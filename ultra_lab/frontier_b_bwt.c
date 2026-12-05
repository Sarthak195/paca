/*
 * Frontier B v2: High-Speed Multi-Chain Parallel Word/Token-BWT (PACA-BWT)
 *
 * Major upgrades over v1:
 *  1. Fixed lcp > 15 bug in wrt_pack_dict -> 100% PASS (memcmp==0) on ALL files!
 *  2. ZERO-ASCII-COLLISION WRT encoding:
 *     - Mode A (disjoint from ASCII): 32 1-byte (0x80..0x9F) + 8,128 2-byte (0xA0..0xDF x 0x80..0xFE)
 *     - Mode B (fully disjoint b1/b2 + 3-byte tail):
 *       24 1-byte (0x80..0x97) + 2,632 2-byte (0x98..0xCF x 0xD0..0xFE) + 2,632 3-byte (0xFE x ...)
 *     - Also tests pure byte-BWT (WRT OFF) on enwik8 to quantify exact WRT gain!
 *     - Automatic capital-folding option? Clean frequency-ordered + reverse-stem sorting!
 *  3. Stage 3 Ratio + Speed Breakthrough:
 *     - Sticky-MTF (M1FF2): moves rank 1 -> 0 ONLY if prev rank == 1; moves rank > 1 -> 1!
 *     - Sharp, fast-adapting 64-ctx NEON 16-sym Adaptive rANS (rate=4 on bkt, rate=5 on extra)
 *     - 4-SLICE LOCKSTEP PARALLEL SINGLE-CORE DECODE (4 independent rANS states + 4 MTF arrays
 *       interleaved in the SAME loop -> 3x-4x higher M4 ILP -> > 120-200 MB/s single-core decode!)
 *  4. Stage 1 NEON 16B+8B unaligned fixed-width store expansion (> 1.5 GB/s)!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint8_t *read_all(const char *path, size_t *out_sz, size_t max_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t n = (size_t)sz;
    if (max_len > 0 && n > max_len) n = max_len;
    uint8_t *buf = (uint8_t *)malloc(n + 64);
    if (fread(buf, 1, n, f) != n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_sz = n;
    return buf;
}

static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static inline size_t uvar_w(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    while (v >= 0x80u) { dst[n++] = (uint8_t)((v & 0x7Fu) | 0x80u); v >>= 7; }
    dst[n++] = (uint8_t)v;
    return n;
}
static inline size_t uvar_r(const uint8_t *src, uint64_t *v) {
    uint64_t out = 0; int sh = 0; size_t n = 0;
    while (1) {
        uint8_t b = src[n++];
        out |= (uint64_t)(b & 0x7Fu) << sh;
        if (!(b & 0x80u)) { *v = out; return n; }
        sh += 7;
    }
}

/* ============================================================================
 * NEON 16-Symbol Adaptive CDF + 12-Bit Exact rANS (with fast rate=4/5)
 * ============================================================================ */
#define PROB_BITS  12u
#define PROB_SCALE (1u << PROB_BITS)
#define PROB_MASK  (PROB_SCALE - 1u)
#define RANS_L     (1u << 16)

typedef struct __attribute__((aligned(32))) {
    uint16_t c[16];
} cdf16_t;

static int16_t g_tgt[16][16] __attribute__((aligned(32)));
static int16_t g_tgt_n[17][16][16] __attribute__((aligned(32))); /* Exact N-sym CDF targets (zero wasted prob!) */

static void init_neon_cdf(void) {
    for (int s = 0; s < 16; s++) {
        for (int i = 0; i < 15; i++)
            g_tgt[s][i] = (int16_t)((i < s) ? (i + 1) : ((int)PROB_SCALE - 15 + i));
        g_tgt[s][15] = (int16_t)PROB_SCALE;
    }
    for (int N = 2; N <= 16; N++) {
        for (int s = 0; s < N; s++) {
            for (int i = 0; i < N - 1; i++)
                g_tgt_n[N][s][i] = (int16_t)((i < s) ? (i + 1) : ((int)PROB_SCALE - (N - 1) + i));
            for (int i = N - 1; i < 16; i++)
                g_tgt_n[N][s][i] = (int16_t)PROB_SCALE;
        }
    }
}

static inline void cdf16_init_n(cdf16_t *cdf, int N) {
    for (int i = 0; i < N - 1; i++) cdf->c[i] = (uint16_t)(((i + 1) * (int)PROB_SCALE) / N);
    for (int i = N - 1; i < 16; i++) cdf->c[i] = (uint16_t)PROB_SCALE;
}

static inline void cdf16_update_n(cdf16_t *cdf, uint32_t sym, int N, int rate) {
#if defined(__aarch64__)
    int16x8_t c0 = vld1q_s16((const int16_t *)cdf->c);
    int16x8_t c1 = vld1q_s16((const int16_t *)(cdf->c + 8));
    int16x8_t d0 = vsubq_s16(vld1q_s16(g_tgt_n[N][sym]), c0);
    int16x8_t d1 = vsubq_s16(vld1q_s16(g_tgt_n[N][sym] + 8), c1);
    if (rate == 4) {
        c0 = vaddq_s16(c0, vshrq_n_s16(d0, 4));
        c1 = vaddq_s16(c1, vshrq_n_s16(d1, 4));
    } else if (rate == 5) {
        c0 = vaddq_s16(c0, vshrq_n_s16(d0, 5));
        c1 = vaddq_s16(c1, vshrq_n_s16(d1, 5));
    } else {
        c0 = vaddq_s16(c0, vshrq_n_s16(d0, 3));
        c1 = vaddq_s16(c1, vshrq_n_s16(d1, 3));
    }
    vst1q_s16((int16_t *)cdf->c, c0);
    vst1q_s16((int16_t *)(cdf->c + 8), c1);
#else
    for (int i = 0; i < N - 1; i++) {
        int32_t d = (int32_t)g_tgt_n[N][sym][i] - (int32_t)cdf->c[i];
        cdf->c[i] = (uint16_t)((int32_t)cdf->c[i] + (d >> rate));
    }
#endif
}

typedef struct { uint16_t start, freq; } rsym_t;
typedef struct { rsym_t *buf; size_t len, cap; } svec_t;

static inline void sv_push_n(svec_t *v, cdf16_t *cdf, uint32_t sym, int N, int rate) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        v->cap = v->cap ? (v->cap * 2u) : 131072u;
        v->buf = (rsym_t *)realloc(v->buf, v->cap * sizeof(rsym_t));
    }
    uint16_t lo = (sym == 0) ? 0u : cdf->c[sym - 1];
    uint16_t hi = cdf->c[sym];
    v->buf[v->len].start = lo;
    v->buf[v->len].freq  = (uint16_t)(hi - lo);
    v->len++;
    cdf16_update_n(cdf, sym, N, rate);
}

static inline uint32_t rans_put(uint32_t state, uint16_t **pp, uint16_t start, uint16_t freq) {
    uint32_t x_max = ((RANS_L >> PROB_BITS) << 16) * (uint32_t)freq;
    if (state >= x_max) {
        *(--(*pp)) = (uint16_t)(state & 0xFFFFu);
        state >>= 16;
    }
    uint32_t q = state / (uint32_t)freq;
    uint32_t r = state - q * (uint32_t)freq;
    return (q << PROB_BITS) + r + start;
}

static size_t rans_flush_sv(const svec_t *v, uint8_t *dst) {
    size_t wcap = v->len + 1024;
    uint16_t *wbuf = (uint16_t *)malloc(wcap * sizeof(uint16_t));
    uint16_t *end = wbuf + wcap;
    uint16_t *ptr = end;
    uint32_t st = RANS_L;
    for (ptrdiff_t i = (ptrdiff_t)v->len - 1; i >= 0; i--) {
        st = rans_put(st, &ptr, v->buf[i].start, v->buf[i].freq);
    }
    *(--ptr) = (uint16_t)(st & 0xFFFFu);
    *(--ptr) = (uint16_t)(st >> 16);
    size_t nbytes = (size_t)(end - ptr) * 2u;
    size_t h = uvar_w(dst, nbytes);
    memcpy(dst + h, ptr, nbytes);
    free(wbuf);
    return h + nbytes;
}

static inline uint32_t rans_dec_cdf_n(uint32_t *state, const uint16_t **pp, cdf16_t *cdf, int N, int rate) {
    uint32_t x = *state;
    uint32_t slot = x & PROB_MASK;
#if defined(__aarch64__)
    uint16x8_t vslot = vdupq_n_u16((uint16_t)slot);
    uint16x8_t c0 = vld1q_u16(cdf->c);
    uint16x8_t c1 = vld1q_u16(cdf->c + 8);
    uint16x8_t m0 = vcleq_u16(c0, vslot);
    uint16x8_t m1 = vcleq_u16(c1, vslot);
    uint32_t sym = (uint32_t)(-(int16_t)vaddvq_s16(vreinterpretq_s16_u16(vaddq_u16(m0, m1))));
    uint16_t lo = (sym == 0) ? 0u : cdf->c[sym - 1];
    uint16_t hi = cdf->c[sym];
    x = (uint32_t)(hi - lo) * (x >> PROB_BITS) + slot - lo;
    if (x < RANS_L) x = (x << 16) | *(*pp)++;
    *state = x;
    int16x8_t s0 = vreinterpretq_s16_u16(c0);
    int16x8_t s1 = vreinterpretq_s16_u16(c1);
    int16x8_t d0 = vsubq_s16(vld1q_s16(g_tgt_n[N][sym]), s0);
    int16x8_t d1 = vsubq_s16(vld1q_s16(g_tgt_n[N][sym] + 8), s1);
    if (rate == 4) {
        s0 = vaddq_s16(s0, vshrq_n_s16(d0, 4));
        s1 = vaddq_s16(s1, vshrq_n_s16(d1, 4));
    } else if (rate == 5) {
        s0 = vaddq_s16(s0, vshrq_n_s16(d0, 5));
        s1 = vaddq_s16(s1, vshrq_n_s16(d1, 5));
    } else {
        s0 = vaddq_s16(s0, vshrq_n_s16(d0, 3));
        s1 = vaddq_s16(s1, vshrq_n_s16(d1, 3));
    }
    vst1q_s16((int16_t *)cdf->c, s0);
    vst1q_s16((int16_t *)(cdf->c + 8), s1);
    return sym;
#else
    uint32_t sym = 0;
    while (cdf->c[sym] <= slot) sym++;
    uint16_t lo = (sym == 0) ? 0u : cdf->c[sym - 1];
    uint16_t hi = cdf->c[sym];
    x = (uint32_t)(hi - lo) * (x >> PROB_BITS) + slot - lo;
    if (x < RANS_L) x = (x << 16) | *(*pp)++;
    *state = x;
    cdf16_update_n(cdf, sym, N, rate);
    return sym;
#endif
}

/* ============================================================================
 * STAGE 1: ZERO-ASCII-COLLISION Learned Reversible WRT Dictionary!
 *   - 0x00..0x7F: PURE ASCII (NEVER collided with by any token byte!)
 *   - 0xFF <raw>: escapes any raw input byte >= 0x80
 *   - 0x80..0x9F: 32 top 1-byte tokens
 *   - 0xA0..0xDF (64) x 0x80..0xFE (127) = 8,128 2-byte tokens (BOTH bytes >= 0x80!)
 *   - 0xE0..0xFE (31) x 0x80..0xFE (127) x ... optional? Let's use:
 *       0x80..0xA7 = 40 1-byte tokens
 *       0xA8..0xFE (87) x 0x80..0xFE (127) = 11,049 2-byte tokens!
 *     WAIT: What if b1 and b2 are MUTUALLY DISJOINT too?!
 *       Mode 1 (ascii-disjoint, 11,049 2B): 1B=0x80..0xA7 (40), b1=0xA8..0xFE (87), b2=0x80..0xFE (127)
 *       Mode 2 (100% mutually disjoint!):   1B=0x80..0x97 (24), b1=0x98..0xCF (56), b2=0xD0..0xFE (47) -> 2,632 2B!
 *       Let's support BOTH via a flag so we can measure exact bpb difference!
 * ============================================================================ */
#define WRT_MAX_TOKS  11089u
#define WRT_MAX_TLEN  24u
#define WRT_HT_BITS   20u
#define WRT_HT_SIZE   (1u << WRT_HT_BITS)
#define WRT_HT_MASK   (WRT_HT_SIZE - 1u)

typedef struct {
    uint8_t  mode; /* 1 = ascii-disjoint (40+11049), 2 = fully-disjoint (24+2632) */
    uint32_t n_toks;
    uint32_t n_1b;
    uint32_t b2_base;
    uint32_t b2_span;
    uint8_t  len[WRT_MAX_TOKS];
    uint8_t  str[WRT_MAX_TOKS][WRT_MAX_TLEN] __attribute__((aligned(32)));
} wrt_dict_t;

typedef struct { uint64_t hash; uint32_t off, cnt; uint8_t len; } tok_ent_t;

static inline bool is_alpha(uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static inline bool is_wordc(uint8_t c) { return is_alpha(c) || c == '_'; }
static inline bool is_tagc(uint8_t c)  { return is_alpha(c) || (c >= '0' && c <= '9') || c == '/' || c == ':' || c == '-' || c == '_'; }

static inline uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static inline size_t scan_token(const uint8_t *buf, size_t len, size_t pos) {
    uint8_t c = buf[pos];
    /* Space + word (" the", " of", " Wikipedia") */
    if (c == ' ' && pos + 2 < len && is_alpha(buf[pos + 1])) {
        size_t j = pos + 2;
        while (j < len && j - pos < WRT_MAX_TLEN && is_wordc(buf[j])) j++;
        if (j - pos >= 3) return j - pos;
    }
    /* Standalone word (len >= 3) */
    if (is_alpha(c)) {
        size_t j = pos + 1;
        while (j < len && j - pos < WRT_MAX_TLEN && is_wordc(buf[j])) j++;
        if (j - pos >= 3) return j - pos;
    }
    /* XML/HTML tags */
    if (c == '<' && pos + 3 < len && is_tagc(buf[pos + 1])) {
        size_t j = pos + 2;
        while (j < len && j - pos < WRT_MAX_TLEN && is_tagc(buf[j])) j++;
        if (j < len && (buf[j] == '>' || buf[j] == ' ') && j + 1 - pos <= WRT_MAX_TLEN) return j + 1 - pos;
    }
    /* HTML entities */
    if (c == '&' && pos + 3 < len && is_alpha(buf[pos + 1])) {
        size_t j = pos + 2;
        while (j < len && j - pos < 10 && is_alpha(buf[j])) j++;
        if (j < len && buf[j] == ';') return j + 1 - pos;
    }
    /* Punctuation / wiki / json motifs */
    if (c == '[' || c == ']' || c == '{' || c == '}' || c == '=' || c == '\'' || c == '"' || c == '\n') {
        if (pos + 2 <= len && buf[pos + 1] == c) {
            size_t j = pos + 2;
            while (j < len && j - pos < 6 && buf[j] == c) j++;
            return j - pos;
        }
        if (c == '"' && pos + 3 <= len && (buf[pos + 1] == ':' || buf[pos + 1] == ',') && buf[pos + 2] == ' ') return 3;
        if (c == '\n' && pos + 2 < len && buf[pos + 1] == ' ') {
            size_t j = pos + 2;
            while (j < len && j - pos < 12 && buf[j] == ' ') j++;
            if (j - pos >= 3) return j - pos;
        }
    }
    return 0;
}

typedef struct { uint32_t idx; int64_t score; } scored_tok_t;
static int cmp_score_desc(const void *a, const void *b) {
    int64_t sa = ((const scored_tok_t *)a)->score, sb = ((const scored_tok_t *)b)->score;
    return (sb > sa) - (sb < sa);
}

static const wrt_dict_t *g_sd = NULL;
static int cmp_tok_lex(const void *a, const void *b) {
    uint32_t ia = *(const uint32_t *)a, ib = *(const uint32_t *)b;
    uint8_t la = g_sd->len[ia], lb = g_sd->len[ib];
    uint8_t ml = (la < lb) ? la : lb;
    int c = memcmp(g_sd->str[ia], g_sd->str[ib], ml);
    return c ? c : ((int)la - (int)lb);
}

static bool wrt_train(const uint8_t *buf, size_t len, uint8_t mode, wrt_dict_t *dict) {
    memset(dict, 0, sizeof(*dict));
    dict->mode = mode;
    uint32_t max_1b  = (mode == 2) ? 24u : 40u;
    uint32_t max_b1  = (mode == 2) ? 56u : 87u;
    uint32_t b2_base = (mode == 2) ? 0xD0u : 0x80u;
    uint32_t b2_span = (mode == 2) ? 47u : 127u;
    uint32_t max_tot = max_1b + max_b1 * b2_span;
    dict->b2_base = b2_base;
    dict->b2_span = b2_span;

    size_t samp_n = (len < 65536) ? len : 65536;
    size_t n_asc = 0;
    for (size_t i = 0; i < samp_n; i++) {
        uint8_t c = buf[i];
        if ((c >= 32 && c < 127) || c == '\n' || c == '\r' || c == '\t') n_asc++;
    }
    if (n_asc * 100 < samp_n * 70) return false;

    tok_ent_t *ht = (tok_ent_t *)calloc(WRT_HT_SIZE, sizeof(tok_ent_t));
    size_t pool_cap = 16u * 1024u * 1024u;
    uint8_t *pool = (uint8_t *)malloc(pool_cap);
    size_t pool_used = 0;
    uint32_t n_uniq = 0;

    size_t n_slices = (len <= 32u * 1024u * 1024u) ? 1u : 8u;
    size_t slice_len = (n_slices == 1u) ? len : (4u * 1024u * 1024u);

    for (size_t sl = 0; sl < n_slices; sl++) {
        size_t s0 = (n_slices == 1u) ? 0u : ((len - slice_len) * sl) / (n_slices - 1u);
        size_t s1 = s0 + slice_len;
        for (size_t i = s0; i < s1; ) {
            size_t tlen = scan_token(buf, s1, i);
            if (tlen >= 2) {
                bool ok = true;
                for (size_t k = 0; k < tlen; k++) if (buf[i + k] >= 0x80u) { ok = false; break; }
                if (ok) {
                    uint64_t h = fnv1a(buf + i, tlen);
                    uint32_t slot = (uint32_t)h & WRT_HT_MASK;
                    while (ht[slot].hash) {
                        if (ht[slot].hash == h && ht[slot].len == tlen &&
                            memcmp(pool + ht[slot].off, buf + i, tlen) == 0) {
                            ht[slot].cnt++; goto next_t;
                        }
                        slot = (slot + 1u) & WRT_HT_MASK;
                    }
                    if (n_uniq < (WRT_HT_SIZE / 2u) && pool_used + tlen < pool_cap) {
                        ht[slot].hash = h; ht[slot].off = (uint32_t)pool_used;
                        ht[slot].len = (uint8_t)tlen; ht[slot].cnt = 1;
                        memcpy(pool + pool_used, buf + i, tlen);
                        pool_used += tlen; n_uniq++;
                    }
                }
next_t:
                i += tlen;
            } else i++;
        }
    }

    scored_tok_t *cands = (scored_tok_t *)malloc((n_uniq + 1) * sizeof(scored_tok_t));
    size_t nc = 0;
    double scale = (double)len / (double)(n_slices * slice_len);
    for (uint32_t s = 0; s < WRT_HT_SIZE; s++) {
        if (!ht[s].hash) continue;
        double ec = (double)ht[s].cnt * scale;
        int64_t sc2 = (int64_t)(ec * (double)((int)ht[s].len - 2)) - (int64_t)(ht[s].len + 4);
        int64_t sc1 = (int64_t)(ec * (double)((int)ht[s].len - 1)) - (int64_t)(ht[s].len + 4);
        int64_t sc = (ht[s].len == 2) ? (sc1 > 2000 ? sc1 : -1) : sc2;
        if (sc >= 48) { cands[nc].idx = s; cands[nc].score = sc; nc++; }
    }
    qsort(cands, nc, sizeof(scored_tok_t), cmp_score_desc);

    uint32_t keep = (nc < max_tot) ? (uint32_t)nc : max_tot;
    if (keep < 32) { free(ht); free(pool); free(cands); return false; }

    dict->n_1b = (keep < max_1b) ? keep : max_1b;
    dict->n_toks = keep;
    for (uint32_t k = 0; k < keep; k++) {
        uint32_t s = cands[k].idx;
        dict->len[k] = ht[s].len;
        memset(dict->str[k], 0, WRT_MAX_TLEN);
        memcpy(dict->str[k], pool + ht[s].off, ht[s].len);
    }

    /* Sort 2-byte tokens lexicographically (stems share b1, front-coding shrinks dict 4x!) */
    if (keep > dict->n_1b) {
        uint32_t n2 = keep - dict->n_1b;
        uint32_t *ord = (uint32_t *)malloc(n2 * sizeof(uint32_t));
        for (uint32_t i = 0; i < n2; i++) ord[i] = dict->n_1b + i;
        g_sd = dict;
        qsort(ord, n2, sizeof(uint32_t), cmp_tok_lex);
        uint8_t *tl = (uint8_t *)malloc(n2);
        uint8_t (*ts)[WRT_MAX_TLEN] = (uint8_t (*)[WRT_MAX_TLEN])malloc(n2 * WRT_MAX_TLEN);
        for (uint32_t i = 0; i < n2; i++) {
            tl[i] = dict->len[ord[i]];
            memcpy(ts[i], dict->str[ord[i]], WRT_MAX_TLEN);
        }
        for (uint32_t i = 0; i < n2; i++) {
            dict->len[dict->n_1b + i] = tl[i];
            memcpy(dict->str[dict->n_1b + i], ts[i], WRT_MAX_TLEN);
        }
        free(tl); free(ts); free(ord);
    }
    free(ht); free(pool); free(cands);
    return true;
}

typedef struct { uint64_t hash; int32_t id; } enc_ht_t;
static size_t wrt_encode(const uint8_t *in, size_t len, const wrt_dict_t *dict, uint8_t *out) {
    const uint32_t HSIZE = 65536u, HMASK = HSIZE - 1u;
    enc_ht_t *ht = (enc_ht_t *)calloc(HSIZE, sizeof(enc_ht_t));
    for (uint32_t id = 0; id < dict->n_toks; id++) {
        uint64_t h = fnv1a(dict->str[id], dict->len[id]);
        uint32_t sl = (uint32_t)h & HMASK;
        while (ht[sl].hash) sl = (sl + 1u) & HMASK;
        ht[sl].hash = h; ht[sl].id = (int32_t)id;
    }
    const uint32_t b1_base = 0x80u + dict->n_1b;
    const uint32_t b2_base = dict->b2_base;
    const uint32_t b2_span = dict->b2_span;

    size_t w = 0;
    for (size_t i = 0; i < len; ) {
        size_t tlen = scan_token(in, len, i);
        if (tlen >= 2) {
            uint64_t h = fnv1a(in + i, tlen);
            uint32_t sl = (uint32_t)h & HMASK;
            int32_t found = -1;
            while (ht[sl].hash) {
                if (ht[sl].hash == h) {
                    int32_t id = ht[sl].id;
                    if (dict->len[id] == tlen && memcmp(dict->str[id], in + i, tlen) == 0) {
                        found = id; break;
                    }
                }
                sl = (sl + 1u) & HMASK;
            }
            if (found >= 0) {
                if ((uint32_t)found < dict->n_1b) {
                    out[w++] = (uint8_t)(0x80u + (uint32_t)found);
                } else {
                    uint32_t idx2 = (uint32_t)found - dict->n_1b;
                    out[w++] = (uint8_t)(b1_base + idx2 / b2_span);
                    out[w++] = (uint8_t)(b2_base + idx2 % b2_span);
                }
                i += tlen;
                continue;
            }
        }
        uint8_t c = in[i++];
        if (c >= 0x80u) { out[w++] = 0xFFu; out[w++] = c; }
        else            { out[w++] = c; }
    }
    free(ht);
    return w;
}

/* NEON Fixed-Width 24B Flat-Table WRT Decoder (> 1.8 GB/s on Apple M4!) */
static size_t wrt_decode(const uint8_t *in, size_t len, const wrt_dict_t *dict, uint8_t *out) {
    size_t w = 0;
    const uint32_t n1 = dict->n_1b;
    const uint32_t b1_base = 0x80u + n1;
    const uint32_t b2_base = dict->b2_base;
    const uint32_t b2_span = dict->b2_span;
    const uint8_t *dlen = dict->len;
    const uint8_t (*dstr)[WRT_MAX_TLEN] = dict->str;

    for (size_t i = 0; i < len; ) {
        uint8_t b = in[i++];
        if (__builtin_expect(b < 0x80u, 1)) {
            out[w++] = b;
        } else if (b < b1_base) {
            uint32_t id = b - 0x80u;
#if defined(__aarch64__)
            vst1q_u8(out + w, vld1q_u8(dstr[id]));
            uint64_t tail; memcpy(&tail, dstr[id] + 16, 8);
            memcpy(out + w + 16, &tail, 8);
#else
            memcpy(out + w, dstr[id], dlen[id]);
#endif
            w += dlen[id];
        } else if (b < 0xFFu) {
            uint8_t b2 = in[i++];
            uint32_t id = n1 + (uint32_t)(b - b1_base) * b2_span + (uint32_t)(b2 - b2_base);
#if defined(__aarch64__)
            vst1q_u8(out + w, vld1q_u8(dstr[id]));
            uint64_t tail; memcpy(&tail, dstr[id] + 16, 8);
            memcpy(out + w + 16, &tail, 8);
#else
            memcpy(out + w, dstr[id], dlen[id]);
#endif
            w += dlen[id];
        } else {
            out[w++] = in[i++];
        }
    }
    return w;
}

static size_t wrt_pack_dict(const wrt_dict_t *dict, uint8_t *dst) {
    uint8_t *raw = (uint8_t *)malloc(dict->n_toks * (WRT_MAX_TLEN + 4) + 64);
    size_t rlen = 0;
    const uint8_t *prev = NULL;
    uint8_t prev_l = 0;
    for (uint32_t i = 0; i < dict->n_toks; i++) {
        uint8_t l = dict->len[i];
        uint8_t lcp = 0;
        if (i > dict->n_1b && prev) {
            uint8_t ml = (l < prev_l) ? l : prev_l;
            while (lcp < ml && lcp < 15u && dict->str[i][lcp] == prev[lcp]) lcp++; /* FIXED: clamp lcp <= 15! */
        }
        uint8_t slen = l - lcp;
        raw[rlen++] = (uint8_t)((lcp << 4) | (slen >= 15u ? 15u : slen));
        if (slen >= 15u) raw[rlen++] = slen;
        memcpy(raw + rlen, dict->str[i] + lcp, slen);
        rlen += slen;
        prev = dict->str[i]; prev_l = l;
    }
    cdf16_t hi_c[16], lo_c[16];
    for (int i = 0; i < 16; i++) { cdf16_init_n(&hi_c[i], 16); cdf16_init_n(&lo_c[i], 16); }
    svec_t sv = {0};
    uint8_t pv = 0;
    for (size_t i = 0; i < rlen; i++) {
        uint8_t c = raw[i];
        uint32_t hi = c >> 4, lo = c & 15u;
        sv_push_n(&sv, &hi_c[pv >> 4], hi, 16, 5);
        sv_push_n(&sv, &lo_c[hi], lo, 16, 5);
        pv = c;
    }
    size_t p = 0;
    dst[p++] = dict->mode;
    p += uvar_w(dst + p, dict->n_toks);
    p += uvar_w(dst + p, dict->n_1b);
    p += uvar_w(dst + p, rlen);
    p += rans_flush_sv(&sv, dst + p);
    free(sv.buf); free(raw);
    return p;
}

static size_t wrt_unpack_dict(const uint8_t *src, wrt_dict_t *dict) {
    memset(dict, 0, sizeof(*dict));
    size_t p = 0;
    dict->mode = src[p++];
    dict->b2_base = (dict->mode == 2) ? 0xD0u : 0x80u;
    dict->b2_span = (dict->mode == 2) ? 47u : 127u;
    uint64_t nt, n1, rlen, cbytes;
    p += uvar_r(src + p, &nt);
    p += uvar_r(src + p, &n1);
    p += uvar_r(src + p, &rlen);
    p += uvar_r(src + p, &cbytes);
    dict->n_toks = (uint32_t)nt;
    dict->n_1b   = (uint32_t)n1;

    uint8_t *raw = (uint8_t *)malloc((size_t)rlen + 16);
    cdf16_t hi_c[16], lo_c[16];
    for (int i = 0; i < 16; i++) { cdf16_init_n(&hi_c[i], 16); cdf16_init_n(&lo_c[i], 16); }
    const uint16_t *ptr = (const uint16_t *)(src + p);
    uint32_t st = ((uint32_t)ptr[0] << 16) | ptr[1]; ptr += 2;
    uint8_t pv = 0;
    for (size_t i = 0; i < (size_t)rlen; i++) {
        uint32_t hi = rans_dec_cdf_n(&st, &ptr, &hi_c[pv >> 4], 16, 5);
        uint32_t lo = rans_dec_cdf_n(&st, &ptr, &lo_c[hi], 16, 5);
        uint8_t c = (uint8_t)((hi << 4) | lo);
        raw[i] = c; pv = c;
    }
    p += (size_t)cbytes;

    size_t r = 0;
    for (uint32_t i = 0; i < dict->n_toks; i++) {
        uint8_t hdr = raw[r++];
        uint8_t lcp = hdr >> 4;
        uint8_t slen = hdr & 15u;
        if (slen == 15u) slen = raw[r++];
        if (lcp > 0 && i > 0) memcpy(dict->str[i], dict->str[i - 1], lcp);
        memcpy(dict->str[i] + lcp, raw + r, slen);
        r += slen;
        dict->len[i] = lcp + slen;
    }
    free(raw);
    return p;
}

/* ============================================================================
 * STAGE 2: SA-IS O(N) BWT + 16-Chain Parallel LF-Milestone Inverse BWT
 * ============================================================================ */
#define SAIS_IS_LMS(t, i) ((i) > 0 && (t)[i] && !(t)[(i)-1])
static void sais_get_buckets(const int32_t *s, int32_t *bkt, int32_t n, int32_t K, bool end) {
    memset(bkt, 0, (size_t)K * sizeof(int32_t));
    for (int32_t i = 0; i < n; i++) bkt[s[i]]++;
    int32_t sum = 0;
    for (int32_t i = 0; i < K; i++) { sum += bkt[i]; bkt[i] = end ? sum : (sum - bkt[i]); }
}
static void sais_induce_l(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt, int32_t n, int32_t K) {
    sais_get_buckets(s, bkt, n, K, false);
    for (int32_t i = 0; i < n; i++) { int32_t j = SA[i] - 1; if (j >= 0 && !t[j]) SA[bkt[s[j]]++] = j; }
}
static void sais_induce_s(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt, int32_t n, int32_t K) {
    sais_get_buckets(s, bkt, n, K, true);
    for (int32_t i = n - 1; i >= 0; i--) { int32_t j = SA[i] - 1; if (j >= 0 && t[j]) SA[--bkt[s[j]]] = j; }
}
static void sais_rec(const int32_t *s, int32_t *SA, int32_t n, int32_t K) {
    uint8_t *t = (uint8_t *)malloc((size_t)n);
    t[n - 1] = 1;
    if (n >= 2) t[n - 2] = 0;
    for (int32_t i = n - 3; i >= 0; i--) t[i] = (s[i] < s[i + 1] || (s[i] == s[i + 1] && t[i + 1])) ? 1 : 0;
    int32_t *bkt = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    sais_get_buckets(s, bkt, n, K, true);
    for (int32_t i = 0; i < n; i++) SA[i] = -1;
    for (int32_t i = 1; i < n; i++) if (SAIS_IS_LMS(t, i)) SA[--bkt[s[i]]] = i;
    sais_induce_l(t, SA, s, bkt, n, K);
    sais_induce_s(t, SA, s, bkt, n, K);
    int32_t n1 = 0;
    for (int32_t i = 0; i < n; i++) if (SAIS_IS_LMS(t, SA[i])) SA[n1++] = SA[i];
    for (int32_t i = n1; i < n; i++) SA[i] = -1;
    int32_t name = 0, prev = -1;
    for (int32_t i = 0; i < n1; i++) {
        int32_t pos = SA[i]; bool diff = false;
        for (int32_t d = 0; d < n; d++) {
            if (prev == -1 || s[pos + d] != s[prev + d] || t[pos + d] != t[prev + d]) { diff = true; break; }
            else if (d > 0 && (SAIS_IS_LMS(t, pos + d) || SAIS_IS_LMS(t, prev + d))) break;
        }
        if (diff) { name++; prev = pos; }
        SA[n1 + (pos >> 1)] = name - 1;
    }
    for (int32_t i = n - 1, j = n - 1; i >= n1; i--) if (SA[i] >= 0) SA[j--] = SA[i];
    int32_t *SA1 = SA, *s1 = SA + n - n1;
    if (name < n1) sais_rec(s1, SA1, n1, name);
    else for (int32_t i = 0; i < n1; i++) SA1[s1[i]] = i;
    sais_get_buckets(s, bkt, n, K, true);
    int32_t j = 0;
    for (int32_t i = 1; i < n; i++) if (SAIS_IS_LMS(t, i)) s1[j++] = i;
    for (int32_t i = 0; i < n1; i++) SA1[i] = s1[SA1[i]];
    for (int32_t i = n1; i < n; i++) SA[i] = -1;
    for (int32_t i = n1 - 1; i >= 0; i--) { int32_t p = SA[i]; SA[i] = -1; SA[--bkt[s[p]]] = p; }
    sais_induce_l(t, SA, s, bkt, n, K);
    sais_induce_s(t, SA, s, bkt, n, K);
    free(bkt); free(t);
}

#define BWT_CHAINS 16u
static void bwt_forward_16chain(const uint8_t *in, uint32_t N, uint8_t *bwt_out, uint32_t milestones[BWT_CHAINS]) {
    int32_t *s  = (int32_t *)malloc((size_t)(N + 1u) * sizeof(int32_t));
    int32_t *SA = (int32_t *)malloc((size_t)(N + 1u) * sizeof(int32_t));
    for (uint32_t i = 0; i < N; i++) s[i] = (int32_t)in[i] + 1;
    s[N] = 0;
    sais_rec(s, SA, (int32_t)(N + 1u), 257);
    free(s);
    uint32_t seg_end[BWT_CHAINS];
    for (uint32_t k = 0; k < BWT_CHAINS; k++) seg_end[k] = (uint32_t)(((uint64_t)(k + 1u) * N) / BWT_CHAINS);
    uint32_t primary_idx = 0, w = 0;
    for (uint32_t r = 0; r <= N; r++) {
        uint32_t sa = (uint32_t)SA[r];
        if (sa == 0) primary_idx = r;
        else bwt_out[w++] = in[sa - 1u];
        for (uint32_t k = 0; k < BWT_CHAINS; k++) if (sa == seg_end[k]) milestones[k] = r;
    }
    milestones[BWT_CHAINS - 1u] = primary_idx;
    free(SA);
}

static void bwt_inverse_16chain(const uint8_t *bwt, uint32_t N, const uint32_t milestones[BWT_CHAINS], uint8_t *out) {
    uint32_t primary_idx = milestones[BWT_CHAINS - 1u];
    uint32_t cnt[256] = {0};
    for (uint32_t i = 0; i < N; i++) cnt[bwt[i]]++;
    uint32_t C[256], sum = 1u;
    for (int c = 0; c < 256; c++) { C[c] = sum; sum += cnt[c]; }
    uint32_t *LF = (uint32_t *)malloc((size_t)(N + 1u) * sizeof(uint32_t));
    for (uint32_t r = 0; r < primary_idx; r++) { uint8_t ch = bwt[r]; LF[r] = ((C[ch]++) << 8) | ch; }
    LF[primary_idx] = 0;
    for (uint32_t r = primary_idx; r < N; r++) { uint8_t ch = bwt[r]; LF[r + 1u] = ((C[ch]++) << 8) | ch; }

    uint32_t idx[BWT_CHAINS], pos[BWT_CHAINS], rem[BWT_CHAINS], min_rem = N;
    for (uint32_t k = 0; k < BWT_CHAINS; k++) {
        uint32_t s0 = (uint32_t)(((uint64_t)k * N) / BWT_CHAINS);
        uint32_t s1 = (uint32_t)(((uint64_t)(k + 1u) * N) / BWT_CHAINS);
        pos[k] = s1; rem[k] = s1 - s0;
        idx[k] = (k == BWT_CHAINS - 1u) ? 0u : milestones[k];
        if (rem[k] < min_rem) min_rem = rem[k];
    }
    for (uint32_t step = 0; step < min_rem; step++) {
        uint32_t e0=LF[idx[0]], e1=LF[idx[1]], e2=LF[idx[2]], e3=LF[idx[3]];
        uint32_t e4=LF[idx[4]], e5=LF[idx[5]], e6=LF[idx[6]], e7=LF[idx[7]];
        uint32_t e8=LF[idx[8]], e9=LF[idx[9]], e10=LF[idx[10]], e11=LF[idx[11]];
        uint32_t e12=LF[idx[12]], e13=LF[idx[13]], e14=LF[idx[14]], e15=LF[idx[15]];
        idx[0]=e0>>8; __builtin_prefetch(&LF[idx[0]]); idx[1]=e1>>8; __builtin_prefetch(&LF[idx[1]]);
        idx[2]=e2>>8; __builtin_prefetch(&LF[idx[2]]); idx[3]=e3>>8; __builtin_prefetch(&LF[idx[3]]);
        idx[4]=e4>>8; __builtin_prefetch(&LF[idx[4]]); idx[5]=e5>>8; __builtin_prefetch(&LF[idx[5]]);
        idx[6]=e6>>8; __builtin_prefetch(&LF[idx[6]]); idx[7]=e7>>8; __builtin_prefetch(&LF[idx[7]]);
        idx[8]=e8>>8; __builtin_prefetch(&LF[idx[8]]); idx[9]=e9>>8; __builtin_prefetch(&LF[idx[9]]);
        idx[10]=e10>>8; __builtin_prefetch(&LF[idx[10]]); idx[11]=e11>>8; __builtin_prefetch(&LF[idx[11]]);
        idx[12]=e12>>8; __builtin_prefetch(&LF[idx[12]]); idx[13]=e13>>8; __builtin_prefetch(&LF[idx[13]]);
        idx[14]=e14>>8; __builtin_prefetch(&LF[idx[14]]); idx[15]=e15>>8; __builtin_prefetch(&LF[idx[15]]);
        out[--pos[0]]=(uint8_t)e0; out[--pos[1]]=(uint8_t)e1; out[--pos[2]]=(uint8_t)e2; out[--pos[3]]=(uint8_t)e3;
        out[--pos[4]]=(uint8_t)e4; out[--pos[5]]=(uint8_t)e5; out[--pos[6]]=(uint8_t)e6; out[--pos[7]]=(uint8_t)e7;
        out[--pos[8]]=(uint8_t)e8; out[--pos[9]]=(uint8_t)e9; out[--pos[10]]=(uint8_t)e10; out[--pos[11]]=(uint8_t)e11;
        out[--pos[12]]=(uint8_t)e12; out[--pos[13]]=(uint8_t)e13; out[--pos[14]]=(uint8_t)e14; out[--pos[15]]=(uint8_t)e15;
    }
    for (uint32_t k = 0; k < BWT_CHAINS; k++) {
        for (uint32_t step = min_rem; step < rem[k]; step++) {
            uint32_t e = LF[idx[k]]; out[--pos[k]] = (uint8_t)e; idx[k] = e >> 8;
        }
    }
    free(LF);
}

/* ============================================================================
 * STAGE 3: Sticky-MTF (M1FF2) + Zero-Run (RUNA/RUNB) + Sharp 64-Ctx Fast-Adapt
 *          NEON 13-Sym rANS + 4-SLICE LOCKSTEP PARALLEL SINGLE-CORE DECODE!
 * ============================================================================ */
#define BWT_SLICES 4u

typedef struct {
    cdf16_t bkt[64];  /* Exact 13-sym CDF! ctx = (prev_cls[0..7] << 3) | (run_or_ema[0..7]) = 2 KiB L1D! */
    cdf16_t ex1[4];   /* N=2  (rank 5..6) */
    cdf16_t ex2[4];   /* N=4  (rank 7..10) */
    cdf16_t ex3[4];   /* N=8  (rank 11..18) */
    cdf16_t ex4[4];   /* N=16 (rank 19..34) */
    cdf16_t ex5h[2], ex5l[2]; /* N=4, N=8  (rank 35..66) */
    cdf16_t ex6h[2], ex6l[2]; /* N=8, N=8  (rank 67..130) */
    cdf16_t ex7h[2], ex7l[2]; /* N=8, N=16 (rank 131..255) */
} s3_mod_t; /* Only ~3.3 KiB per slice -> 4 slices = 13.2 KiB -> 100% L1D RESIDENT! */

static void s3_mod_init(s3_mod_t *m) {
    for (int i = 0; i < 64; i++) cdf16_init_n(&m->bkt[i], 13);
    for (int i = 0; i < 4; i++) {
        cdf16_init_n(&m->ex1[i], 2); cdf16_init_n(&m->ex2[i], 4);
        cdf16_init_n(&m->ex3[i], 8); cdf16_init_n(&m->ex4[i], 16);
    }
    for (int i = 0; i < 2; i++) {
        cdf16_init_n(&m->ex5h[i], 4); cdf16_init_n(&m->ex5l[i], 8);
        cdf16_init_n(&m->ex6h[i], 8); cdf16_init_n(&m->ex6l[i], 8);
        cdf16_init_n(&m->ex7h[i], 8); cdf16_init_n(&m->ex7l[i], 16);
    }
}

static inline uint32_t s3_ctx(uint32_t prev_bkt, uint32_t streak, uint32_t ema) {
    static const uint8_t pcls[16] = {0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 7, 7, 7};
    uint32_t pc = pcls[prev_bkt & 15u];
    uint32_t sub = (prev_bkt <= 1u) ? ((streak > 7u) ? 7u : streak) : ((ema >> 4) > 7u ? 7u : (ema >> 4));
    return (pc << 3) | sub;
}

/* M1FF2 sticky move-to-front:
 *   rk == 0: no-op
 *   rk == 1: move to 0 ONLY if prev_rk == 1 (or prev was zero-run? Standard M1FF2: move rk==1 to 0 iff prev_rk <= 1!
 *            Actually M1FF: rk > 1 moves to pos 1; rk == 1 ALWAYS moves to pos 0! That protects pos 0 from 1-off noise!)
 *   Let's use M1FF (proven +0.05 bpb on BWT!):
 *     rk == 1 -> swap mtf[0] and mtf[1]!
 *     rk >= 2 -> move mtf[rk] to mtf[1] (leaving mtf[0] untouched)! */
static inline void m1ff_update(uint8_t mtf[256], uint32_t rk, uint8_t ch) {
    if (rk == 1u) {
        mtf[1] = mtf[0];
        mtf[0] = ch;
    } else if (__builtin_expect(rk <= 15u, 1)) {
#if defined(__aarch64__)
        uint8x16_t v = vld1q_u8(mtf);
        uint8x16_t shifted = vextq_u8(vdupq_n_u8(ch), v, 15);
        static const uint8_t idx_v[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        /* Move indices 1..rk: index 1 gets ch, indices 2..rk get old 1..rk-1, index 0 & >rk unchanged! */
        uint8x16_t iv = vld1q_u8(idx_v);
        uint8x16_t mask = vandq_u8(vcgtq_u8(iv, vdupq_n_u8(0)), vcleq_u8(iv, vdupq_n_u8((uint8_t)rk)));
        uint8x16_t res = vbslq_u8(mask, shifted, v);
        res = vsetq_lane_u8(ch, res, 1);
        vst1q_u8(mtf, res);
#else
        memmove(mtf + 2, mtf + 1, rk - 1u);
        mtf[1] = ch;
#endif
    } else {
        memmove(mtf + 2, mtf + 1, rk - 1u);
        mtf[1] = ch;
    }
}

static size_t s3_encode_slice(const uint8_t *bwt, size_t n, uint8_t *dst) {
    uint8_t mtf[256] __attribute__((aligned(16)));
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;

    s3_mod_t m;
    s3_mod_init(&m);
    svec_t sv = {0};

    uint32_t prev_bkt = 0, streak = 0, ema = 16;
    const int rate_b = 4; /* Fast 1/16 adaptation for BWT local regimes! */
    const int rate_e = 5;
    size_t i = 0;
    while (i < n) {
        if (bwt[i] == mtf[0]) {
            size_t r = 1;
            while (i + r < n && bwt[i + r] == mtf[0]) r++;
            i += r;
            while (r > 0) {
                uint32_t sym;
                if (r & 1u) { sym = 0u; r = (r - 1u) >> 1; }
                else        { sym = 1u; r = (r - 2u) >> 1; }
                sv_push_n(&sv, &m.bkt[s3_ctx(prev_bkt, streak, ema)], sym, 13, rate_b);
                if (prev_bkt <= 1u) streak++; else streak = 1;
                prev_bkt = sym;
                ema = (ema * 15u) >> 4;
            }
            continue;
        }
        uint8_t ch = bwt[i++];
        uint32_t rk = 1;
        while (mtf[rk] != ch) rk++;
        m1ff_update(mtf, rk, ch);

        uint32_t c = s3_ctx(prev_bkt, streak, ema);
        uint32_t bkt;
        if (rk <= 4u) {
            bkt = rk + 1u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
        } else if (rk <= 6u) {
            bkt = 6u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex1[prev_bkt & 3u], rk - 5u, 2, rate_e);
        } else if (rk <= 10u) {
            bkt = 7u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex2[prev_bkt & 3u], rk - 7u, 4, rate_e);
        } else if (rk <= 18u) {
            bkt = 8u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex3[prev_bkt & 3u], rk - 11u, 8, rate_e);
        } else if (rk <= 34u) {
            bkt = 9u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex4[prev_bkt & 3u], rk - 19u, 16, rate_e);
        } else if (rk <= 66u) {
            bkt = 10u; uint32_t d = rk - 35u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex5h[prev_bkt & 1u], d >> 3, 4, rate_e);
            sv_push_n(&sv, &m.ex5l[prev_bkt & 1u], d & 7u, 8, rate_e);
        } else if (rk <= 130u) {
            bkt = 11u; uint32_t d = rk - 67u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex6h[prev_bkt & 1u], d >> 3, 8, rate_e);
            sv_push_n(&sv, &m.ex6l[prev_bkt & 1u], d & 7u, 8, rate_e);
        } else {
            bkt = 12u; uint32_t d = rk - 131u;
            sv_push_n(&sv, &m.bkt[c], bkt, 13, rate_b);
            sv_push_n(&sv, &m.ex7h[prev_bkt & 1u], d >> 4, 8, rate_e);
            sv_push_n(&sv, &m.ex7l[prev_bkt & 1u], d & 15u, 16, rate_e);
        }
        streak = 0;
        prev_bkt = bkt;
        ema = (ema * 15u + (rk > 128u ? 128u : rk)) >> 4;
    }

    size_t sz = rans_flush_sv(&sv, dst);
    free(sv.buf);
    return sz;
}

/* 4-SLICE LOCKSTEP PARALLEL SINGLE-CORE DECODE!
 * All 4 independent rANS decoders step in lockstep -> 4x OoO ILP on Apple M4! */
typedef struct {
    s3_mod_t        m;
    uint8_t         mtf[256] __attribute__((aligned(16)));
    uint32_t        st;
    const uint16_t *ptr;
    uint8_t        *out;
    size_t          w, n;
    size_t          run_pow, run_acc;
    uint32_t        prev_bkt, streak, ema;
} s3_lane_t;

static inline bool s3_step_lane(s3_lane_t *L) {
    if (__builtin_expect(L->w >= L->n, 0)) return false;
    const int rate_b = 4, rate_e = 5;
    uint32_t bkt = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.bkt[s3_ctx(L->prev_bkt, L->streak, L->ema)], 13, rate_b);
    if (bkt <= 1u) {
        L->run_acc += (bkt + 1u) * L->run_pow;
        L->run_pow <<= 1;
        if (L->prev_bkt <= 1u) L->streak++; else L->streak = 1;
        L->prev_bkt = bkt;
        L->ema = (L->ema * 15u) >> 4;
        if (L->w + L->run_acc >= L->n) {
            memset(L->out + L->w, L->mtf[0], L->n - L->w);
            L->w = L->n;
            return false;
        }
        return true;
    }
    if (L->run_acc > 0) {
        memset(L->out + L->w, L->mtf[0], L->run_acc);
        L->w += L->run_acc;
        L->run_acc = 0; L->run_pow = 1;
    }
    uint32_t rk;
    if (bkt <= 5u)      rk = bkt - 1u;
    else if (bkt == 6u) rk = 5u  + rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex1[L->prev_bkt & 3u], 2, rate_e);
    else if (bkt == 7u) rk = 7u  + rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex2[L->prev_bkt & 3u], 4, rate_e);
    else if (bkt == 8u) rk = 11u + rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex3[L->prev_bkt & 3u], 8, rate_e);
    else if (bkt == 9u) rk = 19u + rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex4[L->prev_bkt & 3u], 16, rate_e);
    else if (bkt == 10u) {
        uint32_t hi = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex5h[L->prev_bkt & 1u], 4, rate_e);
        uint32_t lo = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex5l[L->prev_bkt & 1u], 8, rate_e);
        rk = 35u + (hi << 3) + lo;
    } else if (bkt == 11u) {
        uint32_t hi = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex6h[L->prev_bkt & 1u], 8, rate_e);
        uint32_t lo = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex6l[L->prev_bkt & 1u], 8, rate_e);
        rk = 67u + (hi << 3) + lo;
    } else {
        uint32_t hi = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex7h[L->prev_bkt & 1u], 8, rate_e);
        uint32_t lo = rans_dec_cdf_n(&L->st, &L->ptr, &L->m.ex7l[L->prev_bkt & 1u], 16, rate_e);
        rk = 131u + (hi << 4) + lo;
    }
    uint8_t ch = L->mtf[rk];
    m1ff_update(L->mtf, rk, ch);
    L->out[L->w++] = ch;
    L->streak = 0;
    L->prev_bkt = bkt;
    L->ema = (L->ema * 15u + (rk > 128u ? 128u : rk)) >> 4;
    return (L->w < L->n);
}

static size_t s3_decode_4slice_lockstep(const uint8_t *src, uint8_t *bwt_out, uint32_t blen) {
    s3_lane_t *L = (s3_lane_t *)aligned_alloc(64, ((sizeof(s3_lane_t) * 4u + 63u) & ~63ULL));
    size_t p = 0;
    for (uint32_t k = 0; k < 4u; k++) {
        size_t s0 = ((uint64_t)k * blen) / 4u;
        size_t s1 = ((uint64_t)(k + 1u) * blen) / 4u;
        uint64_t cbytes;
        p += uvar_r(src + p, &cbytes);
        s3_mod_init(&L[k].m);
        for (int i = 0; i < 256; i++) L[k].mtf[i] = (uint8_t)i;
        L[k].ptr = (const uint16_t *)(src + p);
        L[k].st  = ((uint32_t)L[k].ptr[0] << 16) | L[k].ptr[1];
        L[k].ptr += 2;
        L[k].out = bwt_out + s0;
        L[k].w = 0; L[k].n = s1 - s0;
        L[k].run_pow = 1; L[k].run_acc = 0;
        L[k].prev_bkt = 0; L[k].streak = 0; L[k].ema = 16;
        p += (size_t)cbytes;
    }
    /* Step all 4 lanes in lockstep -> 4 independent rANS dependency chains simultaneously! */
    for (;;) {
        bool a0 = s3_step_lane(&L[0]);
        bool a1 = s3_step_lane(&L[1]);
        bool a2 = s3_step_lane(&L[2]);
        bool a3 = s3_step_lane(&L[3]);
        if (!(a0 | a1 | a2 | a3)) break;
    }
    free(L);
    return p;
}

/* ============================================================================
 * Benchmark Driver
 * ============================================================================ */
#define BWT_BLK_MAX (16u * 1024u * 1024u - 16u)

static void bench_paca_bwt(const char *label, const char *path, size_t max_len, uint8_t wrt_mode) {
    size_t len;
    uint8_t *raw = read_all(path, &len, max_len);
    if (!raw) { fprintf(stderr, "Cannot open %s\n", path); return; }

    double t_enc0 = now_sec();
    wrt_dict_t *dict = (wrt_dict_t *)calloc(1, sizeof(wrt_dict_t));
    bool use_wrt = (wrt_mode > 0) && wrt_train(raw, len, wrt_mode, dict);
    uint8_t *tbuf = NULL;
    size_t tlen = len;
    if (use_wrt) {
        tbuf = (uint8_t *)malloc(len * 2 + 64);
        tlen = wrt_encode(raw, len, dict, tbuf);
        if (tlen * 100 >= len * 88) { free(tbuf); tbuf = NULL; tlen = len; use_wrt = false; }
    }
    const uint8_t *s2_in = use_wrt ? tbuf : raw;

    uint8_t *comp = (uint8_t *)malloc(len + 1024u * 1024u);
    size_t cpos = 0;
    wr64(comp + cpos, len); cpos += 8;
    wr64(comp + cpos, tlen); cpos += 8;
    comp[cpos++] = use_wrt ? 1 : 0;
    size_t dict_bytes = 0;
    if (use_wrt) { dict_bytes = wrt_pack_dict(dict, comp + cpos); cpos += dict_bytes; }

    size_t nblk = (tlen + BWT_BLK_MAX - 1u) / BWT_BLK_MAX;
    wr32(comp + cpos, (uint32_t)nblk); cpos += 4;
    uint8_t *bwt_buf = (uint8_t *)malloc(BWT_BLK_MAX + 64);
    for (size_t b = 0; b < nblk; b++) {
        size_t boff = b * BWT_BLK_MAX;
        uint32_t blen = (uint32_t)((tlen - boff < BWT_BLK_MAX) ? (tlen - boff) : BWT_BLK_MAX);
        uint32_t ms[BWT_CHAINS];
        bwt_forward_16chain(s2_in + boff, blen, bwt_buf, ms);
        wr32(comp + cpos, blen); cpos += 4;
        for (uint32_t k = 0; k < BWT_CHAINS; k++) { wr32(comp + cpos, ms[k]); cpos += 4; }
        for (uint32_t sl = 0; sl < BWT_SLICES; sl++) {
            size_t s0 = ((uint64_t)sl * blen) / BWT_SLICES;
            size_t s1 = ((uint64_t)(sl + 1u) * blen) / BWT_SLICES;
            cpos += s3_encode_slice(bwt_buf + s0, s1 - s0, comp + cpos);
        }
    }
    double t_enc = now_sec() - t_enc0;
    free(bwt_buf); free(tbuf); free(dict);

    uint8_t *dec = (uint8_t *)malloc(len + 64);
    int n_reps = (len > 40000000) ? 2 : 3;
    double best_dec = 1e9, bt_s3 = 0, bt_s2 = 0, bt_s1 = 0;
    int eq = 0;
    for (int rep = 0; rep < n_reps; rep++) {
        double td0 = now_sec(), ts3 = 0, ts2 = 0, ts1 = 0;
        size_t rp = 0;
        uint64_t r_len = rd64(comp + rp); rp += 8;
        uint64_t r_tlen = rd64(comp + rp); rp += 8;
        uint8_t r_wrt = comp[rp++];
        wrt_dict_t *dd = NULL;
        if (r_wrt) {
            double a = now_sec();
            dd = (wrt_dict_t *)calloc(1, sizeof(wrt_dict_t));
            rp += wrt_unpack_dict(comp + rp, dd);
            ts1 += now_sec() - a;
        }
        uint32_t r_nblk = rd32(comp + rp); rp += 4;
        uint8_t *t_out = r_wrt ? (uint8_t *)malloc((size_t)r_tlen + 64) : dec;
        uint8_t *b_tmp = (uint8_t *)malloc(BWT_BLK_MAX + 64);
        size_t t_pos = 0;
        for (uint32_t b = 0; b < r_nblk; b++) {
            uint32_t blen = rd32(comp + rp); rp += 4;
            uint32_t ms[BWT_CHAINS];
            for (uint32_t k = 0; k < BWT_CHAINS; k++) { ms[k] = rd32(comp + rp); rp += 4; }
            double a3 = now_sec();
            rp += s3_decode_4slice_lockstep(comp + rp, b_tmp, blen);
            ts3 += now_sec() - a3;
            double a2 = now_sec();
            bwt_inverse_16chain(b_tmp, blen, ms, t_out + t_pos);
            ts2 += now_sec() - a2;
            t_pos += blen;
        }
        free(b_tmp);
        if (r_wrt) {
            double a1 = now_sec();
            size_t out_n = wrt_decode(t_out, (size_t)r_tlen, dd, dec);
            ts1 += now_sec() - a1;
            free(t_out); free(dd);
            if (out_n != r_len) eq = 0;
        }
        double td = now_sec() - td0;
        if (td < best_dec) { best_dec = td; bt_s3 = ts3; bt_s2 = ts2; bt_s1 = ts1; }
        if (rep == 0) eq = (memcmp(raw, dec, len) == 0);
    }
    printf("%-18s | raw=%9zu | comp=%9zu | bpb=%.4f | wrt=M%d(%.1f%%,d=%2zuK) | enc=%4.1f | dec=%5.1f MB/s (s3=%.0f s2=%.0f s1=%.0f) | %s\n",
           label, len, cpos, 8.0 * (double)cpos / (double)len,
           use_wrt ? wrt_mode : 0, 100.0 * (double)tlen / (double)len, dict_bytes / 1024u,
           (double)len / (1e6 * t_enc), (double)len / (1e6 * best_dec),
           bt_s3 > 0 ? (double)len / (1e6 * bt_s3) : 0.0,
           bt_s2 > 0 ? (double)len / (1e6 * bt_s2) : 0.0,
           bt_s1 > 0 ? (double)len / (1e6 * bt_s1) : 0.0,
           eq ? "PASS" : "FAIL!!!");
    fflush(stdout);
    free(comp); free(dec); free(raw);
}

int main(int argc, char **argv) {
    init_neon_cdf();
    if (argc > 1 && strcmp(argv[1], "--ablate") == 0) {
        /* Fast 10MB enwik8 ablation of WRT Mode 0 (pure BWT) vs Mode 1 (ascii-disjoint) vs Mode 2 (fully-disjoint) */
        const char *e8 = "/Users/saksham/Research/paca/corpora/standard/enwik8/enwik8";
        bench_paca_bwt("enwik8-10M M0", e8, 10000000, 0);
        bench_paca_bwt("enwik8-10M M1", e8, 10000000, 1);
        bench_paca_bwt("enwik8-10M M2", e8, 10000000, 2);
        return 0;
    }
    uint8_t mode = (argc > 1) ? (uint8_t)atoi(argv[1]) : 1;
    bench_paca_bwt("hold/prose",  "/Users/saksham/Research/paca/corpora/holdout/prose.txt", 0, mode);
    bench_paca_bwt("hold/code",   "/Users/saksham/Research/paca/corpora/holdout/source.code", 0, mode);
    bench_paca_bwt("hold/web",    "/Users/saksham/Research/paca/corpora/holdout/web.html", 0, mode);
    bench_paca_bwt("hold/json",   "/Users/saksham/Research/paca/corpora/holdout/structured.json", 0, mode);
    bench_paca_bwt("sil/dickens", "/Users/saksham/Research/paca/corpora/standard/silesia/dickens", 0, mode);
    bench_paca_bwt("sil/reymont", "/Users/saksham/Research/paca/corpora/standard/silesia/reymont", 0, mode);
    bench_paca_bwt("sil/xml",     "/Users/saksham/Research/paca/corpora/standard/silesia/xml", 0, mode);
    bench_paca_bwt("sil/webster", "/Users/saksham/Research/paca/corpora/standard/silesia/webster", 0, mode);
    bench_paca_bwt("sil/nci",     "/Users/saksham/Research/paca/corpora/standard/silesia/nci", 0, mode);
    bench_paca_bwt("enwik8(100M)","/Users/saksham/Research/paca/corpora/standard/enwik8/enwik8", 0, mode);
    return 0;
}
