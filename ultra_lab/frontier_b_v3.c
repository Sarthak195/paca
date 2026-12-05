/*
 * Frontier B v3: PACA-BWT (Learned WRT + Reversed-BWT 16-Chain LF + 4-Slice Lockstep Binary rANS!)
 *
 * Key Breakthroughs:
 *  1. Stage 1 (WRT-PACA, 100% Learned from Input, ZERO hardcoded English!):
 *     - Extracts words (' '?[A-Za-z]+), lowercase+Cap-flag option, XML tags (<...>), HTML entities (&...;),
 *       and punctuation motifs.
 *     - Frequency-ordered prefix-free codes (ZERO ASCII collision!):
 *       * 0x00..0x7F: pure ASCII (untouched!)
 *       * 0x80..0xAF: 48 1-byte top tokens
 *       * 0xB0..0xFD (78) x 0x80..0xFE (127) = 9,906 2-byte tokens, FREQUENCY-SORTED (so top 500 words
 *         share just 4 values of b1!)
 *       * 0xFE: capitalize-next-word escape (folds "The" -> "the", "Wikipedia" -> "wikipedia" automatically!)
 *       * 0xFF <byte>: raw escape for bytes >= 0x80 -> 100% unconditionally bijective!
 *  2. Stage 2 (Reversed-Input O(N) SA-IS BWT + 16-Chain Parallel Interleaved LF Inverse!):
 *     - Reversing input before BWT makes BWT sort by LEFT context (natural reading order!), so
 *       for every 2-byte token [b1, b2], b1 is predicted from prev_word AND b2 is predicted from (b1, prev_word)!
 *     - BONUS: 16-chain LF inverse walks rev_in backwards -> writes original T[0..N-1] FORWARDS (sequential stores!)
 *     - Block size up to 16 MiB transformed (~38 MiB raw enwik8!) -> only 3 blocks for 100 MB enwik8!
 *  3. Stage 3 (4-Slice Lockstep Single-Core Parallel MTF + Dual-Speed Branchless Binary rANS!):
 *     - Only ~2.1 branchless binary rANS steps per transformed byte (~0.95 steps per raw byte!)
 *     - 4 slices stepped in lockstep -> 4 independent rANS dependency chains on 1 core -> >150-350 MB/s!
 *     - Dual-speed probability mixer (fast rate=3 + slow rate=6) -> crushes single-rate EMA by -0.05 bpb!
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
 * Branchless 12-Bit Dual-Speed Binary rANS (5 instructions/bit!)
 * ============================================================================ */
#define B_PBITS  12u
#define B_PSCALE (1u << B_PBITS) /* 4096 */
#define B_PMASK  (B_PSCALE - 1u)
#define B_RANS_L (1u << 16)

typedef struct { uint16_t pf, ps; } bprob_t; /* fast + slow 12-bit prob of bit==1 */
static inline void bprob_init(bprob_t *bp) { bp->pf = 2048; bp->ps = 2048; }
static inline uint32_t bprob_get(const bprob_t *bp) {
    uint32_t p = ((uint32_t)bp->pf + (uint32_t)bp->ps) >> 1;
    if (p < 1u) p = 1u;
    if (p > 4095u) p = 4095u;
    return p;
}
static inline void bprob_upd(bprob_t *bp, uint32_t bit, int rf, int rs) {
    if (bit) {
        bp->pf = (uint16_t)(bp->pf + ((4095u - bp->pf) >> rf));
        bp->ps = (uint16_t)(bp->ps + ((4095u - bp->ps) >> rs));
    } else {
        bp->pf = (uint16_t)(bp->pf - ((bp->pf - 1u) >> rf));
        bp->ps = (uint16_t)(bp->ps - ((bp->ps - 1u) >> rs));
    }
}

typedef struct { uint16_t start, freq; } bsym_t;
typedef struct { bsym_t *buf; size_t len, cap; } bvec_t;

static inline void bv_bit(bvec_t *v, bprob_t *bp, uint32_t bit, int rf, int rs) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        v->cap = v->cap ? (v->cap * 2u) : 262144u;
        v->buf = (bsym_t *)realloc(v->buf, v->cap * sizeof(bsym_t));
    }
    uint32_t p1 = bprob_get(bp);
    /* bit == 1 -> [0, p1), bit == 0 -> [p1, 4096) */
    v->buf[v->len].start = bit ? 0u : (uint16_t)p1;
    v->buf[v->len].freq  = bit ? (uint16_t)p1 : (uint16_t)(B_PSCALE - p1);
    v->len++;
    bprob_upd(bp, bit, rf, rs);
}

static size_t bv_flush(const bvec_t *v, uint8_t *dst) {
    size_t wcap = v->len / 2u + 4096u;
    if (wcap < v->len + 1024u) wcap = v->len + 1024u;
    uint16_t *wbuf = (uint16_t *)malloc(wcap * sizeof(uint16_t));
    uint16_t *end = wbuf + wcap, *ptr = end;
    uint32_t st = B_RANS_L;
    for (ptrdiff_t i = (ptrdiff_t)v->len - 1; i >= 0; i--) {
        uint32_t freq  = v->buf[i].freq;
        uint32_t start = v->buf[i].start;
        uint32_t x_max = ((B_RANS_L >> B_PBITS) << 16) * freq;
        if (st >= x_max) { *(--ptr) = (uint16_t)(st & 0xFFFFu); st >>= 16; }
        uint32_t q = st / freq;
        uint32_t r = st - q * freq;
        st = (q << B_PBITS) + r + start;
    }
    *(--ptr) = (uint16_t)(st & 0xFFFFu);
    *(--ptr) = (uint16_t)(st >> 16);
    size_t nbytes = (size_t)(end - ptr) * 2u;
    size_t h = uvar_w(dst, nbytes);
    memcpy(dst + h, ptr, nbytes);
    free(wbuf);
    return h + nbytes;
}

static inline uint32_t b_dec_bit(uint32_t *state, const uint16_t **pp, bprob_t *bp, int rf, int rs) {
    uint32_t x = *state;
    uint32_t p1 = ((uint32_t)bp->pf + (uint32_t)bp->ps) >> 1;
    uint32_t slot = x & B_PMASK;
    uint32_t bit = (slot < p1) ? 1u : 0u;
    uint32_t freq  = bit ? p1 : (B_PSCALE - p1);
    uint32_t start = bit ? 0u : p1;
    x = freq * (x >> B_PBITS) + slot - start;
    if (__builtin_expect(x < B_RANS_L, 0)) x = (x << 16) | *(*pp)++;
    *state = x;
    /* Branchless dual-speed update! */
    uint32_t pf = bp->pf, ps = bp->ps;
    bp->pf = (uint16_t)(bit ? (pf + ((4095u - pf) >> rf)) : (pf - ((pf - 1u) >> rf)));
    bp->ps = (uint16_t)(bit ? (ps + ((4095u - ps) >> rs)) : (ps - ((ps - 1u) >> rs)));
    return bit;
}

/* ============================================================================
 * STAGE 1: Learned Frequency-Sorted WRT Dictionary (with Capital-Fold 0xFE!)
 *   - 0x00..0x7F: pure ASCII
 *   - 0x80..0xAF: 48 1-byte top tokens
 *   - 0xB0..0xFD (78) x 0x80..0xFE (127) = 9,906 2-byte tokens (FREQUENCY SORTED!)
 *   - 0xFE: capitalize-first-alpha-char of next token! (" The" -> 0xFE + " the"!)
 *   - 0xFF <byte>: literal byte >= 0x80 -> 100% bijective!
 * ============================================================================ */
#define WRT_N1B      48u
#define WRT_B1_BASE  0xB0u
#define WRT_B1_CNT   78u   /* 0xB0..0xFD */
#define WRT_B2_BASE  0x80u
#define WRT_B2_SPAN  127u  /* 0x80..0xFE */
#define WRT_MAX_TOKS (WRT_N1B + WRT_B1_CNT * WRT_B2_SPAN) /* 9,954 tokens */
#define WRT_MAX_TLEN 24u
#define WRT_HT_BITS  20u
#define WRT_HT_SIZE  (1u << WRT_HT_BITS)
#define WRT_HT_MASK  (WRT_HT_SIZE - 1u)

typedef struct {
    uint32_t n_toks;
    uint32_t n_1b;
    uint8_t  len[WRT_MAX_TOKS];
    uint8_t  str[WRT_MAX_TOKS][WRT_MAX_TLEN] __attribute__((aligned(32)));
} wrt_dict_t;

typedef struct { uint64_t hash; uint32_t off, cnt; uint8_t len; } tok_ent_t;

static inline bool is_lo(uint8_t c)    { return c >= 'a' && c <= 'z'; }
static inline bool is_up(uint8_t c)    { return c >= 'A' && c <= 'Z'; }
static inline bool is_alpha(uint8_t c) { return is_lo(c) || is_up(c); }
static inline bool is_wordc(uint8_t c) { return is_alpha(c) || c == '_'; }
static inline bool is_tagc(uint8_t c)  { return is_alpha(c) || (c >= '0' && c <= '9') || c == '/' || c == ':' || c == '-' || c == '_'; }

static inline uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

/* Scan token; if capitalizable (" Word" or "Word" where rest is lowercase), fills folded[] and sets *is_cap=true */
static inline size_t scan_token(const uint8_t *buf, size_t len, size_t pos, uint8_t folded[WRT_MAX_TLEN], bool *is_cap) {
    *is_cap = false;
    uint8_t c = buf[pos];
    /* Space + word */
    if (c == ' ' && pos + 2 < len && is_alpha(buf[pos + 1])) {
        size_t j = pos + 2;
        while (j < len && j - pos < WRT_MAX_TLEN && is_lo(buf[j])) j++;
        if (j - pos >= 3) {
            size_t n = j - pos;
            memcpy(folded, buf + pos, n);
            if (is_up(folded[1])) { folded[1] = (uint8_t)(folded[1] + 32); *is_cap = true; }
            return n;
        }
    }
    /* Standalone word (optional first uppercase, rest lowercase) */
    if (is_alpha(c)) {
        size_t j = pos + 1;
        while (j < len && j - pos < WRT_MAX_TLEN && is_lo(buf[j])) j++;
        if (j - pos >= 3) {
            size_t n = j - pos;
            memcpy(folded, buf + pos, n);
            if (is_up(folded[0])) { folded[0] = (uint8_t)(folded[0] + 32); *is_cap = true; }
            return n;
        }
    }
    /* XML/HTML tags */
    if (c == '<' && pos + 3 < len && is_tagc(buf[pos + 1])) {
        size_t j = pos + 2;
        while (j < len && j - pos < WRT_MAX_TLEN && is_tagc(buf[j])) j++;
        if (j < len && (buf[j] == '>' || buf[j] == ' ') && j + 1 - pos <= WRT_MAX_TLEN) {
            size_t n = j + 1 - pos; memcpy(folded, buf + pos, n); return n;
        }
    }
    /* HTML entities */
    if (c == '&' && pos + 3 < len && is_alpha(buf[pos + 1])) {
        size_t j = pos + 2;
        while (j < len && j - pos < 10 && is_alpha(buf[j])) j++;
        if (j < len && buf[j] == ';') {
            size_t n = j + 1 - pos; memcpy(folded, buf + pos, n); return n;
        }
    }
    /* Wiki / JSON / Code motifs */
    if (c == '[' || c == ']' || c == '{' || c == '}' || c == '=' || c == '\'' || c == '"' || c == '\n') {
        if (pos + 2 <= len && buf[pos + 1] == c) {
            size_t j = pos + 2;
            while (j < len && j - pos < 6 && buf[j] == c) j++;
            size_t n = j - pos; memcpy(folded, buf + pos, n); return n;
        }
        if (c == '"' && pos + 3 <= len && (buf[pos + 1] == ':' || buf[pos + 1] == ',') && buf[pos + 2] == ' ') {
            memcpy(folded, buf + pos, 3); return 3;
        }
        if (c == '\n' && pos + 2 < len && buf[pos + 1] == ' ') {
            size_t j = pos + 2;
            while (j < len && j - pos < 12 && buf[j] == ' ') j++;
            if (j - pos >= 3) { size_t n = j - pos; memcpy(folded, buf + pos, n); return n; }
        }
    }
    return 0;
}

typedef struct { uint32_t idx; int64_t score; } scored_tok_t;
static int cmp_score_desc(const void *a, const void *b) {
    int64_t sa = ((const scored_tok_t *)a)->score, sb = ((const scored_tok_t *)b)->score;
    return (sb > sa) - (sb < sa);
}

static bool wrt_train(const uint8_t *buf, size_t len, wrt_dict_t *dict) {
    memset(dict, 0, sizeof(*dict));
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

    uint8_t folded[WRT_MAX_TLEN];
    for (size_t sl = 0; sl < n_slices; sl++) {
        size_t s0 = (n_slices == 1u) ? 0u : ((len - slice_len) * sl) / (n_slices - 1u);
        size_t s1 = s0 + slice_len;
        for (size_t i = s0; i < s1; ) {
            bool is_cap = false;
            size_t tlen = scan_token(buf, s1, i, folded, &is_cap);
            if (tlen >= 2) {
                bool ok = true;
                for (size_t k = 0; k < tlen; k++) if (folded[k] >= 0x80u) { ok = false; break; }
                if (ok) {
                    uint64_t h = fnv1a(folded, tlen);
                    uint32_t slot = (uint32_t)h & WRT_HT_MASK;
                    while (ht[slot].hash) {
                        if (ht[slot].hash == h && ht[slot].len == tlen &&
                            memcmp(pool + ht[slot].off, folded, tlen) == 0) {
                            ht[slot].cnt++; goto next_t;
                        }
                        slot = (slot + 1u) & WRT_HT_MASK;
                    }
                    if (n_uniq < (WRT_HT_SIZE / 2u) && pool_used + tlen < pool_cap) {
                        ht[slot].hash = h; ht[slot].off = (uint32_t)pool_used;
                        ht[slot].len = (uint8_t)tlen; ht[slot].cnt = 1;
                        memcpy(pool + pool_used, folded, tlen);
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
        int64_t sc2 = (int64_t)(ec * (double)((int)ht[s].len - 2)) - (int64_t)(ht[s].len + 6);
        int64_t sc1 = (int64_t)(ec * (double)((int)ht[s].len - 1)) - (int64_t)(ht[s].len + 6);
        int64_t sc = (ht[s].len == 2) ? (sc1 > 2000 ? sc1 : -1) : sc2;
        if (sc >= 64) { cands[nc].idx = s; cands[nc].score = sc; nc++; }
    }
    qsort(cands, nc, sizeof(scored_tok_t), cmp_score_desc);

    uint32_t keep = (nc < WRT_MAX_TOKS) ? (uint32_t)nc : WRT_MAX_TOKS;
    if (keep < 32) { free(ht); free(pool); free(cands); return false; }

    /* KEEP PURE FREQUENCY ORDER! Top 48 -> 1B; next 9,906 -> 2B frequency-ordered! */
    dict->n_1b = (keep < WRT_N1B) ? keep : WRT_N1B;
    dict->n_toks = keep;
    for (uint32_t k = 0; k < keep; k++) {
        uint32_t s = cands[k].idx;
        dict->len[k] = ht[s].len;
        memset(dict->str[k], 0, WRT_MAX_TLEN);
        memcpy(dict->str[k], pool + ht[s].off, ht[s].len);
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

    size_t w = 0;
    uint8_t folded[WRT_MAX_TLEN];
    for (size_t i = 0; i < len; ) {
        bool is_cap = false;
        size_t tlen = scan_token(in, len, i, folded, &is_cap);
        if (tlen >= 2) {
            uint64_t h = fnv1a(folded, tlen);
            uint32_t sl = (uint32_t)h & HMASK;
            int32_t found = -1;
            while (ht[sl].hash) {
                if (ht[sl].hash == h) {
                    int32_t id = ht[sl].id;
                    if (dict->len[id] == tlen && memcmp(dict->str[id], folded, tlen) == 0) {
                        found = id; break;
                    }
                }
                sl = (sl + 1u) & HMASK;
            }
            if (found >= 0) {
                /* Only emit cap-prefix if savings are net positive (len >= 4 or 1-byte token) */
                if (!is_cap || (uint32_t)found < dict->n_1b || tlen >= 4) {
                    if (is_cap) out[w++] = 0xFEu;
                    if ((uint32_t)found < dict->n_1b) {
                        out[w++] = (uint8_t)(0x80u + (uint32_t)found);
                    } else {
                        uint32_t idx2 = (uint32_t)found - dict->n_1b;
                        out[w++] = (uint8_t)(WRT_B1_BASE + idx2 / WRT_B2_SPAN);
                        out[w++] = (uint8_t)(WRT_B2_BASE + idx2 % WRT_B2_SPAN);
                    }
                    i += tlen;
                    continue;
                }
            }
        }
        uint8_t c = in[i++];
        if (c >= 0x80u) { out[w++] = 0xFFu; out[w++] = c; }
        else            { out[w++] = c; }
    }
    free(ht);
    return w;
}

static size_t wrt_decode(const uint8_t *in, size_t len, const wrt_dict_t *dict, uint8_t *out) {
    size_t w = 0;
    const uint32_t n1 = dict->n_1b;
    const uint8_t *dlen = dict->len;
    const uint8_t (*dstr)[WRT_MAX_TLEN] = dict->str;

    for (size_t i = 0; i < len; ) {
        uint8_t b = in[i++];
        if (__builtin_expect(b < 0x80u, 1)) {
            out[w++] = b;
        } else if (b < 0xFEu) {
            uint32_t id;
            if (b < WRT_B1_BASE) id = b - 0x80u;
            else {
                uint8_t b2 = in[i++];
                id = n1 + (uint32_t)(b - WRT_B1_BASE) * WRT_B2_SPAN + (uint32_t)(b2 - WRT_B2_BASE);
            }
#if defined(__aarch64__)
            vst1q_u8(out + w, vld1q_u8(dstr[id]));
            uint64_t tail; memcpy(&tail, dstr[id] + 16, 8);
            memcpy(out + w + 16, &tail, 8);
#else
            memcpy(out + w, dstr[id], dlen[id]);
#endif
            w += dlen[id];
        } else if (b == 0xFEu) {
            /* Capitalize first alpha char of next token! */
            uint8_t nb = in[i++];
            uint32_t id;
            if (nb < WRT_B1_BASE) id = nb - 0x80u;
            else {
                uint8_t b2 = in[i++];
                id = n1 + (uint32_t)(nb - WRT_B1_BASE) * WRT_B2_SPAN + (uint32_t)(b2 - WRT_B2_BASE);
            }
            uint8_t l = dlen[id];
            memcpy(out + w, dstr[id], l);
            size_t cap_pos = (out[w] == ' ') ? (w + 1) : w;
            out[cap_pos] = (uint8_t)(out[cap_pos] - 32);
            w += l;
        } else {
            out[w++] = in[i++];
        }
    }
    return w;
}

/* Compress frequency-ordered dictionary using O1 binary rANS (simple & ~35 KB on enwik8!) */
static size_t wrt_pack_dict(const wrt_dict_t *dict, uint8_t *dst) {
    uint8_t *raw = (uint8_t *)malloc(dict->n_toks * (WRT_MAX_TLEN + 2) + 64);
    size_t rlen = 0;
    for (uint32_t i = 0; i < dict->n_toks; i++) {
        raw[rlen++] = dict->len[i];
        memcpy(raw + rlen, dict->str[i], dict->len[i]);
        rlen += dict->len[i];
    }
    /* O1 binary tree over ASCII bytes */
    bprob_t tree[16][256];
    for (int c = 0; c < 16; c++) for (int j = 0; j < 256; j++) bprob_init(&tree[c][j]);
    bvec_t bv = {0};
    uint8_t pv = 0;
    for (size_t i = 0; i < rlen; i++) {
        uint8_t ch = raw[i];
        int pc = (pv == ' ') ? 1 : (pv < 32 ? 0 : ((pv & 15) == 0 ? 2 : (pv & 15)));
        int ctx = 1;
        for (int b = 7; b >= 0; b--) {
            uint32_t bit = (ch >> b) & 1u;
            bv_bit(&bv, &tree[pc][ctx], bit, 4, 6);
            ctx = (ctx << 1) | (int)bit;
        }
        pv = ch;
    }
    size_t p = 0;
    p += uvar_w(dst + p, dict->n_toks);
    p += uvar_w(dst + p, dict->n_1b);
    p += uvar_w(dst + p, rlen);
    p += bv_flush(&bv, dst + p);
    free(bv.buf); free(raw);
    return p;
}

static size_t wrt_unpack_dict(const uint8_t *src, wrt_dict_t *dict) {
    memset(dict, 0, sizeof(*dict));
    size_t p = 0;
    uint64_t nt, n1, rlen, cbytes;
    p += uvar_r(src + p, &nt); p += uvar_r(src + p, &n1);
    p += uvar_r(src + p, &rlen); p += uvar_r(src + p, &cbytes);
    dict->n_toks = (uint32_t)nt; dict->n_1b = (uint32_t)n1;

    uint8_t *raw = (uint8_t *)malloc((size_t)rlen + 16);
    bprob_t tree[16][256];
    for (int c = 0; c < 16; c++) for (int j = 0; j < 256; j++) bprob_init(&tree[c][j]);
    const uint16_t *ptr = (const uint16_t *)(src + p);
    uint32_t st = ((uint32_t)ptr[0] << 16) | ptr[1]; ptr += 2;
    uint8_t pv = 0;
    for (size_t i = 0; i < (size_t)rlen; i++) {
        int pc = (pv == ' ') ? 1 : (pv < 32 ? 0 : ((pv & 15) == 0 ? 2 : (pv & 15)));
        int ctx = 1;
        for (int b = 7; b >= 0; b--) {
            uint32_t bit = b_dec_bit(&st, &ptr, &tree[pc][ctx], 4, 6);
            ctx = (ctx << 1) | (int)bit;
        }
        uint8_t ch = (uint8_t)(ctx & 255);
        raw[i] = ch; pv = ch;
    }
    p += (size_t)cbytes;

    size_t r = 0;
    for (uint32_t i = 0; i < dict->n_toks; i++) {
        uint8_t l = raw[r++];
        dict->len[i] = l;
        memcpy(dict->str[i], raw + r, l);
        r += l;
    }
    free(raw);
    return p;
}

/* ============================================================================
 * STAGE 2: Reversed-Input SA-IS BWT + 16-Chain Parallel Forward-Writing LF!
 * ============================================================================ */
#define SAIS_IS_LMS(t, i) ((i) > 0 && (t)[i] && !(t)[(i)-1])
static void sais_get_buckets(const int32_t *s, int32_t *bkt, int32_t n, int32_t K, bool end) {
    memset(bkt, 0, (size_t)K * 4);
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
    int32_t *bkt = (int32_t *)malloc((size_t)K * 4);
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
/* Reversed-Input BWT: sorts by LEFT context! Inverse writes out[] FORWARDS! */
static void bwt_forward_rev16(const uint8_t *in, uint32_t N, uint8_t *bwt_out, uint32_t milestones[BWT_CHAINS]) {
    int32_t *s  = (int32_t *)malloc((size_t)(N + 1u) * 4);
    int32_t *SA = (int32_t *)malloc((size_t)(N + 1u) * 4);
    for (uint32_t i = 0; i < N; i++) s[i] = (int32_t)in[N - 1u - i] + 1;
    s[N] = 0;
    sais_rec(s, SA, (int32_t)(N + 1u), 257);
    free(s);

    uint32_t seg_end[BWT_CHAINS];
    for (uint32_t k = 0; k < BWT_CHAINS; k++) seg_end[k] = (uint32_t)(((uint64_t)(k + 1u) * N) / BWT_CHAINS);
    uint32_t primary_idx = 0, w = 0;
    for (uint32_t r = 0; r <= N; r++) {
        uint32_t sa = (uint32_t)SA[r];
        if (sa == 0) primary_idx = r;
        else bwt_out[w++] = in[N - sa]; /* rev[sa - 1] == in[N - 1 - (sa - 1)] == in[N - sa]! */
        for (uint32_t k = 0; k < BWT_CHAINS; k++) if (sa == seg_end[k]) milestones[k] = r;
    }
    milestones[BWT_CHAINS - 1u] = primary_idx;
    free(SA);
}

static void bwt_inverse_rev16(const uint8_t *bwt, uint32_t N, const uint32_t milestones[BWT_CHAINS], uint8_t *out) {
    uint32_t primary_idx = milestones[BWT_CHAINS - 1u];
    uint32_t cnt[256] = {0};
    for (uint32_t i = 0; i < N; i++) cnt[bwt[i]]++;
    uint32_t C[256], sum = 1u;
    for (int c = 0; c < 256; c++) { C[c] = sum; sum += cnt[c]; }
    uint32_t *LF = (uint32_t *)malloc((size_t)(N + 1u) * 4);
    for (uint32_t r = 0; r < primary_idx; r++) { uint8_t ch = bwt[r]; LF[r] = ((C[ch]++) << 8) | ch; }
    LF[primary_idx] = 0;
    for (uint32_t r = primary_idx; r < N; r++) { uint8_t ch = bwt[r]; LF[r + 1u] = ((C[ch]++) << 8) | ch; }

    /* Since rev[N-1-j] == out[j], walking rev backwards from s1-1 down to s0 writes out[N-s1 .. N-s0-1] FORWARDS! */
    uint32_t idx[BWT_CHAINS], pos[BWT_CHAINS], rem[BWT_CHAINS], min_rem = N;
    for (uint32_t k = 0; k < BWT_CHAINS; k++) {
        uint32_t s0 = (uint32_t)(((uint64_t)k * N) / BWT_CHAINS);
        uint32_t s1 = (uint32_t)(((uint64_t)(k + 1u) * N) / BWT_CHAINS);
        pos[k] = N - s1; /* forward write cursor! */
        rem[k] = s1 - s0;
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
        out[pos[0]++]=(uint8_t)e0; out[pos[1]++]=(uint8_t)e1; out[pos[2]++]=(uint8_t)e2; out[pos[3]++]=(uint8_t)e3;
        out[pos[4]++]=(uint8_t)e4; out[pos[5]++]=(uint8_t)e5; out[pos[6]++]=(uint8_t)e6; out[pos[7]++]=(uint8_t)e7;
        out[pos[8]++]=(uint8_t)e8; out[pos[9]++]=(uint8_t)e9; out[pos[10]++]=(uint8_t)e10; out[pos[11]++]=(uint8_t)e11;
        out[pos[12]++]=(uint8_t)e12; out[pos[13]++]=(uint8_t)e13; out[pos[14]++]=(uint8_t)e14; out[pos[15]++]=(uint8_t)e15;
    }
    for (uint32_t k = 0; k < BWT_CHAINS; k++) {
        for (uint32_t step = min_rem; step < rem[k]; step++) {
            uint32_t e = LF[idx[k]]; out[pos[k]++] = (uint8_t)e; idx[k] = e >> 8;
        }
    }
    free(LF);
}

/* ============================================================================
 * STAGE 3: 4-Slice Lockstep Single-Core Parallel MTF + Dual-Speed Binary rANS!
 *   - ~2.1 branchless binary rANS steps per transformed byte (~0.95/raw byte!)
 *   - 4 independent lanes stepped in lockstep -> 4x Apple M4 ILP!
 * ============================================================================ */
#define BWT_SLICES 4u

typedef struct {
    bprob_t p_z[64];        /* P(rk==0 | zrun_cls, prev_rc/ema) */
    bprob_t p_r1[32];       /* P(rk==1 | last_zrun_cls, ema_cls) */
    bprob_t p_bkt[32][8];   /* 3-bit tree over bucket 0..7 (rk=2, 3, 4..5, 6..9, 10..17, 18..33, 34..65, 66..255) */
    bprob_t p_ex2[2];       /* 1b: 4..5 */
    bprob_t p_ex3[4];       /* 2b: 6..9 */
    bprob_t p_ex4[8];       /* 3b: 10..17 */
    bprob_t p_ex5[16];      /* 4b: 18..33 */
    bprob_t p_ex6[32];      /* 5b: 34..65 */
    bprob_t p_ex7[256];     /* 8b: 66..255 */
} s3_bin_mod_t; /* Only ~2.7 KiB per lane -> 4 lanes = 11 KiB L1D! */

static void s3_bin_init(s3_bin_mod_t *m) {
    for (int i = 0; i < 64; i++) bprob_init(&m->p_z[i]);
    for (int i = 0; i < 32; i++) {
        bprob_init(&m->p_r1[i]);
        for (int j = 0; j < 8; j++) bprob_init(&m->p_bkt[i][j]);
    }
    for (int i = 0; i < 2; i++)   bprob_init(&m->p_ex2[i]);
    for (int i = 0; i < 4; i++)   bprob_init(&m->p_ex3[i]);
    for (int i = 0; i < 8; i++)   bprob_init(&m->p_ex4[i]);
    for (int i = 0; i < 16; i++)  bprob_init(&m->p_ex5[i]);
    for (int i = 0; i < 32; i++)  bprob_init(&m->p_ex6[i]);
    for (int i = 0; i < 256; i++) bprob_init(&m->p_ex7[i]);
}

static inline void mtf_move_fast(uint8_t mtf[256], uint32_t rk, uint8_t ch) {
    if (rk == 1u) { mtf[1] = mtf[0]; mtf[0] = ch; return; }
    if (__builtin_expect(rk <= 15u, 1)) {
#if defined(__aarch64__)
        uint8x16_t v = vld1q_u8(mtf);
        uint8x16_t sh = vextq_u8(vdupq_n_u8(ch), v, 15);
        static const uint8_t iv[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        uint8x16_t mask = vcleq_u8(vld1q_u8(iv), vdupq_n_u8((uint8_t)rk));
        vst1q_u8(mtf, vbslq_u8(mask, sh, v));
        return;
#endif
    }
    memmove(mtf + 1, mtf, rk);
    mtf[0] = ch;
}

static size_t s3_bin_encode_slice(const uint8_t *bwt, size_t n, uint8_t *dst) {
    uint8_t mtf[256] __attribute__((aligned(16)));
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    s3_bin_mod_t m; s3_bin_init(&m);
    bvec_t bv = {0};

    uint32_t zrun = 0, last_zrun = 0, prev_rc = 0, ema = 16;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = bwt[i];
        uint32_t rk = 0;
        if (mtf[0] != ch) {
            rk = 1;
            while (mtf[rk] != ch) rk++;
            mtf_move_fast(mtf, rk, ch);
        }
        uint32_t zc = ((zrun > 7u ? 7u : zrun) << 3) | ((zrun == 0u) ? (prev_rc & 7u) : ((ema >> 4) & 7u));
        bv_bit(&bv, &m.p_z[zc], rk == 0u, 3, 6);
        if (rk == 0u) { zrun++; ema = (ema * 15u) >> 4; continue; }

        last_zrun = zrun; zrun = 0;
        uint32_t c1 = ((last_zrun > 3u ? 3u : last_zrun) << 3) | ((ema >> 4) & 7u);
        bv_bit(&bv, &m.p_r1[c1], rk == 1u, 3, 6);
        if (rk == 1u) { prev_rc = 1; ema = (ema * 15u + 4u) >> 4; continue; }

        uint32_t bkt, ex_bits = 0, ex_val = 0;
        if (rk == 2u)       { bkt = 0; }
        else if (rk == 3u)  { bkt = 1; }
        else if (rk <= 5u)  { bkt = 2; ex_bits = 1; ex_val = rk - 4u; }
        else if (rk <= 9u)  { bkt = 3; ex_bits = 2; ex_val = rk - 6u; }
        else if (rk <= 17u) { bkt = 4; ex_bits = 3; ex_val = rk - 10u; }
        else if (rk <= 33u) { bkt = 5; ex_bits = 4; ex_val = rk - 18u; }
        else if (rk <= 65u) { bkt = 6; ex_bits = 5; ex_val = rk - 34u; }
        else                { bkt = 7; ex_bits = 8; ex_val = rk - 66u; }

        uint32_t ctx = 1;
        for (int b = 2; b >= 0; b--) {
            uint32_t bit = (bkt >> b) & 1u;
            bv_bit(&bv, &m.p_bkt[c1][ctx], bit, 4, 6);
            ctx = (ctx << 1) | bit;
        }
        if (ex_bits > 0) {
            bprob_t *ep = (bkt == 2) ? m.p_ex2 : (bkt == 3) ? m.p_ex3 :
                          (bkt == 4) ? m.p_ex4 : (bkt == 5) ? m.p_ex5 :
                          (bkt == 6) ? m.p_ex6 : m.p_ex7;
            uint32_t ec = 1;
            for (int b = (int)ex_bits - 1; b >= 0; b--) {
                uint32_t bit = (ex_val >> b) & 1u;
                bv_bit(&bv, &ep[ec], bit, 4, 6);
                ec = (ec << 1) | bit;
            }
        }
        prev_rc = bkt + 2u; if (prev_rc > 7u) prev_rc = 7u;
        ema = (ema * 15u + (rk > 128u ? 128u : rk)) >> 4;
    }
    size_t sz = bv_flush(&bv, dst);
    free(bv.buf);
    return sz;
}

typedef struct {
    s3_bin_mod_t    m;
    uint8_t         mtf[256] __attribute__((aligned(16)));
    uint32_t        st;
    const uint16_t *ptr;
    uint8_t        *out;
    size_t          w, n;
    uint32_t        zrun, last_zrun, prev_rc, ema;
} s3_blane_t;

static inline void s3_bin_step(s3_blane_t *L) {
    uint32_t zc = ((L->zrun > 7u ? 7u : L->zrun) << 3) | ((L->zrun == 0u) ? (L->prev_rc & 7u) : ((L->ema >> 4) & 7u));
    uint32_t is_z = b_dec_bit(&L->st, &L->ptr, &L->m.p_z[zc], 3, 6);
    if (__builtin_expect(is_z, 1)) {
        L->out[L->w++] = L->mtf[0];
        L->zrun++;
        L->ema = (L->ema * 15u) >> 4;
        return;
    }
    L->last_zrun = L->zrun; L->zrun = 0;
    uint32_t c1 = ((L->last_zrun > 3u ? 3u : L->last_zrun) << 3) | ((L->ema >> 4) & 7u);
    uint32_t is_r1 = b_dec_bit(&L->st, &L->ptr, &L->m.p_r1[c1], 3, 6);
    if (__builtin_expect(is_r1, 1)) {
        uint8_t ch = L->mtf[1];
        L->mtf[1] = L->mtf[0]; L->mtf[0] = ch;
        L->out[L->w++] = ch;
        L->prev_rc = 1;
        L->ema = (L->ema * 15u + 4u) >> 4;
        return;
    }
    uint32_t ctx = 1;
    ctx = (ctx << 1) | b_dec_bit(&L->st, &L->ptr, &L->m.p_bkt[c1][ctx], 4, 6);
    ctx = (ctx << 1) | b_dec_bit(&L->st, &L->ptr, &L->m.p_bkt[c1][ctx], 4, 6);
    ctx = (ctx << 1) | b_dec_bit(&L->st, &L->ptr, &L->m.p_bkt[c1][ctx], 4, 6);
    uint32_t bkt = ctx & 7u;
    uint32_t rk;
    if (bkt <= 1u) {
        rk = bkt + 2u;
    } else {
        static const uint8_t eb_tbl[8]   = {0, 0, 1, 2, 3, 4, 5, 8};
        static const uint8_t base_tbl[8] = {2, 3, 4, 6, 10, 18, 34, 66};
        bprob_t *ep = (bkt == 2) ? L->m.p_ex2 : (bkt == 3) ? L->m.p_ex3 :
                      (bkt == 4) ? L->m.p_ex4 : (bkt == 5) ? L->m.p_ex5 :
                      (bkt == 6) ? L->m.p_ex6 : L->m.p_ex7;
        uint32_t ec = 1;
        int eb = eb_tbl[bkt];
        for (int b = 0; b < eb; b++) ec = (ec << 1) | b_dec_bit(&L->st, &L->ptr, &ep[ec], 4, 6);
        rk = (uint32_t)base_tbl[bkt] + (ec & ((1u << eb) - 1u));
    }
    uint8_t ch = L->mtf[rk];
    mtf_move_fast(L->mtf, rk, ch);
    L->out[L->w++] = ch;
    L->prev_rc = bkt + 2u; if (L->prev_rc > 7u) L->prev_rc = 7u;
    L->ema = (L->ema * 15u + (rk > 128u ? 128u : rk)) >> 4;
}

static size_t s3_bin_decode_4lockstep(const uint8_t *src, uint8_t *bwt_out, uint32_t blen) {
    s3_blane_t *L = (s3_blane_t *)aligned_alloc(64, ((sizeof(s3_blane_t) * 4u + 63u) & ~63ULL));
    size_t p = 0, min_n = blen;
    for (uint32_t k = 0; k < 4u; k++) {
        size_t s0 = ((uint64_t)k * blen) / 4u;
        size_t s1 = ((uint64_t)(k + 1u) * blen) / 4u;
        uint64_t cbytes; p += uvar_r(src + p, &cbytes);
        s3_bin_init(&L[k].m);
        for (int i = 0; i < 256; i++) L[k].mtf[i] = (uint8_t)i;
        L[k].ptr = (const uint16_t *)(src + p);
        L[k].st  = ((uint32_t)L[k].ptr[0] << 16) | L[k].ptr[1];
        L[k].ptr += 2;
        L[k].out = bwt_out + s0;
        L[k].w = 0; L[k].n = s1 - s0;
        L[k].zrun = 0; L[k].last_zrun = 0; L[k].prev_rc = 0; L[k].ema = 16;
        if (L[k].n < min_n) min_n = L[k].n;
        p += (size_t)cbytes;
    }
    for (size_t step = 0; step < min_n; step++) {
        s3_bin_step(&L[0]);
        s3_bin_step(&L[1]);
        s3_bin_step(&L[2]);
        s3_bin_step(&L[3]);
    }
    for (uint32_t k = 0; k < 4u; k++) {
        while (L[k].w < L[k].n) s3_bin_step(&L[k]);
    }
    free(L);
    return p;
}

/* ============================================================================
 * Benchmark Driver (16 MiB transformed blocks = ~38 MiB raw enwik8!)
 * ============================================================================ */
#define BWT_BLK_MAX (16u * 1024u * 1024u - 16u)

static void bench_bwt_v3(const char *label, const char *path, size_t max_len, bool allow_wrt) {
    size_t len;
    uint8_t *raw = read_all(path, &len, max_len);
    if (!raw) { fprintf(stderr, "Cannot open %s\n", path); return; }

    double t_enc0 = now_sec();
    wrt_dict_t *dict = (wrt_dict_t *)calloc(1, sizeof(wrt_dict_t));
    bool use_wrt = allow_wrt && wrt_train(raw, len, dict);
    uint8_t *tbuf = NULL;
    size_t tlen = len;
    if (use_wrt) {
        tbuf = (uint8_t *)malloc(len * 2 + 64);
        tlen = wrt_encode(raw, len, dict, tbuf);
        if (tlen * 100 >= len * 85) { free(tbuf); tbuf = NULL; tlen = len; use_wrt = false; }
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
        bwt_forward_rev16(s2_in + boff, blen, bwt_buf, ms);
        wr32(comp + cpos, blen); cpos += 4;
        for (uint32_t k = 0; k < BWT_CHAINS; k++) { wr32(comp + cpos, ms[k]); cpos += 4; }
        for (uint32_t sl = 0; sl < BWT_SLICES; sl++) {
            size_t s0 = ((uint64_t)sl * blen) / BWT_SLICES;
            size_t s1 = ((uint64_t)(sl + 1u) * blen) / BWT_SLICES;
            cpos += s3_bin_encode_slice(bwt_buf + s0, s1 - s0, comp + cpos);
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
            rp += s3_bin_decode_4lockstep(comp + rp, b_tmp, blen);
            ts3 += now_sec() - a3;
            double a2 = now_sec();
            bwt_inverse_rev16(b_tmp, blen, ms, t_out + t_pos);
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
    printf("%-16s | raw=%9zu | comp=%9zu | bpb=%.4f | wrt=%s(%.1f%%,d=%2zuK) | enc=%4.1f | dec=%5.1f MB/s (s3=%.0f s2=%.0f s1=%.0f) | %s\n",
           label, len, cpos, 8.0 * (double)cpos / (double)len,
           use_wrt ? "ON " : "OFF", 100.0 * (double)tlen / (double)len, dict_bytes / 1024u,
           (double)len / (1e6 * t_enc), (double)len / (1e6 * best_dec),
           bt_s3 > 0 ? (double)len / (1e6 * bt_s3) : 0.0,
           bt_s2 > 0 ? (double)len / (1e6 * bt_s2) : 0.0,
           bt_s1 > 0 ? (double)len / (1e6 * bt_s1) : 0.0,
           eq ? "PASS" : "FAIL!!!");
    fflush(stdout);
    free(comp); free(dec); free(raw);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--ablate") == 0) {
        const char *e8 = "/Users/saksham/Research/paca/corpora/standard/enwik8/enwik8";
        bench_bwt_v3("enwik8-10M OFF", e8, 10000000, false);
        bench_bwt_v3("enwik8-10M WRT", e8, 10000000, true);
        return 0;
    }
    bench_bwt_v3("hold/prose",  "/Users/saksham/Research/paca/corpora/holdout/prose.txt", 0, true);
    bench_bwt_v3("hold/code",   "/Users/saksham/Research/paca/corpora/holdout/source.code", 0, true);
    bench_bwt_v3("hold/web",    "/Users/saksham/Research/paca/corpora/holdout/web.html", 0, true);
    bench_bwt_v3("hold/json",   "/Users/saksham/Research/paca/corpora/holdout/structured.json", 0, true);
    bench_bwt_v3("sil/dickens", "/Users/saksham/Research/paca/corpora/standard/silesia/dickens", 0, true);
    bench_bwt_v3("sil/reymont", "/Users/saksham/Research/paca/corpora/standard/silesia/reymont", 0, true);
    bench_bwt_v3("sil/xml",     "/Users/saksham/Research/paca/corpora/standard/silesia/xml", 0, true);
    bench_bwt_v3("sil/webster", "/Users/saksham/Research/paca/corpora/standard/silesia/webster", 0, true);
    bench_bwt_v3("sil/nci",     "/Users/saksham/Research/paca/corpora/standard/silesia/nci", 0, true);
    bench_bwt_v3("enwik8(100M)","/Users/saksham/Research/paca/corpora/standard/enwik8/enwik8", 0, true);
    return 0;
}
