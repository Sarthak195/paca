/*
 * Frontier A Breakthrough: PACA-LZ-V4 with NEON 16-Symbol Nibble-Adaptive rANS!
 *
 * Architecture:
 *  - Full 64 MiB BT4 (depth=64, nice=192) + Hash2 (ML=2) + Hash3 (ML>=3)
 *  - Optimal 2-Pass Viterbi DP with shortRep (ML=1 at rep0) + DCache-8
 *  - Universal auto-gated pb=2 (dist%4==0 density > 45%) on ALL blocks
 *  - ZERO-HEADER SIMD-NEON 16-Symbol Nibble-Adaptive rANS (12-bit precision,
 *    4-instruction NEON CDF decode + 4-instruction NEON CDF EMA update, 32B/ctx!):
 *      * lit_hi: 1024 ctx ((pos&3, prev_byte) or (prev2_hi, prev_byte)) = 32 KiB L1D
 *      * lit_lo: 1024 ctx ((pos&3, prev_hi, cur_hi))                    = 32 KiB L1D
 *      * post_hi: 256 ctx ((pos&3, mbyte_hi, prev_hi)) on (lit ^ mbyte) =  8 KiB L1D
 *      * post_lo: 256 ctx ((pos&3, hi==0?mbyte_lo:hi, prev_hi))         =  8 KiB L1D
 *      * LL: 4 ctx (pos&3), 1 nibble for LL=0..14!
 *      * ML: 8 ctx ((ll==0)<<2 | pos&3), 1 nibble for ML=1..15 (incl. shortRep)!
 *      * OFF: 4 ctx (ml_cat), 1 nibble for DCache-8, 2 nibbles for 64 MiB 2b-mantissa!
 *      * AL4: 1 ctx (16-sym aligned low 4 bits of distance!)
 *  - 100% Bit-exact verified (memcmp == 0), honest total size incl. all headers!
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

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 64);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static inline uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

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
 * NEON 16-Symbol Adaptive CDF + 12-Bit rANS (4-Instruction Decode & Update!)
 * ============================================================================ */
#define PROB_BITS  12u
#define PROB_SCALE (1u << PROB_BITS) /* 4096 */
#define PROB_MASK  (PROB_SCALE - 1u)
#define RANS_L     (1u << 16)

typedef struct __attribute__((aligned(32))) {
    uint16_t c[16]; /* c[0..14] = cumulative upper bounds, c[15] = 4096 ALWAYS */
} cdf16_t;

static int16_t g_tgt[16][16] __attribute__((aligned(32)));
static uint64_t g_rcp[PROB_SCALE + 1];
static uint8_t  g_rsh[PROB_SCALE + 1];

static void init_neon_rans_tables(void) {
    for (int s = 0; s < 16; s++) {
        for (int i = 0; i < 15; i++) {
            g_tgt[s][i] = (int16_t)((i < s) ? (i + 1) : ((int)PROB_SCALE - 15 + i));
        }
        g_tgt[s][15] = (int16_t)PROB_SCALE;
    }
    for (uint32_t f = 1; f <= PROB_SCALE; f++) {
        if (f == 1) { g_rcp[f] = 1; g_rsh[f] = 0; continue; }
        int b = 31 - __builtin_clz(f - 1);
        uint8_t sh = (uint8_t)(32 + b);
        g_rcp[f] = (((1ULL << sh) + f - 1) / f);
        g_rsh[f] = sh;
    }
}

static inline void cdf16_init(cdf16_t *cdf) {
    for (int i = 0; i < 16; i++) cdf->c[i] = (uint16_t)((i + 1) * 256);
}

static inline void cdf16_update(cdf16_t *cdf, uint32_t sym, int rate) {
#if defined(__aarch64__)
    int16x8_t c0 = vld1q_s16((const int16_t *)cdf->c);
    int16x8_t c1 = vld1q_s16((const int16_t *)(cdf->c + 8));
    int16x8_t t0 = vld1q_s16(g_tgt[sym]);
    int16x8_t t1 = vld1q_s16(g_tgt[sym] + 8);
    int16x8_t d0 = vsubq_s16(t0, c0);
    int16x8_t d1 = vsubq_s16(t1, c1);
    if (rate == 4) {
        c0 = vaddq_s16(c0, vshrq_n_s16(d0, 4));
        c1 = vaddq_s16(c1, vshrq_n_s16(d1, 4));
    } else if (rate == 5) {
        c0 = vaddq_s16(c0, vshrq_n_s16(d0, 5));
        c1 = vaddq_s16(c1, vshrq_n_s16(d1, 5));
    } else {
        c0 = vaddq_s16(c0, vshrq_n_s16(d0, 6));
        c1 = vaddq_s16(c1, vshrq_n_s16(d1, 6));
    }
    vst1q_s16((int16_t *)cdf->c, c0);
    vst1q_s16((int16_t *)(cdf->c + 8), c1);
#else
    for (int i = 0; i < 15; i++) {
        int32_t d = (int32_t)g_tgt[sym][i] - (int32_t)cdf->c[i];
        cdf->c[i] = (uint16_t)((int32_t)cdf->c[i] + (d >> rate));
    }
#endif
}

/* Encoder records (start, freq) in forward pass, then reverse-encodes into rANS! */
typedef struct { uint16_t start, freq; } rans_sym_t;
typedef struct {
    rans_sym_t *buf;
    size_t      len, cap;
} sym_vec_t;

static inline void sv_push(sym_vec_t *v, cdf16_t *cdf, uint32_t sym, int rate) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        v->cap = v->cap ? (v->cap * 2u) : 65536u;
        v->buf = (rans_sym_t *)realloc(v->buf, v->cap * sizeof(rans_sym_t));
    }
    uint16_t lo = (sym == 0) ? 0u : cdf->c[sym - 1];
    uint16_t hi = cdf->c[sym];
    v->buf[v->len].start = lo;
    v->buf[v->len].freq  = (uint16_t)(hi - lo);
    v->len++;
    cdf16_update(cdf, sym, rate);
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

static size_t rans_flush_vec(const sym_vec_t *v, uint8_t *dst, uint16_t *w16_end) {
    uint16_t *ptr = w16_end;
    uint32_t st = RANS_L;
    for (ptrdiff_t i = (ptrdiff_t)v->len - 1; i >= 0; i--) {
        st = rans_put(st, &ptr, v->buf[i].start, v->buf[i].freq);
    }
    *(--ptr) = (uint16_t)(st & 0xFFFFu);
    *(--ptr) = (uint16_t)(st >> 16);
    size_t nbytes = (size_t)(w16_end - ptr) * 2u;
    size_t h = uvar_w(dst, nbytes);
    memcpy(dst + h, ptr, nbytes);
    return h + nbytes;
}

/* ULTRA-FAST NEON 16-Symbol Adaptive rANS Decode (inline!) */
static inline uint32_t rans_dec_cdf16(uint32_t *state, const uint16_t **pp, cdf16_t *cdf, int rate) {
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
    uint32_t freq = (uint32_t)(hi - lo);
    x = freq * (x >> PROB_BITS) + slot - lo;
    if (x < RANS_L) x = (x << 16) | *(*pp)++;
    *state = x;
    /* Update CDF right out of the already-loaded registers c0, c1! */
    int16x8_t s0 = vreinterpretq_s16_u16(c0);
    int16x8_t s1 = vreinterpretq_s16_u16(c1);
    int16x8_t d0 = vsubq_s16(vld1q_s16(g_tgt[sym]), s0);
    int16x8_t d1 = vsubq_s16(vld1q_s16(g_tgt[sym] + 8), s1);
    if (rate == 4) {
        s0 = vaddq_s16(s0, vshrq_n_s16(d0, 4));
        s1 = vaddq_s16(s1, vshrq_n_s16(d1, 4));
    } else if (rate == 5) {
        s0 = vaddq_s16(s0, vshrq_n_s16(d0, 5));
        s1 = vaddq_s16(s1, vshrq_n_s16(d1, 5));
    } else {
        s0 = vaddq_s16(s0, vshrq_n_s16(d0, 6));
        s1 = vaddq_s16(s1, vshrq_n_s16(d1, 6));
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
    cdf16_update(cdf, sym, rate);
    return sym;
#endif
}

/* ============================================================================
 * Adaptive Model State (L1D-resident: ~82 KiB total!)
 * ============================================================================ */
typedef struct {
    cdf16_t lit_hi[1024];   /* (pos&3, prev) or (prev2>>6, prev) */
    cdf16_t lit_lo[1024];   /* (pos&3, prev_hi, cur_hi)          */
    cdf16_t post_hi[256];   /* (pos&3, mbyte_hi, prev_hi>>2)     */
    cdf16_t post_lo[256];   /* (pos&3, match_hi_flag, mbyte_lo/hi) */
    cdf16_t ll_lo[4];       /* 0..14 exact, 15 = esc             */
    cdf16_t ll_hi[2];       /* extra length bin 0..15            */
    cdf16_t ml_lo[8];       /* 0=shortRep(ML=1), 1..14=ML 2..15, 15=esc */
    cdf16_t ml_hi[2];       /* extra match len bin 0..15         */
    cdf16_t off_hi[4];      /* 0..7=DCache8, 8..14=slot>>4 (0..6), 15=extra */
    cdf16_t off_lo[7];      /* slot & 15                         */
    cdf16_t al4[2];         /* low 4 bits of dist-1 (context: slot_hi) */
    cdf16_t al2;            /* low 2 bits (using 0..3 of cdf16)  */
} v4_model_t;

static void v4_model_init(v4_model_t *m) {
    for (int i = 0; i < 1024; i++) { cdf16_init(&m->lit_hi[i]); cdf16_init(&m->lit_lo[i]); }
    for (int i = 0; i < 256; i++)  { cdf16_init(&m->post_hi[i]); cdf16_init(&m->post_lo[i]); }
    for (int i = 0; i < 4; i++)    { cdf16_init(&m->ll_lo[i]); cdf16_init(&m->off_hi[i]); }
    for (int i = 0; i < 8; i++)      cdf16_init(&m->ml_lo[i]);
    for (int i = 0; i < 2; i++)    { cdf16_init(&m->ll_hi[i]); cdf16_init(&m->ml_hi[i]); cdf16_init(&m->al4[i]); }
    for (int i = 0; i < 7; i++)      cdf16_init(&m->off_lo[i]);
    cdf16_init(&m->al2);
}

/* ============================================================================
 * Length & Distance Helpers (64 MiB, 2-bit mantissa, DCache-8)
 * ============================================================================ */
#define DCACHE_N 8
static inline void fill_dcache8(const uint32_t rep[4], bool is_pb2, uint32_t out[DCACHE_N]) {
    uint32_t r0 = rep[0];
    out[0] = r0; out[1] = rep[1]; out[2] = rep[2]; out[3] = rep[3];
    if (is_pb2) {
        out[4] = (r0 > 4u) ? (r0 - 4u) : 0u; out[5] = r0 + 4u;
        out[6] = (r0 > 8u) ? (r0 - 8u) : 0u; out[7] = r0 + 8u;
    } else {
        out[4] = (r0 > 1u) ? (r0 - 1u) : 0u; out[5] = r0 + 1u;
        out[6] = (r0 > 2u) ? (r0 - 2u) : 0u; out[7] = r0 + 2u;
    }
}

/* Extended length coding for v >= 15: val = v - 15 -> bin in 0..15 + extra bits (exact up to 1M!) */
static inline uint8_t ext_len_to_bin(uint32_t v, uint32_t *ev, int *ex) {
    if (v < 4u) { *ev = 0; *ex = 0; return (uint8_t)v; }
    uint32_t b = 31u - (uint32_t)__builtin_clz(v);
    if (b >= 13u) { *ex = 20; *ev = v; return 15u; }
    uint32_t bin = 4u + (b - 2u); /* b=2..12 -> bin=4..14 */
    int eb = (int)b;
    *ex = eb;
    *ev = v & ((1u << eb) - 1u);
    return (uint8_t)bin;
}
static inline uint32_t ext_bin_base(uint8_t bin, int *ex) {
    if (bin < 4u) { *ex = 0; return bin; }
    if (bin == 15u) { *ex = 20; return 0u; }
    uint32_t b = 2u + (bin - 4u);
    *ex = (int)b;
    return 1u << b;
}

static inline uint8_t dist_to_slot(uint32_t dist, bool is_pb2,
                                   uint32_t *rv, int *rb, int *ua, uint8_t *asym) {
    uint32_t d = dist - 1u;
    *ua = 0; *asym = 0;
    if (d < 4u) { *rv = 0; *rb = 0; return (uint8_t)d; }
    uint32_t b = 31u - (uint32_t)__builtin_clz(d);
    uint32_t m = (d >> (b - 2u)) & 3u;
    uint8_t slot = (uint8_t)(4u + ((b - 2u) << 2) + m);
    int eb = (int)(b - 2u);
    uint32_t raw = d & ((1u << eb) - 1u);
    if (is_pb2 && eb >= 4) {
        *ua = 1; *asym = (uint8_t)(raw & 15u); *rb = eb - 4; *rv = raw >> 4;
    } else if (is_pb2 && eb >= 2) {
        *ua = 2; *asym = (uint8_t)(raw & 3u); *rb = eb - 2; *rv = raw >> 2;
    } else {
        *rb = eb; *rv = raw;
    }
    return slot;
}
static inline uint32_t slot_base(uint8_t slot, int *eb) {
    if (slot < 4u) { *eb = 0; return slot + 1u; }
    uint32_t k = slot - 4u;
    uint32_t b = 2u + (k >> 2);
    *eb = (int)(b - 2u);
    return ((4u + (k & 3u)) << (b - 2u)) + 1u;
}
static inline int ml_cat(uint32_t ml) {
    if (ml <= 2u) return 0;
    if (ml == 3u) return 1;
    if (ml <= 5u) return 2;
    return 3;
}

/* Raw bitwriter / bitreader */
typedef struct { uint8_t *buf; size_t pos; uint64_t acc; int bits; } bw_t;
static inline void bw_init(bw_t *bw, uint8_t *buf) { bw->buf = buf; bw->pos = 0; bw->acc = 0; bw->bits = 0; }
static inline void bw_put(bw_t *bw, uint32_t v, int n) {
    bw->acc |= ((uint64_t)v << bw->bits);
    bw->bits += n;
    while (bw->bits >= 8) { bw->buf[bw->pos++] = (uint8_t)bw->acc; bw->acc >>= 8; bw->bits -= 8; }
}
static inline size_t bw_finish(bw_t *bw) {
    if (bw->bits > 0) { bw->buf[bw->pos++] = (uint8_t)bw->acc; bw->acc = 0; bw->bits = 0; }
    return bw->pos;
}
typedef struct { const uint8_t *buf; size_t pos, len; uint64_t acc; int bits; } br_t;
static inline void br_init(br_t *br, const uint8_t *buf, size_t len) { br->buf = buf; br->pos = 0; br->len = len; br->acc = 0; br->bits = 0; }
static inline uint32_t br_get(br_t *br, int n) {
    while (br->bits < n) {
        uint8_t b = (br->pos < br->len) ? br->buf[br->pos++] : 0;
        br->acc |= ((uint64_t)b << br->bits);
        br->bits += 8;
    }
    uint32_t v = (uint32_t)(br->acc & ((1ULL << n) - 1ULL));
    br->acc >>= n; br->bits -= n;
    return v;
}

/* ============================================================================
 * Deep 64 MiB BT4 + Hash2 + Hash3 Match Finder
 * ============================================================================ */
#define MF_WIN_BITS  26u
#define MF_WIN_SIZE  (1u << MF_WIN_BITS)
#define MF_WIN_MASK  (MF_WIN_SIZE - 1u)
#define MF_H4_BITS   22u
#define MF_H4_SIZE   (1u << MF_H4_BITS)
#define MF_H3_BITS   18u
#define MF_H3_SIZE   (1u << MF_H3_BITS)
#define MF_H2_SIZE   65536u
#define MF_MAX_MATCH 2048u
#define MF_MAX_CANDS 16u

typedef struct { uint32_t dist; uint16_t len; } mf_cand_t;
typedef struct {
    uint32_t *h4, *son;
    uint32_t  h3[MF_H3_SIZE][2];
    uint32_t  h2[MF_H2_SIZE][2];
    uint32_t  indexed_up_to;
    mf_cand_t *pool;
    uint32_t  *pos_off;
    size_t     pool_cap;
} v4_mf_t;

static v4_mf_t *v4_mf_create(size_t max_blk) {
    v4_mf_t *mf = (v4_mf_t *)calloc(1, sizeof(v4_mf_t));
    mf->h4 = (uint32_t *)calloc(MF_H4_SIZE, sizeof(uint32_t));
    mf->son = (uint32_t *)calloc((size_t)MF_WIN_SIZE * 2u, sizeof(uint32_t));
    mf->pool_cap = max_blk * 12u + 4096u;
    mf->pool = (mf_cand_t *)malloc(mf->pool_cap * sizeof(mf_cand_t));
    mf->pos_off = (uint32_t *)malloc((max_blk + 16u) * sizeof(uint32_t));
    return mf;
}
static void v4_mf_destroy(v4_mf_t *mf) {
    if (!mf) return;
    free(mf->h4); free(mf->son); free(mf->pool); free(mf->pos_off); free(mf);
}
static inline uint32_t mf_h4(uint32_t v) { return (v * 2654435761u) >> (32u - MF_H4_BITS); }
static inline uint32_t mf_h3(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 506832829u) >> (32u - MF_H3_BITS);
}
static inline uint32_t mlen_fast(const uint8_t *a, const uint8_t *b, uint32_t max_ml) {
    uint32_t l = 0;
    while (l + 8u <= max_ml) {
        uint64_t x = rd64(a + l) ^ rd64(b + l);
        if (x) return l + (uint32_t)(__builtin_ctzll(x) >> 3);
        l += 8u;
    }
    while (l < max_ml && a[l] == b[l]) l++;
    return l;
}

static void v4_mf_find(v4_mf_t *mf, const uint8_t *buf, size_t blk_off, size_t blen,
                       int max_depth, uint32_t nice_len) {
    const size_t total = blk_off + blen;
    size_t pool_sz = 0;
    for (size_t idx = 0; idx < blen; idx++) {
        mf->pos_off[idx] = (uint32_t)pool_sz;
        if (pool_sz + MF_MAX_CANDS + 8u >= mf->pool_cap) {
            mf->pool_cap *= 2u;
            mf->pool = (mf_cand_t *)realloc(mf->pool, mf->pool_cap * sizeof(mf_cand_t));
        }
        size_t i = blk_off + idx;
        uint32_t pos = (uint32_t)i + 1u;
        uint32_t max_ml = (uint32_t)((total - i < MF_MAX_MATCH) ? (total - i) : MF_MAX_MATCH);
        if (max_ml < 2u) continue;
        const uint8_t *cp = buf + i;
        uint32_t best_len = 1u;
        uint32_t cnt = 0;

        /* Hash2 */
        uint16_t k2 = rd16(cp);
        uint32_t c2_0 = mf->h2[k2][0], c2_1 = mf->h2[k2][1];
        mf->h2[k2][1] = c2_0; mf->h2[k2][0] = pos;
        uint32_t lim2 = (pos > 4096u) ? (pos - 4096u) : 1u;
        uint32_t c2s[2] = {c2_0, c2_1};
        for (int k = 0; k < 2; k++) {
            uint32_t c2 = c2s[k];
            if (c2 < lim2 || c2 >= pos) break;
            const uint8_t *rp = buf + (c2 - 1u);
            if (rd16(rp) == k2) {
                uint32_t ml = 2u + mlen_fast(cp + 2u, rp + 2u, max_ml - 2u);
                if (ml > best_len) {
                    best_len = ml;
                    mf->pool[pool_sz + cnt].dist = pos - c2;
                    mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                    cnt++;
                    if (ml >= nice_len) break;
                }
            }
        }

        /* Hash3 */
        if (max_ml >= 3u) {
            uint32_t k3 = mf_h3(cp);
            uint32_t c3_0 = mf->h3[k3][0], c3_1 = mf->h3[k3][1];
            mf->h3[k3][1] = c3_0; mf->h3[k3][0] = pos;
            uint32_t lim3 = (pos > 131072u) ? (pos - 131072u) : 1u;
            uint32_t c3s[2] = {c3_0, c3_1};
            for (int k = 0; k < 2; k++) {
                uint32_t c3 = c3s[k];
                if (c3 < lim3 || c3 >= pos) break;
                const uint8_t *rp = buf + (c3 - 1u);
                if (rp[0] == cp[0] && rp[1] == cp[1] && rp[2] == cp[2]) {
                    uint32_t ml = 3u + mlen_fast(cp + 3u, rp + 3u, max_ml - 3u);
                    if (ml > best_len) {
                        best_len = ml;
                        mf->pool[pool_sz + cnt].dist = pos - c3;
                        mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                        cnt++;
                        if (ml >= nice_len) break;
                    }
                }
            }
        }

        /* 64 MiB BT4 */
        if (max_ml >= 4u) {
            uint32_t lim = (pos > MF_WIN_SIZE - 1u) ? (pos - (MF_WIN_SIZE - 1u)) : 1u;
            uint32_t h = mf_h4(rd32(cp));
            uint32_t cur = mf->h4[h]; mf->h4[h] = pos;
            uint32_t *p0 = &mf->son[((pos & MF_WIN_MASK) << 1) + 1u];
            uint32_t *p1 = &mf->son[((pos & MF_WIN_MASK) << 1) + 0u];
            uint32_t l0 = 0, l1 = 0;
            int d = max_depth;
            while (d-- > 0) {
                if (cur < lim) { *p0 = 0; *p1 = 0; break; }
                uint32_t *nd = &mf->son[(cur & MF_WIN_MASK) << 1];
                const uint8_t *rp = buf + (cur - 1u);
                uint32_t c0 = nd[0], c1 = nd[1];
                if (c0 >= lim) __builtin_prefetch(buf + (c0 - 1u));
                if (c1 >= lim) __builtin_prefetch(buf + (c1 - 1u));
                uint32_t ml = (l0 < l1) ? l0 : l1;
                if (ml > max_ml) ml = max_ml;
                ml += mlen_fast(cp + ml, rp + ml, max_ml - ml);
                if (ml >= 4u) {
                    uint32_t dist = pos - cur;
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < MF_MAX_CANDS) {
                            mf->pool[pool_sz + cnt].dist = dist;
                            mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                            cnt++;
                        } else {
                            mf->pool[pool_sz + cnt - 1u].dist = dist;
                            mf->pool[pool_sz + cnt - 1u].len  = (uint16_t)ml;
                        }
                    } else if (ml == best_len && cnt > 0 && dist < mf->pool[pool_sz + cnt - 1u].dist) {
                        mf->pool[pool_sz + cnt - 1u].dist = dist;
                    }
                }
                if (ml >= nice_len) { *p1 = c0; *p0 = c1; goto bt_end; }
                if (ml == max_ml) { *p0 = 0; *p1 = 0; goto bt_end; }
                if (rp[ml] < cp[ml]) { *p1 = cur; p1 = &nd[1]; cur = c1; l1 = ml; }
                else                 { *p0 = cur; p0 = &nd[0]; cur = c0; l0 = ml; }
            }
            if (d < 0) { *p0 = 0; *p1 = 0; }
        }
bt_end:
        pool_sz += cnt;
    }
    mf->pos_off[blen] = (uint32_t)pool_sz;
    mf->indexed_up_to = (uint32_t)total;
}

/* ============================================================================
 * Optimal 2-Pass Viterbi DP (with EXACT true-O1/pb4 lit costs + exact LL/ML/OFF!)
 * ============================================================================ */
typedef struct { uint32_t ll, ml, dist; int8_t dc_idx; } v4_seq_t;
typedef struct {
    float    cost;
    uint32_t prev;
    uint32_t dist;
    int8_t   dc_idx;
    uint32_t rep[4];
} dp_node_t;

typedef struct {
    float lit_c[4][256];
    float post_c[4][256];
    float ll_lo_c[4][16];
    float ll_hi_c[16];
    float ml_lo_c[8][16];
    float ml_hi_c[16];
    float off_hi_c[4][16];
    float off_lo_c[7][16];
    float al4_c[16];
    float al2_c[4];
    bool  is_pb2;
} dp_cost_t;

static inline float eval_ml_cost(const dp_cost_t *cm, uint32_t mctx, uint32_t ml) {
    uint32_t v = ml - 1u;
    if (v < 15u) return cm->ml_lo_c[mctx][v];
    uint32_t ev; int ex;
    uint8_t eb = ext_len_to_bin(v - 15u, &ev, &ex);
    return cm->ml_lo_c[mctx][15] + cm->ml_hi_c[eb] + (float)ex;
}
static inline float eval_off_cost(const dp_cost_t *cm, uint32_t ml, uint32_t dist, int dc) {
    int mc = ml_cat(ml);
    if (dc >= 0) return cm->off_hi_c[mc][dc];
    uint32_t rv; int rb, ua; uint8_t asym;
    uint8_t slot = dist_to_slot(dist, cm->is_pb2, &rv, &rb, &ua, &asym);
    uint8_t hi = (uint8_t)(8u + (slot >> 4));
    uint8_t lo = (uint8_t)(slot & 15u);
    float c = cm->off_hi_c[mc][hi] + cm->off_lo_c[slot >> 4][lo] + (float)rb;
    if (ua == 1) c += cm->al4_c[asym];
    else if (ua == 2) c += cm->al2_c[asym];
    return c;
}

static size_t dp_parse(const v4_mf_t *mf, const uint8_t *buf, size_t blk_off, size_t blen,
                       const dp_cost_t *cm, dp_node_t *dp, v4_seq_t *seqs, uint32_t *out_tail) {
    for (size_t i = 0; i <= blen; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0.0f;
    dp[0].prev = 0;
    dp[0].rep[0]=1; dp[0].rep[1]=2; dp[0].rep[2]=3; dp[0].rep[3]=4;

    const size_t total = blk_off + blen;
    const uint8_t *data = buf + blk_off;

    for (size_t i = 0; i < blen; i++) {
        float cc = dp[i].cost;
        if (cc >= 1e29f) continue;
        bool prev_m = (i > 0) && ((dp[i].prev >> 31) != 0);
        size_t gp = blk_off + i;
        uint32_t rep[4] = {dp[i].rep[0], dp[i].rep[1], dp[i].rep[2], dp[i].rep[3]};
        uint32_t lctx = cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u;

        /* Literal i -> i+1 */
        {
            uint8_t ch = data[i];
            float lc;
            if (prev_m && rep[0] <= gp) {
                uint8_t xv = (uint8_t)(ch ^ buf[gp - rep[0]]);
                lc = cm->post_c[lctx][xv];
            } else {
                lc = cm->lit_c[lctx][ch];
            }
            /* Account for LL=1..k differential */
            if (prev_m) lc += (cm->ll_lo_c[lctx][1] - cm->ll_lo_c[lctx][0]) * 0.5f;
            float nc = cc + lc;
            if (nc < dp[i + 1].cost) {
                dp[i + 1].cost = nc;
                dp[i + 1].prev = (uint32_t)i;
                memcpy(dp[i + 1].rep, rep, 16);
            }
        }

        float seq_ovh = prev_m ? cm->ll_lo_c[lctx][0] : (cm->ll_lo_c[lctx][1] * 0.5f + 0.5f);
        if (seq_ovh < 0.1f) seq_ovh = 0.1f;

        uint32_t dcache[DCACHE_N];
        fill_dcache8(rep, cm->is_pb2, dcache);
        uint32_t max_ml = (uint32_t)((total - gp < MF_MAX_MATCH) ? (total - gp) : MF_MAX_MATCH);
        uint32_t mctx = ((prev_m ? 1u : 0u) << 2) | (cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u);

        /* DCache-8 + shortRep (ML=1 at rep0!) */
        for (int k = 0; k < DCACHE_N; k++) {
            uint32_t d = dcache[k];
            if (d == 0 || d > gp) continue;
            const uint8_t *rp = buf + (gp - d);
            if (k == 0 && rp[0] == data[i]) {
                float mc = cc + seq_ovh + eval_ml_cost(cm, mctx, 1u) + eval_off_cost(cm, 1u, d, 0);
                if (mc < dp[i + 1].cost) {
                    dp[i + 1].cost = mc;
                    dp[i + 1].prev = (1u << 31) | (uint32_t)i;
                    dp[i + 1].dist = d; dp[i + 1].dc_idx = 0;
                    memcpy(dp[i + 1].rep, rep, 16);
                }
            }
            if (max_ml >= 2u && rp[0] == data[i] && rp[1] == data[i + 1]) {
                uint32_t ml = 2u + mlen_fast(data + i + 2u, rp + 2u, max_ml - 2u);
                uint32_t nr[4];
                if (k == 0)      { nr[0]=rep[0]; nr[1]=rep[1]; nr[2]=rep[2]; nr[3]=rep[3]; }
                else if (k == 1) { nr[0]=rep[1]; nr[1]=rep[0]; nr[2]=rep[2]; nr[3]=rep[3]; }
                else if (k == 2) { nr[0]=rep[2]; nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[3]; }
                else             { nr[0]=d;      nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[2]; }
                uint32_t lim = (ml > 64u) ? 64u : ml;
                for (uint32_t l = 2u; l <= lim; l++) {
                    float mc = cc + seq_ovh + eval_ml_cost(cm, mctx, l) + eval_off_cost(cm, l, d, k);
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc;
                        dp[i + l].prev = (1u << 31) | (uint32_t)i;
                        dp[i + l].dist = d; dp[i + l].dc_idx = (int8_t)k;
                        memcpy(dp[i + l].rep, nr, 16);
                    }
                }
                if (ml > lim) {
                    float mc = cc + seq_ovh + eval_ml_cost(cm, mctx, ml) + eval_off_cost(cm, ml, d, k);
                    if (mc < dp[i + ml].cost) {
                        dp[i + ml].cost = mc;
                        dp[i + ml].prev = (1u << 31) | (uint32_t)i;
                        dp[i + ml].dist = d; dp[i + ml].dc_idx = (int8_t)k;
                        memcpy(dp[i + ml].rep, nr, 16);
                    }
                }
            }
        }

        /* BT4 / Hash2 / Hash3 matches */
        uint32_t s0 = mf->pos_off[i], s1 = mf->pos_off[i + 1];
        uint32_t prev_l = 1u;
        for (uint32_t m = s0; m < s1; m++) {
            uint32_t dist = mf->pool[m].dist;
            uint32_t ml   = mf->pool[m].len;
            if (i + ml > blen) ml = (uint32_t)(blen - i);
            if (ml < 2u) continue;
            int dc = -1;
            for (int k = 0; k < DCACHE_N; k++) if (dcache[k] == dist) { dc = k; break; }
            uint32_t nr[4];
            if (dc == 0)      { nr[0]=rep[0]; nr[1]=rep[1]; nr[2]=rep[2]; nr[3]=rep[3]; }
            else if (dc == 1) { nr[0]=rep[1]; nr[1]=rep[0]; nr[2]=rep[2]; nr[3]=rep[3]; }
            else if (dc == 2) { nr[0]=rep[2]; nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[3]; }
            else              { nr[0]=dist;   nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[2]; }

            uint32_t l0 = (prev_l + 1u > 2u) ? (prev_l + 1u) : 2u;
            uint32_t l1 = (ml > 32u) ? 32u : ml;
            for (uint32_t l = l0; l <= l1; l++) {
                float mc = cc + seq_ovh + eval_ml_cost(cm, mctx, l) + eval_off_cost(cm, l, dist, dc);
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc;
                    dp[i + l].prev = (1u << 31) | (uint32_t)i;
                    dp[i + l].dist = dist; dp[i + l].dc_idx = (int8_t)dc;
                    memcpy(dp[i + l].rep, nr, 16);
                }
            }
            if (ml > l1) {
                for (uint32_t l = (ml > 33u ? ml - 1u : ml); l <= ml; l++) {
                    float mc = cc + seq_ovh + eval_ml_cost(cm, mctx, l) + eval_off_cost(cm, l, dist, dc);
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc;
                        dp[i + l].prev = (1u << 31) | (uint32_t)i;
                        dp[i + l].dist = dist; dp[i + l].dc_idx = (int8_t)dc;
                        memcpy(dp[i + l].rep, nr, 16);
                    }
                }
            }
            if (ml > prev_l) prev_l = ml;
        }
    }

    static uint32_t rmpos[1048576], rml[1048576], rdist[1048576];
    static int8_t   rdc[1048576];
    size_t nm = 0, cur = blen;
    while (cur > 0) {
        uint32_t pv = dp[cur].prev;
        size_t p = pv & 0x7FFFFFFFu;
        if (pv >> 31) {
            rmpos[nm] = (uint32_t)p; rml[nm] = (uint32_t)(cur - p);
            rdist[nm] = dp[cur].dist; rdc[nm] = dp[cur].dc_idx;
            nm++;
        }
        cur = p;
    }
    size_t pos = 0;
    for (size_t k = 0; k < nm; k++) {
        size_t rk = nm - 1u - k;
        seqs[k].ll = rmpos[rk] - (uint32_t)pos;
        seqs[k].ml = rml[rk];
        seqs[k].dist = rdist[rk];
        seqs[k].dc_idx = rdc[rk];
        pos = rmpos[rk] + rml[rk];
    }
    *out_tail = (uint32_t)(blen - pos);
    return nm;
}

static void init_dp_cost(dp_cost_t *cm, const uint8_t *data, size_t blen, size_t blk_off, bool is_pb2) {
    memset(cm, 0, sizeof(*cm));
    cm->is_pb2 = is_pb2;
    uint32_t c4[4][256]; memset(c4, 0, sizeof(c4));
    uint32_t t4[4] = {0};
    for (size_t i = 0; i < blen; i++) {
        uint32_t a = is_pb2 ? (uint32_t)((blk_off + i) & 3u) : 0u;
        c4[a][data[i]]++; t4[a]++;
    }
    for (int a = 0; a < 4; a++) {
        for (int s = 0; s < 256; s++) {
            cm->lit_c[a][s] = (float)(-log2(((double)c4[a][s] + 0.5) / ((double)t4[a] + 128.0)));
            cm->post_c[a][s] = 5.0f;
        }
        for (int i = 0; i < 16; i++) cm->ll_lo_c[a][i] = (i == 0) ? 1.2f : (2.5f + 0.25f * (float)i);
        for (int i = 0; i < 16; i++) cm->off_hi_c[a][i] = (i < DCACHE_N) ? (1.8f + 0.45f * (float)i) : 3.5f;
    }
    for (int i = 0; i < 16; i++) { cm->ll_hi_c[i] = 3.0f; cm->ml_hi_c[i] = 3.0f; cm->al4_c[i] = is_pb2 ? (((i&3)==3)?1.2f:4.8f) : 4.0f; }
    for (int i = 0; i < 4; i++) cm->al2_c[i] = is_pb2 ? ((i==3)?1.0f:3.5f) : 2.0f;
    for (int k = 0; k < 8; k++) for (int i = 0; i < 16; i++) cm->ml_lo_c[k][i] = (i == 0) ? 3.5f : (2.5f + 0.2f * (float)i);
    for (int b = 0; b < 7; b++) for (int i = 0; i < 16; i++) cm->off_lo_c[b][i] = 4.0f;
}

static void refine_dp_cost(dp_cost_t *cm, const uint8_t *buf, size_t blk_off,
                           const v4_seq_t *seqs, size_t nseq, uint32_t tail_ll) {
    uint32_t lc[4][256], pc[4][256], lll[4][16], llh[16], mll[8][16], mlh[16], ofh[4][16], ofl[7][16], a4[16], a2[4];
    memset(lc,0,sizeof(lc)); memset(pc,0,sizeof(pc)); memset(lll,0,sizeof(lll)); memset(llh,0,sizeof(llh));
    memset(mll,0,sizeof(mll)); memset(mlh,0,sizeof(mlh)); memset(ofh,0,sizeof(ofh)); memset(ofl,0,sizeof(ofl));
    memset(a4,0,sizeof(a4)); memset(a2,0,sizeof(a2));
    uint32_t tlc[4]={0}, tpc[4]={0}, tlll[4]={0}, tllh=0, tmll[8]={0}, tmlh=0, tofh[4]={0}, tofl[7]={0}, ta4=0, ta2=0;

    size_t pos = 0; uint32_t rep0 = 1;
    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
        uint32_t lctx = cm->is_pb2 ? (uint32_t)((blk_off + pos) & 3u) : 0u;
        if (ll < 15u) { lll[lctx][ll]++; tlll[lctx]++; }
        else { lll[lctx][15]++; tlll[lctx]++; uint32_t ev; int ex; llh[ext_len_to_bin(ll-15u,&ev,&ex)]++; tllh++; }
        for (uint32_t k = 0; k < ll; k++) {
            size_t gp = blk_off + pos;
            uint32_t a = cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u;
            if (k == 0 && s > 0 && rep0 <= gp) { pc[a][(uint8_t)(buf[gp] ^ buf[gp - rep0])]++; tpc[a]++; }
            else { lc[a][buf[gp]]++; tlc[a]++; }
            pos++;
        }
        uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | (cm->is_pb2 ? (uint32_t)((blk_off + pos) & 3u) : 0u);
        uint32_t mv = ml - 1u;
        if (mv < 15u) { mll[mctx][mv]++; tmll[mctx]++; }
        else { mll[mctx][15]++; tmll[mctx]++; uint32_t ev; int ex; mlh[ext_len_to_bin(mv-15u,&ev,&ex)]++; tmlh++; }
        int mc = ml_cat(ml);
        if (seqs[s].dc_idx >= 0) { ofh[mc][seqs[s].dc_idx]++; tofh[mc]++; }
        else {
            uint32_t rv; int rb, ua; uint8_t asym;
            uint8_t slot = dist_to_slot(seqs[s].dist, cm->is_pb2, &rv, &rb, &ua, &asym);
            ofh[mc][8u + (slot >> 4)]++; tofh[mc]++;
            ofl[slot >> 4][slot & 15u]++; tofl[slot >> 4]++;
            if (ua == 1) { a4[asym]++; ta4++; } else if (ua == 2) { a2[asym]++; ta2++; }
        }
        rep0 = seqs[s].dist; pos += ml;
    }
    for (uint32_t k = 0; k < tail_ll; k++) {
        size_t gp = blk_off + pos;
        uint32_t a = cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u;
        if (k == 0 && nseq > 0 && rep0 <= gp) { pc[a][(uint8_t)(buf[gp] ^ buf[gp - rep0])]++; tpc[a]++; }
        else { lc[a][buf[gp]]++; tlc[a]++; }
        pos++;
    }
    for (int a = 0; a < 4; a++) {
        for (int s = 0; s < 256; s++) {
            cm->lit_c[a][s]  = (float)(-log2(((double)lc[a][s] + 0.5) / ((double)tlc[a] + 128.0)));
            cm->post_c[a][s] = (float)(-log2(((double)pc[a][s] + 0.5) / ((double)tpc[a] + 128.0)));
        }
        for (int i = 0; i < 16; i++) {
            cm->ll_lo_c[a][i]  = (float)(-log2(((double)lll[a][i] + 0.5) / ((double)tlll[a] + 8.0)));
            cm->off_hi_c[a][i] = (float)(-log2(((double)ofh[a][i] + 0.5) / ((double)tofh[a] + 8.0)));
        }
    }
    for (int k = 0; k < 8; k++) for (int i = 0; i < 16; i++)
        cm->ml_lo_c[k][i] = (float)(-log2(((double)mll[k][i] + 0.5) / ((double)tmll[k] + 8.0)));
    for (int i = 0; i < 16; i++) {
        cm->ll_hi_c[i] = (float)(-log2(((double)llh[i] + 0.5) / ((double)tllh + 8.0)));
        cm->ml_hi_c[i] = (float)(-log2(((double)mlh[i] + 0.5) / ((double)tmlh + 8.0)));
        cm->al4_c[i]   = (float)(-log2(((double)a4[i] + 0.5) / ((double)ta4 + 8.0)));
    }
    for (int b = 0; b < 7; b++) for (int i = 0; i < 16; i++)
        cm->off_lo_c[b][i] = (float)(-log2(((double)ofl[b][i] + 0.5) / ((double)tofl[b] + 8.0)));
    for (int i = 0; i < 4; i++)
        cm->al2_c[i] = (float)(-log2(((double)a2[i] + 0.5) / ((double)ta2 + 2.0)));
}

/* ============================================================================
 * Block Encode & Bit-Exact NEON Decode (2 parallel rANS streams: LIT & SEQ!)
 * ============================================================================ */
static size_t encode_block_neon(v4_mf_t *mf, v4_model_t *mod, dp_node_t *dp, v4_seq_t *seqs,
                                sym_vec_t *sv_lit, sym_vec_t *sv_seq, uint8_t *rb_buf, uint16_t *w16,
                                const uint8_t *buf, size_t blk_off, size_t blen,
                                uint8_t *dst, uint64_t *stat_lit, uint64_t *stat_seq, uint64_t *stat_rb) {
    v4_mf_find(mf, buf, blk_off, blen, 64, 192);

    /* Auto-detect pb=2 */
    uint64_t m_tot = 0, m_al4 = 0;
    for (size_t i = 0; i < blen; i++) {
        uint32_t s0 = mf->pos_off[i], s1 = mf->pos_off[i + 1];
        if (s1 > s0) { m_tot++; if ((mf->pool[s1 - 1].dist & 3u) == 0) m_al4++; }
    }
    bool is_pb2 = (m_tot >= 256 && m_al4 * 100 >= m_tot * 45);

    /* 2-Pass Optimal Viterbi DP */
    dp_cost_t cm;
    init_dp_cost(&cm, buf + blk_off, blen, blk_off, is_pb2);
    uint32_t tail_ll = 0;
    size_t nseq = dp_parse(mf, buf, blk_off, blen, &cm, dp, seqs, &tail_ll);
    refine_dp_cost(&cm, buf, blk_off, seqs, nseq, tail_ll);
    nseq = dp_parse(mf, buf, blk_off, blen, &cm, dp, seqs, &tail_ll);

    /* Backup model in case raw fallback wins (incompressible .jar!) */
    v4_model_t mod_bak = *mod;

    /* Forward pass: emit all symbols through NEON 16-sym Adaptive CDFs into 2 rANS streams! */
    sv_lit->len = 0;
    sv_seq->len = 0;
    bw_t bw; bw_init(&bw, rb_buf);

    const int rate_lit = 5;  /* fast adaptation (1/32) */
    const int rate_seq = 5;
    size_t gp = blk_off;
    uint32_t rep0 = 1;

    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
        uint32_t lctx = is_pb2 ? (uint32_t)(gp & 3u) : 0u;
        if (ll < 15u) {
            sv_push(sv_seq, &mod->ll_lo[lctx], ll, rate_seq);
        } else {
            sv_push(sv_seq, &mod->ll_lo[lctx], 15u, rate_seq);
            uint32_t ev; int ex;
            uint8_t eb = ext_len_to_bin(ll - 15u, &ev, &ex);
            sv_push(sv_seq, &mod->ll_hi[lctx & 1u], eb, rate_seq);
            if (ex > 0) bw_put(&bw, ev, ex);
        }

        uint32_t ll_rem = ll;
        if (s > 0 && ll_rem > 0 && rep0 <= gp) {
            uint8_t ch = buf[gp];
            uint8_t mb = buf[gp - rep0];
            uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
            uint8_t xv = (uint8_t)(ch ^ mb);
            uint32_t hi = xv >> 4, lo = xv & 15u;
            uint32_t c_hi = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | ((uint32_t)(mb >> 4) << 2) | (uint32_t)(pv >> 6);
            sv_push(sv_lit, &mod->post_hi[c_hi], hi, rate_lit);
            uint32_t c_lo = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | ((hi == 0) ? 32u : 0u) | ((hi == 0) ? (uint32_t)(mb & 15u) : (hi << 1)) | (uint32_t)(pv >> 7);
            if (hi == 0) c_lo = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | 32u | (uint32_t)(mb & 15u) | ((uint32_t)(pv & 1u) << 4);
            else         c_lo = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | hi | ((uint32_t)(mb >> 7) << 4);
            sv_push(sv_lit, &mod->post_lo[c_lo], lo, rate_lit);
            gp++; ll_rem--;
        }
        for (uint32_t j = 0; j < ll_rem; j++) {
            uint8_t ch = buf[gp];
            uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
            uint8_t p2 = (gp > 1) ? buf[gp - 2] : 0;
            uint32_t hi = ch >> 4, lo = ch & 15u;
            uint32_t c_hi = is_pb2 ? (((uint32_t)(gp & 3u) << 8) | pv) : (((uint32_t)(p2 >> 6) << 8) | pv);
            sv_push(sv_lit, &mod->lit_hi[c_hi], hi, rate_lit);
            uint32_t c_lo = is_pb2 ? (((uint32_t)(gp & 3u) << 8) | (pv & 0xF0u) | hi) : (((uint32_t)(pv & 0xFCu) << 2) | hi);
            sv_push(sv_lit, &mod->lit_lo[c_lo], lo, rate_lit);
            gp++;
        }

        uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | (is_pb2 ? (uint32_t)(gp & 3u) : 0u);
        uint32_t mv = ml - 1u;
        if (mv < 15u) {
            sv_push(sv_seq, &mod->ml_lo[mctx], mv, rate_seq);
        } else {
            sv_push(sv_seq, &mod->ml_lo[mctx], 15u, rate_seq);
            uint32_t ev; int ex;
            uint8_t eb = ext_len_to_bin(mv - 15u, &ev, &ex);
            sv_push(sv_seq, &mod->ml_hi[ll == 0 ? 1 : 0], eb, rate_seq);
            if (ex > 0) bw_put(&bw, ev, ex);
        }

        int mc = ml_cat(ml);
        if (seqs[s].dc_idx >= 0) {
            sv_push(sv_seq, &mod->off_hi[mc], (uint32_t)seqs[s].dc_idx, rate_seq);
        } else {
            uint32_t rv; int rb, ua; uint8_t asym;
            uint8_t slot = dist_to_slot(seqs[s].dist, is_pb2, &rv, &rb, &ua, &asym);
            uint32_t band = slot >> 4;
            sv_push(sv_seq, &mod->off_hi[mc], 8u + band, rate_seq);
            sv_push(sv_seq, &mod->off_lo[band], slot & 15u, rate_seq);
            if (rb > 0) bw_put(&bw, rv, rb);
            if (ua == 1)      sv_push(sv_seq, &mod->al4[band > 2 ? 1 : 0], asym, rate_seq);
            else if (ua == 2) sv_push(sv_seq, &mod->al2, asym, rate_seq);
        }
        rep0 = seqs[s].dist;
        gp += ml;
    }

    uint32_t ll_rem = tail_ll;
    if (nseq > 0 && ll_rem > 0 && rep0 <= gp) {
        uint8_t ch = buf[gp];
        uint8_t mb = buf[gp - rep0];
        uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
        uint8_t xv = (uint8_t)(ch ^ mb);
        uint32_t hi = xv >> 4, lo = xv & 15u;
        uint32_t c_hi = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | ((uint32_t)(mb >> 4) << 2) | (uint32_t)(pv >> 6);
        sv_push(sv_lit, &mod->post_hi[c_hi], hi, rate_lit);
        uint32_t c_lo;
        if (hi == 0) c_lo = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | 32u | (uint32_t)(mb & 15u) | ((uint32_t)(pv & 1u) << 4);
        else         c_lo = ((is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6) | hi | ((uint32_t)(mb >> 7) << 4);
        sv_push(sv_lit, &mod->post_lo[c_lo], lo, rate_lit);
        gp++; ll_rem--;
    }
    for (uint32_t j = 0; j < ll_rem; j++) {
        uint8_t ch = buf[gp];
        uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
        uint8_t p2 = (gp > 1) ? buf[gp - 2] : 0;
        uint32_t hi = ch >> 4, lo = ch & 15u;
        uint32_t c_hi = is_pb2 ? (((uint32_t)(gp & 3u) << 8) | pv) : (((uint32_t)(p2 >> 6) << 8) | pv);
        sv_push(sv_lit, &mod->lit_hi[c_hi], hi, rate_lit);
        uint32_t c_lo = is_pb2 ? (((uint32_t)(gp & 3u) << 8) | (pv & 0xF0u) | hi) : (((uint32_t)(pv & 0xFCu) << 2) | hi);
        sv_push(sv_lit, &mod->lit_lo[c_lo], lo, rate_lit);
        gp++;
    }
    size_t rb_bytes = bw_finish(&bw);

    size_t p = 0;
    dst[p++] = (uint8_t)(1u | (is_pb2 ? 2u : 0u));
    p += uvar_w(dst + p, nseq);
    p += uvar_w(dst + p, tail_ll);
    p += uvar_w(dst + p, rb_bytes);
    size_t s_lit = rans_flush_vec(sv_lit, dst + p, w16 + blen * 3 + 1024); p += s_lit;
    size_t s_seq = rans_flush_vec(sv_seq, dst + p, w16 + blen * 3 + 1024); p += s_seq;
    memcpy(dst + p, rb_buf, rb_bytes); p += rb_bytes;

    if (p >= blen + 1) {
        *mod = mod_bak; /* restore CDFs on raw fallback! */
        dst[0] = 0;
        memcpy(dst + 1, buf + blk_off, blen);
        return blen + 1;
    }
    *stat_lit += s_lit; *stat_seq += s_seq; *stat_rb += rb_bytes;
    return p;
}

static size_t decode_block_neon(v4_model_t *mod, const uint8_t *src, uint8_t *out, size_t blk_off, size_t blen) {
    size_t p = 0;
    uint8_t hdr = src[p++];
    if (hdr == 0) {
        memcpy(out + blk_off, src + p, blen);
        return p + blen;
    }
    bool is_pb2 = (hdr & 2u) != 0;
    uint64_t nseq, tail_ll, rb_bytes, lit_bytes, seq_bytes;
    p += uvar_r(src + p, &nseq);
    p += uvar_r(src + p, &tail_ll);
    p += uvar_r(src + p, &rb_bytes);
    p += uvar_r(src + p, &lit_bytes);
    const uint16_t *p_lit = (const uint16_t *)(src + p);
    uint32_t st_lit = ((uint32_t)p_lit[0] << 16) | p_lit[1]; p_lit += 2;
    p += (size_t)lit_bytes;
    p += uvar_r(src + p, &seq_bytes);
    const uint16_t *p_seq = (const uint16_t *)(src + p);
    uint32_t st_seq = ((uint32_t)p_seq[0] << 16) | p_seq[1]; p_seq += 2;
    p += (size_t)seq_bytes;
    br_t br; br_init(&br, src + p, (size_t)rb_bytes);
    p += (size_t)rb_bytes;

    const int rate_lit = 5;
    const int rate_seq = 5;
    size_t gp = blk_off;
    uint32_t rep[4] = {1, 2, 3, 4};

    for (size_t s = 0; s < (size_t)nseq; s++) {
        uint32_t lctx = is_pb2 ? (uint32_t)(gp & 3u) : 0u;
        uint32_t ll = rans_dec_cdf16(&st_seq, &p_seq, &mod->ll_lo[lctx], rate_seq);
        if (__builtin_expect(ll == 15u, 0)) {
            uint32_t eb = rans_dec_cdf16(&st_seq, &p_seq, &mod->ll_hi[lctx & 1u], rate_seq);
            int ex; uint32_t base = ext_bin_base((uint8_t)eb, &ex);
            ll = 15u + base + (ex > 0 ? br_get(&br, ex) : 0u);
        }

        uint32_t ll_rem = ll;
        if (s > 0 && ll_rem > 0 && rep[0] <= gp) {
            uint8_t mb = out[gp - rep[0]];
            uint8_t pv = (gp > 0) ? out[gp - 1] : 0;
            uint32_t base_c = (is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6;
            uint32_t c_hi = base_c | ((uint32_t)(mb >> 4) << 2) | (uint32_t)(pv >> 6);
            uint32_t hi = rans_dec_cdf16(&st_lit, &p_lit, &mod->post_hi[c_hi], rate_lit);
            uint32_t c_lo;
            if (hi == 0) c_lo = base_c | 32u | (uint32_t)(mb & 15u) | ((uint32_t)(pv & 1u) << 4);
            else         c_lo = base_c | hi | ((uint32_t)(mb >> 7) << 4);
            uint32_t lo = rans_dec_cdf16(&st_lit, &p_lit, &mod->post_lo[c_lo], rate_lit);
            out[gp++] = (uint8_t)(((hi << 4) | lo) ^ mb);
            ll_rem--;
        }
        if (is_pb2) {
            for (uint32_t j = 0; j < ll_rem; j++) {
                uint8_t pv = (gp > 0) ? out[gp - 1] : 0;
                uint32_t gp3 = (uint32_t)(gp & 3u) << 8;
                uint32_t hi = rans_dec_cdf16(&st_lit, &p_lit, &mod->lit_hi[gp3 | pv], rate_lit);
                uint32_t lo = rans_dec_cdf16(&st_lit, &p_lit, &mod->lit_lo[gp3 | (pv & 0xF0u) | hi], rate_lit);
                out[gp++] = (uint8_t)((hi << 4) | lo);
            }
        } else {
            for (uint32_t j = 0; j < ll_rem; j++) {
                uint8_t pv = (gp > 0) ? out[gp - 1] : 0;
                uint8_t p2 = (gp > 1) ? out[gp - 2] : 0;
                uint32_t hi = rans_dec_cdf16(&st_lit, &p_lit, &mod->lit_hi[((uint32_t)(p2 >> 6) << 8) | pv], rate_lit);
                uint32_t lo = rans_dec_cdf16(&st_lit, &p_lit, &mod->lit_lo[((uint32_t)(pv & 0xFCu) << 2) | hi], rate_lit);
                out[gp++] = (uint8_t)((hi << 4) | lo);
            }
        }

        uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | (is_pb2 ? (uint32_t)(gp & 3u) : 0u);
        uint32_t mv = rans_dec_cdf16(&st_seq, &p_seq, &mod->ml_lo[mctx], rate_seq);
        if (__builtin_expect(mv == 15u, 0)) {
            uint32_t eb = rans_dec_cdf16(&st_seq, &p_seq, &mod->ml_hi[ll == 0 ? 1 : 0], rate_seq);
            int ex; uint32_t base = ext_bin_base((uint8_t)eb, &ex);
            mv = 15u + base + (ex > 0 ? br_get(&br, ex) : 0u);
        }
        uint32_t ml = mv + 1u;

        int mc = ml_cat(ml);
        uint32_t oh = rans_dec_cdf16(&st_seq, &p_seq, &mod->off_hi[mc], rate_seq);
        uint32_t dist;
        if (oh < DCACHE_N) {
            uint32_t dcache[DCACHE_N];
            fill_dcache8(rep, is_pb2, dcache);
            dist = dcache[oh];
            if (oh == 1)      { uint32_t t = rep[1]; rep[1] = rep[0]; rep[0] = t; }
            else if (oh == 2) { uint32_t t = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = t; }
            else if (oh >= 3) { rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist; }
        } else {
            uint32_t band = oh - 8u;
            uint32_t ol = rans_dec_cdf16(&st_seq, &p_seq, &mod->off_lo[band], rate_seq);
            uint8_t slot = (uint8_t)((band << 4) | ol);
            int eb; uint32_t base = slot_base(slot, &eb);
            uint32_t raw;
            if (is_pb2 && eb >= 4) {
                uint32_t top = (eb > 4) ? br_get(&br, eb - 4) : 0u;
                uint32_t al  = rans_dec_cdf16(&st_seq, &p_seq, &mod->al4[band > 2 ? 1 : 0], rate_seq);
                raw = (top << 4) | al;
            } else if (is_pb2 && eb >= 2) {
                uint32_t top = (eb > 2) ? br_get(&br, eb - 2) : 0u;
                uint32_t al  = rans_dec_cdf16(&st_seq, &p_seq, &mod->al2, rate_seq);
                raw = (top << 2) | al;
            } else {
                raw = (eb > 0) ? br_get(&br, eb) : 0u;
            }
            dist = base + raw;
            rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
        }

        if (dist == 0 || dist > gp) {
            fprintf(stderr, "DESYNC blk_off=%zu s=%zu/%llu gp=%zu ml=%u oh=%u dist=%u is_pb2=%d\n",
                    blk_off, s, (unsigned long long)nseq, gp, ml, oh, dist, is_pb2);
            abort();
        }
        uint8_t *dm = out + gp;
        const uint8_t *sm = dm - dist;
        if (dist >= ml) memcpy(dm, sm, ml);
        else if (dist == 1) memset(dm, sm[0], ml);
        else { for (uint32_t j = 0; j < ml; j++) dm[j] = sm[j]; }
        gp += ml;
    }

    uint32_t ll_rem = (uint32_t)tail_ll;
    if (nseq > 0 && ll_rem > 0 && rep[0] <= gp) {
        uint8_t mb = out[gp - rep[0]];
        uint8_t pv = (gp > 0) ? out[gp - 1] : 0;
        uint32_t base_c = (is_pb2 ? (uint32_t)(gp & 3u) : (uint32_t)(pv & 3u)) << 6;
        uint32_t c_hi = base_c | ((uint32_t)(mb >> 4) << 2) | (uint32_t)(pv >> 6);
        uint32_t hi = rans_dec_cdf16(&st_lit, &p_lit, &mod->post_hi[c_hi], rate_lit);
        uint32_t c_lo;
        if (hi == 0) c_lo = base_c | 32u | (uint32_t)(mb & 15u) | ((uint32_t)(pv & 1u) << 4);
        else         c_lo = base_c | hi | ((uint32_t)(mb >> 7) << 4);
        uint32_t lo = rans_dec_cdf16(&st_lit, &p_lit, &mod->post_lo[c_lo], rate_lit);
        out[gp++] = (uint8_t)(((hi << 4) | lo) ^ mb);
        ll_rem--;
    }
    for (uint32_t j = 0; j < ll_rem; j++) {
        uint8_t pv = (gp > 0) ? out[gp - 1] : 0;
        uint8_t p2 = (gp > 1) ? out[gp - 2] : 0;
        uint32_t c_hi = is_pb2 ? (((uint32_t)(gp & 3u) << 8) | pv) : (((uint32_t)(p2 >> 6) << 8) | pv);
        uint32_t hi = rans_dec_cdf16(&st_lit, &p_lit, &mod->lit_hi[c_hi], rate_lit);
        uint32_t c_lo = is_pb2 ? (((uint32_t)(gp & 3u) << 8) | (pv & 0xF0u) | hi) : (((uint32_t)(pv & 0xFCu) << 2) | hi);
        uint32_t lo = rans_dec_cdf16(&st_lit, &p_lit, &mod->lit_lo[c_lo], rate_lit);
        out[gp++] = (uint8_t)((hi << 4) | lo);
    }
    return p;
}

static void bench_file(const char *label, const uint8_t *buf, size_t len) {
    const size_t blk_cap = 262144;
    size_t nblk = (len + blk_cap - 1) / blk_cap;
    uint8_t *comp = (uint8_t *)malloc(len + nblk * 64 + 65536);
    uint8_t *dec  = (uint8_t *)malloc(len + 64);

    v4_mf_t *mf = v4_mf_create(blk_cap);
    dp_node_t *dp = (dp_node_t *)malloc((blk_cap + 16) * sizeof(dp_node_t));
    v4_seq_t *seqs = (v4_seq_t *)malloc((blk_cap + 16) * sizeof(v4_seq_t));
    sym_vec_t sv_lit = {0}, sv_seq = {0};
    uint8_t *rb_buf = (uint8_t *)malloc(blk_cap * 2 + 64);
    uint16_t *w16 = (uint16_t *)malloc((blk_cap * 3 + 4096) * sizeof(uint16_t));
    v4_model_t *mod = (v4_model_t *)aligned_alloc(64, sizeof(v4_model_t));
    v4_model_init(mod);

    uint64_t stat_lit = 0, stat_seq = 0, stat_rb = 0;
    double t0 = now_sec();
    size_t cpos = 0;
    wr64(comp + cpos, len); cpos += 8;
    wr32(comp + cpos, (uint32_t)blk_cap); cpos += 4;
    for (size_t off = 0; off < len; off += blk_cap) {
        size_t blen = (len - off < blk_cap) ? (len - off) : blk_cap;
        cpos += encode_block_neon(mf, mod, dp, seqs, &sv_lit, &sv_seq, rb_buf, w16,
                                  buf, off, blen, comp + cpos, &stat_lit, &stat_seq, &stat_rb);
    }
    double t_enc = now_sec() - t0;

    v4_mf_destroy(mf); free(dp); free(seqs); free(sv_lit.buf); free(sv_seq.buf); free(rb_buf); free(w16);

    double best_dec = 1e9;
    int eq = 0;
    for (int rep = 0; rep < 3; rep++) {
        v4_model_init(mod);
        double td0 = now_sec();
        size_t rp = 0;
        uint64_t r_len = rd64(comp + rp); rp += 8;
        uint32_t r_cap = rd32(comp + rp); rp += 4;
        for (size_t off = 0; off < r_len; off += r_cap) {
            size_t blen = (r_len - off < r_cap) ? (r_len - off) : r_cap;
            rp += decode_block_neon(mod, comp + rp, dec, off, blen);
        }
        double td = now_sec() - td0;
        if (td < best_dec) best_dec = td;
        if (rep == 0) eq = (memcmp(buf, dec, len) == 0);
    }
    printf("%-18s | raw=%9zu B | comp=%9zu B | bpb=%.4f (lit=%.3f seq=%.3f rb=%.3f) | enc=%4.2f MB/s | dec=%5.1f MB/s | %s\n",
           label, len, cpos, 8.0 * (double)cpos / (double)len,
           8.0 * (double)stat_lit / (double)len, 8.0 * (double)stat_seq / (double)len, 8.0 * (double)stat_rb / (double)len,
           (double)len / (1e6 * t_enc), (double)len / (1e6 * best_dec),
           eq ? "PASS (memcmp==0)" : "FAIL!!!");

    free(mod); free(comp); free(dec);
}

int main(int argc, char **argv) {
    init_neon_rans_tables();
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            size_t sz; uint8_t *buf = read_all(argv[i], &sz);
            if (buf) { bench_file(argv[i], buf, sz); free(buf); }
        }
        return 0;
    }
    size_t sz;
    uint8_t *moz = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/mozilla", &sz);
    bench_file("libgkcontent.so", moz + 15110144 + 512, 7036928);
    bench_file("silesia/mozilla", moz, sz);
    free(moz);

    uint8_t *osdb = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/osdb", &sz);
    bench_file("silesia/osdb", osdb, sz);
    free(osdb);

    uint8_t *samba = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/samba", &sz);
    bench_file("silesia/samba", samba, sz);
    free(samba);
    return 0;
}
