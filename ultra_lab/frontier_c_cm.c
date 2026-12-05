/*
 * Frontier C v3: PACA-CM — Vectorized 8-Lane Striped NEON Integer Logistic Context Mixer
 *
 * 100% Bit-Exact (memcmp == 0), Zero Hardcoded Dictionaries, Honest Total Size!
 * Architecture:
 *  - 8 Parallel Stripes (Lag-8 read-before-write) + 8-Lane Branchless 12-Bit Binary rANS
 *  - 8 Compact Predictors packed into NEON int16x8_t:
 *      P0: O0         (exact 256 B)
 *      P1: O1         (exact 64 KiB)
 *      P2: O2         (4 MiB 2-way checksummed 16B nibble buckets)
 *      P3: O3         (16 MiB 2-way checksummed 16B nibble buckets)
 *      P4: O4         (32 MiB 2-way checksummed 16B nibble buckets, smart eviction)
 *      P5: MatchModel (SHARED cross-stripe 4B + 8B exact match across ALL 8 stripes!)
 *      P6: Word-Hash  (16 MiB 2-way checksummed rolling word + prev-word hash)
 *      P7: Sparse     (8 MiB 2-way checksummed hash(p2, p4) + p1_hi)
 *  - 8-Lane Batch Prefetching (40 parallel bucket prefetches per nibble boundary!)
 *  - PAQ-Style Count-Adaptive StateMap (8 x 256 x uint32_t = 8 KiB L1D)
 *  - 512-Context NEON Logistic Mixer (vmull_s16 + vmlal_s16 + vaddvq_s32 + 256-entry
 *    stretch/squash LUTs) + 2-insn NEON SGD weight update (vqdmulhq_s16 + vqaddq_s16)
 *  - 2-Stage Interpolated Context-Sensitive SSE (20 KiB L1D)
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

static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

/* ============================================================================
 * 256-Entry Stretch & Squash LUTs + PAQ-Style 256-State Adaptive Bit Machine
 * ============================================================================ */
static int16_t  g_stretch_lut[256] __attribute__((aligned(64))); /* prob>>4 -> logit Q8 */
static uint16_t g_squash_lut[256]  __attribute__((aligned(64))); /* logit   -> 12-bit prob */
static uint16_t g_init_p[256];
static uint8_t  g_nex[256][2]      __attribute__((aligned(64)));
static int16_t  g_match_logit[64][2]; /* exact calibrated match-length logit! */
static uint16_t g_dt[64];             /* PAQ count-adaptive reciprocal 1024/(c+2) */

typedef struct { uint8_t n0, n1; } st_pair_t;

static void init_cm_tables(void) {
    for (int i = 0; i < 256; i++) {
        double p = ((double)i + 0.5) / 256.0;
        int li = (int)llround(256.0 * log(p / (1.0 - p)));
        if (li < -2047) li = -2047; if (li > 2047) li = 2047;
        g_stretch_lut[i] = (int16_t)li;

        double x = ((double)i - 128.0) / 16.0;
        int pi = (int)llround(4096.0 / (1.0 + exp(-x)));
        if (pi < 1) pi = 1; if (pi > 4095) pi = 4095;
        g_squash_lut[i] = (uint16_t)pi;
    }
    for (int c = 0; c < 64; c++) g_dt[c] = (uint16_t)(16384u / (uint32_t)(c + 2));
    for (int l = 0; l < 64; l++) {
        if (l == 0) { g_match_logit[l][0] = 0; g_match_logit[l][1] = 0; }
        else {
            double conf = 1.0 - 0.5 / (double)(l * 2 + 1);
            if (conf > 0.996) conf = 0.996;
            int li = (int)llround(256.0 * log(conf / (1.0 - conf)));
            if (li > 2047) li = 2047;
            g_match_logit[l][1] = (int16_t)li;
            g_match_logit[l][0] = (int16_t)(-li);
        }
    }

    st_pair_t st[256];
    int nst = 0;
    for (int s = 0; s <= 13 && nst < 256; s++)
        for (int n1 = 0; n1 <= s && nst < 256; n1++)
            st[nst++] = (st_pair_t){(uint8_t)(s - n1), (uint8_t)n1};
    static const uint8_t rv[20] = {14,16,18,20,24,28,32,38,45,54,64,76,90,108,128,150,175,200,225,250};
    for (int i = 0; i < 20 && nst + 2 <= 256; i++) {
        st[nst++] = (st_pair_t){rv[i], 0};
        st[nst++] = (st_pair_t){0, rv[i]};
    }
    static const uint8_t hv[10] = {15, 19, 24, 32, 44, 60, 80, 110, 150, 210};
    static const uint8_t lv[5]  = {1, 2, 4, 8, 16};
    for (int i = 0; i < 10 && nst + 2 <= 256; i++)
        for (int j = 0; j < 5 && nst + 2 <= 256; j++) {
            st[nst++] = (st_pair_t){hv[i], lv[j]};
            st[nst++] = (st_pair_t){lv[j], hv[i]};
        }
    for (int a = 8; nst < 256; a += 4) {
        st[nst++] = (st_pair_t){(uint8_t)a, (uint8_t)a};
        if (nst < 256) st[nst++] = (st_pair_t){(uint8_t)(a + 2), (uint8_t)a};
        if (nst < 256) st[nst++] = (st_pair_t){(uint8_t)a, (uint8_t)(a + 2)};
    }

    for (int i = 0; i < 256; i++) {
        double p = ((double)st[i].n1 + 0.45) / ((double)st[i].n0 + (double)st[i].n1 + 0.90);
        int pi = (int)llround(p * 4096.0);
        if (pi < 1) pi = 1; if (pi > 4095) pi = 4095;
        g_init_p[i] = (uint16_t)pi;
    }

    for (int i = 0; i < 256; i++) {
        for (int bit = 0; bit < 2; bit++) {
            double tn0 = st[i].n0, tn1 = st[i].n1;
            if (bit) { tn1 += 1.0; if (tn0 > 2.0) tn0 = floor(tn0 * 0.5) + 1.0; }
            else     { tn0 += 1.0; if (tn1 > 2.0) tn1 = floor(tn1 * 0.5) + 1.0; }
            if (tn0 + tn1 > 250.0) { tn0 *= 0.85; tn1 *= 0.85; }
            double tp = (tn1 + 0.45) / (tn0 + tn1 + 0.90);
            double tl = log(tp / (1.0 - tp));
            double tc = log(tn0 + tn1 + 1.0);
            int best = i; double bd = 1e30;
            for (int j = 0; j < 256; j++) {
                double jp = ((double)st[j].n1 + 0.45) / ((double)st[j].n0 + (double)st[j].n1 + 0.90);
                double jl = log(jp / (1.0 - jp));
                double jc = log((double)st[j].n0 + (double)st[j].n1 + 1.0);
                double d = 4.0 * (tl - jl) * (tl - jl) + (tc - jc) * (tc - jc);
                if (d < bd) { bd = d; best = j; }
            }
            g_nex[i][bit] = (uint8_t)best;
        }
    }
}

/* ============================================================================
 * 8-Lane Branchless 12-Bit Binary rANS
 * ============================================================================ */
#define CM_PBITS  12u
#define CM_PSCALE (1u << CM_PBITS)
#define CM_PMASK  (CM_PSCALE - 1u)
#define CM_RANS_L (1u << 16)
#define N_LANES   8u

typedef struct { uint16_t p1; uint8_t bit; } cm_rec_t;

static inline uint32_t cm_rans_dec_bit(uint32_t *st, const uint16_t **pp, uint32_t p1) {
    uint32_t x = *st;
    uint32_t slot = x & CM_PMASK;
    uint32_t bit = (slot < p1) ? 1u : 0u;
    uint32_t freq  = bit ? p1 : (CM_PSCALE - p1);
    uint32_t start = bit ? 0u : p1;
    x = freq * (x >> CM_PBITS) + slot - start;
    if (__builtin_expect(x < CM_RANS_L, 0)) x = (x << 16) | *(*pp)++;
    *st = x;
    return bit;
}

/* ============================================================================
 * 2-Way Checksummed 16-Byte Nibble Hash Table + Shared Cross-Stripe MatchModel
 * ============================================================================ */
typedef struct __attribute__((aligned(16))) {
    uint8_t tag;
    uint8_t st[15];
} bkt16_t;

#define N_O2_BKT ((1u << 18)) /* 256K x 16B =  4 MiB */
#define N_O3_BKT ((1u << 20)) /*   1M x 16B = 16 MiB */
#define N_O4_BKT ((1u << 21)) /*   2M x 16B = 32 MiB */
#define N_W_BKT  ((1u << 20)) /*   1M x 16B = 16 MiB */
#define N_S_BKT  ((1u << 19)) /* 512K x 16B =  8 MiB */
#define MHT_BITS 21u
#define MHT_SIZE (1u << MHT_BITS) /* 2M entries = 8 MiB shared across all 8 stripes! */
#define MHT_MASK (MHT_SIZE - 1u)

#define MIX_CTXS  512u
#define SSE1_CTXS 256u
#define SSE2_CTXS 64u
#define SSE_BINS  33u

typedef struct {
    uint8_t  t_o0[256];
    uint8_t  t_o1[65536];
    bkt16_t *t_o2;
    bkt16_t *t_o3;
    bkt16_t *t_o4;
    bkt16_t *t_word;
    bkt16_t *t_sparse;
    uint32_t *mht4; /* Shared cross-stripe 4-byte match hash: (lane << 29) | pos */
    uint32_t *mht8; /* Shared cross-stripe 8-byte match hash: (lane << 29) | pos */
    uint32_t sm[8][256]; /* PAQ count-adaptive StateMap: (prob_Q16 << 6) | count(0..63) */
    int16_t  W[MIX_CTXS][8] __attribute__((aligned(64))); /* 8 KiB L1D NEON weights */
    uint16_t sse1[SSE1_CTXS][SSE_BINS];
    uint16_t sse2[SSE2_CTXS][SSE_BINS];
} cm_state_t;

static cm_state_t *cm_create(void) {
    cm_state_t *cm = (cm_state_t *)aligned_alloc(64, ((sizeof(cm_state_t) + 63u) & ~63ULL));
    memset(cm, 0, sizeof(*cm));
    cm->t_o2     = (bkt16_t *)calloc(N_O2_BKT, sizeof(bkt16_t));
    cm->t_o3     = (bkt16_t *)calloc(N_O3_BKT, sizeof(bkt16_t));
    cm->t_o4     = (bkt16_t *)calloc(N_O4_BKT, sizeof(bkt16_t));
    cm->t_word   = (bkt16_t *)calloc(N_W_BKT,  sizeof(bkt16_t));
    cm->t_sparse = (bkt16_t *)calloc(N_S_BKT,  sizeof(bkt16_t));
    cm->mht4     = (uint32_t *)calloc(MHT_SIZE, 4);
    cm->mht8     = (uint32_t *)calloc(MHT_SIZE, 4);
    for (int pr = 0; pr < 8; pr++)
        for (int s = 0; s < 256; s++)
            cm->sm[pr][s] = ((uint32_t)g_init_p[s] << 10) | 4u; /* Q16 prob in bits 6..21, count in 0..5 */
    static const int16_t init_w[8] = {24, 56, 88, 120, 144, 160, 104, 48};
    for (uint32_t c = 0; c < MIX_CTXS; c++) memcpy(cm->W[c], init_w, 16);
    for (uint32_t c = 0; c < SSE1_CTXS; c++) {
        for (uint32_t b = 0; b < SSE_BINS; b++) {
            uint32_t p = (b * 4096u) / 32u;
            if (p < 1u) p = 1u; if (p > 4095u) p = 4095u;
            cm->sse1[c][b] = (uint16_t)p;
        }
    }
    for (uint32_t c = 0; c < SSE2_CTXS; c++) {
        for (uint32_t b = 0; b < SSE_BINS; b++) {
            uint32_t p = (b * 4096u) / 32u;
            if (p < 1u) p = 1u; if (p > 4095u) p = 4095u;
            cm->sse2[c][b] = (uint16_t)p;
        }
    }
    return cm;
}

static void cm_destroy(cm_state_t *cm) {
    if (!cm) return;
    free(cm->t_o2); free(cm->t_o3); free(cm->t_o4);
    free(cm->t_word); free(cm->t_sparse);
    free(cm->mht4); free(cm->mht8); free(cm);
}

static inline uint32_t hmix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}

static inline bkt16_t *bkt_find_or_reset(bkt16_t *tbl, uint32_t mask, uint32_t h, uint8_t tag) {
    uint32_t i0 = h & mask;
    if (__builtin_expect(tbl[i0].tag == tag, 1)) return &tbl[i0];
    uint32_t i1 = i0 ^ 1u;
    if (tbl[i1].tag == tag) return &tbl[i1];
    /* Evict empty slot or lower-activity slot (st[0] is root state -> higher ID = more seen!) */
    bkt16_t *dst;
    if (tbl[i0].tag == 0) dst = &tbl[i0];
    else if (tbl[i1].tag == 0) dst = &tbl[i1];
    else dst = (tbl[i0].st[0] <= tbl[i1].st[0]) ? &tbl[i0] : &tbl[i1];
#if defined(__aarch64__)
    vst1q_u8((uint8_t *)dst, vdupq_n_u8(0));
#else
    memset(dst, 0, sizeof(bkt16_t));
#endif
    dst->tag = tag;
    return dst;
}

typedef struct {
    uint32_t ctx4;
    uint32_t ctx8_hi; /* bytes j-8..j-5 */
    uint32_t wh, pwh;
    uint32_t m_lane, m_pos, m_len;
    uint8_t  m_byte;
    bool     m_ok;
    uint32_t h2, h3, h4, hw, hs;
    uint32_t mh4, mh8;
    bkt16_t *b2, *b3, *b4, *bw, *bs;
} lane_ctx_t;

static inline void lane_prep_hashes(lane_ctx_t *L, const uint8_t * const stripes[N_LANES],
                                    size_t j, cm_state_t *cm) {
    uint32_t c4 = L->ctx4;
    uint32_t p1 = c4 & 0xFFu, p2 = (c4 >> 8) & 0xFFu, p4 = (c4 >> 24) & 0xFFu;

    /* Shared Cross-Stripe MatchModel lookup (reads ONLY positions < j across ALL 8 stripes!) */
    if (j >= 8) {
        L->mh4 = hmix32(c4) & MHT_MASK;
        L->mh8 = hmix32(c4 ^ (L->ctx8_hi * 2654435761u)) & MHT_MASK;
        if (L->m_len > 0 && L->m_pos < j) {
            L->m_byte = stripes[L->m_lane][L->m_pos]; L->m_ok = true;
        } else {
            L->m_len = 0; L->m_ok = false; L->m_byte = 0;
            uint32_t e8 = cm->mht8[L->mh8];
            if (e8) {
                uint32_t ml = e8 >> 29, mp = e8 & 0x1FFFFFFFu;
                if (mp >= 8u && mp < j) {
                    const uint8_t *rp = stripes[ml] + mp;
                    uint32_t r4 = ((uint32_t)rp[-4]<<24)|((uint32_t)rp[-3]<<16)|((uint32_t)rp[-2]<<8)|rp[-1];
                    uint32_t r8 = ((uint32_t)rp[-8]<<24)|((uint32_t)rp[-7]<<16)|((uint32_t)rp[-6]<<8)|rp[-5];
                    if (r4 == c4 && r8 == L->ctx8_hi) {
                        L->m_lane = ml; L->m_pos = mp; L->m_len = 8; L->m_byte = rp[0]; L->m_ok = true;
                    }
                }
            }
            if (!L->m_ok) {
                uint32_t e4 = cm->mht4[L->mh4];
                if (e4) {
                    uint32_t ml = e4 >> 29, mp = e4 & 0x1FFFFFFFu;
                    if (mp >= 4u && mp < j) {
                        const uint8_t *rp = stripes[ml] + mp;
                        uint32_t r4 = ((uint32_t)rp[-4]<<24)|((uint32_t)rp[-3]<<16)|((uint32_t)rp[-2]<<8)|rp[-1];
                        if (r4 == c4) {
                            L->m_lane = ml; L->m_pos = mp; L->m_len = 4; L->m_byte = rp[0]; L->m_ok = true;
                        }
                    }
                }
            }
        }
    }

    L->h2 = hmix32(c4 & 0xFFFFu);
    L->h3 = hmix32(c4 & 0xFFFFFFu);
    L->h4 = hmix32(c4);
    L->hw = hmix32(L->wh ^ (L->pwh * 2654435761u) ^ (p1 << 16));
    L->hs = hmix32((p2 << 12) | (p4 << 4) | (p1 >> 4));

    /* Issue all 5 bucket prefetches BEFORE probing! */
    __builtin_prefetch(&cm->t_o2[L->h2 & (N_O2_BKT - 1u)]);
    __builtin_prefetch(&cm->t_o3[L->h3 & (N_O3_BKT - 1u)]);
    __builtin_prefetch(&cm->t_o4[L->h4 & (N_O4_BKT - 1u)]);
    __builtin_prefetch(&cm->t_word[L->hw & (N_W_BKT - 1u)]);
    __builtin_prefetch(&cm->t_sparse[L->hs & (N_S_BKT - 1u)]);
}

static inline void lane_resolve_hi(lane_ctx_t *L, cm_state_t *cm) {
    L->b2 = bkt_find_or_reset(cm->t_o2,     N_O2_BKT - 1u, L->h2, (uint8_t)((L->h2 >> 24) | 1u));
    L->b3 = bkt_find_or_reset(cm->t_o3,     N_O3_BKT - 1u, L->h3, (uint8_t)((L->h3 >> 24) | 1u));
    L->b4 = bkt_find_or_reset(cm->t_o4,     N_O4_BKT - 1u, L->h4, (uint8_t)((L->h4 >> 24) | 1u));
    L->bw = bkt_find_or_reset(cm->t_word,   N_W_BKT  - 1u, L->hw, (uint8_t)((L->hw >> 24) | 1u));
    L->bs = bkt_find_or_reset(cm->t_sparse, N_S_BKT  - 1u, L->hs, (uint8_t)((L->hs >> 24) | 1u));
}

static inline void lane_prep_lo(lane_ctx_t *L, uint32_t hi_nib, cm_state_t *cm) {
    uint32_t hm = hmix32(hi_nib * 0x9E3779B9u + 0x517CC1B7u);
    L->h2 ^= hm; L->h3 ^= hm; L->h4 ^= hm; L->hw ^= hm; L->hs ^= hm;
    __builtin_prefetch(&cm->t_o2[L->h2 & (N_O2_BKT - 1u)]);
    __builtin_prefetch(&cm->t_o3[L->h3 & (N_O3_BKT - 1u)]);
    __builtin_prefetch(&cm->t_o4[L->h4 & (N_O4_BKT - 1u)]);
    __builtin_prefetch(&cm->t_word[L->hw & (N_W_BKT - 1u)]);
    __builtin_prefetch(&cm->t_sparse[L->hs & (N_S_BKT - 1u)]);
}

static inline void lane_end_byte(lane_ctx_t *L, uint32_t k, size_t j, uint8_t ch, cm_state_t *cm) {
    if (j >= 8) {
        uint32_t entry = (k << 29) | (uint32_t)j;
        cm->mht4[L->mh4] = entry;
        cm->mht8[L->mh8] = entry;
    }
    if (L->m_len > 0) {
        if (L->m_ok && ch == L->m_byte) { L->m_pos++; if (L->m_len < 63u) L->m_len++; }
        else L->m_len = 0;
    }
    L->ctx8_hi = (L->ctx8_hi << 8) | (L->ctx4 >> 24);
    L->ctx4    = (L->ctx4 << 8) | ch;
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) {
        uint8_t lc = (ch >= 'A' && ch <= 'Z') ? (uint8_t)(ch + 32) : ch;
        L->wh = L->wh * 31u + lc;
    } else if (L->wh != 0) {
        L->pwh = L->wh; L->wh = 0;
    }
}

static inline uint32_t neon_mix_and_sse(const cm_state_t *cm, const int16_t x[8],
                                        uint32_t mctx, uint32_t s1ctx, uint32_t s2ctx,
                                        uint32_t *out_pmix, uint32_t *out_s1b, uint32_t *out_s2b) {
#if defined(__aarch64__)
    int16x8_t vx = vld1q_s16(x);
    int16x8_t vw = vld1q_s16(cm->W[mctx]);
    int32x4_t acc = vmull_s16(vget_low_s16(vx), vget_low_s16(vw));
    acc = vmlal_s16(acc, vget_high_s16(vx), vget_high_s16(vw));
    int32_t dot = vaddvq_s32(acc);
#else
    int32_t dot = 0;
    for (int i = 0; i < 8; i++) dot += (int32_t)x[i] * (int32_t)cm->W[mctx][i];
#endif
    int32_t idx = (dot >> 13) + 128;
    if (idx < 0) idx = 0; else if (idx > 255) idx = 255;
    uint32_t p_mix = g_squash_lut[idx];
    *out_pmix = p_mix;

    uint32_t b1 = p_mix >> 7, f1 = p_mix & 127u;
    uint32_t p_sse1 = ((uint32_t)cm->sse1[s1ctx][b1] * (128u - f1) +
                       (uint32_t)cm->sse1[s1ctx][b1 + 1u] * f1) >> 7;
    *out_s1b = b1;
    uint32_t p1 = (p_mix + p_sse1) >> 1;

    uint32_t b2 = p1 >> 7, f2 = p1 & 127u;
    uint32_t p_sse2 = ((uint32_t)cm->sse2[s2ctx][b2] * (128u - f2) +
                       (uint32_t)cm->sse2[s2ctx][b2 + 1u] * f2) >> 7;
    *out_s2b = b2;
    uint32_t p_fin = (p1 * 3u + p_sse2) >> 2;
    if (p_fin < 1u) p_fin = 1u; else if (p_fin > 4095u) p_fin = 4095u;
    return p_fin;
}

static inline void neon_update_weights(cm_state_t *cm, const int16_t x[8], const uint8_t st_ids[8],
                                       uint32_t mctx, uint32_t s1ctx, uint32_t s2ctx,
                                       uint32_t s1b, uint32_t s2b, uint32_t p_mix, uint32_t bit) {
    int32_t err = (int32_t)((bit << 12) - (int32_t)p_mix);
#if defined(__aarch64__)
    int16x8_t vx   = vld1q_s16(x);
    int16x8_t vw   = vld1q_s16(cm->W[mctx]);
    int16x8_t verr = vdupq_n_s16((int16_t)(err << 3)); /* Q15 error -> 2x sharper learning! */
    int16x8_t dw   = vshrq_n_s16(vqdmulhq_s16(vx, verr), 3); /* (vx * err) >> 15 */
    vw = vqaddq_s16(vw, dw);
    vw = vmaxq_s16(vw, vdupq_n_s16(-256));
    vw = vminq_s16(vw, vdupq_n_s16(1536));
    vst1q_s16(cm->W[mctx], vw);
#else
    for (int i = 0; i < 8; i++) {
        int32_t w = (int32_t)cm->W[mctx][i] + (((int32_t)x[i] * err) >> 15);
        if (w < -256) w = -256; if (w > 1536) w = 1536;
        cm->W[mctx][i] = (int16_t)w;
    }
#endif
    /* PAQ Count-Adaptive StateMap update for predictors 0..4, 6..7 */
    for (int pr = 0; pr < 8; pr++) {
        if (pr == 5) continue;
        uint32_t entry = cm->sm[pr][st_ids[pr]];
        uint32_t cnt = entry & 63u;
        int32_t  p16 = (int32_t)(entry >> 6); /* 0..65535 */
        int32_t  e16 = (int32_t)((bit ? 65520 : 16) - p16);
        p16 += (e16 * (int32_t)g_dt[cnt]) >> 14;
        if (p16 < 16) p16 = 16; else if (p16 > 65520) p16 = 65520;
        if (cnt < 63u) cnt++;
        cm->sm[pr][st_ids[pr]] = ((uint32_t)p16 << 6) | cnt;
    }
    uint16_t sp1 = cm->sse1[s1ctx][s1b];
    cm->sse1[s1ctx][s1b] = (uint16_t)(bit ? (sp1 + ((4095u - sp1) >> 5)) : (sp1 - ((sp1 - 1u) >> 5)));
    uint16_t sp2 = cm->sse2[s2ctx][s2b];
    cm->sse2[s2ctx][s2b] = (uint16_t)(bit ? (sp2 + ((4095u - sp2) >> 5)) : (sp2 - ((sp2 - 1u) >> 5)));
}

static size_t paca_cm_encode(const uint8_t *in, size_t len, uint8_t *dst) {
    size_t slen = len / N_LANES, tail = len - slen * N_LANES;
    size_t p = 0;
    wr64(dst + p, len); p += 8;
    memcpy(dst + p, in + slen * N_LANES, tail); p += tail;
    if (slen == 0) return p;

    cm_state_t *cm = cm_create();
    lane_ctx_t L[N_LANES]; memset(L, 0, sizeof(L));
    const uint8_t *stripes[N_LANES];
    for (uint32_t k = 0; k < N_LANES; k++) stripes[k] = in + k * slen;

    cm_rec_t *recs = (cm_rec_t *)malloc(slen * 8u * N_LANES * sizeof(cm_rec_t));
    size_t rpos = 0;

    int16_t  x[N_LANES][8] __attribute__((aligned(64)));
    uint8_t  sids[N_LANES][8];
    uint32_t idx_o1[N_LANES], mctx[N_LANES], s1ctx[N_LANES], s2ctx[N_LANES];
    uint32_t pmix[N_LANES], s1b[N_LANES], s2b[N_LANES], bits[N_LANES];

    for (size_t j = 0; j < slen; j++) {
        uint8_t ch[N_LANES]; uint32_t c0[N_LANES], cn[N_LANES];
        for (uint32_t k = 0; k < N_LANES; k++) {
            lane_prep_hashes(&L[k], stripes, j, cm);
            ch[k] = stripes[k][j]; c0[k] = 1u; cn[k] = 1u;
        }
        for (uint32_t k = 0; k < N_LANES; k++) lane_resolve_hi(&L[k], cm);

        for (int b = 7; b >= 0; b--) {
            if (b == 3) {
                for (uint32_t k = 0; k < N_LANES; k++) { lane_prep_lo(&L[k], c0[k] & 15u, cm); cn[k] = 1u; }
                for (uint32_t k = 0; k < N_LANES; k++) lane_resolve_hi(&L[k], cm);
            }
            for (uint32_t k = 0; k < N_LANES; k++) {
                uint32_t c = c0[k], cb = cn[k] - 1u, p1 = L[k].ctx4 & 0xFFu;
                idx_o1[k] = (p1 << 8) | c;

                sids[k][0] = cm->t_o0[c];
                sids[k][1] = cm->t_o1[idx_o1[k]];
                sids[k][2] = L[k].b2->st[cb];
                sids[k][3] = L[k].b3->st[cb];
                sids[k][4] = L[k].b4->st[cb];
                sids[k][5] = 0;
                sids[k][6] = L[k].bw->st[cb];
                sids[k][7] = L[k].bs->st[cb];

                x[k][0] = g_stretch_lut[cm->sm[0][sids[k][0]] >> 14];
                x[k][1] = g_stretch_lut[cm->sm[1][sids[k][1]] >> 14];
                x[k][2] = g_stretch_lut[cm->sm[2][sids[k][2]] >> 14];
                x[k][3] = g_stretch_lut[cm->sm[3][sids[k][3]] >> 14];
                x[k][4] = g_stretch_lut[cm->sm[4][sids[k][4]] >> 14];
                x[k][5] = (L[k].m_ok && L[k].m_len > 0) ? g_match_logit[L[k].m_len][(L[k].m_byte >> b) & 1u] : 0;
                x[k][6] = g_stretch_lut[cm->sm[6][sids[k][6]] >> 14];
                x[k][7] = g_stretch_lut[cm->sm[7][sids[k][7]] >> 14];

                uint32_t p1c = (p1 == ' ') ? 0u : (p1 >= 'a' && p1 <= 'z') ? 1u : (p1 >= 'A' && p1 <= 'Z') ? 2u :
                               (p1 == '<' || p1 == '>' || p1 == '[' || p1 == ']') ? 3u :
                               (p1 >= '0' && p1 <= '9') ? 4u : (p1 == '\n' || p1 == '\t') ? 5u : (p1 >= 128) ? 6u : 7u;
                uint32_t mflag = (L[k].m_ok && L[k].m_len >= 4u) ? 1u : 0u;
                mctx[k]  = (mflag << 8) | (p1c << 5) | ((uint32_t)b << 2) | (c & 3u);
                s1ctx[k] = ((p1c & 3u) << 6) | ((uint32_t)b << 3) | (c & 7u);
                s2ctx[k] = (mflag << 5) | ((uint32_t)b << 2) | (c & 3u);
            }
            for (uint32_t k = 0; k < N_LANES; k++) {
                uint32_t pf = neon_mix_and_sse(cm, x[k], mctx[k], s1ctx[k], s2ctx[k], &pmix[k], &s1b[k], &s2b[k]);
                uint32_t bit = (ch[k] >> b) & 1u;
                bits[k] = bit;
                recs[rpos].p1 = (uint16_t)pf; recs[rpos].bit = (uint8_t)bit; rpos++;
            }
            for (uint32_t k = 0; k < N_LANES; k++) {
                uint32_t bit = bits[k], c = c0[k], cb = cn[k] - 1u;
                neon_update_weights(cm, x[k], sids[k], mctx[k], s1ctx[k], s2ctx[k], s1b[k], s2b[k], pmix[k], bit);
                cm->t_o0[c]         = g_nex[cm->t_o0[c]][bit];
                cm->t_o1[idx_o1[k]] = g_nex[cm->t_o1[idx_o1[k]]][bit];
                L[k].b2->st[cb]     = g_nex[L[k].b2->st[cb]][bit];
                L[k].b3->st[cb]     = g_nex[L[k].b3->st[cb]][bit];
                L[k].b4->st[cb]     = g_nex[L[k].b4->st[cb]][bit];
                L[k].bw->st[cb]     = g_nex[L[k].bw->st[cb]][bit];
                L[k].bs->st[cb]     = g_nex[L[k].bs->st[cb]][bit];
                if (L[k].m_ok && bit != ((L[k].m_byte >> b) & 1u)) L[k].m_ok = false;
                c0[k] = (c << 1) | bit; cn[k] = (cn[k] << 1) | bit;
            }
        }
        for (uint32_t k = 0; k < N_LANES; k++) lane_end_byte(&L[k], k, j, ch[k], cm);
    }

    size_t wcap = len + 65536u;
    uint16_t *wbuf = (uint16_t *)malloc(wcap * 2), *end = wbuf + wcap, *ptr = end;
    uint32_t st[N_LANES];
    for (uint32_t k = 0; k < N_LANES; k++) st[k] = CM_RANS_L;

    for (ptrdiff_t i = (ptrdiff_t)rpos - 1; i >= 0; i--) {
        uint32_t k = (uint32_t)(i & 7);
        uint32_t p1 = recs[i].p1, bit = recs[i].bit;
        uint32_t freq = bit ? p1 : (CM_PSCALE - p1), start = bit ? 0u : p1;
        uint32_t s = st[k];
        uint64_t x_max = ((uint64_t)(CM_RANS_L >> CM_PBITS) << 16) * (uint64_t)freq;
        if ((uint64_t)s >= x_max) { *(--ptr) = (uint16_t)(s & 0xFFFFu); s >>= 16; }
        uint32_t q = s / freq;
        st[k] = (q << CM_PBITS) + (s - q * freq) + start;
    }
    for (int k = (int)N_LANES - 1; k >= 0; k--) {
        *(--ptr) = (uint16_t)(st[k] & 0xFFFFu);
        *(--ptr) = (uint16_t)(st[k] >> 16);
    }
    size_t nbytes = (size_t)(end - ptr) * 2u;
    wr64(dst + p, nbytes); p += 8;
    memcpy(dst + p, ptr, nbytes); p += nbytes;

    free(wbuf); free(recs); cm_destroy(cm);
    return p;
}

static size_t paca_cm_decode(const uint8_t *src, uint8_t *out) {
    size_t p = 0;
    size_t len = (size_t)rd64(src + p); p += 8;
    size_t slen = len / N_LANES, tail = len - slen * N_LANES;
    memcpy(out + slen * N_LANES, src + p, tail); p += tail;
    if (slen == 0) return len;

    size_t nbytes = (size_t)rd64(src + p); p += 8; (void)nbytes;
    const uint16_t *ptr = (const uint16_t *)(src + p);
    uint32_t st[N_LANES];
    for (uint32_t k = 0; k < N_LANES; k++) {
        st[k] = ((uint32_t)ptr[0] << 16) | ptr[1]; ptr += 2;
    }

    cm_state_t *cm = cm_create();
    lane_ctx_t L[N_LANES]; memset(L, 0, sizeof(L));
    const uint8_t *stripes[N_LANES];
    for (uint32_t k = 0; k < N_LANES; k++) stripes[k] = out + k * slen;

    int16_t  x[N_LANES][8] __attribute__((aligned(64)));
    uint8_t  sids[N_LANES][8];
    uint32_t idx_o1[N_LANES], mctx[N_LANES], s1ctx[N_LANES], s2ctx[N_LANES];
    uint32_t pmix[N_LANES], s1b[N_LANES], s2b[N_LANES], bits[N_LANES];

    for (size_t j = 0; j < slen; j++) {
        uint32_t c0[N_LANES], cn[N_LANES];
        for (uint32_t k = 0; k < N_LANES; k++) {
            lane_prep_hashes(&L[k], stripes, j, cm);
            c0[k] = 1u; cn[k] = 1u;
        }
        for (uint32_t k = 0; k < N_LANES; k++) lane_resolve_hi(&L[k], cm);

        for (int b = 7; b >= 0; b--) {
            if (b == 3) {
                for (uint32_t k = 0; k < N_LANES; k++) { lane_prep_lo(&L[k], c0[k] & 15u, cm); cn[k] = 1u; }
                for (uint32_t k = 0; k < N_LANES; k++) lane_resolve_hi(&L[k], cm);
            }
            for (uint32_t k = 0; k < N_LANES; k++) {
                uint32_t c = c0[k], cb = cn[k] - 1u, p1 = L[k].ctx4 & 0xFFu;
                idx_o1[k] = (p1 << 8) | c;

                sids[k][0] = cm->t_o0[c];
                sids[k][1] = cm->t_o1[idx_o1[k]];
                sids[k][2] = L[k].b2->st[cb];
                sids[k][3] = L[k].b3->st[cb];
                sids[k][4] = L[k].b4->st[cb];
                sids[k][5] = 0;
                sids[k][6] = L[k].bw->st[cb];
                sids[k][7] = L[k].bs->st[cb];

                x[k][0] = g_stretch_lut[cm->sm[0][sids[k][0]] >> 14];
                x[k][1] = g_stretch_lut[cm->sm[1][sids[k][1]] >> 14];
                x[k][2] = g_stretch_lut[cm->sm[2][sids[k][2]] >> 14];
                x[k][3] = g_stretch_lut[cm->sm[3][sids[k][3]] >> 14];
                x[k][4] = g_stretch_lut[cm->sm[4][sids[k][4]] >> 14];
                x[k][5] = (L[k].m_ok && L[k].m_len > 0) ? g_match_logit[L[k].m_len][(L[k].m_byte >> b) & 1u] : 0;
                x[k][6] = g_stretch_lut[cm->sm[6][sids[k][6]] >> 14];
                x[k][7] = g_stretch_lut[cm->sm[7][sids[k][7]] >> 14];

                uint32_t p1c = (p1 == ' ') ? 0u : (p1 >= 'a' && p1 <= 'z') ? 1u : (p1 >= 'A' && p1 <= 'Z') ? 2u :
                               (p1 == '<' || p1 == '>' || p1 == '[' || p1 == ']') ? 3u :
                               (p1 >= '0' && p1 <= '9') ? 4u : (p1 == '\n' || p1 == '\t') ? 5u : (p1 >= 128) ? 6u : 7u;
                uint32_t mflag = (L[k].m_ok && L[k].m_len >= 4u) ? 1u : 0u;
                mctx[k]  = (mflag << 8) | (p1c << 5) | ((uint32_t)b << 2) | (c & 3u);
                s1ctx[k] = ((p1c & 3u) << 6) | ((uint32_t)b << 3) | (c & 7u);
                s2ctx[k] = (mflag << 5) | ((uint32_t)b << 2) | (c & 3u);
            }
            for (uint32_t k = 0; k < N_LANES; k++) {
                uint32_t pf = neon_mix_and_sse(cm, x[k], mctx[k], s1ctx[k], s2ctx[k], &pmix[k], &s1b[k], &s2b[k]);
                bits[k] = cm_rans_dec_bit(&st[k], &ptr, pf);
            }
            for (uint32_t k = 0; k < N_LANES; k++) {
                uint32_t bit = bits[k], c = c0[k], cb = cn[k] - 1u;
                neon_update_weights(cm, x[k], sids[k], mctx[k], s1ctx[k], s2ctx[k], s1b[k], s2b[k], pmix[k], bit);
                cm->t_o0[c]         = g_nex[cm->t_o0[c]][bit];
                cm->t_o1[idx_o1[k]] = g_nex[cm->t_o1[idx_o1[k]]][bit];
                L[k].b2->st[cb]     = g_nex[L[k].b2->st[cb]][bit];
                L[k].b3->st[cb]     = g_nex[L[k].b3->st[cb]][bit];
                L[k].b4->st[cb]     = g_nex[L[k].b4->st[cb]][bit];
                L[k].bw->st[cb]     = g_nex[L[k].bw->st[cb]][bit];
                L[k].bs->st[cb]     = g_nex[L[k].bs->st[cb]][bit];
                if (L[k].m_ok && bit != ((L[k].m_byte >> b) & 1u)) L[k].m_ok = false;
                c0[k] = (c << 1) | bit; cn[k] = (cn[k] << 1) | bit;
            }
        }
        for (uint32_t k = 0; k < N_LANES; k++) {
            uint8_t ch = (uint8_t)(c0[k] & 0xFFu);
            out[k * slen + j] = ch;
            lane_end_byte(&L[k], k, j, ch, cm);
        }
    }

    cm_destroy(cm);
    return len;
}

static void bench_one(const char *name, const char *path, size_t max_len) {
    size_t len = 0;
    uint8_t *in = read_all(path, &len, max_len);
    if (!in) { printf("SKIP %s\n", path); return; }
    uint8_t *comp = (uint8_t *)malloc(len + len / 4 + 262144);
    uint8_t *out  = (uint8_t *)malloc(len + 64);

    double t0 = now_sec();
    size_t csz = paca_cm_encode(in, len, comp);
    double te = now_sec() - t0;

    double td0 = now_sec();
    size_t dlen = paca_cm_decode(comp, out);
    double td = now_sec() - td0;

    bool ok = (dlen == len && memcmp(in, out, len) == 0);
    double bpb = (double)csz * 8.0 / (double)len;
    printf("%-16s | raw=%8zu | comp=%8zu | bpb=%.4f | enc=%5.2f MB/s | dec=%5.2f MB/s | %s\n",
           name, len, csz, bpb, (double)len / (te * 1e6), (double)len / (td * 1e6),
           ok ? "PASS (memcmp==0)" : "FAIL!!!");
    fflush(stdout);
    free(in); free(comp); free(out);
}

int main(int argc, char **argv) {
    init_cm_tables();
    if (argc > 1) {
        for (int i = 1; i < argc; i++) bench_one(argv[i], argv[i], 0);
        return 0;
    }
    const char *names[] = {"hold/prose", "hold/code", "hold/web", "hold/json", "hold/csv", "hold/macho", "enwik8-10M"};
    const char *paths[] = {
        "/Users/saksham/Research/paca/corpora/holdout/prose.txt",
        "/Users/saksham/Research/paca/corpora/holdout/source.code",
        "/Users/saksham/Research/paca/corpora/holdout/web.html",
        "/Users/saksham/Research/paca/corpora/holdout/structured.json",
        "/Users/saksham/Research/paca/corpora/holdout/tabular.csv",
        "/Users/saksham/Research/paca/corpora/holdout/binary.macho",
        "/Users/saksham/Research/paca/corpora/standard/enwik8"
    };
    size_t lims[] = {0, 0, 0, 0, 0, 0, 10000000};
    for (int i = 0; i < 7; i++) bench_one(names[i], paths[i], lims[i]);
    return 0;
}
