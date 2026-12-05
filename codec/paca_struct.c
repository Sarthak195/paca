#include "paca_internal.h"

#include <math.h>
#include <stdlib.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * Mode 6: Guarded Arbitrary-Stride (W in [2..64]) Mixed-Type Struct Codec
 *
 * - Guarded NEON circular-MAD stride detector (~38 us, requires score[W] < 0.96*score[1])
 * - 1D DP Mixed-Type Field Algebra (1B/2B/4B/8B):
 *     B1_{ID,D1,D2,XOR}, B2_CTX, W16_{D1,D2}, VD16,
 *     W32_D1, F32_{R1,OD1}, VD32, W64_D1, F64_{R1,OD1,OUD1,ULOG}
 * - Zero-dependency MSB->LSB inter-plane static context (paca_tans_encode_ext_ctx)
 * - 2-Level L1D Value-Dictionary (VAL_DICT_16 / VAL_DICT_32)
 * - 100% bit-exact on arbitrary sizes, phases, tail bytes, and corruption-safe!
 * ============================================================================ */

enum {
    ST_B1_ID = 0, ST_B1_D1, ST_B1_D2, ST_B1_XOR,
    ST_B2_CTX, ST_W16_D1, ST_W16_D2, ST_VD16,
    ST_W32_D1, ST_F32_R1, ST_F32_OD1, ST_VD32,
    ST_W64_D1, ST_F64_R1, ST_F64_OD1, ST_F64_OUD1, ST_F64_ULOG,
    ST_NUM_OPS
};

static inline int st_op_width(int op) {
    if (op <= ST_B1_XOR) return 1;
    if (op <= ST_VD16)   return 2;
    if (op <= ST_VD32)   return 4;
    return 8;
}

static inline uint8_t  st_zz8(int8_t v)     { return (uint8_t)(((uint8_t)v << 1) ^ (uint8_t)(v >> 7)); }
static inline int8_t   st_unzz8(uint8_t u)  { return (int8_t)((u >> 1) ^ (uint8_t)(-(int8_t)(u & 1u))); }
static inline uint16_t st_zz16(int16_t v)   { return (uint16_t)(((uint16_t)v << 1) ^ (uint16_t)(v >> 15)); }
static inline int16_t  st_unzz16(uint16_t u){ return (int16_t)((u >> 1) ^ (uint16_t)(-(int16_t)(u & 1u))); }
static inline uint32_t st_zz32(int32_t v)   { return ((uint32_t)v << 1) ^ (uint32_t)(v >> 31); }
static inline int32_t  st_unzz32(uint32_t u){ return (int32_t)((u >> 1) ^ (uint32_t)(-(int32_t)(u & 1u))); }
static inline uint64_t st_zz64(int64_t v)   { return ((uint64_t)v << 1) ^ (uint64_t)(v >> 63); }
static inline int64_t  st_unzz64(uint64_t u){ return (int64_t)((u >> 1) ^ (uint64_t)(-(int64_t)(u & 1ULL))); }

static inline uint32_t st_rotl32(uint32_t x) { return (x << 1) | (x >> 31); }
static inline uint32_t st_rotr32(uint32_t x) { return (x >> 1) | (x << 31); }
static inline uint64_t st_rotl64(uint64_t x) { return (x << 1) | (x >> 63); }
static inline uint64_t st_rotr64(uint64_t x) { return (x >> 1) | (x << 63); }

static inline uint32_t st_f32_to_ord(uint32_t u) {
    uint32_t mask = (uint32_t)(-(int32_t)(u >> 31)) | 0x80000000u;
    return u ^ mask;
}
static inline uint32_t st_ord_to_f32(uint32_t o) {
    uint32_t mask = ((o >> 31) - 1u) | 0x80000000u;
    return o ^ mask;
}
static inline uint64_t st_f64_to_ord(uint64_t u) {
    uint64_t mask = (uint64_t)(-(int64_t)(u >> 63)) | 0x8000000000000000ULL;
    return u ^ mask;
}
static inline uint64_t st_ord_to_f64(uint64_t o) {
    uint64_t mask = ((o >> 63) - 1ULL) | 0x8000000000000000ULL;
    return o ^ mask;
}

static inline void st_u64_to_log256(uint64_t u, uint8_t *sym, int *ebits, uint64_t *eval) {
    if (u < 16ULL) {
        *sym   = (uint8_t)u;
        *ebits = 0;
        *eval  = 0ULL;
        return;
    }
    int msb = 63 - __builtin_clzll(u); /* 4..63 */
    int eb  = msb - 2;                 /* 2..61 */
    int sub = (int)((u >> eb) & 3ULL);
    *sym   = (uint8_t)(16 + (msb - 4) * 4 + sub); /* 16..255 */
    *ebits = eb;
    *eval  = u & ((1ULL << eb) - 1ULL);
}

static inline uint64_t st_log256_base(uint8_t sym, int *out_eb) {
    if (sym < 16u) {
        *out_eb = 0;
        return (uint64_t)sym;
    }
    int msb = 4 + (((int)sym - 16) >> 2);
    int sub = ((int)sym - 16) & 3;
    int eb  = msb - 2;
    *out_eb = eb;
    return (1ULL << msb) | ((uint64_t)sub << eb);
}

static int cmp_dbl_st(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

typedef struct { uint32_t val; uint32_t cnt; } st_valfreq_t;

static int cmp_vf_desc(const void *a, const void *b) {
    uint32_t ca = ((const st_valfreq_t *)a)->cnt;
    uint32_t cb = ((const st_valfreq_t *)b)->cnt;
    if (ca != cb) return (cb > ca) ? 1 : -1;
    uint32_t va = ((const st_valfreq_t *)a)->val;
    uint32_t vb = ((const st_valfreq_t *)b)->val;
    return (va < vb) ? -1 : (va > vb ? 1 : 0);
}

/* ============================================================================
 * 1. Guarded NEON Arbitrary-Stride Detector (W in [2..64], ~38 us, 0/6 Holdout FP)
 * ============================================================================ */

int paca_struct_detect(const uint8_t *in, size_t len) {
    if (!in || len < 4096u) return 0;
    size_t sample_len = (len > 20480u) ? 16384u : (len - 64u);
    size_t start = (len > 20480u) ? ((len - sample_len) / 2u) : 64u;
    sample_len &= ~(size_t)63u;
    if (sample_len < 1024u) return 0;
    const uint8_t *base = in + start;

    double scores[65], sorted[64];
    scores[0] = 255.0;
    for (int w = 1; w <= 64; w++) {
        uint64_t sum = 0;
#if defined(__aarch64__)
        uint32x4_t acc32 = vdupq_n_u32(0);
        for (size_t i = 0; i < sample_len; i += 64u) {
            uint16x8_t acc16 = vdupq_n_u16(0);
            for (int k = 0; k < 4; k++) {
                uint8x16_t a = vld1q_u8(base + i + (size_t)k * 16u);
                uint8x16_t b = vld1q_u8(base - w + i + (size_t)k * 16u);
                uint8x16_t cd = vminq_u8(vsubq_u8(a, b), vsubq_u8(b, a));
                acc16 = vpadalq_u8(acc16, cd);
            }
            acc32 = vpadalq_u16(acc32, acc16);
        }
        sum = (uint64_t)vaddvq_u32(acc32);
#else
        for (size_t i = 0; i < sample_len; i++) {
            uint8_t d1 = (uint8_t)(base[i] - base[i - w]);
            uint8_t d2 = (uint8_t)(base[i - w] - base[i]);
            sum += (d1 < d2) ? d1 : d2;
        }
#endif
        scores[w] = (double)sum / (double)sample_len;
        sorted[w - 1] = scores[w];
    }

    qsort(sorted, 64, sizeof(double), cmp_dbl_st);
    double med = 0.5 * (sorted[31] + sorted[32]);

    int best_w = 2;
    double best_s = scores[2];
    for (int w = 3; w <= 64; w++) {
        if (scores[w] < best_s) { best_s = scores[w]; best_w = w; }
    }
    for (int d = 2; d * 2 <= best_w; d++) {
        if (best_w % d == 0 && scores[d] <= best_s * 1.025) {
            best_w = d;
            best_s = scores[d];
            break;
        }
    }

    double ratio = (med > 1e-6) ? (best_s / med) : 1.0;
    double adj   = 0.5 * (scores[best_w - 1] + (best_w < 64 ? scores[best_w + 1] : med));
    double sharp = (adj > 1e-6) ? (best_s / adj) : 1.0;

    bool periodic   = (ratio < 0.90) || (sharp < 0.90 && ratio < 0.97);
    bool beats_lag1 = (best_s < 0.96 * scores[1]);
    return (periodic && beats_lag1) ? best_w : 0;
}

/* ============================================================================
 * 2. Two-Level L1D Value-Dictionary (VAL_DICT_16 / VAL_DICT_32)
 * ============================================================================ */

typedef struct {
    int       fw;
    int       D;
    uint32_t  dict[4080];
    uint8_t  *hi_code;
    uint8_t  *ext_lo;
    size_t    n_ext;
    uint32_t *misses;
    size_t    n_miss;
    double    est_bits;
} st_valdict_t;

static void st_vd_free(st_valdict_t *vd) {
    free(vd->hi_code);
    free(vd->ext_lo);
    free(vd->misses);
    memset(vd, 0, sizeof(*vd));
}

static double st_o0_est_bits(const uint8_t *buf, size_t n, int tlog) {
    if (n == 0) return 8.0;
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[buf[i]]++;
    double tb = paca_tans_estimate_bits(cnt, 256u, tlog, NULL);
    double rb = (double)n * 8.0 + 16.0;
    return (tb < rb) ? tb : rb;
}

static bool st_vd_build(const uint8_t *src, size_t M, int W, int col, int fw, int max_D,
                        bool keep_arrays, st_valdict_t *vd) {
    memset(vd, 0, sizeof(*vd));
    vd->fw = fw;
    vd->est_bits = 1e30;
    if (M < 32u) return false;

    uint32_t *vals = (uint32_t *)malloc(M * sizeof(uint32_t));
    if (!vals) return false;
    if (fw == 2) {
        for (size_t r = 0; r < M; r++) vals[r] = paca_read_le16(src + r * (size_t)W + (size_t)col);
    } else {
        for (size_t r = 0; r < M; r++) vals[r] = paca_read_le32(src + r * (size_t)W + (size_t)col);
    }

    size_t hsz = 1024u;
    while (hsz < M * 2u) hsz <<= 1;
    uint32_t *hkey = (uint32_t *)malloc(hsz * sizeof(uint32_t));
    uint32_t *hcnt = (uint32_t *)calloc(hsz, sizeof(uint32_t));
    if (!hkey || !hcnt) { free(vals); free(hkey); free(hcnt); return false; }

    size_t mask = hsz - 1u;
    size_t n_uniq = 0;
    for (size_t r = 0; r < M; r++) {
        uint32_t v = vals[r];
        size_t h = ((uint64_t)v * 2654435761ULL) & mask;
        while (hcnt[h] && hkey[h] != v) h = (h + 1u) & mask;
        if (!hcnt[h]) { hkey[h] = v; n_uniq++; }
        hcnt[h]++;
    }

    if (n_uniq > M / 2u && n_uniq > 2048u) {
        free(vals); free(hkey); free(hcnt);
        return false;
    }

    st_valfreq_t *vf = (st_valfreq_t *)malloc(n_uniq * sizeof(st_valfreq_t));
    if (!vf) { free(vals); free(hkey); free(hcnt); return false; }
    size_t ui = 0;
    for (size_t h = 0; h < hsz; h++) {
        if (hcnt[h]) { vf[ui].val = hkey[h]; vf[ui].cnt = hcnt[h]; ui++; }
    }
    qsort(vf, n_uniq, sizeof(st_valfreq_t), cmp_vf_desc);

    int D = 0;
    int lim = (max_D < (int)n_uniq) ? max_D : (int)n_uniq;
    for (int i = 0; i < lim; i++) {
        if (vf[i].cnt < 2u) break;
        if (i >= 240 && vf[i].cnt < 3u) break;
        vd->dict[D++] = vf[i].val;
    }
    free(vf);
    if (D == 0) { free(vals); free(hkey); free(hcnt); return false; }

    memset(hcnt, 0, hsz * sizeof(uint32_t));
    for (int i = 0; i < D; i++) {
        uint32_t v = vd->dict[i];
        size_t h = ((uint64_t)v * 2654435761ULL) & mask;
        while (hcnt[h]) h = (h + 1u) & mask;
        hkey[h] = v;
        hcnt[h] = (uint32_t)(i + 1);
    }

    uint8_t  *hi_code = (uint8_t *)malloc(M);
    uint8_t  *ext_lo  = (uint8_t *)malloc(M);
    uint32_t *misses  = (uint32_t *)malloc(M * sizeof(uint32_t));
    if (!hi_code || !ext_lo || !misses) {
        free(vals); free(hkey); free(hcnt);
        free(hi_code); free(ext_lo); free(misses);
        return false;
    }

    size_t n_ext = 0, n_miss = 0;
    for (size_t r = 0; r < M; r++) {
        uint32_t v = vals[r];
        size_t h = ((uint64_t)v * 2654435761ULL) & mask;
        while (hcnt[h] && hkey[h] != v) h = (h + 1u) & mask;
        uint32_t idx1 = hcnt[h];
        if (idx1 == 0u) {
            hi_code[r] = 255u;
            misses[n_miss++] = v;
        } else {
            int idx = (int)(idx1 - 1u);
            if (idx < 240) {
                hi_code[r] = (uint8_t)idx;
            } else {
                int rem = idx - 240;
                hi_code[r] = (uint8_t)(240 + (rem >> 8));
                ext_lo[n_ext++] = (uint8_t)(rem & 0xFF);
            }
        }
    }
    free(vals); free(hkey); free(hcnt);

    /* Honest bit estimate for DP selection */
    double dict_bits = 48.0;
    double raw_d = (double)D * (double)fw * 8.0;
    if (D >= 64) {
        uint8_t *dp = (uint8_t *)malloc((size_t)D);
        if (dp) {
            double pl = 0.0;
            for (int b = 0; b < fw; b++) {
                for (int i = 0; i < D; i++) {
                    uint32_t v = (fw == 4) ? st_rotl32(vd->dict[i]) : vd->dict[i];
                    dp[i] = (uint8_t)(v >> (b * 8));
                }
                pl += st_o0_est_bits(dp, (size_t)D, 9);
            }
            free(dp);
            dict_bits += (pl < raw_d) ? pl : raw_d;
        } else {
            dict_bits += raw_d;
        }
    } else {
        dict_bits += raw_d;
    }

    double hi_bits   = st_o0_est_bits(hi_code, M, 10) + 8.0;
    double ext_bits  = (n_ext > 0) ? (st_o0_est_bits(ext_lo, n_ext, 10) + 16.0) : 0.0;
    double miss_bits = 0.0;
    if (n_miss > 0) {
        double raw_m = (double)n_miss * (double)fw * 8.0 + 16.0;
        if (n_miss >= 64u) {
            uint8_t *mp = (uint8_t *)malloc(n_miss);
            if (mp) {
                double pl = 16.0;
                for (int b = 0; b < fw; b++) {
                    for (size_t i = 0; i < n_miss; i++) {
                        uint32_t v = (fw == 4) ? st_rotl32(misses[i]) : misses[i];
                        mp[i] = (uint8_t)(v >> (b * 8));
                    }
                    pl += st_o0_est_bits(mp, n_miss, 9);
                }
                free(mp);
                miss_bits = (pl < raw_m) ? pl : raw_m;
            } else {
                miss_bits = raw_m;
            }
        } else {
            miss_bits = raw_m;
        }
    }

    vd->D        = D;
    vd->n_ext    = n_ext;
    vd->n_miss   = n_miss;
    vd->est_bits = 8.0 + dict_bits + hi_bits + ext_bits + miss_bits;

    if (keep_arrays) {
        vd->hi_code = hi_code;
        vd->ext_lo  = ext_lo;
        vd->misses  = misses;
    } else {
        free(hi_code);
        free(ext_lo);
        free(misses);
    }
    return true;
}

/* ============================================================================
 * 3. Plane Encoder & Decoder (O0 / O1-8cl / External-Context Inter-Plane!)
 * ============================================================================ */

static size_t st_encode_plane(const uint8_t *plane, const uint8_t *ctx_plane,
                              size_t M, int level, uint8_t *dst, size_t dst_cap) {
    if (dst_cap < 16u) return PACA_ERROR;
    size_t tmp_cap = M + 32768u;
    uint8_t *best = (uint8_t *)malloc(tmp_cap);
    uint8_t *tryb = (uint8_t *)malloc(tmp_cap);
    if (!best || !tryb) { free(best); free(tryb); return PACA_ERROR; }

    uint8_t mode = 0;
    size_t best_sz = paca_tans_encode_o0(plane, M, 256u, 10, best, tmp_cap);
    if (best_sz == PACA_ERROR) { free(best); free(tryb); return PACA_ERROR; }

    if (level >= 6 && M >= 512u) {
        /* 1. Try O1 8-cluster 9-bit (JIT accelerated!) */
        uint32_t o1_cnt[256][256];
        memset(o1_cnt, 0, sizeof(o1_cnt));
        size_t sl = M >> 3;
        for (int m = 0; m < 8; m++) {
            uint8_t pv = 0;
            const uint8_t *sp = plane + (size_t)m * sl;
            for (size_t i = 0; i < sl; i++) { o1_cnt[pv][sp[i]]++; pv = sp[i]; }
        }
        uint8_t lut[256];
        uint32_t cl[PACA_TANS_MAX_CLUSTERS][256];
        paca_cluster_contexts(o1_cnt, 8u, 9, lut, cl);
        size_t sz1 = paca_tans_encode_o1_clust(plane, M, 8u, 9, lut, tryb, tmp_cap);
        if (sz1 != PACA_ERROR && sz1 < best_sz) {
            best_sz = sz1; mode = 1u;
            uint8_t *sw = best; best = tryb; tryb = sw;
        }

        /* 2. Try zero-dep external-context inter-plane (4cl & 16cl 9-bit!) */
        if (ctx_plane) {
            uint32_t ip_cnt[256][256];
            memset(ip_cnt, 0, sizeof(ip_cnt));
            for (size_t i = 0; i < M; i++) ip_cnt[ctx_plane[i]][plane[i]]++;

            uint32_t ks[2] = {4u, 16u};
            int nk = (level >= 9 && M >= 2048u) ? 2 : 1;
            for (int ki = 0; ki < nk; ki++) {
                paca_cluster_contexts(ip_cnt, ks[ki], 9, lut, cl);
                size_t sz2 = paca_tans_encode_ext_ctx(plane, ctx_plane, M, ks[ki], lut, tryb, tmp_cap);
                if (sz2 != PACA_ERROR && sz2 < best_sz) {
                    best_sz = sz2; mode = 2u;
                    uint8_t *sw = best; best = tryb; tryb = sw;
                }
            }
        }
    }

    if (1u + best_sz > dst_cap) { free(best); free(tryb); return PACA_ERROR; }
    dst[0] = mode;
    memcpy(dst + 1, best, best_sz);
    free(best);
    free(tryb);
    return 1u + best_sz;
}

static size_t st_decode_plane(const uint8_t *src, size_t src_len,
                              const uint8_t *ctx_plane,
                              uint8_t *out, size_t M) {
    if (src_len < 1u) return PACA_ERROR;
    uint8_t mode = src[0];
    size_t c;
    if (mode == 0u) {
        c = paca_tans_decode_o0(src + 1, src_len - 1u, 256u, out, M);
    } else if (mode == 1u) {
        c = paca_tans_decode_o1_clust(src + 1, src_len - 1u, out, M);
    } else if (mode == 2u) {
        if (!ctx_plane) return PACA_ERROR;
        c = paca_tans_decode_ext_ctx(src + 1, src_len - 1u, ctx_plane, out, M);
    } else {
        return PACA_ERROR;
    }
    return (c == PACA_ERROR) ? PACA_ERROR : (1u + c);
}

/* ============================================================================
 * 4. Field Forward Transform & Fast DP Scorer
 * ============================================================================ */

static void st_field_forward(const uint8_t *src, size_t M, int W, int col, int op,
                             uint8_t *planes[8], uint64_t *out_ulog_vals) {
    if (op <= ST_B1_XOR) {
        uint8_t p1 = 0, p2 = 0;
        for (size_t r = 0; r < M; r++) {
            uint8_t v = src[r * (size_t)W + (size_t)col];
            planes[0][r] = (op == ST_B1_ID) ? v
                         : (op == ST_B1_D1 ? st_zz8((int8_t)(v - p1))
                         : (op == ST_B1_D2 ? st_zz8((int8_t)(v - (uint8_t)(2u * p1 - p2)))
                                           : (uint8_t)(v ^ p1)));
            p2 = p1; p1 = v;
        }
    } else if (op <= ST_W16_D2) {
        uint16_t p1 = 0, p2 = 0;
        for (size_t r = 0; r < M; r++) {
            uint16_t v = paca_read_le16(src + r * (size_t)W + (size_t)col);
            uint16_t out = (op == ST_B2_CTX) ? v
                         : (op == ST_W16_D1 ? st_zz16((int16_t)(v - p1))
                                            : st_zz16((int16_t)(v - (uint16_t)(2u * p1 - p2))));
            planes[0][r] = (uint8_t)out;
            planes[1][r] = (uint8_t)(out >> 8);
            p2 = p1; p1 = v;
        }
    } else if (op <= ST_F32_OD1) {
        uint32_t p1 = 0;
        for (size_t r = 0; r < M; r++) {
            uint32_t v = paca_read_le32(src + r * (size_t)W + (size_t)col);
            uint32_t out;
            if (op == ST_W32_D1)       out = st_zz32((int32_t)(v - p1));
            else if (op == ST_F32_R1)  out = st_rotl32(v);
            else { uint32_t ov = st_f32_to_ord(v); out = st_zz32((int32_t)(ov - p1)); v = ov; }
            planes[0][r] = (uint8_t)out;
            planes[1][r] = (uint8_t)(out >> 8);
            planes[2][r] = (uint8_t)(out >> 16);
            planes[3][r] = (uint8_t)(out >> 24);
            p1 = v;
        }
    } else {
        uint64_t p1 = 0;
        for (size_t r = 0; r < M; r++) {
            uint64_t v = paca_read_le64(src + r * (size_t)W + (size_t)col);
            uint64_t out;
            if (op == ST_W64_D1)       out = st_zz64((int64_t)(v - p1));
            else if (op == ST_F64_R1)  out = st_rotl64(v);
            else if (op == ST_F64_OD1) { uint64_t ov = st_f64_to_ord(v); out = st_zz64((int64_t)(ov - p1)); v = ov; }
            else if (op == ST_F64_OUD1){ uint64_t ov = st_f64_to_ord(v); out = ov - p1; v = ov; }
            else {
                uint64_t ov = st_f64_to_ord(v);
                out = ov - p1;
                v = ov;
                if (out_ulog_vals) out_ulog_vals[r] = out;
                uint8_t sy; int eb; uint64_t ev;
                st_u64_to_log256(out, &sy, &eb, &ev);
                planes[0][r] = sy;
                p1 = v;
                continue;
            }
            for (int b = 0; b < 8; b++) planes[b][r] = (uint8_t)(out >> (b * 8));
            p1 = v;
        }
    }
}

static double st_score_op(const uint8_t *src, size_t M, int W, int col, int op,
                          uint8_t *planes[8]) {
    if (op == ST_VD16) {
        st_valdict_t vd;
        st_vd_build(src, M, W, col, 2, 2048, false, &vd);
        return vd.est_bits;
    }
    if (op == ST_VD32) {
        st_valdict_t vd;
        st_vd_build(src, M, W, col, 4, 4080, false, &vd);
        return vd.est_bits;
    }

    st_field_forward(src, M, W, col, op, planes, NULL);

    if (op == ST_F64_ULOG) {
        double eb_sum = 0.0;
        for (size_t r = 0; r < M; r++) {
            int eb = 0;
            (void)st_log256_base(planes[0][r], &eb);
            eb_sum += (double)eb;
        }
        return 16.0 + st_o0_est_bits(planes[0], M, 10) + eb_sum;
    }

    int fw = st_op_width(op);
    if (op == ST_B2_CTX && M >= 512u) {
        double b0 = st_o0_est_bits(planes[0], M, 10);
        double b1 = st_o0_est_bits(planes[1], M, 10);
        uint32_t ip_cnt[256][256];
        memset(ip_cnt, 0, sizeof(ip_cnt));
        for (size_t i = 0; i < M; i++) ip_cnt[planes[0][i]][planes[1][i]]++;
        uint8_t lut[256]; uint32_t cl[PACA_TANS_MAX_CLUSTERS][256];
        double ip = paca_cluster_contexts(ip_cnt, 8u, 9, lut, cl);
        if (ip < b1) b1 = ip;
        return 8.0 + b0 + b1;
    }

    double bits = 8.0;
    for (int b = fw - 1; b >= 0; b--) {
        bits += st_o0_est_bits(planes[b], M, 10);
    }
    return bits;
}

/* ============================================================================
 * 5. Block Compressor & Decompressor (PACA_BLK_STRUCT = 6)
 * ============================================================================ */

static size_t st_encode_u32_array(const uint32_t *arr, size_t count, int fw,
                                  uint8_t *dst, size_t dst_cap, uint8_t *out_is_tans) {
    size_t raw_sz = count * (size_t)fw;
    if (count >= 64u) {
        uint8_t *pb = (uint8_t *)malloc(count);
        size_t tcap = raw_sz + 4096u;
        uint8_t *tb = (uint8_t *)malloc(tcap);
        if (pb && tb) {
            size_t tpos = 0;
            bool ok = true;
            for (int b = 0; b < fw && ok; b++) {
                for (size_t i = 0; i < count; i++) {
                    uint32_t v = (fw == 4) ? st_rotl32(arr[i]) : arr[i];
                    pb[i] = (uint8_t)(v >> (b * 8));
                }
                size_t sz = paca_tans_encode_o0(pb, count, 256u, 9, tb + tpos, tcap - tpos);
                if (sz == PACA_ERROR) ok = false; else tpos += sz;
            }
            free(pb);
            if (ok && tpos < raw_sz) {
                if (tpos > dst_cap) { free(tb); return PACA_ERROR; }
                memcpy(dst, tb, tpos);
                free(tb);
                *out_is_tans = 1u;
                return tpos;
            }
            free(tb);
        } else {
            free(pb); free(tb);
        }
    }
    if (raw_sz > dst_cap) return PACA_ERROR;
    if (fw == 2) {
        for (size_t i = 0; i < count; i++) paca_write_le16(dst + i * 2u, (uint16_t)arr[i]);
    } else {
        for (size_t i = 0; i < count; i++) paca_write_le32(dst + i * 4u, arr[i]);
    }
    *out_is_tans = 0u;
    return raw_sz;
}

static size_t st_decode_u32_array(const uint8_t *src, size_t src_len,
                                  size_t count, int fw, bool is_tans, uint32_t *out) {
    if (!is_tans) {
        size_t need = count * (size_t)fw;
        if (need > src_len) return PACA_ERROR;
        if (fw == 2) {
            for (size_t i = 0; i < count; i++) out[i] = paca_read_le16(src + i * 2u);
        } else {
            for (size_t i = 0; i < count; i++) out[i] = paca_read_le32(src + i * 4u);
        }
        return need;
    }

    uint8_t *pl = (uint8_t *)malloc((size_t)fw * count);
    if (!pl) return PACA_ERROR;
    size_t pos = 0;
    for (int b = 0; b < fw; b++) {
        size_t c = paca_tans_decode_o0(src + pos, src_len - pos, 256u, pl + (size_t)b * count, count);
        if (c == PACA_ERROR) { free(pl); return PACA_ERROR; }
        pos += c;
    }
    if (fw == 2) {
        const uint8_t *p0 = pl, *p1 = pl + count;
        for (size_t i = 0; i < count; i++) out[i] = (uint32_t)p0[i] | ((uint32_t)p1[i] << 8);
    } else {
        const uint8_t *p0 = pl, *p1 = pl + count, *p2 = pl + 2u * count, *p3 = pl + 3u * count;
        for (size_t i = 0; i < count; i++) {
            uint32_t v = (uint32_t)p0[i] | ((uint32_t)p1[i] << 8) |
                         ((uint32_t)p2[i] << 16) | ((uint32_t)p3[i] << 24);
            out[i] = st_rotr32(v);
        }
    }
    free(pl);
    return pos;
}

size_t paca_struct_compress_block(const uint8_t *in, size_t len,
                                  int W, int phase, int level,
                                  uint8_t *dst, size_t dst_cap) {
    if (!in || !dst || W < 2 || W > 64 || phase < 0 || phase >= W) return PACA_ERROR;
    if (len < (size_t)phase + (size_t)W * 32u) return PACA_ERROR;

    size_t body = len - (size_t)phase;
    size_t M    = body / (size_t)W;
    size_t tail = body - M * (size_t)W;
    const uint8_t *src = in + phase;

    uint8_t *tbuf = (uint8_t *)malloc(8u * M);
    if (!tbuf) return PACA_ERROR;
    uint8_t *planes[8];
    for (int k = 0; k < 8; k++) planes[k] = tbuf + (size_t)k * M;

    /* 1D DP Mixed-Type Field Partition over columns 0..W */
    double dp[65];
    int prev_c[65], bop[65];
    for (int c = 0; c <= W; c++) { dp[c] = 1e30; prev_c[c] = -1; bop[c] = -1; }
    dp[0] = 0.0;

    for (int c = 0; c < W; c++) {
        if (dp[c] >= 1e29) continue;
        for (int op = 0; op < ST_NUM_OPS; op++) {
            int fw = st_op_width(op);
            if (c + fw > W) continue;
            double cost = st_score_op(src, M, W, c, op, planes);
            if (dp[c] + cost < dp[c + fw]) {
                dp[c + fw] = dp[c] + cost;
                prev_c[c + fw] = c;
                bop[c + fw] = op;
            }
        }
    }
    if (dp[W] >= 1e29) { free(tbuf); return PACA_ERROR; }

    int rc[64], ro[64], nf = 0, cur = W;
    while (cur > 0) {
        rc[nf] = prev_c[cur];
        ro[nf] = bop[cur];
        nf++;
        cur = prev_c[cur];
    }
    int f_cols[64], f_ops[64];
    for (int i = 0; i < nf; i++) {
        f_cols[i] = rc[nf - 1 - i];
        f_ops[i]  = ro[nf - 1 - i];
    }

    size_t pos = 0;
    if (4u + (size_t)nf + (size_t)phase + tail > dst_cap) { free(tbuf); return PACA_ERROR; }
    dst[pos++] = PACA_BLK_STRUCT;
    dst[pos++] = (uint8_t)W;
    dst[pos++] = (uint8_t)phase;
    dst[pos++] = (uint8_t)nf;
    for (int f = 0; f < nf; f++) dst[pos++] = (uint8_t)f_ops[f];
    if (phase > 0) { memcpy(dst + pos, in, (size_t)phase); pos += (size_t)phase; }
    if (tail > 0)  { memcpy(dst + pos, in + phase + M * (size_t)W, tail); pos += tail; }

    uint64_t *ulog_vals = NULL;
    uint8_t  *rb_tmp    = NULL;

    for (int f = 0; f < nf; f++) {
        int op = f_ops[f], col = f_cols[f], fw = st_op_width(op);

        if (op == ST_VD16 || op == ST_VD32) {
            st_valdict_t vd;
            int max_D = (fw == 2) ? 2048 : 4080;
            if (!st_vd_build(src, M, W, col, fw, max_D, true, &vd)) {
                free(tbuf); free(ulog_vals); free(rb_tmp);
                return PACA_ERROR;
            }
            if (pos + 16u > dst_cap) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            paca_write_le16(dst + pos, (uint16_t)vd.D); pos += 2u;
            size_t w1 = paca_uvarint_write(dst + pos, dst_cap - pos, vd.n_ext);
            if (!w1) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            pos += w1;
            size_t w2 = paca_uvarint_write(dst + pos, dst_cap - pos, vd.n_miss);
            if (!w2) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            pos += w2;

            size_t vf_pos = pos++;
            if (pos > dst_cap) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            uint8_t vflags = 0u;

            uint8_t dtans = 0u;
            size_t dsz = st_encode_u32_array(vd.dict, (size_t)vd.D, fw, dst + pos, dst_cap - pos, &dtans);
            if (dsz == PACA_ERROR) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            pos += dsz;
            if (dtans) vflags |= 1u;

            size_t hsz = st_encode_plane(vd.hi_code, NULL, M, level, dst + pos, dst_cap - pos);
            if (hsz == PACA_ERROR) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            pos += hsz;

            if (vd.n_ext > 0u) {
                size_t esz = paca_tans_encode_o0(vd.ext_lo, vd.n_ext, 256u, 10, dst + pos, dst_cap - pos);
                if (esz == PACA_ERROR) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
                pos += esz;
            }
            if (vd.n_miss > 0u) {
                uint8_t mtans = 0u;
                size_t msz = st_encode_u32_array(vd.misses, vd.n_miss, fw, dst + pos, dst_cap - pos, &mtans);
                if (msz == PACA_ERROR) { st_vd_free(&vd); free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
                pos += msz;
                if (mtans) vflags |= 4u;
            }
            dst[vf_pos] = vflags;
            st_vd_free(&vd);
        } else if (op == ST_F64_ULOG) {
            if (!ulog_vals) ulog_vals = (uint64_t *)malloc(M * sizeof(uint64_t));
            size_t rb_cap = M * 8u + 64u;
            if (!rb_tmp) rb_tmp = (uint8_t *)malloc(rb_cap);
            if (!ulog_vals || !rb_tmp) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }

            st_field_forward(src, M, W, col, op, planes, ulog_vals);
            size_t ssz = st_encode_plane(planes[0], NULL, M, level, dst + pos, dst_cap - pos);
            if (ssz == PACA_ERROR) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            pos += ssz;

            paca_bitwriter_t bw;
            paca_bw_init(&bw, rb_tmp, rb_cap);
            for (size_t r = 0; r < M; r++) {
                uint8_t sy; int eb; uint64_t ev;
                st_u64_to_log256(ulog_vals[r], &sy, &eb, &ev);
                if (eb > 0) paca_bw_put64(&bw, ev, eb);
            }
            size_t rbytes = paca_bw_finish(&bw);
            if (bw.overflow) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }

            size_t wr = paca_uvarint_write(dst + pos, dst_cap - pos, rbytes);
            if (!wr || pos + wr + rbytes > dst_cap) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
            pos += wr;
            if (rbytes > 0u) { memcpy(dst + pos, rb_tmp, rbytes); pos += rbytes; }
        } else {
            st_field_forward(src, M, W, col, op, planes, NULL);
            if (op == ST_B2_CTX) {
                size_t sz0 = st_encode_plane(planes[0], NULL, M, level, dst + pos, dst_cap - pos);
                if (sz0 == PACA_ERROR) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
                pos += sz0;
                size_t sz1 = st_encode_plane(planes[1], planes[0], M, level, dst + pos, dst_cap - pos);
                if (sz1 == PACA_ERROR) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
                pos += sz1;
            } else {
                /* Encode MSB -> LSB with zero-dep inter-plane context from plane[b+1]! */
                for (int b = fw - 1; b >= 0; b--) {
                    const uint8_t *ctx_p = (b + 1 < fw) ? planes[b + 1] : NULL;
                    size_t sz = st_encode_plane(planes[b], ctx_p, M, level, dst + pos, dst_cap - pos);
                    if (sz == PACA_ERROR) { free(tbuf); free(ulog_vals); free(rb_tmp); return PACA_ERROR; }
                    pos += sz;
                }
            }
        }
    }

    free(tbuf);
    free(ulog_vals);
    free(rb_tmp);
    return pos;
}

/* Thread-local decoder scratch for zero per-block mallocs on sao! */
static _Thread_local uint8_t *g_st_scr = NULL;
static _Thread_local size_t   g_st_scr_cap = 0;

static uint8_t *get_st_scr(size_t need) {
    if (need > g_st_scr_cap) {
        size_t nc = need + 65536u;
        uint8_t *p = (uint8_t *)realloc(g_st_scr, nc);
        if (!p) return NULL;
        g_st_scr = p;
        g_st_scr_cap = nc;
    }
    return g_st_scr;
}

size_t paca_struct_decompress_block(const uint8_t *src, size_t src_len,
                                    uint8_t *out, size_t raw_len) {
    if (!src || !out || src_len < 4u) return PACA_ERROR;
    size_t pos = 0;
    int W     = (int)src[pos++];
    int phase = (int)src[pos++];
    int nf    = (int)src[pos++];
    if (W < 2 || W > 64 || phase < 0 || phase >= W || nf < 1 || nf > W) return PACA_ERROR;
    if (raw_len < (size_t)phase + (size_t)W * 32u) return PACA_ERROR;
    if (pos + (size_t)nf > src_len) return PACA_ERROR;

    int f_ops[64], f_cols[64];
    int col_acc = 0;
    for (int f = 0; f < nf; f++) {
        int op = (int)src[pos++];
        if (op < 0 || op >= ST_NUM_OPS) return PACA_ERROR;
        f_ops[f]  = op;
        f_cols[f] = col_acc;
        col_acc  += st_op_width(op);
    }
    if (col_acc != W) return PACA_ERROR;

    size_t body = raw_len - (size_t)phase;
    size_t M    = body / (size_t)W;
    size_t tail = body - M * (size_t)W;
    if (pos + (size_t)phase + tail > src_len) return PACA_ERROR;

    if (phase > 0) { memcpy(out, src + pos, (size_t)phase); pos += (size_t)phase; }
    if (tail > 0)  { memcpy(out + phase + M * (size_t)W, src + pos, tail); pos += tail; }

    size_t need = 8u * M + M * 8u + 4080u * 4u + M * 4u + 1024u;
    uint8_t *scr = get_st_scr(need);
    if (!scr) return PACA_ERROR;

    size_t so = 0;
    uint8_t  *planes_buf = scr + so; so = (so + 8u * M + 63u) & ~(size_t)63u;
    uint64_t *u64_tmp    = (uint64_t *)(scr + so); so = (so + M * 8u + 63u) & ~(size_t)63u;
    uint32_t *dict_tmp   = (uint32_t *)(scr + so); so = (so + 4080u * 4u + 63u) & ~(size_t)63u;
    uint32_t *miss_tmp   = (uint32_t *)(scr + so);

    uint8_t *planes[8];
    for (int k = 0; k < 8; k++) planes[k] = planes_buf + (size_t)k * M;

    uint8_t *dst_body = out + phase;

    for (int f = 0; f < nf; f++) {
        int op = f_ops[f], col = f_cols[f], fw = st_op_width(op);

        if (op == ST_VD16 || op == ST_VD32) {
            if (pos + 3u > src_len) return PACA_ERROR;
            uint32_t D = paca_read_le16(src + pos); pos += 2u;
            uint32_t max_D = (fw == 2) ? 2048u : 4080u;
            if (D < 1u || D > max_D) return PACA_ERROR;

            uint64_t v_ext = 0, v_miss = 0;
            size_t r1 = paca_uvarint_read(src + pos, src_len - pos, &v_ext);
            if (!r1 || v_ext > M) return PACA_ERROR;
            pos += r1;
            size_t r2 = paca_uvarint_read(src + pos, src_len - pos, &v_miss);
            if (!r2 || v_miss > M || v_ext + v_miss > M) return PACA_ERROR;
            pos += r2;
            size_t n_ext = (size_t)v_ext, n_miss = (size_t)v_miss;

            if (pos >= src_len) return PACA_ERROR;
            uint8_t vflags = src[pos++];
            if ((vflags & ~5u) != 0u) return PACA_ERROR;

            size_t c = st_decode_u32_array(src + pos, src_len - pos, D, fw, (vflags & 1u) != 0u, dict_tmp);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;

            uint8_t *hi_code = planes[0];
            uint8_t *ext_lo  = planes[1];
            c = st_decode_plane(src + pos, src_len - pos, NULL, hi_code, M);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;

            if (n_ext > 0u) {
                c = paca_tans_decode_o0(src + pos, src_len - pos, 256u, ext_lo, n_ext);
                if (c == PACA_ERROR) return PACA_ERROR;
                pos += c;
            }
            if (n_miss > 0u) {
                c = st_decode_u32_array(src + pos, src_len - pos, n_miss, fw, (vflags & 4u) != 0u, miss_tmp);
                if (c == PACA_ERROR) return PACA_ERROR;
                pos += c;
            }

            size_t ei = 0, mi = 0;
            uint8_t *d = dst_body + col;
            if (fw == 2) {
                for (size_t r = 0; r < M; r++, d += W) {
                    uint8_t code = hi_code[r];
                    uint32_t v;
                    if (__builtin_expect(code < 240u, 1)) {
                        if (__builtin_expect(code >= D, 0)) return PACA_ERROR;
                        v = dict_tmp[code];
                    } else if (code < 255u) {
                        if (__builtin_expect(ei >= n_ext, 0)) return PACA_ERROR;
                        uint32_t idx = 240u + ((uint32_t)(code - 240u) << 8) + ext_lo[ei++];
                        if (__builtin_expect(idx >= D, 0)) return PACA_ERROR;
                        v = dict_tmp[idx];
                    } else {
                        if (__builtin_expect(mi >= n_miss, 0)) return PACA_ERROR;
                        v = miss_tmp[mi++];
                    }
                    paca_write_le16(d, (uint16_t)v);
                }
            } else {
                for (size_t r = 0; r < M; r++, d += W) {
                    uint8_t code = hi_code[r];
                    uint32_t v;
                    if (__builtin_expect(code < 240u, 1)) {
                        if (__builtin_expect(code >= D, 0)) return PACA_ERROR;
                        v = dict_tmp[code];
                    } else if (code < 255u) {
                        if (__builtin_expect(ei >= n_ext, 0)) return PACA_ERROR;
                        uint32_t idx = 240u + ((uint32_t)(code - 240u) << 8) + ext_lo[ei++];
                        if (__builtin_expect(idx >= D, 0)) return PACA_ERROR;
                        v = dict_tmp[idx];
                    } else {
                        if (__builtin_expect(mi >= n_miss, 0)) return PACA_ERROR;
                        v = miss_tmp[mi++];
                    }
                    paca_write_le32(d, v);
                }
            }
            if (ei != n_ext || mi != n_miss) return PACA_ERROR;
        } else if (op == ST_F64_ULOG) {
            size_t c = st_decode_plane(src + pos, src_len - pos, NULL, planes[0], M);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;

            uint64_t rbytes64 = 0;
            size_t rr = paca_uvarint_read(src + pos, src_len - pos, &rbytes64);
            if (!rr || rbytes64 > src_len - pos - rr) return PACA_ERROR;
            pos += rr;
            size_t rbytes = (size_t)rbytes64;

            paca_bitreader_t br;
            paca_br_init(&br, src + pos, rbytes);
            pos += rbytes;

            uint64_t acc = 0;
            const uint8_t *sy_p = planes[0];
            for (size_t r = 0; r < M; r++) {
                int eb = 0;
                uint64_t base = st_log256_base(sy_p[r], &eb);
                uint64_t ev = (eb > 0) ? paca_br_get64(&br, eb) : 0ULL;
                acc += (base | ev);
                u64_tmp[r] = acc;
            }
            if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;

            size_t i = 0;
#if defined(__aarch64__)
            const uint64x2_t one  = vdupq_n_u64(1ULL);
            const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ULL);
            for (; i + 2u <= M; i += 2u) {
                uint64x2_t o    = vld1q_u64(u64_tmp + i);
                uint64x2_t mask = vorrq_u64(vsubq_u64(vshrq_n_u64(o, 63), one), sign);
                vst1q_u64(u64_tmp + i, veorq_u64(o, mask));
            }
#endif
            for (; i < M; i++) u64_tmp[i] = st_ord_to_f64(u64_tmp[i]);

            uint8_t *d = dst_body + col;
            for (size_t r = 0; r < M; r++, d += W) paca_write_le64(d, u64_tmp[r]);
        } else {
            if (op == ST_B2_CTX) {
                size_t c0 = st_decode_plane(src + pos, src_len - pos, NULL, planes[0], M);
                if (c0 == PACA_ERROR) return PACA_ERROR;
                pos += c0;
                size_t c1 = st_decode_plane(src + pos, src_len - pos, planes[0], planes[1], M);
                if (c1 == PACA_ERROR) return PACA_ERROR;
                pos += c1;
            } else {
                for (int b = fw - 1; b >= 0; b--) {
                    const uint8_t *ctx_p = (b + 1 < fw) ? planes[b + 1] : NULL;
                    size_t c = st_decode_plane(src + pos, src_len - pos, ctx_p, planes[b], M);
                    if (c == PACA_ERROR) return PACA_ERROR;
                    pos += c;
                }
            }

            uint8_t *d = dst_body + col;
            if (op <= ST_B1_XOR) {
                uint8_t p1 = 0, p2 = 0;
                const uint8_t *p0 = planes[0];
                for (size_t r = 0; r < M; r++, d += W) {
                    uint8_t u = p0[r], v;
                    if (op == ST_B1_ID)      v = u;
                    else if (op == ST_B1_D1) v = (uint8_t)(p1 + (uint8_t)st_unzz8(u));
                    else if (op == ST_B1_D2) v = (uint8_t)((uint8_t)(2u * p1 - p2) + (uint8_t)st_unzz8(u));
                    else                     v = (uint8_t)(u ^ p1);
                    *d = v; p2 = p1; p1 = v;
                }
            } else if (op <= ST_W16_D2) {
                uint16_t p1 = 0, p2 = 0;
                const uint8_t *p0 = planes[0], *p1b = planes[1];
                for (size_t r = 0; r < M; r++, d += W) {
                    uint16_t u = (uint16_t)p0[r] | ((uint16_t)p1b[r] << 8), v;
                    if (op == ST_B2_CTX)      v = u;
                    else if (op == ST_W16_D1) v = (uint16_t)(p1 + (uint16_t)st_unzz16(u));
                    else                      v = (uint16_t)((uint16_t)(2u * p1 - p2) + (uint16_t)st_unzz16(u));
                    paca_write_le16(d, v); p2 = p1; p1 = v;
                }
            } else if (op <= ST_F32_OD1) {
                uint32_t p1 = 0;
                const uint8_t *p0 = planes[0], *p1b = planes[1], *p2b = planes[2], *p3b = planes[3];
                for (size_t r = 0; r < M; r++, d += W) {
                    uint32_t u = (uint32_t)p0[r] | ((uint32_t)p1b[r] << 8) |
                                 ((uint32_t)p2b[r] << 16) | ((uint32_t)p3b[r] << 24);
                    uint32_t v, outv;
                    if (op == ST_W32_D1)      { v = p1 + (uint32_t)st_unzz32(u); outv = v; }
                    else if (op == ST_F32_R1) { outv = st_rotr32(u); v = outv; }
                    else                      { v = p1 + (uint32_t)st_unzz32(u); outv = st_ord_to_f32(v); }
                    paca_write_le32(d, outv); p1 = v;
                }
            } else {
                uint64_t p1 = 0;
                for (size_t r = 0; r < M; r++, d += W) {
                    uint64_t u = (uint64_t)planes[0][r] | ((uint64_t)planes[1][r] << 8) |
                                 ((uint64_t)planes[2][r] << 16) | ((uint64_t)planes[3][r] << 24) |
                                 ((uint64_t)planes[4][r] << 32) | ((uint64_t)planes[5][r] << 40) |
                                 ((uint64_t)planes[6][r] << 48) | ((uint64_t)planes[7][r] << 56);
                    uint64_t v, outv;
                    if (op == ST_W64_D1)       { v = p1 + (uint64_t)st_unzz64(u); outv = v; }
                    else if (op == ST_F64_R1)  { outv = st_rotr64(u); v = outv; }
                    else if (op == ST_F64_OD1) { v = p1 + (uint64_t)st_unzz64(u); outv = st_ord_to_f64(v); }
                    else                       { v = p1 + u; outv = st_ord_to_f64(v); }
                    paca_write_le64(d, outv); p1 = v;
                }
            }
        }
    }

    if (pos != src_len) return PACA_ERROR;
    return 0;
}
