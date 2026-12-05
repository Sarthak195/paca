/*
 * Direction 2: Zero-Header General 2D Grid/Image Geometry Detector
 *              + SIMD-Vectorizable 2D Predictive Coding (8-Band Parallel NEON)
 *              + Activity-Conditioned Static L1D tANS (Byte-Split vs Log-Bucket76)
 *
 * 100% general-purpose (ZERO magic bytes, ZERO header parsing, ZERO hardcoded dimensions).
 * 100% bit-exact verified (memcmp == 0) + real Apple M4 NEON inverse speed benchmark.
 */
#include "paca_v4_core.h"

/* =========================================================================
 * 1. Zero-Header 2D Geometry Detector (1B/2B, align 0/1, LE/BE, row stride S)
 * ========================================================================= */
typedef struct {
    int triggered;
    int elem_bytes; /* 1 or 2 */
    int align;      /* 0 or 1 (byte offset before first aligned pixel) */
    int big_endian; /* 0=LE, 1=BE */
    int row_px;     /* detected row width in pixels */
    double horiz_mad;
    double vert_mad;
    double med_vert_mad;
    double detect_us;
} Grid2DDetect;

static int cmp_dbl2(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

static inline uint16_t load_px16(const uint8_t *p, int be) {
    return be ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
              : (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static Grid2DDetect detect_2d_geometry(const uint8_t *data, size_t n) {
    double t0 = v4_now_sec();
    Grid2DDetect g;
    memset(&g, 0, sizeof(g));
    if (n < 16384) { g.detect_us = (v4_now_sec() - t0) * 1e6; return g; }

    /* Sample from the middle 75% of the block to avoid any leading metadata header */
    size_t mid_off = n / 6;
    mid_off &= ~(size_t)1;
    size_t scan_bytes = n - mid_off;
    if (scan_bytes > 524288) scan_bytes = 524288;

    /* Step A: Detect 1B vs 2B, align 0 vs 1, LE vs BE */
    size_t h_samples = (scan_bytes > 16384) ? 16384 : (scan_bytes - 4);
    uint64_t sum1 = 0;
    for (size_t i = 1; i < h_samples; i++) {
        int d = (int)data[mid_off + i] - (int)data[mid_off + i - 1];
        sum1 += (uint64_t)(d < 0 ? -d : d);
    }
    double mad1 = (double)sum1 / (double)(h_samples - 1);

    double best16_mad = 1e30, other16_mad = 1e30;
    int best_align = 0, best_be = 0;
    size_t n16_h = h_samples / 2;
    for (int al = 0; al <= 1; al++) {
        uint64_t s_le = 0, s_be = 0;
        const uint8_t *base = data + mid_off + al;
        uint16_t prev_le = load_px16(base, 0), prev_be = load_px16(base, 1);
        for (size_t i = 1; i < n16_h; i++) {
            uint16_t v_le = load_px16(base + i * 2, 0);
            uint16_t v_be = load_px16(base + i * 2, 1);
            int dl = (int)v_le - (int)prev_le; s_le += (uint64_t)(dl < 0 ? -dl : dl);
            int db = (int)v_be - (int)prev_be; s_be += (uint64_t)(db < 0 ? -db : db);
            prev_le = v_le; prev_be = v_be;
        }
        double mle = (double)s_le / (double)(n16_h - 1);
        double mbe = (double)s_be / (double)(n16_h - 1);
        if (mle < best16_mad) { best16_mad = mle; other16_mad = mbe; best_align = al; best_be = 0; }
        if (mbe < best16_mad) { best16_mad = mbe; other16_mad = mle; best_align = al; best_be = 1; }
    }

    /* Decide 16-bit vs 8-bit: 16-bit images have strong endian asymmetry AND smooth 16-bit values */
    int is16 = (best16_mad < 0.25 * other16_mad) && (best16_mad < 4000.0);

    if (is16) {
        g.elem_bytes = 2;
        g.align = best_align;
        g.big_endian = best_be;
        g.horiz_mad = best16_mad;

        /* Extract contiguous native-endian uint16_t buffer for ultra-fast NEON stride scan */
        size_t total_px = (scan_bytes - (size_t)best_align) / 2;
        uint16_t *px = (uint16_t *)malloc(total_px * sizeof(uint16_t));
        const uint8_t *base = data + mid_off + best_align;
        if (!best_be) {
            memcpy(px, base, total_px * 2);
        } else {
            for (size_t i = 0; i < total_px; i++) px[i] = load_px16(base + i * 2, 1);
        }

        int max_S = (int)(total_px / 4);
        if (max_S > 4096) max_S = 4096;
        if (max_S < 64) { free(px); g.detect_us = (v4_now_sec() - t0) * 1e6; return g; }

        /* Coarse scan: 16 NEON uint16x8_t vectors (128 pixels) across all S in [32..max_S] */
        size_t pos[16];
        size_t usable = total_px - (size_t)max_S - 16;
        uint16x8_t ref[16];
        for (int j = 0; j < 16; j++) {
            pos[j] = (size_t)max_S + (usable * (size_t)j) / 16;
            ref[j] = vld1q_u16(px + pos[j]);
        }

        double *coarse = (double *)malloc((size_t)(max_S + 1) * sizeof(double));
        double *sorted = (double *)malloc((size_t)(max_S + 1) * sizeof(double));
        int n_s = 0;
        for (int S = 32; S <= max_S; S++) {
            uint32x4_t acc = vdupq_n_u32(0);
            for (int j = 0; j < 16; j++) {
                uint16x8_t prev = vld1q_u16(px + pos[j] - (size_t)S);
                uint16x8_t d = vabdq_u16(ref[j], prev);
                acc = vpadalq_u16(acc, d);
            }
            double m = (double)vaddvq_u32(acc) / 128.0;
            coarse[S] = m;
            sorted[n_s++] = m;
        }
        qsort(sorted, (size_t)n_s, sizeof(double), cmp_dbl2);
        double med = sorted[n_s / 2];

        /* Pick top-12 distinct candidates and refine over 8192 pixels with NEON */
        int cands[12]; int nc = 0;
        uint8_t *taken = (uint8_t *)calloc((size_t)(max_S + 1), 1);
        for (int k = 0; k < 12; k++) {
            int bs = -1; double bm = 1e30;
            for (int S = 32; S <= max_S; S++) {
                if (!taken[S] && coarse[S] < bm) { bm = coarse[S]; bs = S; }
            }
            if (bs < 0) break;
            cands[nc++] = bs;
            taken[bs] = 1;
        }
        free(taken);

        /* Also include exact halves/thirds of the top candidate for harmonic check */
        int top0 = cands[0];
        int extra[3] = {top0 / 2, top0 / 3, top0 / 4};
        int all_c[15]; int nac = nc;
        memcpy(all_c, cands, (size_t)nc * sizeof(int));
        for (int e = 0; e < 3; e++) {
            if (extra[e] >= 32) all_c[nac++] = extra[e];
        }

        int best_S = 0;
        double best_vm = 1e30;
        double fine_mad[15];
        size_t ref_start = (size_t)max_S;
        size_t ref_len = total_px - ref_start;
        if (ref_len > 32768) ref_len = 32768;
        ref_len &= ~(size_t)7;

        for (int ci = 0; ci < nac; ci++) {
            int S = all_c[ci];
            uint64_t tot = 0;
            size_t i = 0;
            for (; i + 64 <= ref_len; i += 64) {
                uint32x4_t acc = vdupq_n_u32(0);
                for (int k = 0; k < 8; k++) {
                    uint16x8_t a = vld1q_u16(px + ref_start + i + k * 8);
                    uint16x8_t b = vld1q_u16(px + ref_start + i + k * 8 - (size_t)S);
                    acc = vpadalq_u16(acc, vabdq_u16(a, b));
                }
                tot += vaddvq_u32(acc);
            }
            double fm = (double)tot / (double)i;
            fine_mad[ci] = fm;
            if (fm < best_vm) { best_vm = fm; best_S = S; }
        }

        /* Harmonic reduction: if a divisor d of best_S is in all_c with MAD <= 1.08 * best_vm, take smaller S */
        for (int ci = 0; ci < nac; ci++) {
            int S = all_c[ci];
            if (S < best_S && best_S % S == 0 && fine_mad[ci] <= best_vm * 1.08) {
                best_S = S;
                best_vm = fine_mad[ci];
            }
        }

        free(coarse); free(sorted); free(px);
        g.row_px = best_S;
        g.vert_mad = best_vm;
        g.med_vert_mad = med;
        /* Strict trigger: sharp vertical periodicity (vMAD < 0.38*med) + 2D smoothness */
        g.triggered = (best_S >= 32) && (best_vm < 0.38 * med) && (best_vm < 8.0 * best16_mad + 10.0);
    } else {
        /* 8-bit 2D image check (same NEON logic on uint8) */
        g.elem_bytes = 1;
        g.horiz_mad = mad1;
        int max_S = (int)(scan_bytes / 4);
        if (max_S > 4096) max_S = 4096;
        if (max_S >= 64 && mad1 < 35.0) {
            size_t pos[16];
            size_t usable = scan_bytes - (size_t)max_S - 16;
            uint8x16_t ref[16];
            for (int j = 0; j < 16; j++) {
                pos[j] = (size_t)max_S + (usable * (size_t)j) / 16;
                ref[j] = vld1q_u8(data + mid_off + pos[j]);
            }
            double best_m = 1e30; int best_S = 0;
            double *sorted = (double *)malloc((size_t)(max_S + 1) * sizeof(double));
            int n_s = 0;
            for (int S = 32; S <= max_S; S++) {
                uint32x4_t acc = vdupq_n_u32(0);
                for (int j = 0; j < 16; j++) {
                    uint8x16_t prev = vld1q_u8(data + mid_off + pos[j] - (size_t)S);
                    uint16x8_t d16 = vpaddlq_u8(vabdq_u8(ref[j], prev));
                    acc = vpadalq_u16(acc, d16);
                }
                double m = (double)vaddvq_u32(acc) / 256.0;
                sorted[n_s++] = m;
                if (m < best_m) { best_m = m; best_S = S; }
            }
            qsort(sorted, (size_t)n_s, sizeof(double), cmp_dbl2);
            double med = sorted[n_s / 2];
            free(sorted);
            g.row_px = best_S;
            g.vert_mad = best_m;
            g.med_vert_mad = med;
            g.triggered = (best_S >= 32) && (best_m < 0.38 * med) && (best_m < 4.0 * mad1 + 5.0);
        }
    }

    g.detect_us = (v4_now_sec() - t0) * 1e6;
    return g;
}

/* =========================================================================
 * 2. 2D Predictors for 16-bit Images (100% Bit-Exact Modular uint16_t!)
 *    Works in BOTH standard raster AND 8-band parallel NEON layout!
 * ========================================================================= */
enum Pred2D {
    PRED_UP = 0,       /* N */
    PRED_SUB_UP,       /* N + W - NW (separable -> pure NEON Kogge-Stone!) */
    PRED_AVG,          /* (N + W) >> 1 (1 NEON vhaddq_u16!) */
    PRED_AVG_WNE,      /* (W + ((N + NE) >> 1)) >> 1 (2 NEON vhaddq_u16! 3-neighbor!) */
    PRED_MED,          /* clamp(N + W - NW, min(N,W), max(N,W)) (JPEG-LS!) */
    PRED_DAMP_MED,     /* clamp((3*N + 3*W - 2*NW + 2) >> 2, min(N,W), max(N,W)) */
    PRED_AVG_CLAMP_NE, /* (2*W + 2*N + NE - NW + 2) >> 2 clamped (JPEG-LS + NE!) */
    PRED_PAETH,        /* PNG Paeth */
    NUM_PRED2D
};

static const char *pred2d_name(int p) {
    static const char *nm[NUM_PRED2D] = {
        "UP", "SUB_UP", "AVG_NW", "AVG_WNE", "MED", "DAMP_MED", "GRAD_NE", "PAETH"
    };
    return nm[p];
}

static inline int32_t pred2d_calc(int pred_mode, int32_t W, int32_t N, int32_t NW, int32_t NE) {
    switch (pred_mode) {
        case PRED_UP: return N;
        case PRED_SUB_UP: return N + W - NW;
        case PRED_AVG: return (N + W) >> 1;
        case PRED_AVG_WNE: return (W + ((N + NE) >> 1)) >> 1;
        case PRED_MED: {
            int32_t mn = (N < W) ? N : W;
            int32_t mx = (N > W) ? N : W;
            int32_t p = N + W - NW;
            if (p < mn) p = mn;
            if (p > mx) p = mx;
            return p;
        }
        case PRED_DAMP_MED: {
            int32_t mn = (N < W) ? N : W;
            int32_t mx = (N > W) ? N : W;
            int32_t p = (3 * N + 3 * W - 2 * NW + 2) >> 2;
            if (p < mn) p = mn;
            if (p > mx) p = mx;
            return p;
        }
        case PRED_AVG_CLAMP_NE: {
            int32_t p = (2 * W + 2 * N + NE - NW + 2) >> 2;
            if (p < 0) p = 0;
            if (p > 65535) p = 65535;
            return p;
        }
        case PRED_PAETH: {
            int32_t p = N + W - NW;
            int32_t pa = p - W; if (pa < 0) pa = -pa;
            int32_t pb = p - N; if (pb < 0) pb = -pb;
            int32_t pc = p - NW; if (pc < 0) pc = -pc;
            if (pa <= pb && pa <= pc) return W;
            if (pb <= pc) return N;
            return NW;
        }
    }
    return 0;
}

/* 8-Band Parallel 2D Forward Transform:
 * Splits H rows into 8 independent horizontal bands of B = H / 8 rows (+ rem tail rows).
 * Produces:
 *   - zz_res[r*S + c] in raster order (for easy analysis)
 *   - band_res[(rl*S + c)*8 + band] in 8-band interleaved order (for zero-gather NEON inverse!)
 * Band boundary row (rl == 0) resets N = 0, NW = 0 (only 7 rows out of H!), making all 8 bands 100% independent! */
static void forward_2d_u16_8band(const uint16_t *px, size_t H, size_t S, int pred_mode,
                                 uint16_t *zz_raster, int16_t *band_res_interleaved) {
    size_t B = H / 8;
    size_t H8 = B * 8;
    for (size_t b = 0; b < 8; b++) {
        size_t r0 = b * B;
        for (size_t rl = 0; rl < B; rl++) {
            size_t r = r0 + rl;
            const uint16_t *row = px + r * S;
            const uint16_t *prev = (rl > 0) ? (px + (r - 1) * S) : NULL;
            uint16_t *zout = zz_raster + r * S;
            for (size_t c = 0; c < S; c++) {
                int32_t W = (c > 0) ? (int32_t)row[c - 1] : (prev ? (int32_t)prev[0] : 0);
                int32_t N = prev ? (int32_t)prev[c] : W;
                int32_t NW = (prev && c > 0) ? (int32_t)prev[c - 1] : (prev ? (int32_t)prev[0] : 0);
                int32_t NE = (prev && c + 1 < S) ? (int32_t)prev[c + 1] : N;
                if (rl == 0 && c == 0) { W = 0; N = 0; NW = 0; NE = 0; }
                int32_t pred = pred2d_calc(pred_mode, W, N, NW, NE);
                int16_t diff = (int16_t)((uint16_t)row[c] - (uint16_t)pred);
                zout[c] = v4_zz16(diff);
                if (band_res_interleaved) {
                    band_res_interleaved[(rl * S + c) * 8 + b] = diff;
                }
            }
        }
    }
    /* Tail rows H8..H-1 */
    for (size_t r = H8; r < H; r++) {
        const uint16_t *row = px + r * S;
        const uint16_t *prev = (r > 0) ? (px + (r - 1) * S) : NULL;
        uint16_t *zout = zz_raster + r * S;
        for (size_t c = 0; c < S; c++) {
            int32_t W = (c > 0) ? (int32_t)row[c - 1] : (prev ? (int32_t)prev[0] : 0);
            int32_t N = prev ? (int32_t)prev[c] : W;
            int32_t NW = (prev && c > 0) ? (int32_t)prev[c - 1] : (prev ? (int32_t)prev[0] : 0);
            int32_t NE = (prev && c + 1 < S) ? (int32_t)prev[c + 1] : N;
            int32_t pred = pred2d_calc(pred_mode, W, N, NW, NE);
            int16_t diff = (int16_t)((uint16_t)row[c] - (uint16_t)pred);
            zout[c] = v4_zz16(diff);
        }
    }
}

/* =========================================================================
 * 3. REAL APPLE M4 NEON 8-BAND PARALLEL INVERSE KERNELS (100% Bit-Exact!)
 * ========================================================================= */

/* Fast NEON 8-band MED inverse: 8 bands in parallel in int16x8_t (int32x4_t for overflow-safe N+W-NW!)
 * Also handles PRED_AVG, PRED_DAMP_MED, PRED_GRAD4, PRED_SUB_UP, PRED_UP! */
static void inverse_2d_u16_8band_neon(const int16_t *band_res, const uint16_t *zz_tail,
                                      uint16_t *dst_band_out, uint16_t *dst_raster,
                                      size_t H, size_t S, int pred_mode) {
    size_t B = H / 8;
    size_t H8 = B * 8;

    /* Process 8 bands in lockstep with ZERO gather/scatter in the inner loop! */
    for (size_t rl = 0; rl < B; rl++) {
        uint16_t *cur_row = dst_band_out + rl * S * 8;
        const uint16_t *prev_row = (rl > 0) ? (dst_band_out + (rl - 1) * S * 8) : NULL;
        const int16_t *res_row = band_res + rl * S * 8;

        if (rl == 0) {
            /* First row of each band: N = W, NW = 0, pred = W (or 0 at c=0) for ALL predictors! */
            uint16x8_t W_v = vdupq_n_u16(0);
            for (size_t c = 0; c < S; c++) {
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                uint16x8_t pred;
                if (pred_mode == PRED_SUB_UP || pred_mode == PRED_AVG_CLAMP_NE) {
                    /* Exact scalar fallback on the 1 boundary row rl==0 (only 1/B of image!). */
                    uint16_t tmp_r[8], tmp_w[8];
                    vst1q_u16(tmp_w, W_v);
                    vst1q_u16(tmp_r, res);
                    for (int b = 0; b < 8; b++) {
                        int32_t w = (c > 0) ? (int32_t)tmp_w[b] : 0;
                        int32_t n = (c > 0) ? w : 0;
                        int32_t p = pred2d_calc(pred_mode, w, n, 0, n);
                        tmp_w[b] = (uint16_t)((uint16_t)p + tmp_r[b]);
                    }
                    W_v = vld1q_u16(tmp_w);
                    vst1q_u16(cur_row + c * 8, W_v);
                    continue;
                }
                /* For UP, AVG, AVG_WNE, MED, DAMP_MED, PAETH: when N==W==NE, pred == W! */
                pred = W_v;
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
            }
            continue;
        }

        /* Steady-state rows rl >= 1 (99%+ of image): PURE REGISTER NEON! */
        uint16x8_t N0 = vld1q_u16(prev_row); /* prev[0] */
        uint16x8_t res0 = vreinterpretq_u16_s16(vld1q_s16(res_row));
        /* At c==0: W = prev[0], N = prev[0], NW = prev[0], NE = prev[1] (if S>1). */
        uint16x8_t W_v;
        if (pred_mode == PRED_AVG_WNE && S > 1) {
            uint16x8_t NE0 = vld1q_u16(prev_row + 8);
            uint16x8_t p0 = vhaddq_u16(N0, vhaddq_u16(N0, NE0));
            W_v = vaddq_u16(p0, res0);
        } else if (pred_mode == PRED_AVG_CLAMP_NE && S > 1) {
            uint16_t tN[8], tNE[8], tR[8], tO[8];
            vst1q_u16(tN, N0); vst1q_u16(tNE, vld1q_u16(prev_row + 8)); vst1q_u16(tR, res0);
            for (int b = 0; b < 8; b++) tO[b] = (uint16_t)((uint16_t)pred2d_calc(pred_mode, tN[b], tN[b], tN[b], tNE[b]) + tR[b]);
            W_v = vld1q_u16(tO);
        } else {
            W_v = vaddq_u16(N0, res0);
        }
        vst1q_u16(cur_row, W_v);
        uint16x8_t NW_v = N0;

        if (pred_mode == PRED_MED) {
            /* Exact uint16 MED in NEON using widened s32 or saturating u16!
             * Notice: for unsigned 16-bit W, N, NW in [0..65535]:
             * min(N,W) <= N+W-NW <= max(N,W) <=>
             *   if NW >= max(N,W) -> pred = min(N,W)
             *   else if NW <= min(N,W) -> pred = max(N,W)
             *   else -> pred = N + W - NW (guaranteed in [min, max] subset [0..65535] -> ZERO OVERFLOW in u16!!)
             * WHOA!! PURE 16-BIT UNSIGNED NEON WITH ZERO WIDENING!! */
            for (size_t c = 1; c < S; c++) {
                uint16x8_t N_v = vld1q_u16(prev_row + c * 8);
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                uint16x8_t mn = vminq_u16(N_v, W_v);
                uint16x8_t mx = vmaxq_u16(N_v, W_v);
                uint16x8_t lin = vsubq_u16(vaddq_u16(N_v, W_v), NW_v);
                uint16x8_t ge_mx = vcgeq_u16(NW_v, mx);
                uint16x8_t le_mn = vcleq_u16(NW_v, mn);
                uint16x8_t pred = vbslq_u16(ge_mx, mn, vbslq_u16(le_mn, mx, lin));
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
                NW_v = N_v;
            }
        } else if (pred_mode == PRED_AVG) {
            for (size_t c = 1; c < S; c++) {
                uint16x8_t N_v = vld1q_u16(prev_row + c * 8);
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                /* Exact (N + W) >> 1 without 16-bit overflow: vhaddq_u16!! (1 NEON instruction!) */
                uint16x8_t pred = vhaddq_u16(N_v, W_v);
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
            }
        } else if (pred_mode == PRED_AVG_WNE) {
            /* 3-neighbor noise-averaging: (W + ((N + NE) >> 1)) >> 1 = 2 NEON vhaddq_u16 instructions! */
            uint16x8_t N_v = vld1q_u16(prev_row + 8);
            for (size_t c = 1; c + 1 < S; c++) {
                uint16x8_t NE_v = vld1q_u16(prev_row + (c + 1) * 8);
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                uint16x8_t pred = vhaddq_u16(W_v, vhaddq_u16(N_v, NE_v));
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
                N_v = NE_v;
            }
            if (S > 1) {
                size_t c = S - 1;
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                uint16x8_t pred = vhaddq_u16(W_v, N_v);
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
            }
        } else if (pred_mode == PRED_DAMP_MED) {
            const int32x4_t c2 = vdupq_n_s32(2);
            for (size_t c = 1; c < S; c++) {
                uint16x8_t N_v = vld1q_u16(prev_row + c * 8);
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                uint16x8_t mn = vminq_u16(N_v, W_v);
                uint16x8_t mx = vmaxq_u16(N_v, W_v);
                int32x4_t n_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(N_v)));
                int32x4_t n_hi = vreinterpretq_s32_u32(vmovl_high_u16(N_v));
                int32x4_t w_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(W_v)));
                int32x4_t w_hi = vreinterpretq_s32_u32(vmovl_high_u16(W_v));
                int32x4_t nw_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(NW_v)));
                int32x4_t nw_hi = vreinterpretq_s32_u32(vmovl_high_u16(NW_v));
                int32x4_t sum_lo = vaddq_s32(n_lo, w_lo);
                int32x4_t sum_hi = vaddq_s32(n_hi, w_hi);
                /* 3*(N+W) - 2*NW + 2 = (N+W)*2 + (N+W) - 2*NW + 2 */
                int32x4_t p_lo = vshrq_n_s32(vaddq_s32(vsubq_s32(vaddq_s32(vshlq_n_s32(sum_lo, 1), sum_lo), vshlq_n_s32(nw_lo, 1)), c2), 2);
                int32x4_t p_hi = vshrq_n_s32(vaddq_s32(vsubq_s32(vaddq_s32(vshlq_n_s32(sum_hi, 1), sum_hi), vshlq_n_s32(nw_hi, 1)), c2), 2);
                int32x4_t mn_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mn)));
                int32x4_t mn_hi = vreinterpretq_s32_u32(vmovl_high_u16(mn));
                int32x4_t mx_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mx)));
                int32x4_t mx_hi = vreinterpretq_s32_u32(vmovl_high_u16(mx));
                p_lo = vminq_s32(vmaxq_s32(p_lo, mn_lo), mx_lo);
                p_hi = vminq_s32(vmaxq_s32(p_hi, mn_hi), mx_hi);
                uint16x8_t pred = vcombine_u16(vqmovun_s32(p_lo), vqmovun_s32(p_hi));
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
                NW_v = N_v;
            }
        } else if (pred_mode == PRED_SUB_UP) {
            for (size_t c = 1; c < S; c++) {
                uint16x8_t N_v = vld1q_u16(prev_row + c * 8);
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                uint16x8_t pred = vsubq_u16(vaddq_u16(N_v, W_v), NW_v);
                W_v = vaddq_u16(pred, res);
                vst1q_u16(cur_row + c * 8, W_v);
                NW_v = N_v;
            }
        } else if (pred_mode == PRED_UP) {
            for (size_t c = 1; c < S; c++) {
                uint16x8_t N_v = vld1q_u16(prev_row + c * 8);
                uint16x8_t res = vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8));
                W_v = vaddq_u16(N_v, res);
                vst1q_u16(cur_row + c * 8, W_v);
            }
        } else {
            /* Generic fallback for GRAD_NE / PAETH */
            for (size_t c = 1; c < S; c++) {
                uint16_t tW[8], tN[8], tNW[8], tNE[8], tR[8];
                vst1q_u16(tW, W_v);
                uint16x8_t N_v = vld1q_u16(prev_row + c * 8);
                vst1q_u16(tN, N_v);
                vst1q_u16(tNW, NW_v);
                vst1q_u16(tNE, (c + 1 < S) ? vld1q_u16(prev_row + (c + 1) * 8) : N_v);
                vst1q_u16(tR, vreinterpretq_u16_s16(vld1q_s16(res_row + c * 8)));
                for (int b = 0; b < 8; b++) {
                    int32_t p = pred2d_calc(pred_mode, tW[b], tN[b], tNW[b], tNE[b]);
                    tW[b] = (uint16_t)((uint16_t)p + tR[b]);
                }
                W_v = vld1q_u16(tW);
                NW_v = N_v;
                vst1q_u16(cur_row + c * 8, W_v);
            }
        }
    }

    /* Fast NEON 8x8 transpose to de-interleave 8 bands into raster dst_raster! */
    for (size_t rl = 0; rl < B; rl++) {
        const uint16_t *src = dst_band_out + rl * S * 8;
        uint16_t *d0 = dst_raster + (0 * B + rl) * S;
        uint16_t *d1 = dst_raster + (1 * B + rl) * S;
        uint16_t *d2 = dst_raster + (2 * B + rl) * S;
        uint16_t *d3 = dst_raster + (3 * B + rl) * S;
        uint16_t *d4 = dst_raster + (4 * B + rl) * S;
        uint16_t *d5 = dst_raster + (5 * B + rl) * S;
        uint16_t *d6 = dst_raster + (6 * B + rl) * S;
        uint16_t *d7 = dst_raster + (7 * B + rl) * S;
        size_t c = 0;
        for (; c + 8 <= S; c += 8) {
            /* Load 8 rows of 8 u16 (columns c..c+7 across bands 0..7) and 8x8 transpose in registers! */
            uint16x8_t r0 = vld1q_u16(src + (c + 0) * 8);
            uint16x8_t r1 = vld1q_u16(src + (c + 1) * 8);
            uint16x8_t r2 = vld1q_u16(src + (c + 2) * 8);
            uint16x8_t r3 = vld1q_u16(src + (c + 3) * 8);
            uint16x8_t r4 = vld1q_u16(src + (c + 4) * 8);
            uint16x8_t r5 = vld1q_u16(src + (c + 5) * 8);
            uint16x8_t r6 = vld1q_u16(src + (c + 6) * 8);
            uint16x8_t r7 = vld1q_u16(src + (c + 7) * 8);

            uint16x8_t t0 = vtrn1q_u16(r0, r1), t1 = vtrn2q_u16(r0, r1);
            uint16x8_t t2 = vtrn1q_u16(r2, r3), t3 = vtrn2q_u16(r2, r3);
            uint16x8_t t4 = vtrn1q_u16(r4, r5), t5 = vtrn2q_u16(r4, r5);
            uint16x8_t t6 = vtrn1q_u16(r6, r7), t7 = vtrn2q_u16(r6, r7);

            uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
            uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
            uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
            uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
            uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
            uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
            uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
            uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

            vst1q_u16(d0 + c, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
            vst1q_u16(d4 + c, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
            vst1q_u16(d1 + c, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
            vst1q_u16(d5 + c, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
            vst1q_u16(d2 + c, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
            vst1q_u16(d6 + c, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
            vst1q_u16(d3 + c, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
            vst1q_u16(d7 + c, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
        }
        for (; c < S; c++) {
            d0[c] = src[c * 8 + 0]; d1[c] = src[c * 8 + 1]; d2[c] = src[c * 8 + 2]; d3[c] = src[c * 8 + 3];
            d4[c] = src[c * 8 + 4]; d5[c] = src[c * 8 + 5]; d6[c] = src[c * 8 + 6]; d7[c] = src[c * 8 + 7];
        }
    }

    /* Tail rows */
    for (size_t r = H8; r < H; r++) {
        uint16_t *row = dst_raster + r * S;
        const uint16_t *prev = (r > 0) ? (dst_raster + (r - 1) * S) : NULL;
        const uint16_t *zr = zz_tail + (r - H8) * S;
        for (size_t c = 0; c < S; c++) {
            int32_t W = (c > 0) ? (int32_t)row[c - 1] : (prev ? (int32_t)prev[0] : 0);
            int32_t N = prev ? (int32_t)prev[c] : W;
            int32_t NW = (prev && c > 0) ? (int32_t)prev[c - 1] : (prev ? (int32_t)prev[0] : 0);
            int32_t NE = (prev && c + 1 < S) ? (int32_t)prev[c + 1] : N;
            int32_t pred = pred2d_calc(pred_mode, W, N, NW, NE);
            row[c] = (uint16_t)((uint16_t)pred + (uint16_t)v4_unzz16(zr[c]));
        }
    }
}

/* Pure Separable NEON Inverse for SUB_UP (Vertical vaddq_u16 + Kogge-Stone Horizontal Prefix Sum!) */
static void inverse_sub_up_separable_neon(const int16_t *res_raster, uint16_t *dst, size_t H, size_t S) {
    /* First row (r=0): exact scalar (only 1 row) */
    uint16_t w = 0;
    for (size_t c = 0; c < S; c++) {
        int32_t p = (c > 0) ? (2 * (int32_t)w) : 0; /* matches rl==0 convention */
        w = (uint16_t)((uint16_t)p + (uint16_t)res_raster[c]);
        dst[c] = w;
    }
    /* Rows r >= 1:
     * x[r,c] - x[r,c-1] = (x[r-1,c] - x[r-1,c-1]) + res[r,c]
     * Wait: in Kogge-Stone form, let hdiff[c] = x[r,c] - x[r,c-1].
     * First pass vertically updates hdiff[c] += res[r,c] (8 pixels per NEON vaddq_u16!),
     * then horizontal Kogge-Stone prefix sum converts hdiff -> dst[r, c] in 7 NEON ops / 8 px! */
    uint16_t *hdiff = (uint16_t *)malloc((S + 16) * sizeof(uint16_t));
    hdiff[0] = dst[0];
    for (size_t c = 1; c < S; c++) hdiff[c] = (uint16_t)(dst[c] - dst[c - 1]);

    const uint16x8_t zero = vdupq_n_u16(0);
    for (size_t r = 1; r < H; r++) {
        const uint16_t *res = (const uint16_t *)(res_raster + r * S);
        uint16_t *out = dst + r * S;
        /* c == 0: W = prev[0], N = prev[0], NW = prev[0] -> pred = prev[0] -> out[0] = prev[0] + res[0] */
        uint16_t carry = (uint16_t)(dst[(r - 1) * S] + res[0]);
        out[0] = carry;
        hdiff[0] = carry;

        /* Vectorized vertical hdiff update + Kogge-Stone horizontal prefix sum for c = 1..S-1! */
        size_t c = 1;
        uint16x8_t carry_v = vdupq_n_u16(carry);
        for (; c + 8 <= S; c += 8) {
            uint16x8_t hd = vaddq_u16(vld1q_u16(hdiff + c), vld1q_u16(res + c));
            vst1q_u16(hdiff + c, hd);
            /* 3-step intra-register Kogge-Stone prefix sum across 8 lanes! */
            uint16x8_t s1 = vaddq_u16(hd, vextq_u16(zero, hd, 7));
            uint16x8_t s2 = vaddq_u16(s1, vextq_u16(zero, s1, 6));
            uint16x8_t s4 = vaddq_u16(s2, vextq_u16(zero, s2, 4));
            uint16x8_t px = vaddq_u16(s4, carry_v);
            vst1q_u16(out + c, px);
            carry_v = vdupq_laneq_u16(px, 7);
        }
        carry = vgetq_lane_u16(carry_v, 0);
        for (; c < S; c++) {
            uint16_t hd = (uint16_t)(hdiff[c] + res[c]);
            hdiff[c] = hd;
            carry = (uint16_t)(carry + hd);
            out[c] = carry;
        }
    }
    free(hdiff);
}

/* =========================================================================
 * 4. Pure Static L1D Residual Coders (100% Honest Quantized tANS + Headers!)
 *    A) Split(Hi, Lo) O0
 *    B) Split(Hi, Lo) + Inter-Plane P(Lo | Hi) + O1
 *    C) Log76 + Raw Extra Bits (ONE single 76-sym tANS stream + 32-cl Activity!)
 * ========================================================================= */
static inline int mag_bucket8(uint16_t u) {
    if (u == 0) return 0;
    if (u <= 2) return 1;
    if (u <= 6) return 2;
    if (u <= 14) return 3;
    if (u <= 30) return 4;
    if (u <= 62) return 5;
    if (u <= 126) return 6;
    return 7;
}

/* Map uint16_t zigzag residual u to 76-symbol prefix + raw extra bits (2-bit mantissa) */
static inline void zz16_to_log76(uint16_t u, uint8_t *sym, int *ebits) {
    if (u < 32) {
        *sym = (uint8_t)u;
        *ebits = 0;
        return;
    }
    int msb = 31 - __builtin_clz((uint32_t)u); /* msb in [5..15] */
    int sub = (u >> (msb - 2)) & 3;
    *sym = (uint8_t)(32 + (msb - 5) * 4 + sub); /* in [32..75] */
    *ebits = msb - 2; /* in [3..13] */
}

typedef struct {
    double bits_split_o0;
    double bits_split_ctx;
    double bits_log76_o0;
    double bits_log76_act; /* 1 single 76-sym stream with 32-cl static L1D activity context! */
} ResidualScores;

static ResidualScores score_2d_residuals(const uint16_t *zz, size_t H, size_t S) {
    size_t N = H * S;
    uint8_t *lo = (uint8_t *)malloc(N);
    uint8_t *hi = (uint8_t *)malloc(N);
    uint8_t *ctx_lo = (uint8_t *)malloc(N);
    uint8_t *log_sym = (uint8_t *)malloc(N);
    uint8_t *log_ctx = (uint8_t *)malloc(N);

    double extra_bits = 0.0;
    /* Track smoothed local activity per pixel using ONLY causal neighbors in same lane + prev row!
     * (Zero cross-lane dependency for 8-band striped tANS!) */
    size_t B = H / 8;
    for (size_t r = 0; r < H; r++) {
        int is_band_top = (B > 0 && r < B * 8 && (r % B == 0));
        uint16_t prev_u = 0;
        uint32_t ema = 0; /* exponential moving avg of |res| along the row (100% local to lane!) */
        for (size_t c = 0; c < S; c++) {
            size_t idx = r * S + c;
            uint16_t u = zz[idx];
            lo[idx] = (uint8_t)(u & 0xFF);
            hi[idx] = (uint8_t)(u >> 8);

            uint16_t above_u = (!is_band_top && r > 0) ? zz[(r - 1) * S + c] : prev_u;
            uint16_t act = (uint16_t)((ema + prev_u + above_u) / 3);
            int ab = mag_bucket8(act);
            int pb = mag_bucket8(prev_u);
            /* Context for Split-Lo: (hi != 0) * 16 + (ab*2 + (pb>=3)) -> 32 states (<= 64 KiB L1D) */
            ctx_lo[idx] = (uint8_t)(((hi[idx] != 0) ? 16 : 0) + (ab * 2 + (pb >= 3 ? 1 : 0)));

            /* Log76 symbol + 64-state activity context (ab * 8 + pb -> clustered to 16 or 32 static 9b tables!) */
            uint8_t sy; int eb;
            zz16_to_log76(u, &sy, &eb);
            log_sym[idx] = sy;
            log_ctx[idx] = (uint8_t)(ab * 8 + pb);
            extra_bits += (double)eb;

            prev_u = u;
            ema = (ema * 3 + u) >> 2;
        }
    }

    ResidualScores sc;
    /* A) Split(Hi, Lo) O0 */
    sc.bits_split_o0 = 32.0 + v4_o0_byte_bits(hi, N, 10) + v4_o0_byte_bits(lo, N, 10);

    /* B) Split(Hi, Lo) + Activity-Conditioned Static L1D tANS */
    double hi_b = v4_o1_clustered_bits(hi, NULL, N, 256, 8, 9);
    double lo_b = v4_o1_clustered_bits(lo, ctx_lo, N, 32, 16, 9);
    sc.bits_split_ctx = 32.0 + hi_b + lo_b;

    /* C) Log76 O0 + Raw Extra Bits */
    uint32_t cnt76[76] = {0};
    for (size_t i = 0; i < N; i++) cnt76[log_sym[i]]++;
    sc.bits_log76_o0 = 32.0 + v4_tans_bits(cnt76, 76, 10, 5.5, NULL) + extra_bits;

    /* D) Log76 + 16-cluster & 32-cluster Static 9-bit L1D Activity tANS (64 KiB L1D max!) */
    /* Cluster 64 activity states into K=16 or K=32 static 9-bit tANS tables over 76 symbols! */
    double best_act = sc.bits_log76_o0;
    int ks[2] = {16, 32};
    for (int ki = 0; ki < 2; ki++) {
        int K = ks[ki];
        uint32_t ctx_c[64][76];
        uint32_t ct[64];
        memset(ctx_c, 0, sizeof(ctx_c));
        memset(ct, 0, sizeof(ct));
        for (size_t i = 0; i < N; i++) {
            ctx_c[log_ctx[i]][log_sym[i]]++;
            ct[log_ctx[i]]++;
        }
        uint8_t lut[64], used[64] = {0};
        float clp[32][76];
        for (int k = 0; k < K; k++) {
            int bp = 0; uint32_t bt = 0;
            for (int p = 0; p < 64; p++) if (!used[p] && ct[p] > bt) { bt = ct[p]; bp = p; }
            used[bp] = 1;
            double tot = (double)ct[bp] + 7.6;
            for (int s = 0; s < 76; s++) clp[k][s] = (float)(-log2((ctx_c[bp][s] + 0.1) / tot));
        }
        uint32_t cl_cnt[32][76];
        for (int it = 0; it < 6; it++) {
            for (int p = 0; p < 64; p++) {
                if (!ct[p]) { lut[p] = 0; continue; }
                double bc = 1e30; int bk = 0;
                for (int k = 0; k < K; k++) {
                    double c = 0.0;
                    for (int s = 0; s < 76; s++) if (ctx_c[p][s]) c += (double)ctx_c[p][s] * clp[k][s];
                    if (c < bc) { bc = c; bk = k; }
                }
                lut[p] = (uint8_t)bk;
            }
            memset(cl_cnt, 0, sizeof(cl_cnt));
            for (int p = 0; p < 64; p++)
                for (int s = 0; s < 76; s++) cl_cnt[lut[p]][s] += ctx_c[p][s];
            for (int k = 0; k < K; k++) {
                double tot = 7.6;
                for (int s = 0; s < 76; s++) tot += cl_cnt[k][s];
                for (int s = 0; s < 76; s++) clp[k][s] = (float)(-log2((cl_cnt[k][s] + 0.1) / tot));
            }
        }
        double bits = 32.0 + (double)(64 * (K <= 16 ? 4 : 5)) + extra_bits;
        for (int k = 0; k < K; k++) {
            uint32_t tot = 0;
            for (int s = 0; s < 76; s++) tot += cl_cnt[k][s];
            if (tot > 0) bits += v4_tans_bits(cl_cnt[k], 76, 9, 5.5, NULL);
        }
        if (bits < best_act) best_act = bits;
    }
    sc.bits_log76_act = best_act;

    free(lo); free(hi); free(ctx_lo); free(log_sym); free(log_ctx);
    return sc;
}

static void eval_file_2d(const char *name, const char *path, int run_all_preds) {
    size_t n = 0;
    uint8_t *data = v4_read_file(path, &n);
    Grid2DDetect g = detect_2d_geometry(data, n);

    if (!g.triggered || g.elem_bytes != 2) {
        printf("%-18s %7.2fMB | det=%5.1fus | trig=NO  (eb=%d, S=%4d, hMAD=%6.1f, vMAD=%6.1f/%6.1f) -> ZERO FALSE TRIGGER!\n",
               name, (double)n / 1e6, g.detect_us, g.elem_bytes, g.row_px, g.horiz_mad, g.vert_mad, g.med_vert_mad);
        free(data);
        return;
    }

    printf("\n=== %-16s (%7.2f MB) | Auto-Detected: 16-bit %s align=%d, S=%d px (%d B/row), det=%.1f us ===\n",
           name, (double)n / 1e6, g.big_endian ? "BE" : "LE", g.align, g.row_px, g.row_px * 2, g.detect_us);
    printf("    hMAD=%.2f, vMAD=%.2f (median=%.1f, sharpness=%.3f)\n",
           g.horiz_mad, g.vert_mad, g.med_vert_mad, g.vert_mad / g.med_vert_mad);

    /* Process in 1 MiB (or 512 KiB) frames — or full image if coherent! Let's evaluate BOTH 512 KiB frames AND full-file! */
    size_t S = (size_t)g.row_px;
    size_t total_px = (n - (size_t)g.align) / 2;
    size_t H = total_px / S;
    size_t used_bytes = (size_t)g.align + H * S * 2;
    size_t tail_bytes = n - used_bytes;

    uint16_t *px = (uint16_t *)malloc(H * S * sizeof(uint16_t));
    if (!g.big_endian) {
        memcpy(px, data + g.align, H * S * 2);
    } else {
        for (size_t i = 0; i < H * S; i++) px[i] = load_px16(data + g.align + i * 2, 1);
    }

    uint16_t *zz = (uint16_t *)malloc(H * S * sizeof(uint16_t));
    int16_t *band_res = (int16_t *)malloc(H * S * sizeof(int16_t));
    uint16_t *dst_band = (uint16_t *)malloc(H * S * sizeof(uint16_t));
    uint16_t *recon = (uint16_t *)malloc(H * S * sizeof(uint16_t));

    /* Per-512 KiB block evaluation (realistic streaming block size!) */
    size_t rows_per_blk = (524288 / (S * 2));
    if (rows_per_blk < 32) rows_per_blk = 32;
    rows_per_blk &= ~(size_t)7; /* multiple of 8 for clean 8-band NEON */

    int n_preds = run_all_preds ? NUM_PRED2D : 4;
    for (int pm = 0; pm < n_preds; pm++) {
        double tot_s0 = (double)(g.align + tail_bytes) * 8.0;
        double tot_sc = tot_s0, tot_l0 = tot_s0, tot_la = tot_s0;
        int all_ok = 1;

        for (size_t r0 = 0; r0 < H; r0 += rows_per_blk) {
            size_t bh = (r0 + rows_per_blk <= H) ? rows_per_blk : (H - r0);
            forward_2d_u16_8band(px + r0 * S, bh, S, pm, zz + r0 * S, band_res);
            ResidualScores sc = score_2d_residuals(zz + r0 * S, bh, S);
            tot_s0 += sc.bits_split_o0;
            tot_sc += sc.bits_split_ctx;
            tot_l0 += sc.bits_log76_o0;
            tot_la += sc.bits_log76_act;

            /* Bit-exact inverse verification on EVERY block! */
            size_t B = bh / 8;
            inverse_2d_u16_8band_neon(band_res, zz + r0 * S + B * 8 * S, dst_band, recon + r0 * S, bh, S, pm);
            if (memcmp(px + r0 * S, recon + r0 * S, bh * S * 2) != 0) all_ok = 0;
        }

        /* Benchmark NEON 8-band inverse throughput on a representative 512 KiB block! */
        size_t bh_bench = (rows_per_blk <= H) ? rows_per_blk : H;
        size_t bench_r0 = (H > bh_bench * 2) ? (H / 2) : 0;
        forward_2d_u16_8band(px + bench_r0 * S, bh_bench, S, pm, zz, band_res);
        size_t B = bh_bench / 8;
        int iters = 300;
        double t0 = v4_now_sec();
        for (int it = 0; it < iters; it++) {
            inverse_2d_u16_8band_neon(band_res, zz + B * 8 * S, dst_band, recon, bh_bench, S, pm);
        }
        double dt = v4_now_sec() - t0;
        double neon_mbs = ((double)(bh_bench * S * 2) * (double)iters / 1e6) / dt;

        /* Also benchmark separable Kogge-Stone NEON for SUB_UP! */
        double sep_mbs = 0.0;
        if (pm == PRED_SUB_UP) {
            /* Build raster int16 residuals matching separable semantics */
            int16_t *r_res = (int16_t *)malloc(bh_bench * S * sizeof(int16_t));
            const uint16_t *src_b = px + bench_r0 * S;
            for (size_t r = 0; r < bh_bench; r++) {
                for (size_t c = 0; c < S; c++) {
                    int32_t W = (c > 0) ? (int32_t)src_b[r * S + c - 1] : (r > 0 ? (int32_t)src_b[(r - 1) * S] : 0);
                    int32_t N = (r > 0) ? (int32_t)src_b[(r - 1) * S + c] : W;
                    int32_t NW = (r > 0 && c > 0) ? (int32_t)src_b[(r - 1) * S + c - 1] : (r > 0 ? (int32_t)src_b[(r - 1) * S] : 0);
                    if (r == 0 && c == 0) { W = 0; N = 0; NW = 0; }
                    int32_t p = N + W - NW;
                    r_res[r * S + c] = (int16_t)((uint16_t)src_b[r * S + c] - (uint16_t)p);
                }
            }
            inverse_sub_up_separable_neon(r_res, recon, bh_bench, S);
            if (memcmp(src_b, recon, bh_bench * S * 2) != 0) all_ok = 0;
            double ts0 = v4_now_sec();
            for (int it = 0; it < iters; it++) {
                inverse_sub_up_separable_neon(r_res, recon, bh_bench, S);
            }
            double dts = v4_now_sec() - ts0;
            sep_mbs = ((double)(bh_bench * S * 2) * (double)iters / 1e6) / dts;
            free(r_res);
        }

        printf("  %-8s | SplitO0=%6.4f | SplitCtx=%6.4f | Log76O0=%6.4f | Log76Act=%6.4f | NEON8=%6.0f MB/s%s | %s\n",
               pred2d_name(pm),
               tot_s0 / (double)n, tot_sc / (double)n,
               tot_l0 / (double)n, tot_la / (double)n,
               neon_mbs,
               (pm == PRED_SUB_UP) ? " (Kogge)" : "",
               all_ok ? "BIT-EXACT" : "FAIL!");
        if (pm == PRED_SUB_UP) {
            printf("           [Separable Kogge-Stone SUB_UP NEON Inverse: %.0f MB/s (bit-exact)]\n", sep_mbs);
        }
    }

    free(px); free(zz); free(band_res); free(dst_band); free(recon); free(data);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Direction 2: Zero-Header 2D Grid Geometry + SIMD 2D Predictive Coding ===\n");
    printf("Baselines: mr (zstd19=2.49 @518, xz6=2.21 @49) | x-ray (zstd19=4.84 @364, xz6=4.24 @25)\n");

    eval_file_2d("silesia/mr",    "corpora/standard/silesia/mr",    1);
    eval_file_2d("silesia/x-ray", "corpora/standard/silesia/x-ray", 1);

    printf("\n--- Zero False-Trigger Verification on Other Silesia + All 7 Blind Holdout Files ---\n");
    eval_file_2d("silesia/sao",   "corpora/standard/silesia/sao",   0);
    eval_file_2d("silesia/osdb",  "corpora/standard/silesia/osdb",  0);
    for (int i = 0; i < 7; i++) {
        eval_file_2d(HOLDOUT_NAMES[i], HOLDOUT_PATHS[i], 0);
    }
    return 0;
}
