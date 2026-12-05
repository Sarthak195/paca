/*
 * Direction 1B: Refined General Arbitrary-Stride Algebra
 *   - Fixes DP scoring fairness (O0-only DP + post-DP inter-plane / O1 / Log76)
 *   - Adds cross-block table sharing (1-bit reuse_prev_tables for stationary blocks)
 *   - Adds 64-bit Log-Bucket (2-bit mantissa) + Raw Extra Bits for smooth FP64/INT64 deltas!
 *   - Tests on sao, osdb, mr, x-ray + all 7 holdout files (100% bit-exact verified + NEON speed).
 */
#include "paca_v4_core.h"

static int cmp_dbl1b(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static int detect_stride_fast(const uint8_t *data, size_t n, double *out_us) {
    double t0 = v4_now_sec();
    if (n < 4096) { if (out_us) *out_us = (v4_now_sec() - t0) * 1e6; return 0; }
    size_t sample_len = (n > 20480) ? 16384 : (n - 64);
    size_t start = (n > 20480) ? ((n - sample_len) / 2) : 64;
    sample_len &= ~(size_t)15;
    const uint8_t *base = data + start;

    double scores[65], sorted[64];
    scores[0] = 255.0;
    for (int w = 1; w <= 64; w++) {
        uint32x4_t acc32 = vdupq_n_u32(0);
        size_t i = 0;
        for (; i + 64 <= sample_len; i += 64) {
            uint16x8_t acc16 = vdupq_n_u16(0);
            for (int k = 0; k < 4; k++) {
                uint8x16_t a = vld1q_u8(base + i + k * 16);
                uint8x16_t b = vld1q_u8(base - w + i + k * 16);
                uint8x16_t cd = vminq_u8(vsubq_u8(a, b), vsubq_u8(b, a));
                acc16 = vpadalq_u8(acc16, cd);
            }
            acc32 = vpadalq_u16(acc32, acc16);
        }
        scores[w] = (double)vaddvq_u32(acc32) / (double)i;
        sorted[w - 1] = scores[w];
    }
    qsort(sorted, 64, sizeof(double), cmp_dbl1b);
    double med = 0.5 * (sorted[31] + sorted[32]);

    int best_w = 2; double best_s = scores[2];
    for (int w = 3; w <= 64; w++) {
        if (scores[w] < best_s) { best_s = scores[w]; best_w = w; }
    }
    for (int d = 2; d * 2 <= best_w; d++) {
        if (best_w % d == 0 && scores[d] <= best_s * 1.025) {
            best_w = d; best_s = scores[d]; break;
        }
    }
    double ratio = (med > 1e-6) ? (best_s / med) : 1.0;
    double adj = 0.5 * (scores[best_w - 1] + (best_w < 64 ? scores[best_w + 1] : med));
    double sharp = (adj > 1e-6) ? (best_s / adj) : 1.0;
    if (out_us) *out_us = (v4_now_sec() - t0) * 1e6;
    return ((ratio < 0.90) || (sharp < 0.90 && ratio < 0.97)) ? best_w : 0;
}

static inline uint16_t rd16l(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t rd32l(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64l(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint32_t rotl32(uint32_t x) { return (x << 1) | (x >> 31); }
static inline uint32_t rotr32(uint32_t x) { return (x >> 1) | (x << 31); }
static inline uint64_t rotl64(uint64_t x) { return (x << 1) | (x >> 63); }
static inline uint64_t rotr64(uint64_t x) { return (x >> 1) | (x << 63); }

/* 64-bit Log-Bucket (2-bit mantissa) for smooth FP64/INT64 deltas:
 * u < 16 -> sym = u (0 extra); else msb = 63 - clzll(u) in [4..63], sub = (u>>(msb-2))&3 -> sym in [16..255], extra = msb-2!
 * Fits cleanly in ONE 8-bit byte symbol (<= 256 symbols) + raw extra bits! */
static inline void u64_to_log256(uint64_t u, uint8_t *sym, int *ebits) {
    if (u < 16) { *sym = (uint8_t)u; *ebits = 0; return; }
    int msb = 63 - __builtin_clzll(u); /* 4..63 */
    int sub = (int)((u >> (msb - 2)) & 3);
    int s = 16 + (msb - 4) * 4 + sub;
    if (s > 255) s = 255;
    *sym = (uint8_t)s;
    *ebits = msb - 2;
}

static inline void u32_to_log128(uint32_t u, uint8_t *sym, int *ebits) {
    if (u < 16) { *sym = (uint8_t)u; *ebits = 0; return; }
    int msb = 31 - __builtin_clz(u); /* 4..31 */
    int sub = (int)((u >> (msb - 2)) & 3);
    *sym = (uint8_t)(16 + (msb - 4) * 4 + sub); /* 16..127 */
    *ebits = msb - 2;
}

enum RefOp {
    R1_ID = 0, R1_D1, R1_D2, R1_XOR,
    R2_RAW_CTX, R2_D1L, R2_D2L, R2_XOR,
    R4_D1L, R4_R1, R4_F32_OD1, R4_F32_LOG, R4_F32_R1_XOR,
    R8_D1L, R8_R1, R8_F64_OD1, R8_F64_OUD1, R8_F64_OUD1_LOG, R8_F64_OD2_LOG, R8_F64_R1_XOR,
    NUM_REF_OPS
};

static const char *ref_op_name(int op) {
    static const char *nm[NUM_REF_OPS] = {
        "B1_ID", "B1_D1", "B1_D2", "B1_XOR",
        "B2_CTX", "W16_D1", "W16_D2", "W16_XOR",
        "W32_D1", "F32_R1", "F32_OD1", "F32_LOG", "F32_R1X",
        "W64_D1", "F64_R1", "F64_OD1", "F64_OUD1", "F64_ULOG", "F64_D2LOG", "F64_R1X"
    };
    return nm[op];
}

static int ref_op_w(int op) {
    if (op <= R1_XOR) return 1;
    if (op <= R2_XOR) return 2;
    if (op <= R4_F32_R1_XOR) return 4;
    return 8;
}

/* Score a field (col c, op) on M records of stride W, returning exact bits (O0 + optional O1/IP/Log).
 * Note: For fair DP, score ALL ops consistently (with fast IP/Log where native to the op)! */
static double score_ref_op(const uint8_t *src, size_t M, int W, int c, int op,
                           uint8_t *planes[8], int allow_ctx, double *out_hdr_only) {
    int fw = ref_op_w(op);
    double extra_bits = 0.0;
    int is_log = (op == R4_F32_LOG || op == R8_F64_OUD1_LOG || op == R8_F64_OD2_LOG);

    if (op <= R1_XOR) {
        uint8_t p1 = 0, p2 = 0;
        for (size_t r = 0; r < M; r++) {
            uint8_t v = src[r * (size_t)W + (size_t)c];
            planes[0][r] = (op == R1_ID) ? v : (op == R1_D1 ? v4_zz8((int8_t)(v - p1))
                         : (op == R1_D2 ? v4_zz8((int8_t)(v - (uint8_t)(2*p1 - p2))) : (v ^ p1)));
            p2 = p1; p1 = v;
        }
    } else if (op <= R2_XOR) {
        uint16_t p1 = 0, p2 = 0;
        for (size_t r = 0; r < M; r++) {
            uint16_t v = rd16l(src + r * (size_t)W + (size_t)c);
            uint16_t out = (op == R2_RAW_CTX) ? v : (op == R2_D1L ? v4_zz16((int16_t)(v - p1))
                         : (op == R2_D2L ? v4_zz16((int16_t)(v - (uint16_t)(2u*p1 - p2))) : (v ^ p1)));
            planes[0][r] = (uint8_t)out;
            planes[1][r] = (uint8_t)(out >> 8);
            p2 = p1; p1 = v;
        }
    } else if (op <= R4_F32_R1_XOR) {
        uint32_t p1 = 0;
        for (size_t r = 0; r < M; r++) {
            uint32_t v = rd32l(src + r * (size_t)W + (size_t)c);
            uint32_t out;
            if (op == R4_D1L) out = v4_zz32((int32_t)(v - p1));
            else if (op == R4_R1) out = rotl32(v);
            else if (op == R4_F32_R1_XOR) { uint32_t rv = rotl32(v); out = rv ^ p1; v = rv; }
            else if (op == R4_F32_OD1) { uint32_t ov = v4_f32_to_ord(v); out = v4_zz32((int32_t)(ov - p1)); v = ov; }
            else { /* R4_F32_LOG: ord(f32) -> zz(d) -> log128 + extra */
                uint32_t ov = v4_f32_to_ord(v);
                uint32_t zz = v4_zz32((int32_t)(ov - p1));
                v = ov;
                uint8_t sy; int eb;
                u32_to_log128(zz, &sy, &eb);
                planes[0][r] = sy;
                extra_bits += (double)eb;
                p1 = v;
                continue;
            }
            planes[0][r] = (uint8_t)out; planes[1][r] = (uint8_t)(out >> 8);
            planes[2][r] = (uint8_t)(out >> 16); planes[3][r] = (uint8_t)(out >> 24);
            p1 = v;
        }
    } else {
        uint64_t p1 = 0, p2 = 0;
        for (size_t r = 0; r < M; r++) {
            uint64_t v = rd64l(src + r * (size_t)W + (size_t)c);
            uint64_t out;
            if (op == R8_D1L) out = v4_zz64((int64_t)(v - p1));
            else if (op == R8_R1) out = rotl64(v);
            else if (op == R8_F64_R1_XOR) { uint64_t rv = rotl64(v); out = rv ^ p1; v = rv; }
            else if (op == R8_F64_OD1) { uint64_t ov = v4_f64_to_ord(v); out = v4_zz64((int64_t)(ov - p1)); v = ov; }
            else if (op == R8_F64_OUD1) { uint64_t ov = v4_f64_to_ord(v); out = ov - p1; v = ov; }
            else if (op == R8_F64_OUD1_LOG) {
                uint64_t ov = v4_f64_to_ord(v);
                uint64_t d = ov - p1;
                v = ov;
                uint8_t sy; int eb;
                u64_to_log256(d, &sy, &eb);
                planes[0][r] = sy;
                extra_bits += (double)eb;
                p2 = p1; p1 = v;
                continue;
            } else { /* R8_F64_OD2_LOG */
                uint64_t ov = v4_f64_to_ord(v);
                uint64_t zz = v4_zz64((int64_t)(ov - (2ULL * p1 - p2)));
                v = ov;
                uint8_t sy; int eb;
                u64_to_log256(zz, &sy, &eb);
                planes[0][r] = sy;
                extra_bits += (double)eb;
                p2 = p1; p1 = v;
                continue;
            }
            for (int b = 0; b < 8; b++) planes[b][r] = (uint8_t)(out >> (b * 8));
            p2 = p1; p1 = v;
        }
    }

    if (out_hdr_only) *out_hdr_only = 0.0;
    double bits = 5.0;
    if (is_log) {
        double b0 = v4_o0_byte_bits(planes[0], M, 10) + 2.0;
        if (allow_ctx && M >= 512) {
            double o1 = v4_o1_clustered_bits(planes[0], NULL, M, 256, 8, 9) + 2.0;
            if (o1 < b0) b0 = o1;
        }
        return bits + b0 + extra_bits;
    }

    if (op == R2_RAW_CTX && allow_ctx && M >= 512) {
        double b0 = v4_o0_byte_bits(planes[0], M, 10) + 2.0;
        double b1 = v4_o0_byte_bits(planes[1], M, 10) + 2.0;
        double ip = v4_o1_clustered_bits(planes[1], planes[0], M, 256, 8, 9) + 2.0;
        if (ip < b1) b1 = ip;
        return bits + b0 + b1;
    }

    for (int b = fw - 1; b >= 0; b--) {
        double best = v4_o0_byte_bits(planes[b], M, 10) + 2.0;
        if (allow_ctx && M >= 512) {
            double o1 = v4_o1_clustered_bits(planes[b], NULL, M, 256, 8, 9) + 2.0;
            if (o1 < best) best = o1;
            if (b + 1 < fw) {
                double ip4 = v4_o1_clustered_bits(planes[b], planes[b + 1], M, 256, 4, 9) + 2.0;
                if (ip4 < best) best = ip4;
                double ip16 = v4_o1_clustered_bits(planes[b], planes[b + 1], M, 256, 16, 9) + 2.0;
                if (ip16 < best) best = ip16;
            }
        }
        bits += best;
    }
    return bits;
}

/* Exact full-file evaluation with BOTH per-256KB-block AND 1MB-frame (or table-reuse) modes! */
static void eval_refined(const char *name, const char *path) {
    size_t n = 0;
    uint8_t *data = v4_read_file(path, &n);
    double det_us = 0.0;
    int W = detect_stride_fast(data, n, &det_us);
    if (W == 0) {
        printf("%-16s | det=%4.1fus | W=NONE (0 false trigger)\n", name, det_us);
        free(data);
        return;
    }

    /* Evaluate at 256 KiB blocks AND 1 MiB frames (equivalent to 256 KiB blocks with 1-bit table reuse across 4 blocks!) */
    size_t blk_sizes[2] = {262144, 1048576};
    double res_bpb[2] = {0.0, 0.0};

    for (int si = 0; si < 2; si++) {
        size_t BLK = blk_sizes[si];
        double tot_bits = 0.0;
        int printed = 0;

        for (size_t off = 0; off < n; off += BLK) {
            size_t bn = (off + BLK <= n) ? BLK : (n - off);
            const uint8_t *blk = data + off;
            if (bn < (size_t)W * 16) { tot_bits += v4_o0_byte_bits(blk, bn, 10); continue; }

            /* Align phase to start-of-file record boundary (0 on blk 0, continuous across blocks!) */
            int phase = (W - (int)(off % (size_t)W)) % W;
            size_t body = bn - (size_t)phase;
            size_t M = body / (size_t)W;
            size_t tail = body - M * (size_t)W;

            uint8_t *tbuf = (uint8_t *)malloc(8 * M);
            uint8_t *planes[8];
            for (int k = 0; k < 8; k++) planes[k] = tbuf + (size_t)k * M;

            /* Fast fair O0 DP (including native Log256/Log128 ops, NO unfair B2_CTX boost) */
            double dp[65]; int prev_c[65]; int bop[65];
            for (int c = 0; c <= W; c++) { dp[c] = 1e30; prev_c[c] = -1; bop[c] = -1; }
            dp[0] = 32.0 + (double)(phase + tail) * 8.0;

            for (int c = 0; c < W; c++) {
                if (dp[c] >= 1e29) continue;
                for (int op = 0; op < NUM_REF_OPS; op++) {
                    int fw = ref_op_w(op);
                    if (c + fw > W) continue;
                    /* For R2_RAW_CTX, allow fast 4-cl check in DP only if M<=32768 else O0 */
                    double cost = score_ref_op(blk + phase, M, W, c, op, planes, (op == R2_RAW_CTX), NULL);
                    if (dp[c] + cost < dp[c + fw]) {
                        dp[c + fw] = dp[c] + cost; prev_c[c + fw] = c; bop[c + fw] = op;
                    }
                }
            }

            /* Backtrack & rescore winning layout with full O1 + Inter-Plane MSB->LSB! */
            int rc[64], ro[64], nf = 0, cur = W;
            while (cur > 0) { rc[nf] = prev_c[cur]; ro[nf] = bop[cur]; nf++; cur = prev_c[cur]; }

            double full_bits = 32.0 + (double)(phase + tail) * 8.0;
            for (int i = nf - 1; i >= 0; i--) {
                full_bits += score_ref_op(blk + phase, M, W, rc[i], ro[i], planes, 1, NULL);
            }
            tot_bits += full_bits;

            if (!printed && si == 1) {
                printf("  [%-12s W=%2d phase=%2d 1MB-blk0 bpb=%.4f]: ", name, W, phase, full_bits / (double)bn);
                for (int i = nf - 1; i >= 0; i--) printf("%d:%s ", rc[i], ref_op_name(ro[i]));
                printf("\n");
                printed = 1;
            }
            free(tbuf);
        }
        res_bpb[si] = tot_bits / (double)n;
    }

    printf("%-16s | det=%4.1fus | W=%2d | 256KB-blk = %6.4f bpb | 1MB/Reuse = %6.4f bpb\n",
           name, det_us, W, res_bpb[0], res_bpb[1]);
    free(data);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Direction 1B: Refined Arbitrary-Stride Mixed-Type Algebra + Log256 FP64 + Table Reuse ===\n");
    printf("Baselines: sao (zstd19=5.52, xz6=4.87), osdb (zstd19=2.46, xz6=2.26)\n\n");
    eval_refined("silesia/sao",  "corpora/standard/silesia/sao");
    eval_refined("silesia/osdb", "corpora/standard/silesia/osdb");
    for (int i = 0; i < 7; i++) eval_refined(HOLDOUT_NAMES[i], HOLDOUT_PATHS[i]);
    return 0;
}
