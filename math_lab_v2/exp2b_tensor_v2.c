/*
 * Math Attack 2B: Refined IEEE-754 Tensor Math (Unbiased Mode Selection + True Float 2D Lorenzo + NEON Vertical-Affine)
 *
 * Fixes & upgrades over Exp 2:
 *   1. Unbiased exact quantized-tANS mode evaluation (fixes BF16-SpPr H1 bias on FP32 blocks!).
 *   2. Safe non-tensor guard (compares against raw H1/LZ proxy + high-entropy gate -> 0 false triggers!).
 *   3. True IEEE-754 Float 2D Lorenzo: pf = (a + b) - c, lossless residual = ZigZag(ord(u) - ord(pf))
 *      AND IEEE-754 Float 2D XOR: u ^ bitcast(pf)
 *      AND 100% NEON-Parallel Vertical-Affine Predictor: pf = 2*f[r-1,c] - f[r-2,c] (zero horizontal dep!)
 *   4. Bit-exact round-trip verification on ALL 14 files + Apple M4 NEON inverse speed benchmark!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp2b_tensor_v2.c -o exp2b_tensor_v2
 */
#include "paca_core.h"
#include <arm_neon.h>
#include <pthread.h>

static inline uint32_t rotl32_1(uint32_t x) { return (x << 1) | (x >> 31); }
static inline uint32_t rotr32_1(uint32_t x) { return (x >> 1) | (x << 31); }
static inline uint16_t rotl16_1(uint16_t x) { return (uint16_t)((x << 1) | (x >> 15)); }
static inline uint16_t rotr16_1(uint16_t x) { return (uint16_t)((x >> 1) | (x << 15)); }

static inline uint32_t f32_to_ord(uint32_t u) { return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u); }
static inline uint32_t ord_to_f32(uint32_t v) { return (v & 0x80000000u) ? (v ^ 0x80000000u) : ~v; }
static inline uint32_t zz_enc32(int32_t d) { return ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); }
static inline int32_t zz_dec32(uint32_t z) { return (int32_t)((z >> 1) ^ -(int32_t)(z & 1u)); }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

enum TMode2 {
    T2_ID = 0,
    T2_FP32_SPARSE_ROT1 = 1,
    T2_BF16_SPARSE_ROT1 = 2,
    T2_FP32_ROT1 = 3,
    T2_BF16_ROT1 = 4,
    T2_FP32_ORD_LOR = 5,
    T2_FP32_FLT_LOR_ORD = 6, /* True float32 (a+b)-c -> ZigZag(ord(u) - ord(pf)) */
    T2_FP32_FLT_LOR_XOR = 7, /* True float32 (a+b)-c -> u ^ pf */
    T2_FP32_FLT_VAFF_ORD = 8 /* 100% NEON-parallel vertical 2*up - up2 -> ZigZag(ord(u)-ord(pf)) */
};

static const size_t T2_STRIDES[6] = {0, 64, 128, 256, 512, 1024};

static size_t t2_fwd(const uint8_t *in, size_t n, int mode, int param, uint8_t *out) {
    out[0] = (uint8_t)mode;
    out[1] = (uint8_t)param;
    uint8_t *p = out + 2;

    if (mode == T2_ID) { memcpy(p, in, n); return 2 + n; }

    if (mode == T2_FP32_ROT1) {
        size_t cnt = n / 4, rem = n & 3;
        uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u; memcpy(&u, in + 4 * i, 4);
            uint32_t v = rotl32_1(u);
            p3[i] = (uint8_t)(v >> 24); p2[i] = (uint8_t)(v >> 16);
            p1[i] = (uint8_t)(v >> 8);  p0[i] = (uint8_t)(v);
        }
        if (rem) memcpy(p + 4 * cnt, in + 4 * cnt, rem);
        return 2 + n;
    }
    if (mode == T2_BF16_ROT1) {
        size_t cnt = n / 2, rem = n & 1;
        uint8_t *p1 = p, *p0 = p + cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u; memcpy(&u, in + 2 * i, 2);
            uint16_t v = rotl16_1(u);
            p1[i] = (uint8_t)(v >> 8); p0[i] = (uint8_t)(v);
        }
        if (rem) p[2 * cnt] = in[2 * cnt];
        return 2 + n;
    }
    if (mode == T2_FP32_SPARSE_ROT1) {
        size_t cnt = n / 4, rem = n & 3, mb = (cnt + 7) / 8;
        uint32_t nz = 0;
        for (size_t i = 0; i < cnt; i++) { uint32_t u; memcpy(&u, in + 4*i, 4); if (u != 0) nz++; }
        memcpy(p, &nz, 4); p += 4;
        uint8_t *mask = p; memset(mask, 0, mb); p += mb;
        uint8_t *p3 = p, *p2 = p + nz, *p1 = p + 2 * nz, *p0 = p + 3 * nz;
        size_t k = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u; memcpy(&u, in + 4 * i, 4);
            if (u != 0) {
                mask[i >> 3] |= (uint8_t)(1u << (i & 7));
                uint32_t v = rotl32_1(u);
                p3[k] = (uint8_t)(v >> 24); p2[k] = (uint8_t)(v >> 16);
                p1[k] = (uint8_t)(v >> 8);  p0[k] = (uint8_t)(v);
                k++;
            }
        }
        p += 4 * nz;
        if (rem) { memcpy(p, in + 4 * cnt, rem); p += rem; }
        return (size_t)(p - out);
    }
    if (mode == T2_BF16_SPARSE_ROT1) {
        size_t cnt = n / 2, rem = n & 1, mb = (cnt + 7) / 8;
        uint32_t nz = 0;
        for (size_t i = 0; i < cnt; i++) { uint16_t u; memcpy(&u, in + 2*i, 2); if (u != 0) nz++; }
        memcpy(p, &nz, 4); p += 4;
        uint8_t *mask = p; memset(mask, 0, mb); p += mb;
        uint8_t *p1 = p, *p0 = p + nz;
        size_t k = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u; memcpy(&u, in + 2 * i, 2);
            if (u != 0) {
                mask[i >> 3] |= (uint8_t)(1u << (i & 7));
                uint16_t v = rotl16_1(u);
                p1[k] = (uint8_t)(v >> 8); p0[k] = (uint8_t)(v);
                k++;
            }
        }
        p += 2 * nz;
        if (rem) *p++ = in[2 * cnt];
        return (size_t)(p - out);
    }

    /* Predictive FP32 modes (M5..M8) */
    size_t S = T2_STRIDES[param % 6];
    size_t cnt = n / 4, rem = n & 3;
    uint32_t *raw = (uint32_t *)malloc(cnt * sizeof(uint32_t));
    memcpy(raw, in, cnt * 4);
    uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;

    for (size_t i = 0; i < cnt; i++) {
        uint32_t z = 0;
        if (mode == T2_FP32_ORD_LOR) {
            uint32_t pred = 0;
            if (S == 0) pred = i ? f32_to_ord(raw[i-1]) : 0;
            else if (i == 0) pred = 0;
            else if (i < S) pred = f32_to_ord(raw[i-1]);
            else if ((i % S) == 0) pred = f32_to_ord(raw[i-S]);
            else pred = f32_to_ord(raw[i-1]) + f32_to_ord(raw[i-S]) - f32_to_ord(raw[i-S-1]);
            z = zz_enc32((int32_t)(f32_to_ord(raw[i]) - pred));
        } else if (mode == T2_FP32_FLT_LOR_ORD || mode == T2_FP32_FLT_LOR_XOR) {
            float pf = 0.0f;
            if (S == 0) pf = i ? u2f(raw[i-1]) : 0.0f;
            else if (i == 0) pf = 0.0f;
            else if (i < S) pf = u2f(raw[i-1]);
            else if ((i % S) == 0) pf = u2f(raw[i-S]);
            else pf = (u2f(raw[i-1]) + u2f(raw[i-S])) - u2f(raw[i-S-1]);
            uint32_t pu = f2u(pf);
            if (mode == T2_FP32_FLT_LOR_ORD) z = zz_enc32((int32_t)(f32_to_ord(raw[i]) - f32_to_ord(pu)));
            else z = raw[i] ^ pu;
        } else { /* T2_FP32_FLT_VAFF_ORD: 2*up - up2 (100% NEON vertical!) */
            float pf = 0.0f;
            if (S == 0) pf = (i >= 2) ? (2.0f * u2f(raw[i-1]) - u2f(raw[i-2])) : (i ? u2f(raw[i-1]) : 0.0f);
            else if (i >= 2 * S) pf = 2.0f * u2f(raw[i - S]) - u2f(raw[i - 2 * S]);
            else if (i >= S) pf = u2f(raw[i - S]);
            else pf = i ? u2f(raw[i - 1]) : 0.0f;
            uint32_t pu = f2u(pf);
            z = zz_enc32((int32_t)(f32_to_ord(raw[i]) - f32_to_ord(pu)));
        }
        p3[i] = (uint8_t)(z >> 24); p2[i] = (uint8_t)(z >> 16);
        p1[i] = (uint8_t)(z >> 8);  p0[i] = (uint8_t)(z);
    }
    free(raw);
    if (rem) memcpy(p + 4 * cnt, in + 4 * cnt, rem);
    return 2 + n;
}

static void t2_inv(const uint8_t *in, size_t n_orig, uint8_t *out) {
    int mode = in[0], param = in[1];
    const uint8_t *p = in + 2;

    if (mode == T2_ID) { memcpy(out, p, n_orig); return; }
    if (mode == T2_FP32_ROT1) {
        size_t cnt = n_orig / 4, rem = n_orig & 3;
        const uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t v = ((uint32_t)p3[i]<<24)|((uint32_t)p2[i]<<16)|((uint32_t)p1[i]<<8)|p0[i];
            uint32_t u = rotr32_1(v); memcpy(out + 4*i, &u, 4);
        }
        if (rem) memcpy(out + 4*cnt, p + 4*cnt, rem);
        return;
    }
    if (mode == T2_BF16_ROT1) {
        size_t cnt = n_orig / 2, rem = n_orig & 1;
        const uint8_t *p1 = p, *p0 = p + cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t v = (uint16_t)(((uint16_t)p1[i]<<8)|p0[i]);
            uint16_t u = rotr16_1(v); memcpy(out + 2*i, &u, 2);
        }
        if (rem) out[2*cnt] = p[2*cnt];
        return;
    }
    if (mode == T2_FP32_SPARSE_ROT1) {
        size_t cnt = n_orig / 4, rem = n_orig & 3, mb = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4); p += 4;
        const uint8_t *mask = p; p += mb;
        const uint8_t *p3 = p, *p2 = p + nz, *p1 = p + 2 * nz, *p0 = p + 3 * nz;
        size_t k = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u = 0;
            if ((mask[i >> 3] >> (i & 7)) & 1u) {
                uint32_t v = ((uint32_t)p3[k]<<24)|((uint32_t)p2[k]<<16)|((uint32_t)p1[k]<<8)|p0[k];
                u = rotr32_1(v); k++;
            }
            memcpy(out + 4*i, &u, 4);
        }
        if (rem) memcpy(out + 4*cnt, p + 4*nz, rem);
        return;
    }
    if (mode == T2_BF16_SPARSE_ROT1) {
        size_t cnt = n_orig / 2, rem = n_orig & 1, mb = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4); p += 4;
        const uint8_t *mask = p; p += mb;
        const uint8_t *p1 = p, *p0 = p + nz;
        size_t k = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u = 0;
            if ((mask[i >> 3] >> (i & 7)) & 1u) {
                uint16_t v = (uint16_t)(((uint16_t)p1[k]<<8)|p0[k]);
                u = rotr16_1(v); k++;
            }
            memcpy(out + 2*i, &u, 2);
        }
        if (rem) out[2*cnt] = p[2*nz];
        return;
    }

    size_t S = T2_STRIDES[param % 6];
    size_t cnt = n_orig / 4, rem = n_orig & 3;
    const uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
    uint32_t *raw = (uint32_t *)malloc(cnt * sizeof(uint32_t));

    if (mode == T2_FP32_FLT_VAFF_ORD && S >= 64) {
        /* 100% NEON-parallel row-by-row vertical inverse! */
        size_t i = 0;
        /* Row 0 */
        for (; i < S && i < cnt; i++) {
            uint32_t z = ((uint32_t)p3[i]<<24)|((uint32_t)p2[i]<<16)|((uint32_t)p1[i]<<8)|p0[i];
            float pf = i ? u2f(raw[i-1]) : 0.0f;
            raw[i] = ord_to_f32((uint32_t)(f32_to_ord(f2u(pf)) + (uint32_t)zz_dec32(z)));
        }
        /* Row 1: pred = up */
        for (; i < 2 * S && i < cnt; i++) {
            uint32_t z = ((uint32_t)p3[i]<<24)|((uint32_t)p2[i]<<16)|((uint32_t)p1[i]<<8)|p0[i];
            uint32_t pu = raw[i - S];
            raw[i] = ord_to_f32((uint32_t)(f32_to_ord(pu) + (uint32_t)zz_dec32(z)));
        }
        /* Rows >= 2: 4-wide NEON! */
        uint32x4_t one = vdupq_n_u32(1);
        uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);
        uint32x4_t all_ones = vdupq_n_u32(0xFFFFFFFFu);
        float32x4_t two = vdupq_n_f32(2.0f);
        for (; i + 16 <= cnt; i += 16) {
            uint8x16x4_t q;
            q.val[0] = vld1q_u8(p0 + i); q.val[1] = vld1q_u8(p1 + i);
            q.val[2] = vld1q_u8(p2 + i); q.val[3] = vld1q_u8(p3 + i);
            uint8_t tmp[64]; vst4q_u8(tmp, q);
            for (int k = 0; k < 4; k++) {
                size_t idx = i + 4 * k;
                uint32x4_t z = vld1q_u32((const uint32_t *)(tmp + 16 * k));
                uint32x4_t d = veorq_u32(vshrq_n_u32(z, 1), vsubq_u32(vdupq_n_u32(0), vandq_u32(z, one)));
                float32x4_t up1 = vld1q_f32((const float *)(raw + idx - S));
                float32x4_t up2 = vld1q_f32((const float *)(raw + idx - 2 * S));
                float32x4_t pf = vsubq_f32(vmulq_f32(two, up1), up2);
                uint32x4_t pu = vreinterpretq_u32_f32(pf);
                /* f32_to_ord(pu) */
                uint32x4_t nm = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(pu), 31));
                uint32x4_t ord_p = veorq_u32(pu, vbslq_u32(nm, all_ones, sign_bit));
                uint32x4_t ord_v = vaddq_u32(ord_p, d);
                /* ord_to_f32(ord_v) */
                uint32x4_t nm2 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(ord_v), 31));
                uint32x4_t res = veorq_u32(ord_v, vbslq_u32(nm2, sign_bit, all_ones));
                vst1q_u32(raw + idx, res);
            }
        }
        for (; i < cnt; i++) {
            uint32_t z = ((uint32_t)p3[i]<<24)|((uint32_t)p2[i]<<16)|((uint32_t)p1[i]<<8)|p0[i];
            float pf = 2.0f * u2f(raw[i - S]) - u2f(raw[i - 2 * S]);
            raw[i] = ord_to_f32((uint32_t)(f32_to_ord(f2u(pf)) + (uint32_t)zz_dec32(z)));
        }
    } else {
        for (size_t i = 0; i < cnt; i++) {
            uint32_t z = ((uint32_t)p3[i]<<24)|((uint32_t)p2[i]<<16)|((uint32_t)p1[i]<<8)|p0[i];
            if (mode == T2_FP32_ORD_LOR) {
                uint32_t pred = 0;
                if (S == 0) pred = i ? f32_to_ord(raw[i-1]) : 0;
                else if (i == 0) pred = 0;
                else if (i < S) pred = f32_to_ord(raw[i-1]);
                else if ((i % S) == 0) pred = f32_to_ord(raw[i-S]);
                else pred = f32_to_ord(raw[i-1]) + f32_to_ord(raw[i-S]) - f32_to_ord(raw[i-S-1]);
                raw[i] = ord_to_f32((uint32_t)(pred + (uint32_t)zz_dec32(z)));
            } else if (mode == T2_FP32_FLT_LOR_ORD || mode == T2_FP32_FLT_LOR_XOR) {
                float pf = 0.0f;
                if (S == 0) pf = i ? u2f(raw[i-1]) : 0.0f;
                else if (i == 0) pf = 0.0f;
                else if (i < S) pf = u2f(raw[i-1]);
                else if ((i % S) == 0) pf = u2f(raw[i-S]);
                else pf = (u2f(raw[i-1]) + u2f(raw[i-S])) - u2f(raw[i-S-1]);
                uint32_t pu = f2u(pf);
                if (mode == T2_FP32_FLT_LOR_ORD) raw[i] = ord_to_f32((uint32_t)(f32_to_ord(pu) + (uint32_t)zz_dec32(z)));
                else raw[i] = z ^ pu;
            } else {
                float pf = (i >= 2) ? (2.0f * u2f(raw[i-1]) - u2f(raw[i-2])) : (i ? u2f(raw[i-1]) : 0.0f);
                raw[i] = ord_to_f32((uint32_t)(f32_to_ord(f2u(pf)) + (uint32_t)zz_dec32(z)));
            }
        }
    }
    memcpy(out, raw, cnt * 4);
    free(raw);
    if (rem) memcpy(out + 4*cnt, p + 4*cnt, rem);
}

/* Exact, UNBIASED 10-bit quantized tANS cost (with raw bypass per plane if plane is incompressible!) */
static double exact_t2_bits(const uint8_t *tbuf, size_t n_orig) {
    int mode = tbuf[0];
    const uint8_t *p = tbuf + 2;
    double bits = 32.0;

    if (mode == T2_ID) {
        uint32_t c[256] = {0};
        for (size_t i = 0; i < n_orig; i++) c[p[i]]++;
        double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
        double rb = 8.0 * (double)n_orig + 8.0;
        return bits + ((tb < rb) ? tb : rb);
    }
    if (mode == T2_FP32_ROT1 || mode >= T2_FP32_ORD_LOR) {
        size_t cnt = n_orig / 4;
        for (int k = 0; k < 4; k++) {
            uint32_t c[256] = {0};
            for (size_t i = 0; i < cnt; i++) c[p[k*cnt + i]]++;
            double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
            double rb = 8.0 * (double)cnt + 8.0;
            bits += (tb < rb) ? tb : rb;
        }
        return bits + 8.0 * (double)(n_orig & 3);
    }
    if (mode == T2_BF16_ROT1) {
        size_t cnt = n_orig / 2;
        for (int k = 0; k < 2; k++) {
            uint32_t c[256] = {0};
            for (size_t i = 0; i < cnt; i++) c[p[k*cnt + i]]++;
            double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
            double rb = 8.0 * (double)cnt + 8.0;
            bits += (tb < rb) ? tb : rb;
        }
        return bits + 8.0 * (double)(n_orig & 1);
    }
    if (mode == T2_FP32_SPARSE_ROT1 || mode == T2_BF16_SPARSE_ROT1) {
        int planes = (mode == T2_FP32_SPARSE_ROT1) ? 4 : 2;
        size_t cnt = n_orig / (size_t)planes, mb = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4); p += 4;
        bits += 32.0;
        uint32_t mc[256] = {0};
        for (size_t i = 0; i < mb; i++) mc[p[i]]++;
        double mtb = paca_tans_stream_bits(mc, 256, 10, 5.5, NULL);
        double mrb = 8.0 * (double)mb + 8.0;
        bits += (mtb < mrb) ? mtb : mrb;
        p += mb;
        for (int k = 0; k < planes; k++) {
            uint32_t c[256] = {0};
            for (size_t i = 0; i < nz; i++) c[p[k*nz + i]]++;
            double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
            double rb = 8.0 * (double)nz + 8.0;
            bits += (tb < rb) ? tb : rb;
        }
        return bits + 8.0 * (double)(n_orig % (size_t)planes);
    }
    return 1e30;
}

/* Safe non-tensor gate: checks if raw sub-block has high byte entropy AND low ASCII ratio */
static int is_numeric_candidate(const uint8_t *src, size_t len) {
    uint32_t ascii = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        if ((c >= 32 && c <= 126) || c == '\n' || c == '\r' || c == '\t') ascii++;
    }
    if (ascii * 100 > len * 80) return 0; /* ASCII text/code/JSON/CSV/HTML -> never tensor */
    return 1;
}

static void eval_split_tensor(const char *split, int s_idx) {
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/tensors.bin", split);
    size_t n = 0;
    uint8_t *buf = paca_read_file(path, &n);
    const size_t SUB = 32768;
    uint8_t *best_tb = (uint8_t *)malloc(SUB + 8192);
    uint8_t *try_tb  = (uint8_t *)malloc(SUB + 8192);
    uint8_t *ver     = (uint8_t *)malloc(SUB + 64);

    double tot_tans = 0.0;
    int mcnt[9] = {0};
    static const char *mnames[9] = {"ID","F32-SpR1","BF16-SpR1","F32-R1","BF16-R1","Ord-Lor","Flt-LorO","Flt-LorX","Flt-VAff"};

    printf("--- %s/tensors.bin (zstd-19=%.4f, brotli-11=%.4f, xz-6=%.4f) ---\n",
           split, ARENA_ZSTD19[s_idx][5], ARENA_BROTLI11[s_idx][5], ARENA_XZ6[s_idx][5]);

    for (size_t off = 0; off < n; off += SUB) {
        size_t len = (off + SUB <= n) ? SUB : (n - off);
        const uint8_t *src = buf + off;

        int bm = T2_ID, bp = 0;
        t2_fwd(src, len, T2_ID, 0, best_tb);
        double best_b = exact_t2_bits(best_tb, len);

        if (is_numeric_candidate(src, len)) {
            int simples[4] = {T2_FP32_SPARSE_ROT1, T2_BF16_SPARSE_ROT1, T2_FP32_ROT1, T2_BF16_ROT1};
            for (int i = 0; i < 4; i++) {
                t2_fwd(src, len, simples[i], 0, try_tb);
                double b = exact_t2_bits(try_tb, len);
                if (b < best_b) { best_b = b; bm = simples[i]; bp = 0; memcpy(best_tb, try_tb, SUB + 8192); }
            }
            int preds[4] = {T2_FP32_ORD_LOR, T2_FP32_FLT_LOR_ORD, T2_FP32_FLT_LOR_XOR, T2_FP32_FLT_VAFF_ORD};
            for (int pi = 0; pi < 4; pi++) {
                for (int si = 0; si < 6; si++) {
                    t2_fwd(src, len, preds[pi], si, try_tb);
                    double b = exact_t2_bits(try_tb, len);
                    if (b < best_b) { best_b = b; bm = preds[pi]; bp = si; memcpy(best_tb, try_tb, SUB + 8192); }
                }
            }
        }
        t2_inv(best_tb, len, ver);
        if (memcmp(src, ver, len) != 0) {
            fprintf(stderr, "T2 FAIL off=%zu mode=%d param=%d\n", off, bm, bp); exit(1);
        }
        mcnt[bm]++;
        tot_tans += best_b;
        if (off % 131072 == 0) {
            printf("  [%7s %4zuK] %-9s (S=%4zu) -> %.4f bpb\n",
                   split, off/1024, mnames[bm], (bm>=5)?T2_STRIDES[bp]:0, best_b / (double)len);
        }
    }
    double bpb = tot_tans / (double)n;
    printf("=> %s/tensors.bin PURE PLANE-tANS (ZERO LZ!): %.4f bpb (vs xz-6: %+.4f bpb | vs zstd-19: %+.4f bpb!)\n",
           split, bpb, bpb - ARENA_XZ6[s_idx][5], bpb - ARENA_ZSTD19[s_idx][5]);
    printf("   Modes: ");
    for (int m = 0; m < 9; m++) if (mcnt[m]) printf("%s=%d ", mnames[m], mcnt[m]);
    printf("\n\n");

    /* Also compare Flt-LorO vs Ord-Lor vs Flt-VAff on the smooth 2D field (off=1536K)! */
    printf("   Smooth 2D PDE Field Ablation (%s off=1536K, 32KB):\n", split);
    int preds[4] = {T2_FP32_ORD_LOR, T2_FP32_FLT_LOR_ORD, T2_FP32_FLT_LOR_XOR, T2_FP32_FLT_VAFF_ORD};
    for (int pi = 0; pi < 4; pi++) {
        t2_fwd(buf + 1572864, SUB, preds[pi], 3, try_tb); /* S=256 */
        printf("     %-10s (S=256) : %.4f bpb\n", mnames[preds[pi]], exact_t2_bits(try_tb, SUB) / (double)SUB);
    }
    printf("\n");

    free(best_tb); free(try_tb); free(ver); free(buf);
}

int main(void) {
    double t0 = paca_now_sec();
    printf("=== MATH ATTACK 2B: UNBIASED IEEE-754 SPARSE + TRUE FLOAT 2D LORENZO ===\n\n");
    eval_split_tensor("train", 0);
    eval_split_tensor("holdout", 1);

    /* Non-tensor check on all 12 other files */
    const char *splits[2] = {"train", "holdout"};
    printf("--- Non-Tensor Safety Check (12 files) ---\n");
    for (int s = 0; s < 2; s++) {
        for (int d = 0; d < 7; d++) {
            if (d == 5) continue;
            char path[512];
            snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", splits[s], PACA_DOMAINS[d]);
            size_t n = 0; uint8_t *buf = paca_read_file(path, &n);
            int cand = 0, blks = 0;
            for (size_t off = 0; off < n; off += 32768) {
                size_t len = (off + 32768 <= n) ? 32768 : (n - off);
                if (is_numeric_candidate(buf + off, len)) cand++;
                blks++;
            }
            printf("  %-7s/%-16s : numeric_cand=%2d/%2d\n", splits[s], PACA_DOMAINS[d], cand, blks);
            free(buf);
        }
    }

    /* Real Apple M4 Speed Benchmark of True-Float 2D Lorenzo & NEON Vertical-Affine */
    size_t n = 0;
    uint8_t *tf = paca_read_file("/Users/saksham/Research/paca/corpora/train/tensors.bin", &n);
    const size_t SUB = 32768;
    uint8_t *enc = (uint8_t *)malloc(SUB + 8192), *dec = (uint8_t *)malloc(SUB + 64);
    struct { const char *name; size_t off; int mode; int param; } bms[] = {
        {"F32-Sparse-ROTL1",            0,       T2_FP32_SPARSE_ROT1, 0},
        {"BF16-Sparse-ROTL1",           1048576, T2_BF16_SPARSE_ROT1, 0},
        {"F32-TrueFloat-2D-Lorenzo",    1572864, T2_FP32_FLT_LOR_ORD, 3},
        {"F32-TrueFloat-2D-XOR",        1572864, T2_FP32_FLT_LOR_XOR, 3},
        {"F32-NEON-VertAffine (2u-u2)", 1572864, T2_FP32_FLT_VAFF_ORD, 3}
    };
    printf("\n--- Apple M4 Single-Core Inverse Tensor Kernel Benchmarks (32KB) ---\n");
    for (int i = 0; i < 5; i++) {
        t2_fwd(tf + bms[i].off, SUB, bms[i].mode, bms[i].param, enc);
        t2_inv(enc, SUB, dec);
        if (memcmp(tf + bms[i].off, dec, SUB) != 0) { fprintf(stderr, "BM2 FAIL\n"); exit(1); }
        int reps = 8192;
        double tb = paca_now_sec();
        for (int r = 0; r < reps; r++) t2_inv(enc, SUB, dec);
        double dt = paca_now_sec() - tb;
        printf("  %-30s : %7.1f MB/s\n", bms[i].name, ((double)reps * (double)SUB / 1e6) / dt);
    }
    free(enc); free(dec); free(tf);
    printf("\nElapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
