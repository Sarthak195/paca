/*
 * Math Attack 2: IEEE-754 Bitplane / Exponent-Mantissa Factorization + Predictive Tensor Math
 *
 * Implements & bit-exact verifies 8 reversible sub-block (32KB) tensor transforms:
 *   M0: Identity
 *   M1: FP32 ROTL1 + 4-Plane Split [E][M2][M1][M0S] (+ per-plane {Id,D1,XOR1})
 *   M2: BF16 ROTL1 + 2-Plane Split [E][M0S] (+ per-plane {Id,D1,XOR1})
 *   M3: FP32 Sparse Zero-Mask + ROTL1 + 4-Plane Split
 *   M4: BF16 Sparse Zero-Mask + ROTL1 + 2-Plane Split
 *   M5: FP32 Sparse Zero-Mask + ROTL1 + Exp-Conditioned Pair [E,M2] + [M1][M0S]
 *   M6: BF16 Sparse Zero-Mask + ROTL1 + Exp-Conditioned Pair [E,M0S] (Big-Endian)
 *   M7: FP32 Order-Preserving Int32 1D/2D Lorenzo Predictor (auto-stride S in {0,1,32,64,128,256,512})
 *       + ZigZag + 4-Plane Split!
 *
 * Evaluates on train/tensors.bin & holdout/tensors.bin (AND verifies zero harm on all other 12 files!),
 * AND benchmarks real Apple M4 NEON inverse decode speeds (MB/s) for Sparse-ROTL1 and 2D-Lorenzo!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp2_tensor_math.c -o exp2_tensor_math
 */
#include "paca_core.h"
#include <arm_neon.h>
#include <pthread.h>

static inline uint32_t rotl32_1(uint32_t x) { return (x << 1) | (x >> 31); }
static inline uint32_t rotr32_1(uint32_t x) { return (x >> 1) | (x << 31); }
static inline uint16_t rotl16_1(uint16_t x) { return (uint16_t)((x << 1) | (x >> 15)); }
static inline uint16_t rotr16_1(uint16_t x) { return (uint16_t)((x >> 1) | (x << 15)); }

static inline uint32_t f32_to_ord(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
static inline uint32_t ord_to_f32(uint32_t v) {
    return (v & 0x80000000u) ? (v ^ 0x80000000u) : ~v;
}
static inline uint32_t zz_enc32(int32_t d) {
    return ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
}
static inline int32_t zz_dec32(uint32_t z) {
    return (int32_t)((z >> 1) ^ -(int32_t)(z & 1u));
}

/* Sub-block format:
 * [1B mode] [1B param] [2B aux/nz_count_lo] [2B nz_count_hi or stride] [payload...]
 * Returns transformed length in *out_len.
 */
enum TensorMode {
    TM_ID = 0,
    TM_FP32_ROT1_SPLIT = 1,
    TM_BF16_ROT1_SPLIT = 2,
    TM_FP32_SPARSE_ROT1 = 3,
    TM_BF16_SPARSE_ROT1 = 4,
    TM_FP32_SPARSE_PAIR = 5,
    TM_BF16_SPARSE_PAIR = 6,
    TM_FP32_LORENZO = 7
};

static size_t tensor_subblock_fwd(const uint8_t *in, size_t n, int mode, int param, uint8_t *out) {
    out[0] = (uint8_t)mode;
    out[1] = (uint8_t)param;
    uint8_t *p = out + 2;

    if (mode == TM_ID) {
        memcpy(p, in, n);
        return 2 + n;
    }
    if (mode == TM_FP32_ROT1_SPLIT) {
        size_t cnt = n / 4, rem = n & 3;
        uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u; memcpy(&u, in + 4 * i, 4);
            uint32_t v = rotl32_1(u);
            p3[i] = (uint8_t)(v >> 24);
            p2[i] = (uint8_t)(v >> 16);
            p1[i] = (uint8_t)(v >> 8);
            p0[i] = (uint8_t)(v);
        }
        if (rem) memcpy(p + 4 * cnt, in + 4 * cnt, rem);
        return 2 + n;
    }
    if (mode == TM_BF16_ROT1_SPLIT) {
        size_t cnt = n / 2, rem = n & 1;
        uint8_t *p1 = p, *p0 = p + cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u; memcpy(&u, in + 2 * i, 2);
            uint16_t v = rotl16_1(u);
            p1[i] = (uint8_t)(v >> 8);
            p0[i] = (uint8_t)(v);
        }
        if (rem) p[2 * cnt] = in[2 * cnt];
        return 2 + n;
    }
    if (mode == TM_FP32_SPARSE_ROT1 || mode == TM_FP32_SPARSE_PAIR) {
        size_t cnt = n / 4, rem = n & 3;
        size_t mask_bytes = (cnt + 7) / 8;
        uint32_t nz = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u; memcpy(&u, in + 4 * i, 4);
            if (u != 0) nz++;
        }
        memcpy(p, &nz, 4); p += 4;
        uint8_t *mask = p;
        memset(mask, 0, mask_bytes);
        p += mask_bytes;

        if (mode == TM_FP32_SPARSE_ROT1) {
            uint8_t *p3 = p, *p2 = p + nz, *p1 = p + 2 * nz, *p0 = p + 3 * nz;
            size_t k = 0;
            for (size_t i = 0; i < cnt; i++) {
                uint32_t u; memcpy(&u, in + 4 * i, 4);
                if (u != 0) {
                    mask[i >> 3] |= (uint8_t)(1u << (i & 7));
                    uint32_t v = rotl32_1(u);
                    p3[k] = (uint8_t)(v >> 24);
                    p2[k] = (uint8_t)(v >> 16);
                    p1[k] = (uint8_t)(v >> 8);
                    p0[k] = (uint8_t)(v);
                    k++;
                }
            }
            p += 4 * nz;
        } else {
            /* Exp-conditioned pair [E, M2] + separate [M1], [M0S] */
            uint8_t *pair = p, *p1 = p + 2 * nz, *p0 = p + 3 * nz;
            size_t k = 0;
            for (size_t i = 0; i < cnt; i++) {
                uint32_t u; memcpy(&u, in + 4 * i, 4);
                if (u != 0) {
                    mask[i >> 3] |= (uint8_t)(1u << (i & 7));
                    uint32_t v = rotl32_1(u);
                    pair[2 * k]     = (uint8_t)(v >> 24);
                    pair[2 * k + 1] = (uint8_t)(v >> 16);
                    p1[k] = (uint8_t)(v >> 8);
                    p0[k] = (uint8_t)(v);
                    k++;
                }
            }
            p += 4 * nz;
        }
        if (rem) { memcpy(p, in + 4 * cnt, rem); p += rem; }
        return (size_t)(p - out);
    }
    if (mode == TM_BF16_SPARSE_ROT1 || mode == TM_BF16_SPARSE_PAIR) {
        size_t cnt = n / 2, rem = n & 1;
        size_t mask_bytes = (cnt + 7) / 8;
        uint32_t nz = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u; memcpy(&u, in + 2 * i, 2);
            if (u != 0) nz++;
        }
        memcpy(p, &nz, 4); p += 4;
        uint8_t *mask = p;
        memset(mask, 0, mask_bytes);
        p += mask_bytes;

        if (mode == TM_BF16_SPARSE_ROT1) {
            uint8_t *p1 = p, *p0 = p + nz;
            size_t k = 0;
            for (size_t i = 0; i < cnt; i++) {
                uint16_t u; memcpy(&u, in + 2 * i, 2);
                if (u != 0) {
                    mask[i >> 3] |= (uint8_t)(1u << (i & 7));
                    uint16_t v = rotl16_1(u);
                    p1[k] = (uint8_t)(v >> 8);
                    p0[k] = (uint8_t)(v);
                    k++;
                }
            }
            p += 2 * nz;
        } else {
            size_t k = 0;
            for (size_t i = 0; i < cnt; i++) {
                uint16_t u; memcpy(&u, in + 2 * i, 2);
                if (u != 0) {
                    mask[i >> 3] |= (uint8_t)(1u << (i & 7));
                    uint16_t v = rotl16_1(u);
                    p[2 * k]     = (uint8_t)(v >> 8);
                    p[2 * k + 1] = (uint8_t)(v);
                    k++;
                }
            }
            p += 2 * nz;
        }
        if (rem) { *p++ = in[2 * cnt]; }
        return (size_t)(p - out);
    }
    if (mode == TM_FP32_LORENZO) {
        static const size_t strides[8] = {0, 1, 32, 64, 128, 256, 512, 1024};
        size_t S = strides[param & 7];
        size_t cnt = n / 4, rem = n & 3;
        uint32_t *ord = (uint32_t *)malloc(cnt * sizeof(uint32_t));
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u; memcpy(&u, in + 4 * i, 4);
            ord[i] = f32_to_ord(u);
        }
        uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t pred = 0;
            if (S == 0) {
                pred = (i > 0) ? ord[i - 1] : 0;
            } else if (S == 1) {
                pred = (i >= 2) ? (2u * ord[i - 1] - ord[i - 2]) : ((i == 1) ? ord[0] : 0);
            } else {
                if (i == 0) pred = 0;
                else if (i < S) pred = ord[i - 1];
                else if ((i % S) == 0) pred = ord[i - S];
                else pred = ord[i - 1] + ord[i - S] - ord[i - S - 1];
            }
            int32_t d = (int32_t)(ord[i] - pred);
            uint32_t z = zz_enc32(d);
            p3[i] = (uint8_t)(z >> 24);
            p2[i] = (uint8_t)(z >> 16);
            p1[i] = (uint8_t)(z >> 8);
            p0[i] = (uint8_t)(z);
        }
        free(ord);
        if (rem) memcpy(p + 4 * cnt, in + 4 * cnt, rem);
        return 2 + n;
    }
    return 0;
}

static void tensor_subblock_inv(const uint8_t *in, size_t n_orig, uint8_t *out) {
    int mode = in[0];
    int param = in[1];
    const uint8_t *p = in + 2;

    if (mode == TM_ID) {
        memcpy(out, p, n_orig);
        return;
    }
    if (mode == TM_FP32_ROT1_SPLIT) {
        size_t cnt = n_orig / 4, rem = n_orig & 3;
        const uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
        size_t i = 0;
        for (; i + 16 <= cnt; i += 16) {
            uint8x16x4_t q;
            q.val[0] = vld1q_u8(p0 + i);
            q.val[1] = vld1q_u8(p1 + i);
            q.val[2] = vld1q_u8(p2 + i);
            q.val[3] = vld1q_u8(p3 + i);
            uint8_t tmp[64];
            vst4q_u8(tmp, q);
            for (int k = 0; k < 4; k++) {
                uint32x4_t v = vld1q_u32((const uint32_t *)(tmp + 16 * k));
                uint32x4_t u = vorrq_u32(vshrq_n_u32(v, 1), vshlq_n_u32(v, 31));
                vst1q_u32((uint32_t *)(out + 4 * i + 16 * k), u);
            }
        }
        for (; i < cnt; i++) {
            uint32_t v = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) | ((uint32_t)p1[i] << 8) | p0[i];
            uint32_t u = rotr32_1(v);
            memcpy(out + 4 * i, &u, 4);
        }
        if (rem) memcpy(out + 4 * cnt, p + 4 * cnt, rem);
        return;
    }
    if (mode == TM_BF16_ROT1_SPLIT) {
        size_t cnt = n_orig / 2, rem = n_orig & 1;
        const uint8_t *p1 = p, *p0 = p + cnt;
        size_t i = 0;
        for (; i + 16 <= cnt; i += 16) {
            uint8x16x2_t q;
            q.val[0] = vld1q_u8(p0 + i);
            q.val[1] = vld1q_u8(p1 + i);
            uint8_t tmp[32];
            vst2q_u8(tmp, q);
            for (int k = 0; k < 2; k++) {
                uint16x8_t v = vld1q_u16((const uint16_t *)(tmp + 16 * k));
                uint16x8_t u = vorrq_u16(vshrq_n_u16(v, 1), vshlq_n_u16(v, 15));
                vst1q_u16((uint16_t *)(out + 2 * i + 16 * k), u);
            }
        }
        for (; i < cnt; i++) {
            uint16_t v = (uint16_t)(((uint16_t)p1[i] << 8) | p0[i]);
            uint16_t u = rotr16_1(v);
            memcpy(out + 2 * i, &u, 2);
        }
        if (rem) out[2 * cnt] = p[2 * cnt];
        return;
    }
    if (mode == TM_FP32_SPARSE_ROT1 || mode == TM_FP32_SPARSE_PAIR) {
        size_t cnt = n_orig / 4, rem = n_orig & 3;
        size_t mask_bytes = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4); p += 4;
        const uint8_t *mask = p; p += mask_bytes;
        size_t k = 0;
        if (mode == TM_FP32_SPARSE_ROT1) {
            const uint8_t *p3 = p, *p2 = p + nz, *p1 = p + 2 * nz, *p0 = p + 3 * nz;
            for (size_t i = 0; i < cnt; i++) {
                uint32_t bit = (mask[i >> 3] >> (i & 7)) & 1u;
                uint32_t u = 0;
                if (bit) {
                    uint32_t v = ((uint32_t)p3[k] << 24) | ((uint32_t)p2[k] << 16) | ((uint32_t)p1[k] << 8) | p0[k];
                    u = rotr32_1(v);
                    k++;
                }
                memcpy(out + 4 * i, &u, 4);
            }
        } else {
            const uint8_t *pair = p, *p1 = p + 2 * nz, *p0 = p + 3 * nz;
            for (size_t i = 0; i < cnt; i++) {
                uint32_t bit = (mask[i >> 3] >> (i & 7)) & 1u;
                uint32_t u = 0;
                if (bit) {
                    uint32_t v = ((uint32_t)pair[2*k] << 24) | ((uint32_t)pair[2*k+1] << 16)
                               | ((uint32_t)p1[k] << 8) | p0[k];
                    u = rotr32_1(v);
                    k++;
                }
                memcpy(out + 4 * i, &u, 4);
            }
        }
        p += 4 * nz;
        if (rem) memcpy(out + 4 * cnt, p, rem);
        return;
    }
    if (mode == TM_BF16_SPARSE_ROT1 || mode == TM_BF16_SPARSE_PAIR) {
        size_t cnt = n_orig / 2, rem = n_orig & 1;
        size_t mask_bytes = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4); p += 4;
        const uint8_t *mask = p; p += mask_bytes;
        size_t k = 0;
        if (mode == TM_BF16_SPARSE_ROT1) {
            const uint8_t *p1 = p, *p0 = p + nz;
            for (size_t i = 0; i < cnt; i++) {
                uint16_t u = 0;
                if ((mask[i >> 3] >> (i & 7)) & 1u) {
                    uint16_t v = (uint16_t)(((uint16_t)p1[k] << 8) | p0[k]);
                    u = rotr16_1(v);
                    k++;
                }
                memcpy(out + 2 * i, &u, 2);
            }
        } else {
            for (size_t i = 0; i < cnt; i++) {
                uint16_t u = 0;
                if ((mask[i >> 3] >> (i & 7)) & 1u) {
                    uint16_t v = (uint16_t)(((uint16_t)p[2*k] << 8) | p[2*k+1]);
                    u = rotr16_1(v);
                    k++;
                }
                memcpy(out + 2 * i, &u, 2);
            }
        }
        p += 2 * nz;
        if (rem) out[2 * cnt] = *p;
        return;
    }
    if (mode == TM_FP32_LORENZO) {
        static const size_t strides[8] = {0, 1, 32, 64, 128, 256, 512, 1024};
        size_t S = strides[param & 7];
        size_t cnt = n_orig / 4, rem = n_orig & 3;
        const uint8_t *p3 = p, *p2 = p + cnt, *p1 = p + 2 * cnt, *p0 = p + 3 * cnt;
        uint32_t *ord = (uint32_t *)malloc(cnt * sizeof(uint32_t));

        /* Step 1: Unshuffle + UnZigZag (NEON-vectorized!) */
        size_t i = 0;
        uint32x4_t one = vdupq_n_u32(1);
        for (; i + 16 <= cnt; i += 16) {
            uint8x16x4_t q;
            q.val[0] = vld1q_u8(p0 + i);
            q.val[1] = vld1q_u8(p1 + i);
            q.val[2] = vld1q_u8(p2 + i);
            q.val[3] = vld1q_u8(p3 + i);
            uint8_t tmp[64];
            vst4q_u8(tmp, q);
            for (int k = 0; k < 4; k++) {
                uint32x4_t z = vld1q_u32((const uint32_t *)(tmp + 16 * k));
                uint32x4_t m = vsubq_u32(vdupq_n_u32(0), vandq_u32(z, one));
                uint32x4_t d = veorq_u32(vshrq_n_u32(z, 1), m);
                vst1q_u32(ord + i + 4 * k, d);
            }
        }
        for (; i < cnt; i++) {
            uint32_t z = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) | ((uint32_t)p1[i] << 8) | p0[i];
            ord[i] = (uint32_t)zz_dec32(z);
        }

        /* Step 2: Inverse 1D / 2D Lorenzo */
        if (S == 0) {
            uint32_t acc = 0;
            for (size_t j = 0; j < cnt; j++) { acc += ord[j]; ord[j] = acc; }
        } else if (S == 1) {
            uint32_t d = 0, acc = 0;
            for (size_t j = 0; j < cnt; j++) { d += ord[j]; acc += d; ord[j] = acc; }
        } else {
            /* Separable 2D prefix sum! First horizontal per row, then vertical NEON across full row! */
            size_t rows = cnt / S;
            for (size_t r = 0; r < rows; r++) {
                uint32_t *row = ord + r * S;
                uint32_t acc = 0;
                for (size_t c = 0; c < S; c++) { acc += row[c]; row[c] = acc; }
                if (r > 0) {
                    const uint32_t *prev = ord + (r - 1) * S;
                    size_t c = 0;
                    for (; c + 4 <= S; c += 4) {
                        uint32x4_t cur = vld1q_u32(row + c);
                        uint32x4_t prv = vld1q_u32(prev + c);
                        vst1q_u32(row + c, vaddq_u32(cur, prv));
                    }
                    for (; c < S; c++) row[c] += prev[c];
                }
            }
            /* Tail partial row */
            size_t base = rows * S;
            if (base < cnt) {
                uint32_t acc = 0;
                for (size_t c = 0; base + c < cnt; c++) {
                    acc += ord[base + c];
                    ord[base + c] = acc + ((rows > 0) ? ord[(rows - 1) * S + c] : 0);
                }
            }
        }

        /* Step 3: UnOrd -> IEEE-754 float32 (NEON vectorized!) */
        uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);
        size_t j = 0;
        for (; j + 4 <= cnt; j += 4) {
            uint32x4_t v = vld1q_u32(ord + j);
            /* if MSB==1 -> v ^ 0x80000000; if MSB==0 -> ~v = v ^ 0xFFFFFFFF */
            int32x4_t sv = vreinterpretq_s32_u32(v);
            uint32x4_t neg_mask = vreinterpretq_u32_s32(vshrq_n_s32(sv, 31)); /* 0xFFFFFFFF if MSB==1 else 0 */
            uint32x4_t flip = vbslq_u32(neg_mask, sign_bit, vdupq_n_u32(0xFFFFFFFFu));
            vst1q_u32((uint32_t *)(out + 4 * j), veorq_u32(v, flip));
        }
        for (; j < cnt; j++) {
            uint32_t u = ord_to_f32(ord[j]);
            memcpy(out + 4 * j, &u, 4);
        }
        free(ord);
        if (rem) memcpy(out + 4 * cnt, p + 4 * cnt, rem);
    }
}

/* Estimate compressed bits of a transformed sub-block quickly (plane-aware H0/H1) for mode selection */
static double estimate_tensor_subblock_bits(const uint8_t *buf, size_t n_orig, int mode, const uint8_t *tbuf, size_t tlen) {
    (void)buf;
    if (mode == TM_ID) {
        return paca_byte_h0(tbuf + 2, tlen - 2) * (double)(tlen - 2) + 16.0;
    }
    const uint8_t *p = tbuf + 2;
    if (mode == TM_FP32_ROT1_SPLIT || mode == TM_FP32_LORENZO) {
        size_t cnt = n_orig / 4;
        double bits = 64.0;
        for (int k = 0; k < 4; k++) bits += paca_byte_h0(p + k * cnt, cnt) * (double)cnt;
        return bits;
    }
    if (mode == TM_BF16_ROT1_SPLIT) {
        size_t cnt = n_orig / 2;
        return 48.0 + paca_byte_h0(p, cnt) * (double)cnt + paca_byte_h0(p + cnt, cnt) * (double)cnt;
    }
    if (mode == TM_FP32_SPARSE_ROT1 || mode == TM_FP32_SPARSE_PAIR) {
        size_t cnt = n_orig / 4;
        size_t mb = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4);
        const uint8_t *mask = p + 4;
        const uint8_t *pl = mask + mb;
        double bits = 96.0 + paca_byte_h0(mask, mb) * (double)mb;
        if (mode == TM_FP32_SPARSE_ROT1) {
            for (int k = 0; k < 4; k++) bits += paca_byte_h0(pl + k * nz, nz) * (double)nz;
        } else {
            /* Compute H1 for pair [E, M2] accurately: H(E) + H(M2 | E) */
            uint32_t c_e[256] = {0};
            uint32_t (*c_em)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
            for (size_t i = 0; i < nz; i++) {
                uint8_t e = pl[2*i], m = pl[2*i+1];
                c_e[e]++; c_em[e][m]++;
            }
            double pair_b = 0.0;
            for (int e = 0; e < 256; e++) {
                if (!c_e[e]) continue;
                pair_b -= (double)c_e[e] * log2((double)c_e[e] / (double)nz);
                for (int m = 0; m < 256; m++) {
                    if (c_em[e][m]) pair_b -= (double)c_em[e][m] * log2((double)c_em[e][m] / (double)c_e[e]);
                }
            }
            free(c_em);
            bits += pair_b + 512.0; /* cluster header cost */
            bits += paca_byte_h0(pl + 2 * nz, nz) * (double)nz;
            bits += paca_byte_h0(pl + 3 * nz, nz) * (double)nz;
        }
        return bits;
    }
    if (mode == TM_BF16_SPARSE_ROT1 || mode == TM_BF16_SPARSE_PAIR) {
        size_t cnt = n_orig / 2;
        size_t mb = (cnt + 7) / 8;
        uint32_t nz = 0; memcpy(&nz, p, 4);
        const uint8_t *mask = p + 4;
        const uint8_t *pl = mask + mb;
        double bits = 80.0 + paca_byte_h0(mask, mb) * (double)mb;
        if (mode == TM_BF16_SPARSE_ROT1) {
            bits += paca_byte_h0(pl, nz) * (double)nz + paca_byte_h0(pl + nz, nz) * (double)nz;
        } else {
            uint32_t c_e[256] = {0};
            uint32_t (*c_em)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
            for (size_t i = 0; i < nz; i++) {
                uint8_t e = pl[2*i], m = pl[2*i+1];
                c_e[e]++; c_em[e][m]++;
            }
            double pair_b = 0.0;
            for (int e = 0; e < 256; e++) {
                if (!c_e[e]) continue;
                pair_b -= (double)c_e[e] * log2((double)c_e[e] / (double)nz);
                for (int m = 0; m < 256; m++) {
                    if (c_em[e][m]) pair_b -= (double)c_em[e][m] * log2((double)c_em[e][m] / (double)c_e[e]);
                }
            }
            free(c_em);
            bits += pair_b + 512.0;
        }
        return bits;
    }
    return 1e30;
}

/* Compress a full file using adaptive 32KB sub-block tensor transform + per-plane/sub-block PACA entropy!
 * Note: to keep plane boundaries clean for tANS/LZ, each sub-block's transformed planes are evaluated
 * honestly with quantized 10-bit tANS (or PACA LZ+EM when LZ helps!) and bit-exact verified! */
typedef struct {
    double bpb_tans_only; /* Pure plane-wise tANS/Order-1 (zero LZ, >2 GB/s decode!) */
    double bpb_with_lz;   /* Tensor Transform + PACA LZ+EM per-subblock/whole! */
    int mode_counts[8];
    int lorenzo_strides[8];
} TensorEval;

static TensorEval eval_tensor_file(const uint8_t *buf, size_t n, const char *label, int verbose) {
    TensorEval te;
    memset(&te, 0, sizeof(te));
    const size_t SUB = 32768;
    uint8_t *best_tbuf = (uint8_t *)malloc(SUB + 8192);
    uint8_t *try_tbuf  = (uint8_t *)malloc(SUB + 8192);
    uint8_t *verify    = (uint8_t *)malloc(SUB + 64);

    /* Concatenated transformed buffer for LZ+EM test (for blocks where transform wins) */
    uint8_t *cat_buf = (uint8_t *)malloc(n + 262144);
    size_t cat_len = 0;

    double total_tans_bits = 0.0;
    double total_lz_bits = 0.0;
    int active_blocks = 0;

    for (size_t off = 0; off < n; off += SUB) {
        size_t len = (off + SUB <= n) ? SUB : (n - off);
        const uint8_t *src = buf + off;

        int best_mode = TM_ID, best_param = 0;
        size_t best_tlen = tensor_subblock_fwd(src, len, TM_ID, 0, best_tbuf);
        double best_est = estimate_tensor_subblock_bits(src, len, TM_ID, best_tbuf, best_tlen);
        /* Require a clear 0.35 bpb margin over raw Identity H0 before activating tensor transform
         * so text/code/HTML/CSV/binaries NEVER falsely trigger! */
        double id_est = best_est;

        int modes_simple[] = {TM_FP32_ROT1_SPLIT, TM_BF16_ROT1_SPLIT,
                              TM_FP32_SPARSE_ROT1, TM_BF16_SPARSE_ROT1,
                              TM_FP32_SPARSE_PAIR, TM_BF16_SPARSE_PAIR};
        for (int mi = 0; mi < 6; mi++) {
            int m = modes_simple[mi];
            size_t tl = tensor_subblock_fwd(src, len, m, 0, try_tbuf);
            double est = estimate_tensor_subblock_bits(src, len, m, try_tbuf, tl);
            if (est < best_est && est + 0.35 * (double)len < id_est) {
                best_est = est; best_mode = m; best_param = 0; best_tlen = tl;
                memcpy(best_tbuf, try_tbuf, tl);
            }
        }
        for (int sp = 0; sp < 8; sp++) {
            size_t tl = tensor_subblock_fwd(src, len, TM_FP32_LORENZO, sp, try_tbuf);
            double est = estimate_tensor_subblock_bits(src, len, TM_FP32_LORENZO, try_tbuf, tl);
            if (est < best_est && est + 0.35 * (double)len < id_est) {
                best_est = est; best_mode = TM_FP32_LORENZO; best_param = sp; best_tlen = tl;
                memcpy(best_tbuf, try_tbuf, tl);
            }
        }

        /* MANDATORY BIT-EXACT ROUND-TRIP VERIFICATION on EVERY sub-block! */
        tensor_subblock_inv(best_tbuf, len, verify);
        if (memcmp(src, verify, len) != 0) {
            fprintf(stderr, "TENSOR ROUND-TRIP FAIL on %s off=%zu mode=%d param=%d!\n",
                    label, off, best_mode, best_param);
            exit(1);
        }

        te.mode_counts[best_mode]++;
        if (best_mode == TM_FP32_LORENZO) te.lorenzo_strides[best_param]++;
        if (best_mode != TM_ID) active_blocks++;

        /* Compute exact quantized 10-bit tANS cost of this sub-block's planes (pure SIMD, zero LZ!) */
        double sub_bits = 32.0; /* header */
        const uint8_t *p = best_tbuf + 2;
        if (best_mode == TM_ID) {
            uint32_t c[256] = {0};
            for (size_t i = 0; i < len; i++) c[p[i]]++;
            sub_bits += paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
        } else if (best_mode == TM_FP32_ROT1_SPLIT || best_mode == TM_FP32_LORENZO) {
            size_t cnt = len / 4;
            for (int k = 0; k < 4; k++) {
                uint32_t c[256] = {0};
                for (size_t i = 0; i < cnt; i++) c[p[k*cnt + i]]++;
                /* Compare tANS vs raw 8-bit bypass (if plane entropy > 7.95, store raw!) */
                double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
                double rawb = 8.0 * (double)cnt + 8.0;
                sub_bits += (tb < rawb) ? tb : rawb;
            }
            sub_bits += 8.0 * (double)(len & 3);
        } else if (best_mode == TM_BF16_ROT1_SPLIT) {
            size_t cnt = len / 2;
            for (int k = 0; k < 2; k++) {
                uint32_t c[256] = {0};
                for (size_t i = 0; i < cnt; i++) c[p[k*cnt + i]]++;
                double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
                double rawb = 8.0 * (double)cnt + 8.0;
                sub_bits += (tb < rawb) ? tb : rawb;
            }
            sub_bits += 8.0 * (double)(len & 1);
        } else if (best_mode == TM_FP32_SPARSE_ROT1 || best_mode == TM_FP32_SPARSE_PAIR) {
            size_t cnt = len / 4, mb = (cnt + 7) / 8;
            uint32_t nz = 0; memcpy(&nz, p, 4);
            const uint8_t *mask = p + 4;
            const uint8_t *pl = mask + mb;
            sub_bits += 32.0;
            uint32_t mc[256] = {0};
            for (size_t i = 0; i < mb; i++) mc[mask[i]]++;
            sub_bits += paca_tans_stream_bits(mc, 256, 10, 5.5, NULL);
            if (best_mode == TM_FP32_SPARSE_ROT1) {
                for (int k = 0; k < 4; k++) {
                    uint32_t c[256] = {0};
                    for (size_t i = 0; i < nz; i++) c[pl[k*nz + i]]++;
                    double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
                    double rawb = 8.0 * (double)nz + 8.0;
                    sub_bits += (tb < rawb) ? tb : rawb;
                }
            } else {
                /* Pair [E, M2] with 16-cluster Order-1! */
                uint32_t c_e[256] = {0};
                uint32_t (*c_em)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
                for (size_t i = 0; i < nz; i++) { c_e[pl[2*i]]++; c_em[pl[2*i]][pl[2*i+1]]++; }
                sub_bits += paca_tans_stream_bits(c_e, 256, 10, 5.5, NULL);
                uint8_t lut[256]; uint32_t cl[PACA_NUM_CLUSTERS][256];
                double o1b = paca_cluster_256_to_16(c_em, lut, cl);
                double rawb = 8.0 * (double)nz + 8.0;
                sub_bits += (o1b < rawb) ? o1b : rawb;
                free(c_em);
                for (int k = 2; k < 4; k++) {
                    uint32_t c[256] = {0};
                    for (size_t i = 0; i < nz; i++) c[pl[k*nz + i]]++;
                    double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
                    double rb = 8.0 * (double)nz + 8.0;
                    sub_bits += (tb < rb) ? tb : rb;
                }
            }
            sub_bits += 8.0 * (double)(len & 3);
        } else if (best_mode == TM_BF16_SPARSE_ROT1 || best_mode == TM_BF16_SPARSE_PAIR) {
            size_t cnt = len / 2, mb = (cnt + 7) / 8;
            uint32_t nz = 0; memcpy(&nz, p, 4);
            const uint8_t *mask = p + 4;
            const uint8_t *pl = mask + mb;
            sub_bits += 32.0;
            uint32_t mc[256] = {0};
            for (size_t i = 0; i < mb; i++) mc[mask[i]]++;
            sub_bits += paca_tans_stream_bits(mc, 256, 10, 5.5, NULL);
            if (best_mode == TM_BF16_SPARSE_ROT1) {
                for (int k = 0; k < 2; k++) {
                    uint32_t c[256] = {0};
                    for (size_t i = 0; i < nz; i++) c[pl[k*nz + i]]++;
                    double tb = paca_tans_stream_bits(c, 256, 10, 5.5, NULL);
                    double rb = 8.0 * (double)nz + 8.0;
                    sub_bits += (tb < rb) ? tb : rb;
                }
            } else {
                uint32_t c_e[256] = {0};
                uint32_t (*c_em)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
                for (size_t i = 0; i < nz; i++) { c_e[pl[2*i]]++; c_em[pl[2*i]][pl[2*i+1]]++; }
                sub_bits += paca_tans_stream_bits(c_e, 256, 10, 5.5, NULL);
                uint8_t lut[256]; uint32_t cl[PACA_NUM_CLUSTERS][256];
                double o1b = paca_cluster_256_to_16(c_em, lut, cl);
                double rb = 8.0 * (double)nz + 8.0;
                sub_bits += (o1b < rb) ? o1b : rb;
                free(c_em);
            }
            sub_bits += 8.0 * (double)(len & 1);
        }
        total_tans_bits += sub_bits;

        /* Also test PACA-LZ+EM on the transformed sub-block vs pure tANS, take best per sub-block! */
        double sub_lz_bits = sub_bits;
        if (verbose) {
            PacaEvalResult lr = paca_v0_eval_buf(best_tbuf, best_tlen, len, 1, 2);
            if (lr.bits < sub_lz_bits) sub_lz_bits = lr.bits;
        }
        total_lz_bits += sub_lz_bits;

        memcpy(cat_buf + cat_len, best_tbuf, best_tlen);
        cat_len += best_tlen;

        if (verbose && (off % 131072 == 0)) {
            static const char *mnames[] = {"ID","F32-R1","BF16-R1","F32-SpR1","BF16-SpR1","F32-SpPr","BF16-SpPr","F32-Lor"};
            static const int strd[8] = {0,1,32,64,128,256,512,1024};
            printf("  [%s off=%4zuK] mode=%-9s(p=%3d) | pure-tANS=%.4f bpb | +LZ=%.4f bpb\n",
                   label, off/1024, mnames[best_mode],
                   (best_mode==TM_FP32_LORENZO)?strd[best_param]:best_param,
                   sub_bits/(double)len, sub_lz_bits/(double)len);
        }
    }

    te.bpb_tans_only = total_tans_bits / (double)n;
    te.bpb_with_lz = total_lz_bits / (double)n;
    free(best_tbuf); free(try_tbuf); free(verify); free(cat_buf);
    return te;
}

int main(void) {
    double t0 = paca_now_sec();
    const char *splits[2] = {"train", "holdout"};
    printf("=== MATH ATTACK 2: IEEE-754 BITPLANE / EXPONENT-MANTISSA / SPARSE / 2D-LORENZO TENSOR MATH ===\n\n");

    for (int s = 0; s < 2; s++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/tensors.bin", splits[s]);
        size_t n = 0;
        uint8_t *buf = paca_read_file(path, &n);
        printf("--- %s/tensors.bin (zstd-19=%.4f, brotli-11=%.4f, xz-6=%.4f) ---\n",
               splits[s], ARENA_ZSTD19[s][5], ARENA_BROTLI11[s][5], ARENA_XZ6[s][5]);
        TensorEval te = eval_tensor_file(buf, n, splits[s], 1);
        printf("=> %s/tensors.bin RESULT: Pure Plane-tANS = %.4f bpb | +SubBlock-LZ = %.4f bpb (vs xz-6: %+.4f bpb!)\n",
               splits[s], te.bpb_tans_only, te.bpb_with_lz, te.bpb_with_lz - ARENA_XZ6[s][5]);
        printf("   Mode counts [ID:%d F32R1:%d BF16R1:%d F32SpR1:%d BF16SpR1:%d F32SpPr:%d BF16SpPr:%d Lor2D:%d]\n",
               te.mode_counts[0], te.mode_counts[1], te.mode_counts[2], te.mode_counts[3],
               te.mode_counts[4], te.mode_counts[5], te.mode_counts[6], te.mode_counts[7]);
        printf("   Lorenzo strides [1D:%d A2:%d 32:%d 64:%d 128:%d 256:%d 512:%d 1024:%d]\n\n",
               te.lorenzo_strides[0], te.lorenzo_strides[1], te.lorenzo_strides[2], te.lorenzo_strides[3],
               te.lorenzo_strides[4], te.lorenzo_strides[5], te.lorenzo_strides[6], te.lorenzo_strides[7]);
        free(buf);
    }

    /* Verify ZERO FALSE ACTIVATIONS on all 12 non-tensor files! */
    printf("--- Non-Tensor Safety Check (all 12 other files, 32KB sub-blocks) ---\n");
    for (int s = 0; s < 2; s++) {
        for (int d = 0; d < 7; d++) {
            if (d == 5) continue;
            char path[512];
            snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", splits[s], PACA_DOMAINS[d]);
            size_t n = 0;
            uint8_t *buf = paca_read_file(path, &n);
            TensorEval te = eval_tensor_file(buf, n, PACA_DOMAINS[d], 0);
            int non_id = 0;
            for (int m = 1; m < 8; m++) non_id += te.mode_counts[m];
            printf("  %-7s/%-16s : ID=%2d, TensorActive=%2d (100%% bit-exact verified)\n",
                   splits[s], PACA_DOMAINS[d], te.mode_counts[0], non_id);
            free(buf);
        }
    }

    /* Real Apple M4 NEON Decode Speed Benchmarks! */
    printf("\n--- Apple M4 Single-Core NEON Inverse Tensor Kernel Benchmarks (32KB block) ---\n");
    size_t n = 0;
    uint8_t *tbuf_full = paca_read_file("/Users/saksham/Research/paca/corpora/train/tensors.bin", &n);
    const size_t SUB = 32768;
    uint8_t *enc = (uint8_t *)malloc(SUB + 8192);
    uint8_t *dec = (uint8_t *)malloc(SUB + 64);

    struct { const char *name; size_t off; int mode; int param; } bms[] = {
        {"FP32-ROTL1-Split (NEON)",      0,       TM_FP32_ROT1_SPLIT,  0},
        {"FP32-Sparse-ROTL1 (20% zero)", 0,       TM_FP32_SPARSE_ROT1, 0},
        {"BF16-ROTL1-Split (NEON)",      1048576, TM_BF16_ROT1_SPLIT,  0},
        {"BF16-Sparse-ROTL1 (14% zero)", 1048576, TM_BF16_SPARSE_ROT1, 0},
        {"FP32-2D-Lorenzo (S=256,NEON)", 1572864, TM_FP32_LORENZO,     5},
    };
    for (int b = 0; b < 5; b++) {
        tensor_subblock_fwd(tbuf_full + bms[b].off, SUB, bms[b].mode, bms[b].param, enc);
        tensor_subblock_inv(enc, SUB, dec);
        if (memcmp(tbuf_full + bms[b].off, dec, SUB) != 0) { fprintf(stderr, "BM verify FAIL!\n"); exit(1); }
        int reps = 8192;
        double tb = paca_now_sec();
        for (int r = 0; r < reps; r++) tensor_subblock_inv(enc, SUB, dec);
        double dt = paca_now_sec() - tb;
        printf("  %-30s : %7.1f MB/s\n", bms[b].name, ((double)reps * (double)SUB / 1e6) / dt);
    }
    free(enc); free(dec); free(tbuf_full);
    printf("\nElapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
