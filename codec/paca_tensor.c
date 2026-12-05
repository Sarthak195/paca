#pragma STDC FP_CONTRACT OFF
#include "paca_internal.h"

#include <stdlib.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * Mode 2: IEEE-754 32 KiB Sub-Block Tensor Codec (Zero LZ77, Pure Plane tANS)
 *
 * Strictly bit-exact on all IEEE-754 patterns (NaNs, subnormals, -0.0, odd len).
 * ============================================================================ */

#define PACA_TENSOR_SUB_SIZE 65536u

enum {
    TMODE_ID              = 0,
    TMODE_FP32_SPARSE_R1  = 1,
    TMODE_BF16_SPARSE_R1  = 2,
    TMODE_FP32_R1         = 3,
    TMODE_BF16_R1         = 4,
    TMODE_FP32_VAFF_ORD   = 5
};

static const size_t kTensorStrides[6] = {0, 64, 128, 256, 512, 1024};

static inline uint32_t rotl32_1(uint32_t x) { return (x << 1) | (x >> 31); }
static inline uint32_t rotr32_1(uint32_t x) { return (x >> 1) | (x << 31); }
static inline uint16_t rotl16_1(uint16_t x) { return (uint16_t)((x << 1) | (x >> 15)); }
static inline uint16_t rotr16_1(uint16_t x) { return (uint16_t)((x >> 1) | (x << 15)); }

static inline uint32_t f32_to_ord(uint32_t u) { return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u); }
static inline uint32_t ord_to_f32(uint32_t v) { return (v & 0x80000000u) ? (v ^ 0x80000000u) : ~v; }
static inline uint32_t zz_enc32(int32_t d)    { return ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); }
static inline int32_t  zz_dec32(uint32_t z)   { return (int32_t)((z >> 1) ^ -(int32_t)(z & 1u)); }

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* Non-FMA exact IEEE-754 2*a - b (matches NEON vsubq_f32(vmulq_f32(2, a), b) bit-for-bit!) */
static inline float vaff_pred_scalar(uint32_t u1, uint32_t u2) {
    float f1 = u2f(u1);
    float f2 = u2f(u2);
    float twice = 2.0f * f1;
    return twice - f2;
}

/* Fast 4 KiB 4-byte LZ match-rate probe (< 3 us) to distinguish raw float/image
 * streams (tensors.bin, sao, x-ray: <20% hits) from LZ-rich binaries (mozilla: 50-85%). */
static uint32_t tensor_lz4_hit_pct(const uint8_t *in, size_t len) {
    size_t n = (len < 4096u) ? len : 4096u;
    if (n < 16u) return 0u;
    uint32_t ht[1024];
    memset(ht, 0, sizeof(ht));
    uint32_t hits = 0;
    for (size_t i = 0; i + 4u <= n; i++) {
        uint32_t v = paca_read_le32(in + i);
        uint32_t h = (v * 2654435761u) >> 22;
        if (ht[h] == (v | 1u)) {
            hits++;
        } else {
            ht[h] = v | 1u;
        }
    }
    return (hits * 100u) / (uint32_t)(n - 3u);
}

bool paca_tensor_is_candidate(const uint8_t *in, size_t len, bool *out_low_lz) {
    if (out_low_lz) *out_low_lz = false;
    if (len < 1024u) return false;
    size_t sample = (len < 8192u) ? len : 8192u;
    uint32_t ascii = 0;
    for (size_t i = 0; i < sample; i++) {
        uint8_t c = in[i];
        if ((c >= 32u && c <= 126u) || c == '\n' || c == '\r' || c == '\t') ascii++;
    }
    if (ascii * 100u > sample * 75u) return false;

    /* Check IEEE-754 FP32 (rotl32_1 top byte) and BF16/16-bit (rotl16_1 top byte)
     * exponent concentration. Rejects random/encrypted/x86-code blocks cleanly! */
    uint32_t cnt32[256] = {0}, cnt16[256] = {0};
    uint32_t nz32 = 0, nz16 = 0;
    for (size_t i = 0; i + 4u <= sample; i += 4u) {
        uint32_t u = paca_read_le32(in + i);
        if (u != 0u) {
            nz32++;
            cnt32[rotl32_1(u) >> 24]++;
        }
    }
    for (size_t i = 0; i + 2u <= sample; i += 2u) {
        uint16_t u = paca_read_le16(in + i);
        if (u != 0u) {
            nz16++;
            cnt16[rotl16_1(u) >> 8]++;
        }
    }

    /* Sum top-8 most frequent exponent buckets */
    uint32_t top32[8] = {0}, top16[8] = {0};
    for (int s = 0; s < 256; s++) {
        uint32_t c3 = cnt32[s];
        if (c3 > top32[7]) {
            int k = 7;
            while (k > 0 && c3 > top32[k - 1]) { top32[k] = top32[k - 1]; k--; }
            top32[k] = c3;
        }
        uint32_t c1 = cnt16[s];
        if (c1 > top16[7]) {
            int k = 7;
            while (k > 0 && c1 > top16[k - 1]) { top16[k] = top16[k - 1]; k--; }
            top16[k] = c1;
        }
    }
    uint32_t sum32 = 0, sum16 = 0;
    for (int k = 0; k < 8; k++) { sum32 += top32[k]; sum16 += top16[k]; }

    bool fp32_like = (nz32 >= 64u) && (sum32 * 100u >= nz32 * 52u);
    bool bf16_like = (nz16 >= 128u) && (sum16 * 100u >= nz16 * 60u);
    if (!fp32_like && !bf16_like) return false;

    uint32_t lz_pct = tensor_lz4_hit_pct(in, len);
    if (out_low_lz) *out_low_lz = (lz_pct < 20u);
    return true;
}

static double estimate_plane_bits(const uint8_t *p, size_t n) {
    if (n == 0) return 8.0;
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[p[i]]++;
    double tb = paca_tans_estimate_bits(cnt, 256, 10, NULL);
    double rb = 8.0 * (double)n + 8.0;
    return (tb < rb) ? tb : rb;
}

/* Forward transform of a 32 KiB sub-block into `buf`:
 *   TMODE_ID:            p[0..n)
 *   TMODE_FP32_R1:       p3[cnt] | p2[cnt] | p1[cnt] | p0[cnt] | rem[n&3]
 *   TMODE_BF16_R1:       p1[cnt] | p0[cnt] | rem[n&1]
 *   TMODE_FP32_SPARSE_R1: mask[mb] | p3[nz] | p2[nz] | p1[nz] | p0[nz] | rem[n&3] (sets *out_nz)
 *   TMODE_BF16_SPARSE_R1: mask[mb] | p1[nz] | p0[nz] | rem[n&1] (sets *out_nz)
 *   TMODE_FP32_VAFF_ORD: p3[cnt] | p2[cnt] | p1[cnt] | p0[cnt] | rem[n&3]
 */
static void tensor_sub_fwd(const uint8_t *in, size_t n, int mode, int param,
                           uint8_t *buf, uint32_t *out_nz) {
    *out_nz = 0;
    if (mode == TMODE_ID) {
        memcpy(buf, in, n);
        return;
    }
    if (mode == TMODE_FP32_R1) {
        size_t cnt = n >> 2, rem = n & 3u;
        uint8_t *p3 = buf, *p2 = buf + cnt, *p1 = buf + 2 * cnt, *p0 = buf + 3 * cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u = paca_read_le32(in + 4 * i);
            uint32_t v = rotl32_1(u);
            p3[i] = (uint8_t)(v >> 24);
            p2[i] = (uint8_t)(v >> 16);
            p1[i] = (uint8_t)(v >> 8);
            p0[i] = (uint8_t)v;
        }
        if (rem) memcpy(buf + 4 * cnt, in + 4 * cnt, rem);
        return;
    }
    if (mode == TMODE_BF16_R1) {
        size_t cnt = n >> 1, rem = n & 1u;
        uint8_t *p1 = buf, *p0 = buf + cnt;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u = paca_read_le16(in + 2 * i);
            uint16_t v = rotl16_1(u);
            p1[i] = (uint8_t)(v >> 8);
            p0[i] = (uint8_t)v;
        }
        if (rem) buf[2 * cnt] = in[2 * cnt];
        return;
    }
    if (mode == TMODE_FP32_SPARSE_R1) {
        size_t cnt = n >> 2, rem = n & 3u, mb = (cnt + 7u) >> 3;
        uint32_t nz = 0;
        for (size_t i = 0; i < cnt; i++) {
            if (paca_read_le32(in + 4 * i) != 0) nz++;
        }
        *out_nz = nz;
        uint8_t *mask = buf;
        memset(mask, 0, mb);
        uint8_t *p3 = buf + mb;
        uint8_t *p2 = p3 + nz;
        uint8_t *p1 = p2 + nz;
        uint8_t *p0 = p1 + nz;
        size_t k = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint32_t u = paca_read_le32(in + 4 * i);
            if (u != 0) {
                mask[i >> 3] |= (uint8_t)(1u << (i & 7u));
                uint32_t v = rotl32_1(u);
                p3[k] = (uint8_t)(v >> 24);
                p2[k] = (uint8_t)(v >> 16);
                p1[k] = (uint8_t)(v >> 8);
                p0[k] = (uint8_t)v;
                k++;
            }
        }
        if (rem) memcpy(p0 + nz, in + 4 * cnt, rem);
        return;
    }
    if (mode == TMODE_BF16_SPARSE_R1) {
        size_t cnt = n >> 1, rem = n & 1u, mb = (cnt + 7u) >> 3;
        uint32_t nz = 0;
        for (size_t i = 0; i < cnt; i++) {
            if (paca_read_le16(in + 2 * i) != 0) nz++;
        }
        *out_nz = nz;
        uint8_t *mask = buf;
        memset(mask, 0, mb);
        uint8_t *p1 = buf + mb;
        uint8_t *p0 = p1 + nz;
        size_t k = 0;
        for (size_t i = 0; i < cnt; i++) {
            uint16_t u = paca_read_le16(in + 2 * i);
            if (u != 0) {
                mask[i >> 3] |= (uint8_t)(1u << (i & 7u));
                uint16_t v = rotl16_1(u);
                p1[k] = (uint8_t)(v >> 8);
                p0[k] = (uint8_t)v;
                k++;
            }
        }
        if (rem) p0[nz] = in[2 * cnt];
        return;
    }
    /* TMODE_FP32_VAFF_ORD */
    size_t S = kTensorStrides[param % 6];
    size_t cnt = n >> 2, rem = n & 3u;
    static _Thread_local uint32_t raw[PACA_TENSOR_SUB_SIZE / 4];
    memcpy(raw, in, cnt * 4);
    uint8_t *p3 = buf, *p2 = buf + cnt, *p1 = buf + 2 * cnt, *p0 = buf + 3 * cnt;
    for (size_t i = 0; i < cnt; i++) {
        float pf = 0.0f;
        if (S == 0) {
            pf = (i >= 2) ? vaff_pred_scalar(raw[i - 1], raw[i - 2]) : (i ? u2f(raw[i - 1]) : 0.0f);
        } else if (i >= 2 * S) {
            pf = vaff_pred_scalar(raw[i - S], raw[i - 2 * S]);
        } else if (i >= S) {
            pf = u2f(raw[i - S]);
        } else {
            pf = i ? u2f(raw[i - 1]) : 0.0f;
        }
        uint32_t z = zz_enc32((int32_t)(f32_to_ord(raw[i]) - f32_to_ord(f2u(pf))));
        p3[i] = (uint8_t)(z >> 24);
        p2[i] = (uint8_t)(z >> 16);
        p1[i] = (uint8_t)(z >> 8);
        p0[i] = (uint8_t)z;
    }
    if (rem) memcpy(buf + 4 * cnt, in + 4 * cnt, rem);
}

static double tensor_sub_est_bits(const uint8_t *buf, size_t n, int mode, uint32_t nz) {
    double bits = 16.0;
    if (mode == TMODE_ID) {
        return bits + estimate_plane_bits(buf, n);
    }
    if (mode == TMODE_FP32_R1 || mode == TMODE_FP32_VAFF_ORD) {
        size_t cnt = n >> 2;
        for (int k = 0; k < 4; k++) bits += estimate_plane_bits(buf + k * cnt, cnt);
        return bits + 8.0 * (double)(n & 3u);
    }
    if (mode == TMODE_BF16_R1) {
        size_t cnt = n >> 1;
        bits += estimate_plane_bits(buf, cnt);
        bits += estimate_plane_bits(buf + cnt, cnt);
        return bits + 8.0 * (double)(n & 1u);
    }
    if (mode == TMODE_FP32_SPARSE_R1) {
        size_t cnt = n >> 2, mb = (cnt + 7u) >> 3;
        bits += 32.0 + estimate_plane_bits(buf, mb);
        const uint8_t *p = buf + mb;
        for (int k = 0; k < 4; k++) bits += estimate_plane_bits(p + k * nz, nz);
        return bits + 8.0 * (double)(n & 3u);
    }
    if (mode == TMODE_BF16_SPARSE_R1) {
        size_t cnt = n >> 1, mb = (cnt + 7u) >> 3;
        bits += 32.0 + estimate_plane_bits(buf, mb);
        const uint8_t *p = buf + mb;
        bits += estimate_plane_bits(p, nz);
        bits += estimate_plane_bits(p + nz, nz);
        return bits + 8.0 * (double)(n & 1u);
    }
    return 1e30;
}

static size_t tensor_sub_encode(const uint8_t *buf, size_t n, int mode, int param,
                                uint32_t nz, uint8_t *dst, size_t dst_cap) {
    if (dst_cap < 2) return PACA_ERROR;
    size_t pos = 0;
    dst[pos++] = (uint8_t)((mode & 0x0Fu) | ((param & 0x0Fu) << 4));

    if (mode == TMODE_ID) {
        size_t c = paca_tans_encode_o0(buf, n, 256, (n <= 16384) ? 9 : 10, dst + pos, dst_cap - pos);
        if (c == PACA_ERROR) return PACA_ERROR;
        return pos + c;
    }
    if (mode == TMODE_FP32_R1 || mode == TMODE_FP32_VAFF_ORD) {
        size_t cnt = n >> 2, rem = n & 3u;
        int tlog = (cnt <= 16384) ? 9 : 10;
        for (int k = 0; k < 4; k++) {
            size_t c = paca_tans_encode_o0(buf + k * cnt, cnt, 256, tlog, dst + pos, dst_cap - pos);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;
        }
        if (rem) {
            if (pos + rem > dst_cap) return PACA_ERROR;
            memcpy(dst + pos, buf + 4 * cnt, rem);
            pos += rem;
        }
        return pos;
    }
    if (mode == TMODE_BF16_R1) {
        size_t cnt = n >> 1, rem = n & 1u;
        int tlog = (cnt <= 16384) ? 9 : 10;
        for (int k = 0; k < 2; k++) {
            size_t c = paca_tans_encode_o0(buf + k * cnt, cnt, 256, tlog, dst + pos, dst_cap - pos);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;
        }
        if (rem) {
            if (pos + rem > dst_cap) return PACA_ERROR;
            dst[pos++] = buf[2 * cnt];
        }
        return pos;
    }
    if (mode == TMODE_FP32_SPARSE_R1 || mode == TMODE_BF16_SPARSE_R1) {
        int planes = (mode == TMODE_FP32_SPARSE_R1) ? 4 : 2;
        size_t cnt = n / (size_t)planes;
        size_t rem = n - cnt * (size_t)planes;
        size_t mb = (cnt + 7u) >> 3;

        size_t w = paca_uvarint_write(dst + pos, dst_cap - pos, nz);
        if (w == 0) return PACA_ERROR;
        pos += w;

        size_t c = paca_tans_encode_o0(buf, mb, 256, 9, dst + pos, dst_cap - pos);
        if (c == PACA_ERROR) return PACA_ERROR;
        pos += c;

        int tlog = (nz <= 16384) ? 9 : 10;
        const uint8_t *p = buf + mb;
        for (int k = 0; k < planes; k++) {
            c = paca_tans_encode_o0(p + k * nz, nz, 256, tlog, dst + pos, dst_cap - pos);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;
        }
        if (rem) {
            if (pos + rem > dst_cap) return PACA_ERROR;
            memcpy(dst + pos, p + (size_t)planes * nz, rem);
            pos += rem;
        }
        return pos;
    }
    return PACA_ERROR;
}

size_t paca_tensor_compress_block(const uint8_t *in, size_t len, int level,
                                  uint8_t *dst, size_t dst_cap) {
    if (len == 0 || dst_cap < 2) return PACA_ERROR;
    if (!paca_tensor_is_candidate(in, len, NULL)) return PACA_ERROR;

    uint8_t *best_tb = (uint8_t *)malloc(PACA_TENSOR_SUB_SIZE + 8192);
    uint8_t *try_tb  = (uint8_t *)malloc(PACA_TENSOR_SUB_SIZE + 8192);
    if (!best_tb || !try_tb) {
        free(best_tb); free(try_tb);
        return PACA_ERROR;
    }

    size_t out_pos = 0;
    dst[out_pos++] = PACA_BLK_TENSOR;

    for (size_t off = 0; off < len; off += PACA_TENSOR_SUB_SIZE) {
        size_t sub_len = (off + PACA_TENSOR_SUB_SIZE <= len) ? PACA_TENSOR_SUB_SIZE : (len - off);
        const uint8_t *sub = in + off;

        int best_mode = TMODE_ID, best_param = 0;
        uint32_t best_nz = 0;
        tensor_sub_fwd(sub, sub_len, TMODE_ID, 0, best_tb, &best_nz);
        double best_bits = tensor_sub_est_bits(best_tb, sub_len, TMODE_ID, 0);

        if (sub_len >= 128) {
            const int simples[4] = {
                TMODE_FP32_SPARSE_R1, TMODE_BF16_SPARSE_R1,
                TMODE_FP32_R1,        TMODE_BF16_R1
            };
            for (int i = 0; i < 4; i++) {
                uint32_t nz = 0;
                tensor_sub_fwd(sub, sub_len, simples[i], 0, try_tb, &nz);
                double b = tensor_sub_est_bits(try_tb, sub_len, simples[i], nz);
                if (b < best_bits) {
                    best_bits = b; best_mode = simples[i]; best_param = 0; best_nz = nz;
                    uint8_t *sw = best_tb; best_tb = try_tb; try_tb = sw;
                }
            }

            /* Predictive NEON Vertical-Affine */
            if (level >= 6) {
                for (int si = 0; si < 6; si++) {
                    uint32_t nz = 0;
                    tensor_sub_fwd(sub, sub_len, TMODE_FP32_VAFF_ORD, si, try_tb, &nz);
                    double b = tensor_sub_est_bits(try_tb, sub_len, TMODE_FP32_VAFF_ORD, 0);
                    if (b < best_bits) {
                        best_bits = b; best_mode = TMODE_FP32_VAFF_ORD; best_param = si; best_nz = 0;
                        uint8_t *sw = best_tb; best_tb = try_tb; try_tb = sw;
                    }
                }
            } else {
                const int fast_si[2] = {0, 3}; /* S=0 (1D), S=256 (2D) */
                for (int k = 0; k < 2; k++) {
                    int si = fast_si[k];
                    uint32_t nz = 0;
                    tensor_sub_fwd(sub, sub_len, TMODE_FP32_VAFF_ORD, si, try_tb, &nz);
                    double b = tensor_sub_est_bits(try_tb, sub_len, TMODE_FP32_VAFF_ORD, 0);
                    if (b < best_bits) {
                        best_bits = b; best_mode = TMODE_FP32_VAFF_ORD; best_param = si; best_nz = 0;
                        uint8_t *sw = best_tb; best_tb = try_tb; try_tb = sw;
                    }
                }
            }
        }

        size_t enc_sz = tensor_sub_encode(best_tb, sub_len, best_mode, best_param,
                                          best_nz, dst + out_pos, dst_cap - out_pos);
        if (enc_sz == PACA_ERROR) {
            free(best_tb); free(try_tb);
            return PACA_ERROR;
        }
        out_pos += enc_sz;
    }

    free(best_tb);
    free(try_tb);
    return out_pos;
}

/* ============================================================================
 * Ultra-Fast NEON Inverse Tensor Sub-Block Decoder (Zero Per-Block Malloc!)
 * ============================================================================ */

static _Thread_local uint8_t g_tdec_scratch[PACA_TENSOR_SUB_SIZE * 2u + 16384u] __attribute__((aligned(64)));

#if defined(__aarch64__)
static uint8_t g_bf16_sparse_tbl[256][16] __attribute__((aligned(64)));
static uint8_t g_fp32_sparse_tbl[16][16]  __attribute__((aligned(64)));
static uint8_t g_popcnt8[256]             __attribute__((aligned(64)));
static bool    g_tensor_tbl_init = false;

static void init_tensor_sparse_tables(void) {
    if (__builtin_expect(g_tensor_tbl_init, 1)) return;
    for (int m = 0; m < 256; m++) {
        int rank = 0;
        for (int b = 0; b < 8; b++) {
            if ((m >> b) & 1) {
                g_bf16_sparse_tbl[m][2 * b]     = (uint8_t)(2 * rank);
                g_bf16_sparse_tbl[m][2 * b + 1] = (uint8_t)(2 * rank + 1);
                rank++;
            } else {
                g_bf16_sparse_tbl[m][2 * b]     = 0xFFu;
                g_bf16_sparse_tbl[m][2 * b + 1] = 0xFFu;
            }
        }
        g_popcnt8[m] = (uint8_t)rank;
    }
    for (int m = 0; m < 16; m++) {
        int rank = 0;
        for (int b = 0; b < 4; b++) {
            if ((m >> b) & 1) {
                g_fp32_sparse_tbl[m][4 * b + 0] = (uint8_t)(4 * rank + 0);
                g_fp32_sparse_tbl[m][4 * b + 1] = (uint8_t)(4 * rank + 1);
                g_fp32_sparse_tbl[m][4 * b + 2] = (uint8_t)(4 * rank + 2);
                g_fp32_sparse_tbl[m][4 * b + 3] = (uint8_t)(4 * rank + 3);
                rank++;
            } else {
                g_fp32_sparse_tbl[m][4 * b + 0] = 0xFFu;
                g_fp32_sparse_tbl[m][4 * b + 1] = 0xFFu;
                g_fp32_sparse_tbl[m][4 * b + 2] = 0xFFu;
                g_fp32_sparse_tbl[m][4 * b + 3] = 0xFFu;
            }
        }
    }
    g_tensor_tbl_init = true;
}

/* Pure-register NEON interleave + ROTR1 for 16 FP32s (ZERO stack temp, ZERO store-fwd stall!) */
static inline void neon_interleave_rotr32_16(const uint8_t *p0, const uint8_t *p1,
                                             const uint8_t *p2, const uint8_t *p3,
                                             uint8_t *dst) {
    uint8x16_t b0 = vld1q_u8(p0), b1 = vld1q_u8(p1);
    uint8x16_t b2 = vld1q_u8(p2), b3 = vld1q_u8(p3);
    uint16x8_t lo01 = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
    uint16x8_t hi01 = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
    uint16x8_t lo23 = vreinterpretq_u16_u8(vzip1q_u8(b2, b3));
    uint16x8_t hi23 = vreinterpretq_u16_u8(vzip2q_u8(b2, b3));

    uint32x4_t w0 = vreinterpretq_u32_u16(vzip1q_u16(lo01, lo23));
    uint32x4_t w1 = vreinterpretq_u32_u16(vzip2q_u16(lo01, lo23));
    uint32x4_t w2 = vreinterpretq_u32_u16(vzip1q_u16(hi01, hi23));
    uint32x4_t w3 = vreinterpretq_u32_u16(vzip2q_u16(hi01, hi23));

    vst1q_u8(dst +  0, vreinterpretq_u8_u32(vorrq_u32(vshrq_n_u32(w0, 1), vshlq_n_u32(w0, 31))));
    vst1q_u8(dst + 16, vreinterpretq_u8_u32(vorrq_u32(vshrq_n_u32(w1, 1), vshlq_n_u32(w1, 31))));
    vst1q_u8(dst + 32, vreinterpretq_u8_u32(vorrq_u32(vshrq_n_u32(w2, 1), vshlq_n_u32(w2, 31))));
    vst1q_u8(dst + 48, vreinterpretq_u8_u32(vorrq_u32(vshrq_n_u32(w3, 1), vshlq_n_u32(w3, 31))));
}

/* Pure-register NEON interleave + ROTR1 for 16 BF16s (ZERO stack temp!) */
static inline void neon_interleave_rotr16_16(const uint8_t *p0, const uint8_t *p1, uint8_t *dst) {
    uint8x16_t b0 = vld1q_u8(p0), b1 = vld1q_u8(p1);
    uint16x8_t w0 = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
    uint16x8_t w1 = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
    vst1q_u8(dst +  0, vreinterpretq_u8_u16(vorrq_u16(vshrq_n_u16(w0, 1), vshlq_n_u16(w0, 15))));
    vst1q_u8(dst + 16, vreinterpretq_u8_u16(vorrq_u16(vshrq_n_u16(w1, 1), vshlq_n_u16(w1, 15))));
}
#endif

static inline uint32_t count_mask_bits(const uint8_t *mask, size_t cnt) {
    size_t full_bytes = cnt >> 3;
    uint32_t pop = 0;
    size_t i = 0;
    while (i + 8 <= full_bytes) {
        uint64_t w;
        memcpy(&w, mask + i, 8);
        pop += (uint32_t)__builtin_popcountll(w);
        i += 8;
    }
    while (i < full_bytes) {
        pop += (uint32_t)__builtin_popcount(mask[i]);
        i++;
    }
    size_t rem_bits = cnt & 7u;
    if (rem_bits > 0) {
        uint8_t b = mask[full_bytes];
        if ((b >> rem_bits) != 0) return UINT32_MAX; /* Non-zero padding bit = corrupted! */
        pop += (uint32_t)__builtin_popcount(b);
    }
    return pop;
}

size_t paca_tensor_decompress_block(const uint8_t *src, size_t src_len,
                                    uint8_t *out, size_t raw_len) {
    size_t spos = 0;

    for (size_t off = 0; off < raw_len; off += PACA_TENSOR_SUB_SIZE) {
        size_t sub_len = (off + PACA_TENSOR_SUB_SIZE <= raw_len) ? PACA_TENSOR_SUB_SIZE : (raw_len - off);
        uint8_t *sub_out = out + off;

        if (spos >= src_len) return PACA_ERROR;
        uint8_t hdr = src[spos++];
        int mode  = hdr & 0x0Fu;
        int param = hdr >> 4;

        if (mode == TMODE_ID) {
            if (param != 0) return PACA_ERROR;
            size_t c = paca_tans_decode_o0(src + spos, src_len - spos, 256, sub_out, sub_len);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
        } else if (mode == TMODE_FP32_R1) {
            if (param != 0) return PACA_ERROR;
            size_t cnt = sub_len >> 2, rem = sub_len & 3u;
            uint8_t *p3 = g_tdec_scratch;
            uint8_t *p2 = p3 + cnt;
            uint8_t *p1 = p2 + cnt;
            uint8_t *p0 = p1 + cnt;
            uint8_t *pl[4] = {p3, p2, p1, p0};
            for (int k = 0; k < 4; k++) {
                size_t c = paca_tans_decode_o0(src + spos, src_len - spos, 256, pl[k], cnt);
                if (c == PACA_ERROR) return PACA_ERROR;
                spos += c;
            }
            size_t i = 0;
#if defined(__aarch64__)
            for (; i + 16 <= cnt; i += 16) {
                neon_interleave_rotr32_16(p0 + i, p1 + i, p2 + i, p3 + i, sub_out + 4 * i);
            }
#endif
            for (; i < cnt; i++) {
                uint32_t v = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) |
                             ((uint32_t)p1[i] << 8)  | (uint32_t)p0[i];
                paca_write_le32(sub_out + 4 * i, rotr32_1(v));
            }
            if (rem) {
                if (spos + rem > src_len) return PACA_ERROR;
                memcpy(sub_out + 4 * cnt, src + spos, rem);
                spos += rem;
            }
        } else if (mode == TMODE_BF16_R1) {
            if (param != 0) return PACA_ERROR;
            size_t cnt = sub_len >> 1, rem = sub_len & 1u;
            uint8_t *p1 = g_tdec_scratch;
            uint8_t *p0 = p1 + cnt;
            size_t c = paca_tans_decode_o0(src + spos, src_len - spos, 256, p1, cnt);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
            c = paca_tans_decode_o0(src + spos, src_len - spos, 256, p0, cnt);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;

            size_t i = 0;
#if defined(__aarch64__)
            for (; i + 16 <= cnt; i += 16) {
                neon_interleave_rotr16_16(p0 + i, p1 + i, sub_out + 2 * i);
            }
#endif
            for (; i < cnt; i++) {
                uint16_t v = (uint16_t)(((uint16_t)p1[i] << 8) | p0[i]);
                paca_write_le16(sub_out + 2 * i, rotr16_1(v));
            }
            if (rem) {
                if (spos + rem > src_len) return PACA_ERROR;
                sub_out[2 * cnt] = src[spos++];
            }
        } else if (mode == TMODE_FP32_SPARSE_R1) {
            if (param != 0) return PACA_ERROR;
            size_t cnt = sub_len >> 2, rem = sub_len & 3u, mb = (cnt + 7u) >> 3;
            uint64_t nz64 = 0;
            size_t r = paca_uvarint_read(src + spos, src_len - spos, &nz64);
            if (r == 0 || nz64 > cnt) return PACA_ERROR;
            spos += r;
            uint32_t nz = (uint32_t)nz64;

            uint8_t *mask = g_tdec_scratch;
            size_t c = paca_tans_decode_o0(src + spos, src_len - spos, 256, mask, mb);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;

            if (count_mask_bits(mask, cnt) != nz) return PACA_ERROR;

            uint8_t *p3 = mask + ((mb + 15u) & ~(size_t)15u);
            uint8_t *p2 = p3 + nz;
            uint8_t *p1 = p2 + nz;
            uint8_t *p0 = p1 + nz;
            uint8_t *pl[4] = {p3, p2, p1, p0};
            for (int k = 0; k < 4; k++) {
                c = paca_tans_decode_o0(src + spos, src_len - spos, 256, pl[k], nz);
                if (c == PACA_ERROR) return PACA_ERROR;
                spos += c;
            }

            size_t k = 0;
            size_t full_bytes = cnt >> 3;
#if defined(__aarch64__)
            init_tensor_sparse_tables();
            uint8_t *nz_buf = p0 + ((nz + 15u) & ~(size_t)15u);
            size_t zi = 0;
            for (; zi + 16 <= nz; zi += 16) {
                neon_interleave_rotr32_16(p0 + zi, p1 + zi, p2 + zi, p3 + zi, nz_buf + 4 * zi);
            }
            for (; zi < nz; zi++) {
                uint32_t v = ((uint32_t)p3[zi] << 24) | ((uint32_t)p2[zi] << 16) |
                             ((uint32_t)p1[zi] << 8)  | (uint32_t)p0[zi];
                paca_write_le32(nz_buf + 4 * zi, rotr32_1(v));
            }
            memset(nz_buf + 4 * (size_t)nz, 0, 16);
            for (size_t bi = 0; bi < full_bytes; bi++) {
                uint8_t m = mask[bi];
                uint8_t m0 = m & 15u;
                uint8_t m1 = m >> 4;
                uint8_t *dst8 = sub_out + (bi << 5);
                vst1q_u8(dst8,      vqtbl1q_u8(vld1q_u8(nz_buf + (k << 2)), vld1q_u8(g_fp32_sparse_tbl[m0])));
                k += g_popcnt8[m0];
                vst1q_u8(dst8 + 16, vqtbl1q_u8(vld1q_u8(nz_buf + (k << 2)), vld1q_u8(g_fp32_sparse_tbl[m1])));
                k += g_popcnt8[m1];
            }
#else
            for (size_t bi = 0; bi < full_bytes; bi++) {
                uint8_t m = mask[bi];
                uint8_t *dst8 = sub_out + (bi << 5);
                memset(dst8, 0, 32);
                while (m) {
                    int bit = __builtin_ctz(m);
                    m &= (uint8_t)(m - 1u);
                    uint32_t v = ((uint32_t)p3[k] << 24) | ((uint32_t)p2[k] << 16) |
                                 ((uint32_t)p1[k] << 8)  | (uint32_t)p0[k];
                    paca_write_le32(dst8 + (bit << 2), rotr32_1(v));
                    k++;
                }
            }
#endif
            for (size_t i = full_bytes << 3; i < cnt; i++) {
                uint32_t u = 0;
                if ((mask[i >> 3] >> (i & 7u)) & 1u) {
                    uint32_t v = ((uint32_t)p3[k] << 24) | ((uint32_t)p2[k] << 16) |
                                 ((uint32_t)p1[k] << 8)  | (uint32_t)p0[k];
                    u = rotr32_1(v);
                    k++;
                }
                paca_write_le32(sub_out + 4 * i, u);
            }
            if (k != nz) return PACA_ERROR;
            if (rem) {
                if (spos + rem > src_len) return PACA_ERROR;
                memcpy(sub_out + 4 * cnt, src + spos, rem);
                spos += rem;
            }
        } else if (mode == TMODE_BF16_SPARSE_R1) {
            if (param != 0) return PACA_ERROR;
            size_t cnt = sub_len >> 1, rem = sub_len & 1u, mb = (cnt + 7u) >> 3;
            uint64_t nz64 = 0;
            size_t r = paca_uvarint_read(src + spos, src_len - spos, &nz64);
            if (r == 0 || nz64 > cnt) return PACA_ERROR;
            spos += r;
            uint32_t nz = (uint32_t)nz64;

            uint8_t *mask = g_tdec_scratch;
            size_t c = paca_tans_decode_o0(src + spos, src_len - spos, 256, mask, mb);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;

            if (count_mask_bits(mask, cnt) != nz) return PACA_ERROR;

            uint8_t *p1 = mask + ((mb + 15u) & ~(size_t)15u);
            uint8_t *p0 = p1 + nz;
            c = paca_tans_decode_o0(src + spos, src_len - spos, 256, p1, nz);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
            c = paca_tans_decode_o0(src + spos, src_len - spos, 256, p0, nz);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;

            size_t k = 0;
            size_t full_bytes = cnt >> 3;
#if defined(__aarch64__)
            init_tensor_sparse_tables();
            uint8_t *nz_buf = p0 + ((nz + 15u) & ~(size_t)15u);
            size_t zi = 0;
            for (; zi + 16 <= nz; zi += 16) {
                neon_interleave_rotr16_16(p0 + zi, p1 + zi, nz_buf + 2 * zi);
            }
            for (; zi < nz; zi++) {
                uint16_t v = (uint16_t)(((uint16_t)p1[zi] << 8) | p0[zi]);
                paca_write_le16(nz_buf + 2 * zi, rotr16_1(v));
            }
            memset(nz_buf + 2 * (size_t)nz, 0, 16);
            for (size_t bi = 0; bi < full_bytes; bi++) {
                uint8_t m = mask[bi];
                vst1q_u8(sub_out + (bi << 4),
                         vqtbl1q_u8(vld1q_u8(nz_buf + (k << 1)), vld1q_u8(g_bf16_sparse_tbl[m])));
                k += g_popcnt8[m];
            }
#else
            for (size_t bi = 0; bi < full_bytes; bi++) {
                uint8_t m = mask[bi];
                uint8_t *dst8 = sub_out + (bi << 4);
                memset(dst8, 0, 16);
                while (m) {
                    int bit = __builtin_ctz(m);
                    m &= (uint8_t)(m - 1u);
                    uint16_t v = (uint16_t)(((uint16_t)p1[k] << 8) | p0[k]);
                    paca_write_le16(dst8 + (bit << 1), rotr16_1(v));
                    k++;
                }
            }
#endif
            for (size_t i = full_bytes << 3; i < cnt; i++) {
                uint16_t u = 0;
                if ((mask[i >> 3] >> (i & 7u)) & 1u) {
                    uint16_t v = (uint16_t)(((uint16_t)p1[k] << 8) | p0[k]);
                    u = rotr16_1(v);
                    k++;
                }
                paca_write_le16(sub_out + 2 * i, u);
            }
            if (k != nz) return PACA_ERROR;
            if (rem) {
                if (spos + rem > src_len) return PACA_ERROR;
                sub_out[2 * cnt] = src[spos++];
            }
        } else if (mode == TMODE_FP32_VAFF_ORD) {
            if (param >= 6) return PACA_ERROR;
            size_t S = kTensorStrides[param];
            size_t cnt = sub_len >> 2, rem = sub_len & 3u;
            uint8_t *p3 = g_tdec_scratch;
            uint8_t *p2 = p3 + cnt;
            uint8_t *p1 = p2 + cnt;
            uint8_t *p0 = p1 + cnt;
            uint8_t *pl[4] = {p3, p2, p1, p0};
            for (int k = 0; k < 4; k++) {
                size_t c = paca_tans_decode_o0(src + spos, src_len - spos, 256, pl[k], cnt);
                if (c == PACA_ERROR) return PACA_ERROR;
                spos += c;
            }

            static _Thread_local uint32_t raw_buf[PACA_TENSOR_SUB_SIZE / 4] __attribute__((aligned(16)));
            if (S >= 64) {
                size_t i = 0;
                for (; i < S && i < cnt; i++) {
                    uint32_t z = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) |
                                 ((uint32_t)p1[i] << 8)  | (uint32_t)p0[i];
                    float pf = i ? u2f(raw_buf[i - 1]) : 0.0f;
                    raw_buf[i] = ord_to_f32((uint32_t)(f32_to_ord(f2u(pf)) + (uint32_t)zz_dec32(z)));
                }
                for (; i < 2 * S && i < cnt; i++) {
                    uint32_t z = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) |
                                 ((uint32_t)p1[i] << 8)  | (uint32_t)p0[i];
                    uint32_t pu = raw_buf[i - S];
                    raw_buf[i] = ord_to_f32((uint32_t)(f32_to_ord(pu) + (uint32_t)zz_dec32(z)));
                }
#if defined(__aarch64__)
                const uint32x4_t one      = vdupq_n_u32(1u);
                const uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);
                const uint32x4_t all_ones = vdupq_n_u32(0xFFFFFFFFu);
                const float32x4_t two     = vdupq_n_f32(2.0f);
                for (; i + 16 <= cnt; i += 16) {
                    uint8x16x4_t q;
                    q.val[0] = vld1q_u8(p0 + i);
                    q.val[1] = vld1q_u8(p1 + i);
                    q.val[2] = vld1q_u8(p2 + i);
                    q.val[3] = vld1q_u8(p3 + i);
                    uint8_t tmp[64];
                    vst4q_u8(tmp, q);
                    for (int k = 0; k < 4; k++) {
                        size_t idx = i + 4 * (size_t)k;
                        uint32x4_t z = vld1q_u32((const uint32_t *)(tmp + 16 * k));
                        uint32x4_t d = veorq_u32(vshrq_n_u32(z, 1), vsubq_u32(vdupq_n_u32(0), vandq_u32(z, one)));
                        float32x4_t up1 = vld1q_f32((const float *)(raw_buf + idx - S));
                        float32x4_t up2 = vld1q_f32((const float *)(raw_buf + idx - 2 * S));
                        float32x4_t pf  = vsubq_f32(vmulq_f32(two, up1), up2);
                        uint32x4_t pu   = vreinterpretq_u32_f32(pf);
                        uint32x4_t nm   = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(pu), 31));
                        uint32x4_t ord_p = veorq_u32(pu, vbslq_u32(nm, all_ones, sign_bit));
                        uint32x4_t ord_v = vaddq_u32(ord_p, d);
                        uint32x4_t nm2   = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(ord_v), 31));
                        uint32x4_t res   = veorq_u32(ord_v, vbslq_u32(nm2, sign_bit, all_ones));
                        vst1q_u32(raw_buf + idx, res);
                    }
                }
#endif
                for (; i < cnt; i++) {
                    uint32_t z = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) |
                                 ((uint32_t)p1[i] << 8)  | (uint32_t)p0[i];
                    float pf = vaff_pred_scalar(raw_buf[i - S], raw_buf[i - 2 * S]);
                    raw_buf[i] = ord_to_f32((uint32_t)(f32_to_ord(f2u(pf)) + (uint32_t)zz_dec32(z)));
                }
            } else {
                for (size_t i = 0; i < cnt; i++) {
                    uint32_t z = ((uint32_t)p3[i] << 24) | ((uint32_t)p2[i] << 16) |
                                 ((uint32_t)p1[i] << 8)  | (uint32_t)p0[i];
                    float pf = (i >= 2) ? vaff_pred_scalar(raw_buf[i - 1], raw_buf[i - 2])
                                        : (i ? u2f(raw_buf[i - 1]) : 0.0f);
                    raw_buf[i] = ord_to_f32((uint32_t)(f32_to_ord(f2u(pf)) + (uint32_t)zz_dec32(z)));
                }
            }
            memcpy(sub_out, raw_buf, cnt * 4);
            if (rem) {
                if (spos + rem > src_len) return PACA_ERROR;
                memcpy(sub_out + 4 * cnt, src + spos, rem);
                spos += rem;
            }
        } else {
            return PACA_ERROR;
        }
    }

    if (spos != src_len) return PACA_ERROR;
    return 0;
}
