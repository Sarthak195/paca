#include "microjit.h"

#include <arm_neon.h>
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * rANS Parameters (12-bit probability scale, 16-bit word renormalization)
 * ============================================================================ */

#define PROB_BITS  12
#define PROB_SCALE (1u << PROB_BITS)   /* 4096 */
#define PROB_MASK  (PROB_SCALE - 1u)   /* 4095 */
#define RANS_L     (1u << 16)          /* 65536 */
#define STREAM_PAD 32                  /* Safe over-read padding for speculative loads */

typedef struct {
    uint16_t freq;
    uint16_t cum;
} rans_enc_sym_t;

typedef struct {
    rans_enc_sym_t enc[256];
    uint32_t       dec_lut[PROB_SCALE] __attribute__((aligned(64)));
    double         entropy_bpb;
} rans_model_t;

/* Packed dec_lut entry:
 *   bits [0..7]   : sym (uint8_t)
 *   bits [8..19]  : bias = slot - cum_freq (0..4094)
 *   bits [20..31] : freq (1..4095) */
static inline uint32_t pack_lut_entry(uint8_t sym, uint16_t bias, uint16_t freq) {
    return (uint32_t)sym | ((uint32_t)bias << 8) | ((uint32_t)freq << 20);
}

/* Build normalized frequency model (sum == 4096, max_freq <= 4095, every present
 * symbol gets freq >= 1) and packed 16 KB decode LUT. */
static void rans_build_model(rans_model_t *m, const uint8_t *data, size_t len) {
    memset(m, 0, sizeof(*m));
    uint64_t counts[256] = {0};
    for (size_t i = 0; i < len; i++) counts[data[i]]++;

    /* Empirical Shannon entropy */
    double ent = 0.0;
    int active = 0;
    for (int s = 0; s < 256; s++) {
        if (counts[s] > 0) {
            active++;
            double p = (double)counts[s] / (double)len;
            ent -= p * log2(p);
        }
    }
    m->entropy_bpb = ent;

    uint32_t freqs[256] = {0};
    uint32_t total = 0;
    for (int s = 0; s < 256; s++) {
        if (counts[s] > 0) {
            uint32_t f = (uint32_t)((counts[s] * PROB_SCALE + len / 2) / len);
            if (f == 0) f = 1;
            freqs[s] = f;
            total += f;
        }
    }

    /* Guarantee at least 2 symbols have non-zero frequency so max_freq <= 4095 */
    if (active == 1) {
        for (int s = 0; s < 256; s++) {
            if (freqs[s] == 0) {
                freqs[s] = 1;
                total += 1;
                break;
            }
        }
    }

    /* Adjust total to exactly PROB_SCALE (4096) */
    while (total > PROB_SCALE) {
        int best = -1;
        uint32_t best_f = 1;
        for (int s = 0; s < 256; s++) {
            if (freqs[s] > best_f) {
                best_f = freqs[s];
                best = s;
            }
        }
        assert(best >= 0);
        freqs[best]--;
        total--;
    }
    while (total < PROB_SCALE) {
        int best = -1;
        uint64_t best_c = 0;
        for (int s = 0; s < 256; s++) {
            if (counts[s] > best_c && freqs[s] < PROB_SCALE - 1) {
                best_c = counts[s];
                best = s;
            }
        }
        assert(best >= 0);
        freqs[best]++;
        total++;
    }

    uint16_t cum = 0;
    for (int s = 0; s < 256; s++) {
        m->enc[s].freq = (uint16_t)freqs[s];
        m->enc[s].cum  = cum;
        for (uint16_t b = 0; b < freqs[s]; b++) {
            m->dec_lut[cum + b] = pack_lut_entry((uint8_t)s, b, (uint16_t)freqs[s]);
        }
        cum = (uint16_t)(cum + freqs[s]);
    }
    assert(cum == PROB_SCALE);
}

/* ============================================================================
 * Bit-Exact rANS Encoders (Single-Stream N-way & Multi-Stream N-way)
 * ============================================================================ */

static inline void rans_enc_step(uint32_t *state, uint16_t **p_back, rans_enc_sym_t sym) {
    uint32_t x = *state;
    uint64_t x_max = ((uint64_t)(RANS_L >> PROB_BITS) << 16) * (uint64_t)sym.freq;
    if ((uint64_t)x >= x_max) {
        *(--(*p_back)) = (uint16_t)(x & 0xFFFFu);
        x >>= 16;
    }
    *state = ((x / sym.freq) << PROB_BITS) + (x % sym.freq) + sym.cum;
}

typedef struct {
    int       ways;
    int       num_streams; /* 1 (shared), 2, 4, or ways */
    size_t    orig_len;
    uint32_t  init_states[16];
    uint8_t  *buf;         /* Contiguous buffer holding all streams + padding */
    size_t    stream_off[16];
    size_t    stream_bytes[16];
    size_t    total_compressed_bytes;
} rans_encoded_t;

static void rans_encoded_free(rans_encoded_t *enc) {
    free(enc->buf);
    memset(enc, 0, sizeof(*enc));
}

/* Encode `len` bytes into `ways` interleaved rANS lanes spread across
 * `num_streams` independent bitstreams (where `ways % num_streams == 0`).
 * Specifically, lane `k` writes to bitstream `k / (ways / num_streams)`. */
static void rans_encode(const rans_model_t *m, const uint8_t *in, size_t len,
                        int ways, int num_streams, rans_encoded_t *out) {
    assert(ways >= 1 && ways <= 16);
    assert(num_streams >= 1 && num_streams <= ways && (ways % num_streams == 0));

    memset(out, 0, sizeof(*out));
    out->ways = ways;
    out->num_streams = num_streams;
    out->orig_len = len;

    int lanes_per_stream = ways / num_streams;
    size_t max_words_per_stream = (len / (size_t)num_streams) + 64;

    uint16_t **tmp_bufs = (uint16_t **)calloc((size_t)num_streams, sizeof(uint16_t *));
    uint16_t **ptrs     = (uint16_t **)calloc((size_t)num_streams, sizeof(uint16_t *));
    for (int s = 0; s < num_streams; s++) {
        tmp_bufs[s] = (uint16_t *)malloc(max_words_per_stream * sizeof(uint16_t));
        ptrs[s] = tmp_bufs[s] + max_words_per_stream;
    }

    uint32_t states[16];
    for (int k = 0; k < ways; k++) states[k] = RANS_L;

    /* Encode backwards: i = len-1 down to 0 so decoder consumes lanes 0..ways-1 forward */
    for (size_t i = len; i-- > 0;) {
        int lane = (int)(i % (size_t)ways);
        int strm = lane / lanes_per_stream;
        rans_enc_step(&states[lane], &ptrs[strm], m->enc[in[i]]);
    }

    size_t total_alloc = 0;
    size_t total_comp  = 0;
    for (int k = 0; k < ways; k++) out->init_states[k] = states[k];
    for (int s = 0; s < num_streams; s++) {
        size_t words = (size_t)((tmp_bufs[s] + max_words_per_stream) - ptrs[s]);
        size_t bytes = words * sizeof(uint16_t);
        out->stream_bytes[s] = bytes;
        out->stream_off[s]   = total_alloc;
        total_comp  += bytes;
        total_alloc += ((bytes + STREAM_PAD + 15u) & ~15u);
    }

    out->buf = (uint8_t *)calloc(1, total_alloc + 64);
    out->total_compressed_bytes = total_comp + (size_t)ways * 4 + (size_t)num_streams * 4;
    for (int s = 0; s < num_streams; s++) {
        memcpy(out->buf + out->stream_off[s], ptrs[s], out->stream_bytes[s]);
        free(tmp_bufs[s]);
    }
    free(tmp_bufs);
    free(ptrs);
}

/* ============================================================================
 * NEON Precomputed TBL Shuffle Tables (for 4-lane branchless SIMD refill)
 * ============================================================================ */

static uint8x16_t g_tbl1_shuf[16] __attribute__((aligned(64)));
static uint8x16_t g_tbl2_shuf[16] __attribute__((aligned(64)));
static uint8_t    g_tbl_adv[16]   __attribute__((aligned(16)));

static void init_neon_tables(void) {
    for (int mask = 0; mask < 16; mask++) {
        uint8_t s1[16];
        uint8_t s2[16];
        uint8_t src = 0;
        for (int k = 0; k < 4; k++) {
            if (mask & (1 << k)) {
                /* TBL1: place u16 in low 16 bits, zero high 16 bits */
                s1[4 * k + 0] = src;
                s1[4 * k + 1] = (uint8_t)(src + 1);
                s1[4 * k + 2] = 0xFF;
                s1[4 * k + 3] = 0xFF;

                /* TBL2: {s (0..15), raw (16..31)} -> (s << 16) | u16 in ONE op */
                s2[4 * k + 0] = (uint8_t)(16 + src);
                s2[4 * k + 1] = (uint8_t)(16 + src + 1);
                s2[4 * k + 2] = (uint8_t)(4 * k + 0);
                s2[4 * k + 3] = (uint8_t)(4 * k + 1);
                src = (uint8_t)(src + 2);
            } else {
                s1[4 * k + 0] = 0xFF;
                s1[4 * k + 1] = 0xFF;
                s1[4 * k + 2] = 0xFF;
                s1[4 * k + 3] = 0xFF;

                /* TBL2: keep lane unchanged from Vn (s) */
                s2[4 * k + 0] = (uint8_t)(4 * k + 0);
                s2[4 * k + 1] = (uint8_t)(4 * k + 1);
                s2[4 * k + 2] = (uint8_t)(4 * k + 2);
                s2[4 * k + 3] = (uint8_t)(4 * k + 3);
            }
        }
        g_tbl1_shuf[mask] = vld1q_u8(s1);
        g_tbl2_shuf[mask] = vld1q_u8(s2);
        g_tbl_adv[mask]   = src;
    }
}

/* ============================================================================
 * Decoder Variants (All Bit-Exact)
 * ============================================================================ */

static inline uint8_t scalar_step_branchy(uint32_t *state, const uint8_t **ptr,
                                          const uint32_t *lut) {
    uint32_t s = *state;
    uint32_t e = lut[s & PROB_MASK];
    uint32_t bias = (e >> 8) & PROB_MASK;
    uint32_t freq = e >> 20;
    s = freq * (s >> PROB_BITS) + bias;
    if (s < RANS_L) {
        uint16_t w;
        memcpy(&w, *ptr, 2);
        *ptr += 2;
        s = (s << 16) | w;
    }
    *state = s;
    return (uint8_t)e;
}

static inline uint8_t scalar_step_branchless(uint32_t *state, const uint8_t **ptr,
                                             const uint32_t *lut) {
    /* NOTE: Clang -O3 often lowers this ternary + load back into a `cbnz` branch! */
    uint32_t s = *state;
    uint32_t e = lut[s & PROB_MASK];
    uint16_t w;
    memcpy(&w, *ptr, 2);
    uint32_t bias = (e >> 8) & PROB_MASK;
    uint32_t freq = e >> 20;
    s = freq * (s >> PROB_BITS) + bias;
    uint32_t need = (s < RANS_L);
    s = need ? ((s << 16) | w) : s;
    *ptr += (size_t)need * 2;
    *state = s;
    return (uint8_t)e;
}

static inline uint8_t scalar_step_true_csel(uint32_t *state, const uint8_t **ptr,
                                            const uint32_t *lut) {
    /* Guaranteed branchless via explicit ARM64 CMP + CSEL (prevents LLVM cbnz lowering) */
    uint32_t s = *state;
    const uint8_t *p = *ptr;
    uint32_t e = lut[s & PROB_MASK];
    uint16_t w;
    memcpy(&w, p, 2);
    uint32_t bias = (e >> 8) & PROB_MASK;
    uint32_t freq = e >> 20;
    s = freq * (s >> PROB_BITS) + bias;
    uint32_t s_ref = (s << 16) | (uint32_t)w;
    const uint8_t *p_next = p + 2;
    __asm__(
        "cmp  %w0, #16, lsl #12\n\t"
        "csel %w0, %w2, %w0, lo\n\t"
        "csel %1,  %3,  %1,  lo\n\t"
        : "+r"(s), "+r"(p)
        : "r"(s_ref), "r"(p_next)
        : "cc"
    );
    *state = s;
    *ptr = p;
    return (uint8_t)e;
}

/* 1. Scalar 1-way (branchy) */
static void decode_scalar1_branchy(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    uint32_t s = enc->init_states[0];
    const uint8_t *p = enc->buf + enc->stream_off[0];
    size_t n = enc->orig_len;
    for (size_t i = 0; i < n; i++) {
        out[i] = scalar_step_branchy(&s, &p, lut);
    }
}

/* 2. Scalar 1-way (branchless) */
static void decode_scalar1_branchless(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    uint32_t s = enc->init_states[0];
    const uint8_t *p = enc->buf + enc->stream_off[0];
    size_t n = enc->orig_len;
    for (size_t i = 0; i < n; i++) {
        out[i] = scalar_step_branchless(&s, &p, lut);
    }
}

/* 3. Scalar 4-way (single shared stream, branchy) */
static void decode_scalar4_1s_branchy(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    uint32_t s0 = enc->init_states[0], s1 = enc->init_states[1];
    uint32_t s2 = enc->init_states[2], s3 = enc->init_states[3];
    const uint8_t *p = enc->buf + enc->stream_off[0];
    size_t groups = enc->orig_len / 4;
    for (size_t g = 0; g < groups; g++) {
        uint32_t e0 = lut[s0 & PROB_MASK];
        uint32_t e1 = lut[s1 & PROB_MASK];
        uint32_t e2 = lut[s2 & PROB_MASK];
        uint32_t e3 = lut[s3 & PROB_MASK];
        out[0] = (uint8_t)e0; out[1] = (uint8_t)e1;
        out[2] = (uint8_t)e2; out[3] = (uint8_t)e3;
        out += 4;
        s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & PROB_MASK);
        s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & PROB_MASK);
        s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & PROB_MASK);
        s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & PROB_MASK);
        if (s0 < RANS_L) { uint16_t w; memcpy(&w, p, 2); p += 2; s0 = (s0 << 16) | w; }
        if (s1 < RANS_L) { uint16_t w; memcpy(&w, p, 2); p += 2; s1 = (s1 << 16) | w; }
        if (s2 < RANS_L) { uint16_t w; memcpy(&w, p, 2); p += 2; s2 = (s2 << 16) | w; }
        if (s3 < RANS_L) { uint16_t w; memcpy(&w, p, 2); p += 2; s3 = (s3 << 16) | w; }
    }
    uint32_t st[4] = {s0, s1, s2, s3};
    for (size_t t = 0; t < (enc->orig_len & 3); t++) {
        *out++ = scalar_step_branchy(&st[t], &p, lut);
    }
}

/* 4. Scalar 4-way (4 independent streams, branchless) */
static void decode_scalar4_4s_branchless(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    uint32_t s0 = enc->init_states[0], s1 = enc->init_states[1];
    uint32_t s2 = enc->init_states[2], s3 = enc->init_states[3];
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];
    const uint8_t *p2 = enc->buf + enc->stream_off[2];
    const uint8_t *p3 = enc->buf + enc->stream_off[3];
    size_t groups = enc->orig_len / 4;
    for (size_t g = 0; g < groups; g++) {
        out[0] = scalar_step_branchless(&s0, &p0, lut);
        out[1] = scalar_step_branchless(&s1, &p1, lut);
        out[2] = scalar_step_branchless(&s2, &p2, lut);
        out[3] = scalar_step_branchless(&s3, &p3, lut);
        out += 4;
    }
    uint32_t st[4] = {s0, s1, s2, s3};
    const uint8_t *pt[4] = {p0, p1, p2, p3};
    for (size_t t = 0; t < (enc->orig_len & 3); t++) {
        *out++ = scalar_step_branchless(&st[t], &pt[t], lut);
    }
}

/* 5. Scalar 8-way (8 independent streams, branchless) */
static void decode_scalar8_8s_branchless(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    uint32_t s0 = enc->init_states[0], s1 = enc->init_states[1];
    uint32_t s2 = enc->init_states[2], s3 = enc->init_states[3];
    uint32_t s4 = enc->init_states[4], s5 = enc->init_states[5];
    uint32_t s6 = enc->init_states[6], s7 = enc->init_states[7];
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];
    const uint8_t *p2 = enc->buf + enc->stream_off[2];
    const uint8_t *p3 = enc->buf + enc->stream_off[3];
    const uint8_t *p4 = enc->buf + enc->stream_off[4];
    const uint8_t *p5 = enc->buf + enc->stream_off[5];
    const uint8_t *p6 = enc->buf + enc->stream_off[6];
    const uint8_t *p7 = enc->buf + enc->stream_off[7];
    size_t groups = enc->orig_len / 8;
    for (size_t g = 0; g < groups; g++) {
        out[0] = scalar_step_branchless(&s0, &p0, lut);
        out[1] = scalar_step_branchless(&s1, &p1, lut);
        out[2] = scalar_step_branchless(&s2, &p2, lut);
        out[3] = scalar_step_branchless(&s3, &p3, lut);
        out[4] = scalar_step_branchless(&s4, &p4, lut);
        out[5] = scalar_step_branchless(&s5, &p5, lut);
        out[6] = scalar_step_branchless(&s6, &p6, lut);
        out[7] = scalar_step_branchless(&s7, &p7, lut);
        out += 8;
    }
    uint32_t st[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const uint8_t *pt[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    for (size_t t = 0; t < (enc->orig_len & 7); t++) {
        *out++ = scalar_step_branchless(&st[t], &pt[t], lut);
    }
}

/* 5b. Scalar 8-way (8 independent streams, guaranteed branchless CSEL) */
static void decode_scalar8_8s_csel(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    uint32_t s0 = enc->init_states[0], s1 = enc->init_states[1];
    uint32_t s2 = enc->init_states[2], s3 = enc->init_states[3];
    uint32_t s4 = enc->init_states[4], s5 = enc->init_states[5];
    uint32_t s6 = enc->init_states[6], s7 = enc->init_states[7];
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];
    const uint8_t *p2 = enc->buf + enc->stream_off[2];
    const uint8_t *p3 = enc->buf + enc->stream_off[3];
    const uint8_t *p4 = enc->buf + enc->stream_off[4];
    const uint8_t *p5 = enc->buf + enc->stream_off[5];
    const uint8_t *p6 = enc->buf + enc->stream_off[6];
    const uint8_t *p7 = enc->buf + enc->stream_off[7];
    size_t groups = enc->orig_len / 8;
    for (size_t g = 0; g < groups; g++) {
        out[0] = scalar_step_true_csel(&s0, &p0, lut);
        out[1] = scalar_step_true_csel(&s1, &p1, lut);
        out[2] = scalar_step_true_csel(&s2, &p2, lut);
        out[3] = scalar_step_true_csel(&s3, &p3, lut);
        out[4] = scalar_step_true_csel(&s4, &p4, lut);
        out[5] = scalar_step_true_csel(&s5, &p5, lut);
        out[6] = scalar_step_true_csel(&s6, &p6, lut);
        out[7] = scalar_step_true_csel(&s7, &p7, lut);
        out += 8;
    }
    uint32_t st[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const uint8_t *pt[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    for (size_t t = 0; t < (enc->orig_len & 7); t++) {
        *out++ = scalar_step_true_csel(&st[t], &pt[t], lut);
    }
}

/* NEON helper A (baseline): Gather 4 LUT entries via serialized LD1 lane loads */
static inline uint32x4_t neon_gather4_ld1(const uint32_t *lut, uint32x4_t slots) {
    uint32x4_t e = vld1q_dup_u32(&lut[vgetq_lane_u32(slots, 0)]);
    e = vld1q_lane_u32(&lut[vgetq_lane_u32(slots, 1)], e, 1);
    e = vld1q_lane_u32(&lut[vgetq_lane_u32(slots, 2)], e, 2);
    e = vld1q_lane_u32(&lut[vgetq_lane_u32(slots, 3)], e, 3);
    return e;
}

/* NEON helper B (optimized): 2x 64-bit NEON->GPR extracts + 4 parallel scalar
 * LDR [base, idx, LSL #2] loads + 2x 64-bit GPR->NEON pair inserts. */
static inline uint32x4_t neon_gather4_fast(const uint32_t *lut, uint32x4_t s) {
    uint64x2_t s64 = vreinterpretq_u64_u32(s);
    uint64_t lo = vgetq_lane_u64(s64, 0);
    uint64_t hi = vgetq_lane_u64(s64, 1);
    uint32_t e0 = lut[lo & PROB_MASK];
    uint32_t e1 = lut[(lo >> 32) & PROB_MASK];
    uint32_t e2 = lut[hi & PROB_MASK];
    uint32_t e3 = lut[(hi >> 32) & PROB_MASK];
    uint64_t p0 = (uint64_t)e0 | ((uint64_t)e1 << 32);
    uint64_t p1 = (uint64_t)e2 | ((uint64_t)e3 << 32);
    return vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(p0), vcreate_u64(p1)));
}

/* NEON helper: 4-lane rANS step + single-instruction TBL2 branchless refill */
static inline uint32x4_t neon_step4_tbl2(uint32x4_t *s_io, const uint8_t **ptr_io,
                                         const uint32_t *lut,
                                         uint32x4_t v_mask, uint32x4_t v_L,
                                         uint32x4_t v_bits) {
    uint32x4_t s = *s_io;
    uint32x4_t e = neon_gather4_fast(lut, s);
    uint32x4_t freq = vshrq_n_u32(e, 20);
    uint32x4_t bias = vandq_u32(vshrq_n_u32(e, 8), v_mask);
    uint32x4_t q    = vshrq_n_u32(s, PROB_BITS);
    s = vmlaq_u32(bias, freq, q);

    uint32x4_t need = vcltq_u32(s, v_L);
    uint32_t mask = vaddvq_u32(vandq_u32(need, v_bits));
    uint8x16_t raw = vld1q_u8(*ptr_io);
    uint8x16x2_t pair = {{ vreinterpretq_u8_u32(s), raw }};
    *s_io = vreinterpretq_u32_u8(vqtbl2q_u8(pair, g_tbl2_shuf[mask]));
    *ptr_io += g_tbl_adv[mask];
    return e;
}

/* NEON helper: 4-lane rANS step + TBL1 + SHL/ORR/BSL refill (for A/B comparison) */
static inline uint32x4_t neon_step4_tbl1(uint32x4_t *s_io, const uint8_t **ptr_io,
                                         const uint32_t *lut,
                                         uint32x4_t v_mask, uint32x4_t v_L,
                                         uint32x4_t v_bits) {
    uint32x4_t s = *s_io;
    uint32x4_t e = neon_gather4_fast(lut, s);
    uint32x4_t freq = vshrq_n_u32(e, 20);
    uint32x4_t bias = vandq_u32(vshrq_n_u32(e, 8), v_mask);
    uint32x4_t q    = vshrq_n_u32(s, PROB_BITS);
    s = vmlaq_u32(bias, freq, q);

    uint32x4_t need = vcltq_u32(s, v_L);
    uint32_t mask = vaddvq_u32(vandq_u32(need, v_bits));
    uint8x16_t raw = vld1q_u8(*ptr_io);
    uint32x4_t words = vreinterpretq_u32_u8(vqtbl1q_u8(raw, g_tbl1_shuf[mask]));
    uint32x4_t ref = vorrq_u32(vshlq_n_u32(s, 16), words);
    *s_io = vbslq_u32(need, ref, s);
    *ptr_io += g_tbl_adv[mask];
    return e;
}

/* 6. NEON 8-way (single shared stream, TBL2) */
static void decode_neon8_1s_tbl2(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    const uint32x4_t v_mask = vdupq_n_u32(PROB_MASK);
    const uint32x4_t v_L    = vdupq_n_u32(RANS_L);
    const uint32_t bits_arr[4] = {1, 2, 4, 8};
    const uint32x4_t v_bits = vld1q_u32(bits_arr);

    uint32x4_t s0 = vld1q_u32(&enc->init_states[0]);
    uint32x4_t s1 = vld1q_u32(&enc->init_states[4]);
    const uint8_t *p = enc->buf + enc->stream_off[0];

    size_t groups = enc->orig_len / 8;
    for (size_t g = 0; g < groups; g++) {
        uint32x4_t e0 = neon_step4_tbl2(&s0, &p, lut, v_mask, v_L, v_bits);
        uint32x4_t e1 = neon_step4_tbl2(&s1, &p, lut, v_mask, v_L, v_bits);
        uint16x8_t p16 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
        uint8x8_t  b8  = vmovn_u16(p16);
        vst1_u8(out, b8);
        out += 8;
    }
    uint32_t st[8];
    vst1q_u32(&st[0], s0);
    vst1q_u32(&st[4], s1);
    for (size_t t = 0; t < (enc->orig_len & 7); t++) {
        *out++ = scalar_step_branchless(&st[t], &p, lut);
    }
}

/* 7. NEON 8-way (2 independent streams, 1 per NEON vec, TBL2) */
static void decode_neon8_2s_tbl2(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    const uint32x4_t v_mask = vdupq_n_u32(PROB_MASK);
    const uint32x4_t v_L    = vdupq_n_u32(RANS_L);
    const uint32_t bits_arr[4] = {1, 2, 4, 8};
    const uint32x4_t v_bits = vld1q_u32(bits_arr);

    uint32x4_t s0 = vld1q_u32(&enc->init_states[0]);
    uint32x4_t s1 = vld1q_u32(&enc->init_states[4]);
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];

    size_t groups = enc->orig_len / 8;
    for (size_t g = 0; g < groups; g++) {
        /* Interleave both vectors so gathers & TBL2s overlap completely */
        uint32x4_t e0 = neon_gather4_fast(lut, s0);
        uint32x4_t e1 = neon_gather4_fast(lut, s1);

        uint32x4_t f0 = vshrq_n_u32(e0, 20), f1 = vshrq_n_u32(e1, 20);
        uint32x4_t b0 = vandq_u32(vshrq_n_u32(e0, 8), v_mask);
        uint32x4_t b1 = vandq_u32(vshrq_n_u32(e1, 8), v_mask);
        s0 = vmlaq_u32(b0, f0, vshrq_n_u32(s0, PROB_BITS));
        s1 = vmlaq_u32(b1, f1, vshrq_n_u32(s1, PROB_BITS));

        uint32x4_t n0 = vcltq_u32(s0, v_L), n1 = vcltq_u32(s1, v_L);
        uint32_t m0 = vaddvq_u32(vandq_u32(n0, v_bits));
        uint32_t m1 = vaddvq_u32(vandq_u32(n1, v_bits));
        uint8x16_t r0 = vld1q_u8(p0), r1 = vld1q_u8(p1);
        uint8x16x2_t pr0 = {{ vreinterpretq_u8_u32(s0), r0 }};
        uint8x16x2_t pr1 = {{ vreinterpretq_u8_u32(s1), r1 }};
        s0 = vreinterpretq_u32_u8(vqtbl2q_u8(pr0, g_tbl2_shuf[m0]));
        s1 = vreinterpretq_u32_u8(vqtbl2q_u8(pr1, g_tbl2_shuf[m1]));
        p0 += g_tbl_adv[m0];
        p1 += g_tbl_adv[m1];

        uint16x8_t p16 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
        vst1_u8(out, vmovn_u16(p16));
        out += 8;
    }
    uint32_t st[8];
    vst1q_u32(&st[0], s0);
    vst1q_u32(&st[4], s1);
    const uint8_t *pt[2] = {p0, p1};
    for (size_t t = 0; t < (enc->orig_len & 7); t++) {
        *out++ = scalar_step_branchless(&st[t], &pt[t / 4], lut);
    }
}

/* 8. NEON 16-way (single shared stream, TBL2) */
static void decode_neon16_1s_tbl2(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    const uint32x4_t v_mask = vdupq_n_u32(PROB_MASK);
    const uint32x4_t v_L    = vdupq_n_u32(RANS_L);
    const uint32_t bits_arr[4] = {1, 2, 4, 8};
    const uint32x4_t v_bits = vld1q_u32(bits_arr);

    uint32x4_t s0 = vld1q_u32(&enc->init_states[0]);
    uint32x4_t s1 = vld1q_u32(&enc->init_states[4]);
    uint32x4_t s2 = vld1q_u32(&enc->init_states[8]);
    uint32x4_t s3 = vld1q_u32(&enc->init_states[12]);
    const uint8_t *p = enc->buf + enc->stream_off[0];

    size_t groups = enc->orig_len / 16;
    for (size_t g = 0; g < groups; g++) {
        uint32x4_t e0 = neon_step4_tbl2(&s0, &p, lut, v_mask, v_L, v_bits);
        uint32x4_t e1 = neon_step4_tbl2(&s1, &p, lut, v_mask, v_L, v_bits);
        uint32x4_t e2 = neon_step4_tbl2(&s2, &p, lut, v_mask, v_L, v_bits);
        uint32x4_t e3 = neon_step4_tbl2(&s3, &p, lut, v_mask, v_L, v_bits);

        uint16x8_t p01 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
        uint16x8_t p23 = vuzp1q_u16(vreinterpretq_u16_u32(e2), vreinterpretq_u16_u32(e3));
        uint8x16_t b16 = vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23));
        vst1q_u8(out, b16);
        out += 16;
    }
    uint32_t st[16];
    vst1q_u32(&st[0],  s0);
    vst1q_u32(&st[4],  s1);
    vst1q_u32(&st[8],  s2);
    vst1q_u32(&st[12], s3);
    for (size_t t = 0; t < (enc->orig_len & 15); t++) {
        *out++ = scalar_step_branchless(&st[t], &p, lut);
    }
}

/* 9. NEON 16-way (4 independent streams, 1 per NEON vec, TBL2) */
static void decode_neon16_4s_tbl2(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    const uint32x4_t v_mask = vdupq_n_u32(PROB_MASK);
    const uint32x4_t v_L    = vdupq_n_u32(RANS_L);
    const uint32_t bits_arr[4] = {1, 2, 4, 8};
    const uint32x4_t v_bits = vld1q_u32(bits_arr);

    uint32x4_t s0 = vld1q_u32(&enc->init_states[0]);
    uint32x4_t s1 = vld1q_u32(&enc->init_states[4]);
    uint32x4_t s2 = vld1q_u32(&enc->init_states[8]);
    uint32x4_t s3 = vld1q_u32(&enc->init_states[12]);
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];
    const uint8_t *p2 = enc->buf + enc->stream_off[2];
    const uint8_t *p3 = enc->buf + enc->stream_off[3];

    size_t groups = enc->orig_len / 16;
    for (size_t g = 0; g < groups; g++) {
        uint32x4_t e0 = neon_gather4_fast(lut, s0);
        uint32x4_t e1 = neon_gather4_fast(lut, s1);
        uint32x4_t e2 = neon_gather4_fast(lut, s2);
        uint32x4_t e3 = neon_gather4_fast(lut, s3);

        s0 = vmlaq_u32(vandq_u32(vshrq_n_u32(e0, 8), v_mask), vshrq_n_u32(e0, 20), vshrq_n_u32(s0, PROB_BITS));
        s1 = vmlaq_u32(vandq_u32(vshrq_n_u32(e1, 8), v_mask), vshrq_n_u32(e1, 20), vshrq_n_u32(s1, PROB_BITS));
        s2 = vmlaq_u32(vandq_u32(vshrq_n_u32(e2, 8), v_mask), vshrq_n_u32(e2, 20), vshrq_n_u32(s2, PROB_BITS));
        s3 = vmlaq_u32(vandq_u32(vshrq_n_u32(e3, 8), v_mask), vshrq_n_u32(e3, 20), vshrq_n_u32(s3, PROB_BITS));

        uint32_t m0 = vaddvq_u32(vandq_u32(vcltq_u32(s0, v_L), v_bits));
        uint32_t m1 = vaddvq_u32(vandq_u32(vcltq_u32(s1, v_L), v_bits));
        uint32_t m2 = vaddvq_u32(vandq_u32(vcltq_u32(s2, v_L), v_bits));
        uint32_t m3 = vaddvq_u32(vandq_u32(vcltq_u32(s3, v_L), v_bits));

        uint8x16x2_t pr0 = {{ vreinterpretq_u8_u32(s0), vld1q_u8(p0) }};
        uint8x16x2_t pr1 = {{ vreinterpretq_u8_u32(s1), vld1q_u8(p1) }};
        uint8x16x2_t pr2 = {{ vreinterpretq_u8_u32(s2), vld1q_u8(p2) }};
        uint8x16x2_t pr3 = {{ vreinterpretq_u8_u32(s3), vld1q_u8(p3) }};

        s0 = vreinterpretq_u32_u8(vqtbl2q_u8(pr0, g_tbl2_shuf[m0]));
        s1 = vreinterpretq_u32_u8(vqtbl2q_u8(pr1, g_tbl2_shuf[m1]));
        s2 = vreinterpretq_u32_u8(vqtbl2q_u8(pr2, g_tbl2_shuf[m2]));
        s3 = vreinterpretq_u32_u8(vqtbl2q_u8(pr3, g_tbl2_shuf[m3]));
        p0 += g_tbl_adv[m0];
        p1 += g_tbl_adv[m1];
        p2 += g_tbl_adv[m2];
        p3 += g_tbl_adv[m3];

        uint16x8_t p01 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
        uint16x8_t p23 = vuzp1q_u16(vreinterpretq_u16_u32(e2), vreinterpretq_u16_u32(e3));
        vst1q_u8(out, vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23)));
        out += 16;
    }
    uint32_t st[16];
    vst1q_u32(&st[0],  s0);
    vst1q_u32(&st[4],  s1);
    vst1q_u32(&st[8],  s2);
    vst1q_u32(&st[12], s3);
    const uint8_t *pt[4] = {p0, p1, p2, p3};
    for (size_t t = 0; t < (enc->orig_len & 15); t++) {
        *out++ = scalar_step_branchless(&st[t], &pt[t / 4], lut);
    }
}

/* 10. NEON 16-way (4 independent streams, TBL1 + SHL/ORR/BSL) */
static void decode_neon16_4s_tbl1(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    const uint32x4_t v_mask = vdupq_n_u32(PROB_MASK);
    const uint32x4_t v_L    = vdupq_n_u32(RANS_L);
    const uint32_t bits_arr[4] = {1, 2, 4, 8};
    const uint32x4_t v_bits = vld1q_u32(bits_arr);

    uint32x4_t s0 = vld1q_u32(&enc->init_states[0]);
    uint32x4_t s1 = vld1q_u32(&enc->init_states[4]);
    uint32x4_t s2 = vld1q_u32(&enc->init_states[8]);
    uint32x4_t s3 = vld1q_u32(&enc->init_states[12]);
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];
    const uint8_t *p2 = enc->buf + enc->stream_off[2];
    const uint8_t *p3 = enc->buf + enc->stream_off[3];

    size_t groups = enc->orig_len / 16;
    for (size_t g = 0; g < groups; g++) {
        uint32x4_t e0 = neon_step4_tbl1(&s0, &p0, lut, v_mask, v_L, v_bits);
        uint32x4_t e1 = neon_step4_tbl1(&s1, &p1, lut, v_mask, v_L, v_bits);
        uint32x4_t e2 = neon_step4_tbl1(&s2, &p2, lut, v_mask, v_L, v_bits);
        uint32x4_t e3 = neon_step4_tbl1(&s3, &p3, lut, v_mask, v_L, v_bits);

        uint16x8_t p01 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
        uint16x8_t p23 = vuzp1q_u16(vreinterpretq_u16_u32(e2), vreinterpretq_u16_u32(e3));
        vst1q_u8(out, vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23)));
        out += 16;
    }
    uint32_t st[16];
    vst1q_u32(&st[0],  s0);
    vst1q_u32(&st[4],  s1);
    vst1q_u32(&st[8],  s2);
    vst1q_u32(&st[12], s3);
    const uint8_t *pt[4] = {p0, p1, p2, p3};
    for (size_t t = 0; t < (enc->orig_len & 15); t++) {
        *out++ = scalar_step_branchless(&st[t], &pt[t / 4], lut);
    }
}

/* 10b. NEON 16-way (4-stream, baseline LD1 lane gather + TBL2) for A/B comparison */
static void decode_neon16_4s_ld1_tbl2(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    const uint32_t *lut = m->dec_lut;
    const uint32x4_t v_mask = vdupq_n_u32(PROB_MASK);
    const uint32x4_t v_L    = vdupq_n_u32(RANS_L);
    const uint32_t bits_arr[4] = {1, 2, 4, 8};
    const uint32x4_t v_bits = vld1q_u32(bits_arr);

    uint32x4_t s0 = vld1q_u32(&enc->init_states[0]);
    uint32x4_t s1 = vld1q_u32(&enc->init_states[4]);
    uint32x4_t s2 = vld1q_u32(&enc->init_states[8]);
    uint32x4_t s3 = vld1q_u32(&enc->init_states[12]);
    const uint8_t *p0 = enc->buf + enc->stream_off[0];
    const uint8_t *p1 = enc->buf + enc->stream_off[1];
    const uint8_t *p2 = enc->buf + enc->stream_off[2];
    const uint8_t *p3 = enc->buf + enc->stream_off[3];

    size_t groups = enc->orig_len / 16;
    for (size_t g = 0; g < groups; g++) {
        uint32x4_t e0 = neon_gather4_ld1(lut, vandq_u32(s0, v_mask));
        uint32x4_t e1 = neon_gather4_ld1(lut, vandq_u32(s1, v_mask));
        uint32x4_t e2 = neon_gather4_ld1(lut, vandq_u32(s2, v_mask));
        uint32x4_t e3 = neon_gather4_ld1(lut, vandq_u32(s3, v_mask));

        s0 = vmlaq_u32(vandq_u32(vshrq_n_u32(e0, 8), v_mask), vshrq_n_u32(e0, 20), vshrq_n_u32(s0, PROB_BITS));
        s1 = vmlaq_u32(vandq_u32(vshrq_n_u32(e1, 8), v_mask), vshrq_n_u32(e1, 20), vshrq_n_u32(s1, PROB_BITS));
        s2 = vmlaq_u32(vandq_u32(vshrq_n_u32(e2, 8), v_mask), vshrq_n_u32(e2, 20), vshrq_n_u32(s2, PROB_BITS));
        s3 = vmlaq_u32(vandq_u32(vshrq_n_u32(e3, 8), v_mask), vshrq_n_u32(e3, 20), vshrq_n_u32(s3, PROB_BITS));

        uint32_t m0 = vaddvq_u32(vandq_u32(vcltq_u32(s0, v_L), v_bits));
        uint32_t m1 = vaddvq_u32(vandq_u32(vcltq_u32(s1, v_L), v_bits));
        uint32_t m2 = vaddvq_u32(vandq_u32(vcltq_u32(s2, v_L), v_bits));
        uint32_t m3 = vaddvq_u32(vandq_u32(vcltq_u32(s3, v_L), v_bits));

        uint8x16x2_t pr0 = {{ vreinterpretq_u8_u32(s0), vld1q_u8(p0) }};
        uint8x16x2_t pr1 = {{ vreinterpretq_u8_u32(s1), vld1q_u8(p1) }};
        uint8x16x2_t pr2 = {{ vreinterpretq_u8_u32(s2), vld1q_u8(p2) }};
        uint8x16x2_t pr3 = {{ vreinterpretq_u8_u32(s3), vld1q_u8(p3) }};

        s0 = vreinterpretq_u32_u8(vqtbl2q_u8(pr0, g_tbl2_shuf[m0]));
        s1 = vreinterpretq_u32_u8(vqtbl2q_u8(pr1, g_tbl2_shuf[m1]));
        s2 = vreinterpretq_u32_u8(vqtbl2q_u8(pr2, g_tbl2_shuf[m2]));
        s3 = vreinterpretq_u32_u8(vqtbl2q_u8(pr3, g_tbl2_shuf[m3]));
        p0 += g_tbl_adv[m0];
        p1 += g_tbl_adv[m1];
        p2 += g_tbl_adv[m2];
        p3 += g_tbl_adv[m3];

        uint16x8_t p01 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
        uint16x8_t p23 = vuzp1q_u16(vreinterpretq_u16_u32(e2), vreinterpretq_u16_u32(e3));
        vst1q_u8(out, vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23)));
        out += 16;
    }
    uint32_t st[16];
    vst1q_u32(&st[0],  s0);
    vst1q_u32(&st[4],  s1);
    vst1q_u32(&st[8],  s2);
    vst1q_u32(&st[12], s3);
    const uint8_t *pt[4] = {p0, p1, p2, p3};
    for (size_t t = 0; t < (enc->orig_len & 15); t++) {
        *out++ = scalar_step_branchless(&st[t], &pt[t / 4], lut);
    }
}

/* Wrapper for JIT-compiled 4-way & 8-way decoders (handles tail bytes cleanly) */
static void decode_with_jit_fn(jit_rans_decode_fn_t fn, int ways,
                               const rans_model_t *m, const rans_encoded_t *enc,
                               uint8_t *out) {
    uint32_t st[8];
    const uint8_t *pt[8];
    for (int k = 0; k < ways; k++) {
        st[k] = enc->init_states[k];
        pt[k] = enc->buf + enc->stream_off[k];
    }
    size_t groups = enc->orig_len / (size_t)ways;
    fn(st, pt, out, groups);
    size_t done = groups * (size_t)ways;
    for (size_t t = 0; t < enc->orig_len - done; t++) {
        out[done + t] = scalar_step_branchless(&st[t], &pt[t], m->dec_lut);
    }
}

/* ============================================================================
 * Synthetic Data Generators (Deterministic PRNG)
 * ============================================================================ */

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

typedef enum {
    DIST_SKEWED_TEXT = 0,
    DIST_UNIFORM_ISH = 1,
    DIST_NEAR_ZERO   = 2,
    DIST_BIMODAL     = 3,
    DIST_COUNT       = 4
} dist_kind_t;

static const char *dist_name(dist_kind_t d) {
    switch (d) {
        case DIST_SKEWED_TEXT: return "Skewed Text-like (~4.2 bpb)";
        case DIST_UNIFORM_ISH: return "Uniform-ish (~7.9 bpb)";
        case DIST_NEAR_ZERO:   return "Near-Zero Sparse (~0.7 bpb)";
        case DIST_BIMODAL:     return "Bimodal Structured (~2.5 bpb)";
        default:               return "Unknown";
    }
}

static void generate_dataset(dist_kind_t kind, uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (kind == DIST_SKEWED_TEXT) {
        /* Zipfian weights over 96 printable ASCII symbols */
        double cdf[96];
        double sum = 0.0;
        for (int i = 0; i < 96; i++) {
            sum += 1.0 / pow((double)(i + 1), 1.15);
            cdf[i] = sum;
        }
        for (int i = 0; i < 96; i++) cdf[i] /= sum;
        for (size_t i = 0; i < len; i++) {
            double u = (double)(xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0);
            int lo = 0, hi = 95;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (cdf[mid] < u) lo = mid + 1; else hi = mid;
            }
            buf[i] = (uint8_t)(32 + lo);
        }
    } else if (kind == DIST_UNIFORM_ISH) {
        /* Slightly sloped uniform over all 256 bytes */
        for (size_t i = 0; i < len; i++) {
            uint64_t r = xorshift64(&rng);
            uint8_t b = (uint8_t)(r & 0xFF);
            if ((r >> 8) % 5 == 0) b &= 0x7F; /* slight bias (~7.9 bpb) */
            buf[i] = b;
        }
    } else if (kind == DIST_NEAR_ZERO) {
        /* 91% zeros, 9% small geometric residuals */
        for (size_t i = 0; i < len; i++) {
            uint64_t r = xorshift64(&rng);
            if ((r % 1000) < 910) {
                buf[i] = 0;
            } else {
                uint8_t v = (uint8_t)(1 + ((r >> 12) % 15));
                if ((r >> 20) % 4 == 0) v = (uint8_t)(256 - v);
                buf[i] = v;
            }
        }
    } else { /* DIST_BIMODAL */
        for (size_t i = 0; i < len; i++) {
            uint64_t r = xorshift64(&rng);
            uint32_t p = (uint32_t)(r % 1000);
            if (p < 420)      buf[i] = 0x00;
            else if (p < 700) buf[i] = 0x20;
            else if (p < 830) buf[i] = 0x65;
            else if (p < 910) buf[i] = 0x74;
            else              buf[i] = (uint8_t)((r >> 16) & 0x3F);
        }
    }
}

/* ============================================================================
 * Benchmark Harness
 * ============================================================================ */

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef struct {
    const char *name;
    double      mbps_med;
    double      mbps_peak;
    double      cyc_per_byte;
    double      compile_us;
} bench_res_t;

static bench_res_t run_bench(const char *name,
                             void (*fn)(const rans_model_t *, const rans_encoded_t *, uint8_t *),
                             const rans_model_t *m, const rans_encoded_t *enc,
                             const uint8_t *orig, uint8_t *out,
                             int warmup, int iters, double ghz) {
    /* Bit-exact verification first */
    memset(out, 0xCC, enc->orig_len);
    fn(m, enc, out);
    if (memcmp(out, orig, enc->orig_len) != 0) {
        for (size_t i = 0; i < enc->orig_len; i++) {
            if (out[i] != orig[i]) {
                fprintf(stderr, "FATAL MISMATCH in [%s] at byte %zu: got=0x%02x exp=0x%02x\n",
                        name, i, out[i], orig[i]);
                exit(1);
            }
        }
    }

    for (int w = 0; w < warmup; w++) fn(m, enc, out);

    double *times_ns = (double *)malloc((size_t)iters * sizeof(double));
    for (int i = 0; i < iters; i++) {
        uint64_t t0 = jit_now_ns();
        fn(m, enc, out);
        uint64_t t1 = jit_now_ns();
        times_ns[i] = (double)(t1 - t0);
    }
    qsort(times_ns, (size_t)iters, sizeof(double), cmp_dbl);
    double min_ns = times_ns[0];
    double med_ns = times_ns[iters / 2];
    free(times_ns);

    double mib = (double)enc->orig_len / (1024.0 * 1024.0);
    double mbps_med  = mib / (med_ns / 1e9);
    double mbps_peak = mib / (min_ns / 1e9);
    double cpb       = (min_ns * ghz) / (double)enc->orig_len;
    bench_res_t r = { name, mbps_med, mbps_peak, cpb, 0.0 };
    return r;
}

/* Context globals for uniform JIT callback signature */
static jit_rans_decode_fn_t g_active_jit_fn = NULL;
static int                  g_active_jit_ways = 4;

static void decode_jit_trampoline(const rans_model_t *m, const rans_encoded_t *enc, uint8_t *out) {
    decode_with_jit_fn(g_active_jit_fn, g_active_jit_ways, m, enc, out);
}

/* Reference two-pass decode + XOR or Delta for fused Copy-and-Patch benchmark */
static void run_fused_transform_benchmark(jit_arena_t *arena,
                                          const rans_model_t *m,
                                          const rans_encoded_t *enc4_4s,
                                          const uint8_t *orig,
                                          size_t len, double ghz) {
    uint8_t *out_ref = (uint8_t *)malloc(len);
    uint8_t *out_jit = (uint8_t *)malloc(len);
    const uint8_t xor_key = 0x5A;

    /* Compile non-fused Copy-and-Patch 4-way for apples-to-apples 2-pass baseline */
    size_t code_bytes = 0;
    jit_arena_reset(arena);
    jit_rans_decode_fn_t fn_cp_none = jit_compile_cp_rans4_decoder(
        arena, m->dec_lut, CP_TRANSFORM_NONE, 0, &code_bytes);
    assert(fn_cp_none != NULL);

    /* 1. Fused XOR (key=0x5A) */
    uint64_t ct0 = jit_now_ns();
    jit_rans_decode_fn_t fn_cp_xor = jit_compile_cp_rans4_decoder(
        arena, m->dec_lut, CP_TRANSFORM_XOR, xor_key, &code_bytes);
    uint64_t ct1 = jit_now_ns();
    double cp_xor_us = (double)(ct1 - ct0) / 1000.0;
    assert(fn_cp_xor != NULL);

    /* Verify bit-exactness (for aligned multiple of 4) */
    size_t aligned_len = (len / 4) * 4;
    for (size_t i = 0; i < aligned_len; i++) out_ref[i] = (uint8_t)(orig[i] ^ xor_key);

    uint32_t st[4];
    const uint8_t *pt[4];
    for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
    fn_cp_xor(st, pt, out_jit, aligned_len / 4);
    assert(memcmp(out_jit, out_ref, aligned_len) == 0);

    /* Measure Two-Pass (branchless 4-way decode + XOR pass) vs Fused Copy-and-Patch */
    const int iters = 25;
    double t_2pass[25], t_fused[25];
    for (int i = 0; i < 5; i++) {
        for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
        fn_cp_none(st, pt, out_ref, aligned_len / 4);
        for (size_t j = 0; j < aligned_len; j++) out_ref[j] ^= xor_key;
        for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
        fn_cp_xor(st, pt, out_jit, aligned_len / 4);
    }
    for (int i = 0; i < iters; i++) {
        uint64_t a = jit_now_ns();
        for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
        fn_cp_none(st, pt, out_ref, aligned_len / 4);
        for (size_t j = 0; j < aligned_len; j++) out_ref[j] ^= xor_key;
        uint64_t b = jit_now_ns();
        t_2pass[i] = (double)(b - a);

        uint64_t c = jit_now_ns();
        for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
        fn_cp_xor(st, pt, out_jit, aligned_len / 4);
        uint64_t d = jit_now_ns();
        t_fused[i] = (double)(d - c);
    }
    qsort(t_2pass, iters, sizeof(double), cmp_dbl);
    qsort(t_fused, iters, sizeof(double), cmp_dbl);

    double mbps_2p = ((double)aligned_len / (1024.0 * 1024.0)) / (t_2pass[iters / 2] / 1e9);
    double mbps_fu = ((double)aligned_len / (1024.0 * 1024.0)) / (t_fused[iters / 2] / 1e9);

    /* 2. Fused Delta prefix-sum */
    ct0 = jit_now_ns();
    jit_rans_decode_fn_t fn_cp_del = jit_compile_cp_rans4_decoder(
        arena, m->dec_lut, CP_TRANSFORM_DELTA, 0, &code_bytes);
    ct1 = jit_now_ns();
    double cp_del_us = (double)(ct1 - ct0) / 1000.0;
    assert(fn_cp_del != NULL);

    uint8_t acc = 0;
    for (size_t i = 0; i < aligned_len; i++) { acc = (uint8_t)(acc + orig[i]); out_ref[i] = acc; }
    for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
    fn_cp_del(st, pt, out_jit, aligned_len / 4);
    assert(memcmp(out_jit, out_ref, aligned_len) == 0);

    double t_del_2p[25], t_del_fu[25];
    for (int i = 0; i < iters; i++) {
        uint64_t a = jit_now_ns();
        for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
        fn_cp_none(st, pt, out_ref, aligned_len / 4);
        uint8_t p = 0;
        for (size_t j = 0; j < aligned_len; j++) { p = (uint8_t)(p + out_ref[j]); out_ref[j] = p; }
        uint64_t b = jit_now_ns();
        t_del_2p[i] = (double)(b - a);

        uint64_t c = jit_now_ns();
        for (int k = 0; k < 4; k++) { st[k] = enc4_4s->init_states[k]; pt[k] = enc4_4s->buf + enc4_4s->stream_off[k]; }
        fn_cp_del(st, pt, out_jit, aligned_len / 4);
        uint64_t d = jit_now_ns();
        t_del_fu[i] = (double)(d - c);
    }
    qsort(t_del_2p, iters, sizeof(double), cmp_dbl);
    qsort(t_del_fu, iters, sizeof(double), cmp_dbl);
    double mbps_d2 = ((double)aligned_len / (1024.0 * 1024.0)) / (t_del_2p[iters / 2] / 1e9);
    double mbps_df = ((double)aligned_len / (1024.0 * 1024.0)) / (t_del_fu[iters / 2] / 1e9);

    printf("\n=== Copy-and-Patch Fused Decode + Post-Transform Pipeline (1 MiB Skewed Text) ===\n");
    printf("  %-44s | %8.1f MB/s | %5.2f cyc/B | compile %5.3f us | VERIFIED\n",
           "2-Pass (Branchless rANS 4-way + XOR pass)", mbps_2p, (t_2pass[iters/2]*ghz)/aligned_len, 0.0);
    printf("  %-44s | %8.1f MB/s | %5.2f cyc/B | compile %5.3f us | VERIFIED (%.2fx)\n",
           "Copy-and-Patch Fused: rANS 4-way + XOR", mbps_fu, (t_fused[iters/2]*ghz)/aligned_len, cp_xor_us, mbps_fu / mbps_2p);
    printf("  %-44s | %8.1f MB/s | %5.2f cyc/B | compile %5.3f us | VERIFIED\n",
           "2-Pass (Branchless rANS 4-way + Delta pass)", mbps_d2, (t_del_2p[iters/2]*ghz)/aligned_len, 0.0);
    printf("  %-44s | %8.1f MB/s | %5.2f cyc/B | compile %5.3f us | VERIFIED (%.2fx)\n",
           "Copy-and-Patch Fused: rANS 4-way + Delta", mbps_df, (t_del_fu[iters/2]*ghz)/aligned_len, cp_del_us, mbps_df / mbps_d2);

    free(out_ref);
    free(out_jit);
}

int main(void) {
    jit_request_pcore();
    init_neon_tables();

    double ghz = jit_calibrate_ghz();
    printf("=== PACA ARM64 NEON SIMD & Micro-JIT rANS Benchmark Suite (Apple M4) ===\n");
    printf("Calibrated active core clock: %.3f GHz | PROB_BITS=%d (LUT=16 KB) | RANS_L=%u\n",
           ghz, PROB_BITS, RANS_L);

    jit_arena_t arena;
    if (jit_arena_init(&arena, 65536) != 0) {
        fprintf(stderr, "FAIL: jit_arena_init\n");
        return 1;
    }

    /* Odd-length verification test (prime size 100,003 bytes) across all distributions */
    printf("\n[Phase 1] Exhaustive Bit-Exact Verification (prime length = 100,003 B, all 4 distributions)...\n");
    {
        const size_t VLEN = 100003;
        uint8_t *in  = (uint8_t *)malloc(VLEN);
        uint8_t *out = (uint8_t *)malloc(VLEN);
        for (int d = 0; d < DIST_COUNT; d++) {
            generate_dataset((dist_kind_t)d, in, VLEN, 0xCAFE0001ULL + (uint64_t)d);
            rans_model_t model;
            rans_build_model(&model, in, VLEN);

            rans_encoded_t e1, e4_1s, e4_4s, e8_1s, e8_2s, e8_8s, e16_1s, e16_4s;
            rans_encode(&model, in, VLEN,  1, 1, &e1);
            rans_encode(&model, in, VLEN,  4, 1, &e4_1s);
            rans_encode(&model, in, VLEN,  4, 4, &e4_4s);
            rans_encode(&model, in, VLEN,  8, 1, &e8_1s);
            rans_encode(&model, in, VLEN,  8, 2, &e8_2s);
            rans_encode(&model, in, VLEN,  8, 8, &e8_8s);
            rans_encode(&model, in, VLEN, 16, 1, &e16_1s);
            rans_encode(&model, in, VLEN, 16, 4, &e16_4s);

            run_bench("s1b",   decode_scalar1_branchy,       &model, &e1,     in, out, 0, 1, ghz);
            run_bench("s1bl",  decode_scalar1_branchless,    &model, &e1,     in, out, 0, 1, ghz);
            run_bench("s4_1s", decode_scalar4_1s_branchy,    &model, &e4_1s,  in, out, 0, 1, ghz);
            run_bench("s4_4s", decode_scalar4_4s_branchless, &model, &e4_4s,  in, out, 0, 1, ghz);
            run_bench("s8_8s", decode_scalar8_8s_branchless, &model, &e8_8s,  in, out, 0, 1, ghz);
            run_bench("s8_cs", decode_scalar8_8s_csel,       &model, &e8_8s,  in, out, 0, 1, ghz);
            run_bench("n8_1s", decode_neon8_1s_tbl2,         &model, &e8_1s,  in, out, 0, 1, ghz);
            run_bench("n8_2s", decode_neon8_2s_tbl2,         &model, &e8_2s,  in, out, 0, 1, ghz);
            run_bench("n16_1", decode_neon16_1s_tbl2,        &model, &e16_1s, in, out, 0, 1, ghz);
            run_bench("n16_4", decode_neon16_4s_tbl2,        &model, &e16_4s, in, out, 0, 1, ghz);
            run_bench("n16_l", decode_neon16_4s_ld1_tbl2,    &model, &e16_4s, in, out, 0, 1, ghz);
            run_bench("n16_t1",decode_neon16_4s_tbl1,        &model, &e16_4s, in, out, 0, 1, ghz);

            jit_arena_reset(&arena);
            size_t csz = 0;
            g_active_jit_fn = jit_compile_cp_rans4_decoder(&arena, model.dec_lut, CP_TRANSFORM_NONE, 0, &csz);
            g_active_jit_ways = 4;
            run_bench("cp_r4", decode_jit_trampoline, &model, &e4_4s, in, out, 0, 1, ghz);

            g_active_jit_fn = jit_compile_rans_decoder(&arena, 4, model.dec_lut, PROB_BITS, CP_TRANSFORM_NONE, 0, &csz);
            g_active_jit_ways = 4;
            run_bench("jit_r4", decode_jit_trampoline, &model, &e4_4s, in, out, 0, 1, ghz);

            g_active_jit_fn = jit_compile_rans_decoder(&arena, 8, model.dec_lut, PROB_BITS, CP_TRANSFORM_NONE, 0, &csz);
            g_active_jit_ways = 8;
            run_bench("jit_r8", decode_jit_trampoline, &model, &e8_8s, in, out, 0, 1, ghz);

            rans_encoded_free(&e1); rans_encoded_free(&e4_1s); rans_encoded_free(&e4_4s);
            rans_encoded_free(&e8_1s); rans_encoded_free(&e8_2s); rans_encoded_free(&e8_8s);
            rans_encoded_free(&e16_1s); rans_encoded_free(&e16_4s);
        }
        free(in);
        free(out);
        printf("  [PASS] 15/15 decoders x 4 distributions = 60/60 bit-exact matches!\n");
    }

    /* Phase 2: Full Throughput Benchmarks on 1 MiB payloads across all 4 distributions */
    const size_t BLEN = 1024 * 1024; /* 1 MiB */
    const int WARMUP = 5;
    const int ITERS  = 25;
    uint8_t *in  = (uint8_t *)malloc(BLEN);
    uint8_t *out = (uint8_t *)malloc(BLEN);

    printf("\n[Phase 2] Decode Throughput Benchmarks (payload = 1 MiB, median of %d runs)\n", ITERS);

    for (int d = 0; d < DIST_COUNT; d++) {
        generate_dataset((dist_kind_t)d, in, BLEN, 0xBEEF1000ULL + (uint64_t)d);
        rans_model_t model;
        rans_build_model(&model, in, BLEN);

        rans_encoded_t e1, e4_1s, e4_4s, e8_1s, e8_2s, e8_8s, e16_1s, e16_4s;
        rans_encode(&model, in, BLEN,  1, 1, &e1);
        rans_encode(&model, in, BLEN,  4, 1, &e4_1s);
        rans_encode(&model, in, BLEN,  4, 4, &e4_4s);
        rans_encode(&model, in, BLEN,  8, 1, &e8_1s);
        rans_encode(&model, in, BLEN,  8, 2, &e8_2s);
        rans_encode(&model, in, BLEN,  8, 8, &e8_8s);
        rans_encode(&model, in, BLEN, 16, 1, &e16_1s);
        rans_encode(&model, in, BLEN, 16, 4, &e16_4s);

        double actual_bpb = (double)e1.total_compressed_bytes * 8.0 / (double)BLEN;
        printf("\n--- %s | H=%.3f bpb | rANS=%.3f bpb (%.2fx) ---\n",
               dist_name((dist_kind_t)d), model.entropy_bpb, actual_bpb, 8.0 / actual_bpb);
        printf("  %-38s | %10s | %10s | %9s | %7s\n", "Decoder Variant", "Med MB/s", "Peak MB/s", "Peak c/B", "Speedup");
        printf("  ---------------------------------------+------------+------------+-----------+--------\n");

        bench_res_t res[15];
        res[0]  = run_bench("Scalar 1-way (branchy)",           decode_scalar1_branchy,       &model, &e1,     in, out, WARMUP, ITERS, ghz);
        res[1]  = run_bench("Scalar 1-way (branchless)",        decode_scalar1_branchless,    &model, &e1,     in, out, WARMUP, ITERS, ghz);
        res[2]  = run_bench("Scalar 4-way (1-stream, branchy)", decode_scalar4_1s_branchy,    &model, &e4_1s,  in, out, WARMUP, ITERS, ghz);
        res[3]  = run_bench("Scalar 4-way (4-stream, C cbnz)",  decode_scalar4_4s_branchless, &model, &e4_4s,  in, out, WARMUP, ITERS, ghz);
        res[4]  = run_bench("Scalar 8-way (8-stream, C cbnz)",  decode_scalar8_8s_branchless, &model, &e8_8s,  in, out, WARMUP, ITERS, ghz);
        res[5]  = run_bench("Scalar 8-way (8-stream, CSEL)",    decode_scalar8_8s_csel,       &model, &e8_8s,  in, out, WARMUP, ITERS, ghz);
        res[6]  = run_bench("NEON 8-way  (1-stream, TBL2)",     decode_neon8_1s_tbl2,         &model, &e8_1s,  in, out, WARMUP, ITERS, ghz);
        res[7]  = run_bench("NEON 8-way  (2-stream, TBL2)",     decode_neon8_2s_tbl2,         &model, &e8_2s,  in, out, WARMUP, ITERS, ghz);
        res[8]  = run_bench("NEON 16-way (1-stream, TBL2)",     decode_neon16_1s_tbl2,        &model, &e16_1s, in, out, WARMUP, ITERS, ghz);
        res[9]  = run_bench("NEON 16-way (4-stream, GPR+TBL2)", decode_neon16_4s_tbl2,        &model, &e16_4s, in, out, WARMUP, ITERS, ghz);
        res[10] = run_bench("NEON 16-way (4-stream, LD1+TBL2)", decode_neon16_4s_ld1_tbl2,    &model, &e16_4s, in, out, WARMUP, ITERS, ghz);
        res[11] = run_bench("NEON 16-way (4-stream, TBL1+BSL)", decode_neon16_4s_tbl1,        &model, &e16_4s, in, out, WARMUP, ITERS, ghz);

        jit_arena_reset(&arena);
        size_t csz = 0;
        uint64_t t0 = jit_now_ns();
        g_active_jit_fn = jit_compile_cp_rans4_decoder(&arena, model.dec_lut, CP_TRANSFORM_NONE, 0, &csz);
        uint64_t t1 = jit_now_ns();
        g_active_jit_ways = 4;
        res[12] = run_bench("JIT Copy-and-Patch 4-way (4-stream)", decode_jit_trampoline, &model, &e4_4s, in, out, WARMUP, ITERS, ghz);
        res[12].compile_us = (double)(t1 - t0) / 1000.0;

        t0 = jit_now_ns();
        g_active_jit_fn = jit_compile_rans_decoder(&arena, 4, model.dec_lut, PROB_BITS, CP_TRANSFORM_NONE, 0, &csz);
        t1 = jit_now_ns();
        g_active_jit_ways = 4;
        res[13] = run_bench("JIT Micro-JIT 4-way (4-stream)", decode_jit_trampoline, &model, &e4_4s, in, out, WARMUP, ITERS, ghz);
        res[13].compile_us = (double)(t1 - t0) / 1000.0;

        t0 = jit_now_ns();
        g_active_jit_fn = jit_compile_rans_decoder(&arena, 8, model.dec_lut, PROB_BITS, CP_TRANSFORM_NONE, 0, &csz);
        t1 = jit_now_ns();
        g_active_jit_ways = 8;
        res[14] = run_bench("JIT Micro-JIT 8-way (8-stream)", decode_jit_trampoline, &model, &e8_8s, in, out, WARMUP, ITERS, ghz);
        res[14].compile_us = (double)(t1 - t0) / 1000.0;

        double base = res[0].mbps_peak;
        for (int i = 0; i < 15; i++) {
            printf("  %-38s | %7.1f MB | %7.1f MB | %6.2f c/B | %6.2fx",
                   res[i].name, res[i].mbps_med, res[i].mbps_peak, res[i].cyc_per_byte, res[i].mbps_peak / base);
            if (res[i].compile_us > 0.0) {
                printf(" (jit %.2f us)", res[i].compile_us);
            }
            printf("\n");
        }

        if (d == DIST_SKEWED_TEXT) {
            run_fused_transform_benchmark(&arena, &model, &e4_4s, in, BLEN, ghz);
        }

        rans_encoded_free(&e1); rans_encoded_free(&e4_1s); rans_encoded_free(&e4_4s);
        rans_encoded_free(&e8_1s); rans_encoded_free(&e8_2s); rans_encoded_free(&e8_8s);
        rans_encoded_free(&e16_1s); rans_encoded_free(&e16_4s);
    }

    /* Phase 3: L1/L2 Cache-Resident 64 KiB Benchmark (Skewed Text) */
    {
        const size_t SLEN = 65536;
        generate_dataset(DIST_SKEWED_TEXT, in, SLEN, 0x12345678ULL);
        rans_model_t model;
        rans_build_model(&model, in, SLEN);
        rans_encoded_t e1, e4_4s, e8_8s, e16_4s;
        rans_encode(&model, in, SLEN,  1, 1, &e1);
        rans_encode(&model, in, SLEN,  4, 4, &e4_4s);
        rans_encode(&model, in, SLEN,  8, 8, &e8_8s);
        rans_encode(&model, in, SLEN, 16, 4, &e16_4s);

        printf("\n[Phase 3] L1/L2-Hot 64 KiB Block Throughput (Skewed Text, median of 200 runs)\n");
        bench_res_t r0 = run_bench("Scalar 1-way (branchy)",           decode_scalar1_branchy,       &model, &e1,     in, out, 20, 200, ghz);
        bench_res_t r1 = run_bench("Scalar 8-way (8-stream, C cbnz)",  decode_scalar8_8s_branchless, &model, &e8_8s,  in, out, 20, 200, ghz);
        bench_res_t r2 = run_bench("Scalar 8-way (8-stream, CSEL)",    decode_scalar8_8s_csel,       &model, &e8_8s,  in, out, 20, 200, ghz);
        bench_res_t r3 = run_bench("NEON 16-way (4-stream, GPR+TBL2)", decode_neon16_4s_tbl2,        &model, &e16_4s, in, out, 20, 200, ghz);
        jit_arena_reset(&arena);
        size_t csz = 0;
        g_active_jit_fn = jit_compile_rans_decoder(&arena, 8, model.dec_lut, PROB_BITS, CP_TRANSFORM_NONE, 0, &csz);
        g_active_jit_ways = 8;
        bench_res_t r4 = run_bench("JIT Micro-JIT 8-way (8-stream)",   decode_jit_trampoline,        &model, &e8_8s,  in, out, 20, 200, ghz);

        bench_res_t arr[5] = {r0, r1, r2, r3, r4};
        for (int i = 0; i < 5; i++) {
            printf("  %-38s | %7.1f MB | %7.1f MB | %6.2f c/B | %6.2fx\n",
                   arr[i].name, arr[i].mbps_med, arr[i].mbps_peak, arr[i].cyc_per_byte, arr[i].mbps_peak / r0.mbps_peak);
        }
        rans_encoded_free(&e1); rans_encoded_free(&e4_4s); rans_encoded_free(&e8_8s); rans_encoded_free(&e16_4s);
    }

    free(in);
    free(out);
    jit_arena_destroy(&arena);
    return 0;
}
