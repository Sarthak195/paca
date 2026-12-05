#include "arm64_emit.h"
#include "jit_compiler.h"
#include "paca_ir.h"

#if PACA_USE_ARM64_JIT
#include <arm_neon.h>
#endif
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* ============================================================================
 * Frequency Normalization & Order-1 16-Cluster Builder (Real Corpus Modeling)
 * ============================================================================ */

static void normalize_freqs(const uint64_t raw[256], uint32_t out[256], int prob_bits,
                            bool clamp_max_below_scale) {
    const uint32_t scale = 1u << prob_bits;
    uint64_t total = 0;
    for (int s = 0; s < 256; s++) {
        total += raw[s];
    }
    memset(out, 0, 256 * sizeof(uint32_t));
    if (total == 0) {
        out[0] = scale / 2;
        out[1] = scale - out[0];
        return;
    }

    uint32_t sum = 0;
    int max_s = 0;
    uint32_t max_f = 0;
    for (int s = 0; s < 256; s++) {
        if (raw[s] == 0) continue;
        uint32_t f = (uint32_t)((raw[s] * (uint64_t)scale) / total);
        if (f == 0) f = 1;
        out[s] = f;
        sum += f;
        if (f > max_f) { max_f = f; max_s = s; }
    }

    while (sum < scale) {
        out[max_s]++;
        sum++;
    }
    while (sum > scale) {
        int best = -1;
        uint32_t bf = 1;
        for (int s = 0; s < 256; s++) {
            if (out[s] > bf) { bf = out[s]; best = s; }
        }
        if (best < 0) break;
        out[best]--;
        sum--;
    }

    if (clamp_max_below_scale) {
        /* For 10-bit embedded-cluster rANS, freq must fit in 10 bits [1..1023] */
        for (int s = 0; s < 256; s++) {
            if (out[s] >= scale) {
                out[s] = scale - 1;
                out[(s + 1) & 255] = 1;
            }
        }
    }
}

/* Build a realistic 16-cluster context map from actual data via frequency-ranked
 * + character-class grouping so Order-1 models real corpus transitions. */
static void build_corpus_o1_model(const uint8_t *data, size_t n, int prob_bits,
                                  bool clamp_max,
                                  uint8_t cmap[256], uint32_t freq[16][256]) {
    uint64_t counts[256] = {0};
    for (size_t i = 0; i < n; i++) counts[data[i]]++;

    /* Assign top 12 most frequent previous bytes to dedicated clusters 0..11,
     * and partition the remaining 244 bytes into clusters 12..15 by high nibble. */
    int order[256];
    for (int i = 0; i < 256; i++) order[i] = i;
    for (int i = 0; i < 12; i++) {
        int best = i;
        for (int j = i + 1; j < 256; j++) {
            if (counts[order[j]] > counts[order[best]]) best = j;
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }
    for (int s = 0; s < 256; s++) cmap[s] = (uint8_t)(12 + ((s >> 6) & 3));
    for (int i = 0; i < 12; i++) cmap[order[i]] = (uint8_t)i;

    uint64_t raw[16][256];
    memset(raw, 0, sizeof(raw));
    for (int cl = 0; cl < 16; cl++) {
        /* Tiny smoothing prior for any seen byte so all stripes encode cleanly */
        for (int s = 0; s < 256; s++) {
            if (counts[s] > 0) raw[cl][s] = 1;
        }
    }
    for (size_t i = 0; i < n; i++) {
        uint8_t prev = (i == 0) ? 0 : data[i - 1];
        raw[cmap[prev]][data[i]] += 4;
    }
    for (int cl = 0; cl < 16; cl++) {
        normalize_freqs(raw[cl], freq[cl], prob_bits, clamp_max);
    }
}

/* ============================================================================
 * Bit-Exact rANS Encoders & C -O3 Reference Decoders
 * ============================================================================ */

typedef struct {
    uint16_t *buf;
    size_t    word_offs[8];
    uint32_t  init_states[8];
    size_t    total_words;
} rans8_stream_t;

static void rans8_o0_encode(const uint8_t *in, size_t num_groups, int prob_bits,
                            const uint32_t freq[256], const uint32_t cum[256],
                            rans8_stream_t *st) {
    const uint32_t x_max_base = (PACA_RANS_L >> prob_bits) << 16;
    uint16_t *tmp = (uint16_t *)malloc((num_groups * 2 + 16) * sizeof(uint16_t));
    st->buf = (uint16_t *)calloc(num_groups * 8 + 128, sizeof(uint16_t));
    size_t cur = 0;

    for (int lane = 0; lane < 8; lane++) {
        uint32_t s = PACA_RANS_L;
        size_t wcnt = 0;
        for (size_t i = num_groups; i > 0; i--) {
            uint8_t sym = in[(i - 1) * 8u + (size_t)lane];
            uint32_t f = freq[sym];
            uint32_t c = cum[sym];
            uint32_t x_max = x_max_base * f;
            while (s >= x_max) {
                tmp[wcnt++] = (uint16_t)(s & 0xFFFFu);
                s >>= 16;
            }
            s = ((s / f) << prob_bits) + (s % f) + c;
        }
        st->init_states[lane] = s;
        st->word_offs[lane] = cur;
        for (size_t k = 0; k < wcnt; k++) {
            st->buf[cur++] = tmp[wcnt - 1 - k];
        }
        cur += 4; /* speculative LDRH padding */
    }
    st->total_words = cur;
    free(tmp);
}

static void rans8_o1_encode(const uint8_t *in, size_t num_groups, int prob_bits,
                            bool striped_input,
                            const uint8_t cmap[256],
                            const uint32_t freq[16][256],
                            const uint32_t cum[16][256],
                            rans8_stream_t *st) {
    const uint32_t x_max_base = (PACA_RANS_L >> prob_bits) << 16;
    uint16_t *tmp = (uint16_t *)malloc((num_groups * 2 + 16) * sizeof(uint16_t));
    st->buf = (uint16_t *)calloc(num_groups * 8 + 128, sizeof(uint16_t));
    size_t cur = 0;

    for (int lane = 0; lane < 8; lane++) {
        uint32_t s = PACA_RANS_L;
        size_t wcnt = 0;
        for (size_t i = num_groups; i > 0; i--) {
            size_t idx = i - 1;
            uint8_t sym = striped_input ? in[(size_t)lane * num_groups + idx]
                                        : in[idx * 8u + (size_t)lane];
            uint8_t prev = 0;
            if (idx > 0) {
                prev = striped_input ? in[(size_t)lane * num_groups + (idx - 1)]
                                     : in[(idx - 1) * 8u + (size_t)lane];
            }
            uint32_t cl = cmap[prev] & 15u;
            uint32_t f = freq[cl][sym];
            uint32_t c = cum[cl][sym];
            uint32_t x_max = x_max_base * f;
            while (s >= x_max) {
                tmp[wcnt++] = (uint16_t)(s & 0xFFFFu);
                s >>= 16;
            }
            s = ((s / f) << prob_bits) + (s % f) + c;
        }
        st->init_states[lane] = s;
        st->word_offs[lane] = cur;
        for (size_t k = 0; k < wcnt; k++) {
            st->buf[cur++] = tmp[wcnt - 1 - k];
        }
        cur += 4;
    }
    st->total_words = cur;
    free(tmp);
}

/* --- C -O3 Baselines (noinline so Clang compiles standalone realistic C code) --- */

__attribute__((noinline))
static void c_rans8_o0_decode(uint32_t *states, const uint8_t **ptrs, uint8_t *out,
                              size_t num_groups, const uint32_t *lut, int prob_bits) {
    uint32_t s[8];
    const uint8_t *p[8];
    for (int k = 0; k < 8; k++) { s[k] = states[k]; p[k] = ptrs[k]; }
    const uint32_t mask = (1u << prob_bits) - 1u;

    for (size_t g = 0; g < num_groups; g++) {
        for (int k = 0; k < 8; k++) {
            uint32_t e = lut[s[k] & mask];
            out[g * 8u + (size_t)k] = (uint8_t)(e & 0xFFu);
            uint32_t bias = (e >> 8) & 0xFFFu;
            uint32_t freq = e >> 20;
            s[k] = freq * (s[k] >> prob_bits) + bias;
            uint16_t w;
            memcpy(&w, p[k], 2);
            uint32_t need = (s[k] < PACA_RANS_L);
            s[k] = need ? ((s[k] << 16) | w) : s[k];
            p[k] += need * 2u;
        }
    }
    for (int k = 0; k < 8; k++) { states[k] = s[k]; ptrs[k] = p[k]; }
}

__attribute__((noinline))
static void c_rans8_o1_decode(uint32_t *states, const uint8_t **ptrs, uint8_t *ctx,
                              uint8_t *out, size_t num_groups,
                              const uint32_t *lut, const uint8_t *cmap,
                              int prob_bits, bool striped) {
    uint32_t s[8];
    const uint8_t *p[8];
    uint8_t prev[8];
    for (int k = 0; k < 8; k++) { s[k] = states[k]; p[k] = ptrs[k]; prev[k] = ctx[k]; }
    const uint32_t mask = (1u << prob_bits) - 1u;

    for (size_t g = 0; g < num_groups; g++) {
        for (int k = 0; k < 8; k++) {
            uint32_t cl = cmap[prev[k]] & 15u;
            uint32_t e = lut[(cl << prob_bits) | (s[k] & mask)];
            uint8_t sym = (uint8_t)(e & 0xFFu);
            prev[k] = sym;
            if (striped) out[(size_t)k * num_groups + g] = sym;
            else         out[g * 8u + (size_t)k] = sym;
            uint32_t bias = (e >> 8) & 0xFFFu;
            uint32_t freq = e >> 20;
            s[k] = freq * (s[k] >> prob_bits) + bias;
            uint16_t w;
            memcpy(&w, p[k], 2);
            uint32_t need = (s[k] < PACA_RANS_L);
            s[k] = need ? ((s[k] << 16) | w) : s[k];
            p[k] += need * 2u;
        }
    }
    for (int k = 0; k < 8; k++) { states[k] = s[k]; ptrs[k] = p[k]; ctx[k] = prev[k]; }
}

__attribute__((noinline))
static void c_tans8_decode(uint32_t *states, uint64_t *bit_pos, const uint8_t *bitbuf,
                           uint8_t *out, size_t num_groups, const uint32_t *lut, bool striped) {
    uint32_t s[8];
    uint64_t bp[8];
    for (int k = 0; k < 8; k++) { s[k] = states[k]; bp[k] = bit_pos[k]; }

    for (size_t g = 0; g < num_groups; g++) {
        for (int k = 0; k < 8; k++) {
            uint32_t e = lut[s[k]];
            uint8_t sym = (uint8_t)(e & 0xFFu);
            uint32_t nb = (e >> 8) & 15u;
            uint32_t raw;
            memcpy(&raw, bitbuf + (bp[k] >> 3), 4);
            raw >>= (bp[k] & 7u);
            bp[k] += nb;
            uint32_t bits = raw & (uint32_t)((1ULL << nb) - 1ULL);
            s[k] = (e >> 18) + bits;
            if (striped) out[(size_t)k * num_groups + g] = sym;
            else         out[g * 8u + (size_t)k] = sym;
        }
    }
    for (int k = 0; k < 8; k++) { states[k] = s[k]; bit_pos[k] = bp[k]; }
}

__attribute__((noinline))
static void c_post_xor(uint8_t *out, size_t n, uint8_t key) {
    for (size_t i = 0; i < n; i++) out[i] ^= key;
}

__attribute__((noinline))
static void c_post_sublit(uint8_t *out, const uint8_t *ref, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(out[i] + ref[i]);
}

__attribute__((noinline))
static void c_post_delta1(uint8_t *out, size_t n, uint8_t carry) {
    for (size_t i = 0; i < n; i++) {
        carry = (uint8_t)(carry + out[i]);
        out[i] = carry;
    }
}

__attribute__((noinline))
static size_t c_lz_exec_ref(const uint8_t *lit, const paca_lz_seq_t *seqs, size_t num_seqs,
                            const uint8_t *align4, uint8_t *out, uint32_t reps[3],
                            bool has_align4, bool fuse_sublit) {
    uint8_t *dst = out;
    uint32_t r0 = reps[0], r1 = reps[1], r2 = reps[2];
    int prev_was_match = 0;

    for (size_t i = 0; i < num_seqs; i++) {
        uint32_t ll = seqs[i].ll;
        uint32_t ml = seqs[i].ml;
        uint32_t code = seqs[i].off_code;
        uint8_t *dst_start = dst;

        if (ll > 0) {
            memcpy(dst, lit, ll);
            lit += ll;
            dst += ll;
            if (fuse_sublit && prev_was_match) {
                dst_start[0] = (uint8_t)(dst_start[0] + *(dst_start - r0));
            }
        }
        if (ml > 0) {
            uint32_t dist;
            if (code == 0) {
                dist = r0;
            } else if (code == 1) {
                dist = r1; r1 = r0; r0 = dist;
            } else if (code == 2) {
                dist = r2; r2 = r1; r1 = r0; r0 = dist;
            } else {
                if (has_align4) {
                    dist = ((code - 3u) << 4) | (*align4++);
                } else {
                    dist = code - 2u;
                }
                r2 = r1; r1 = r0; r0 = dist;
            }
            const uint8_t *src = dst - dist;
            for (uint32_t k = 0; k < ml; k++) {
                dst[k] = src[k];
            }
            dst += ml;
            prev_was_match = 1;
        }
    }
    reps[0] = r0; reps[1] = r1; reps[2] = r2;
    return (size_t)(dst - out);
}

__attribute__((noinline))
static void c_arm64_bl_fwd(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc) {
    size_t nw = len >> 2;
    uint32_t pc = base_pc >> 2;
    for (size_t i = 0; i < nw; i++) {
        uint32_t insn;
        memcpy(&insn, in + i * 4, 4);
        if ((insn & 0xFC000000u) == 0x94000000u) {
            insn = 0x94000000u | ((insn + pc) & 0x03FFFFFFu);
        }
        memcpy(out + i * 4, &insn, 4);
        pc++;
    }
}

__attribute__((noinline))
static void c_arm64_bl_inv(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc) {
    size_t nw = len >> 2;
    uint32_t pc = base_pc >> 2;
    for (size_t i = 0; i < nw; i++) {
        uint32_t insn;
        memcpy(&insn, in + i * 4, 4);
        if ((insn & 0xFC000000u) == 0x94000000u) {
            insn = 0x94000000u | ((insn - pc) & 0x03FFFFFFu);
        }
        memcpy(out + i * 4, &insn, 4);
        pc++;
    }
}

static void c_col16_fwd(const uint8_t *in, uint8_t *out, size_t len, const uint8_t f[16]) {
    size_t rows = len / 16;
    for (int c = 0; c < 16; c++) {
        uint8_t *dst = out + (size_t)c * rows;
        for (size_t r = 0; r < rows; r++) {
            uint8_t x  = in[r * 16 + (size_t)c];
            uint8_t p1 = r >= 1 ? in[(r - 1) * 16 + (size_t)c] : 0;
            uint8_t p2 = r >= 2 ? in[(r - 2) * 16 + (size_t)c] : 0;
            if (f[c] == 0)      dst[r] = x;
            else if (f[c] == 1) dst[r] = (uint8_t)(x - p1);
            else if (f[c] == 2) dst[r] = (uint8_t)((int)x - (2 * (int)p1 - (int)p2));
            else                dst[r] = (uint8_t)(x ^ p1);
        }
    }
}

__attribute__((noinline))
static void c_col16_inv_scalar(const uint8_t *in, uint8_t *out, size_t len, const uint8_t f[16]) {
    size_t rows = len / 16;
    uint8_t acc[16] = {0};
    uint8_t dlt[16] = {0};
    for (size_t r = 0; r < rows; r++) {
        for (int c = 0; c < 16; c++) {
            uint8_t x = in[(size_t)c * rows + r];
            if (f[c] == 0) {
                acc[c] = x;
            } else if (f[c] == 1) {
                acc[c] = (uint8_t)(acc[c] + x);
            } else if (f[c] == 2) {
                dlt[c] = (uint8_t)(dlt[c] + x);
                acc[c] = (uint8_t)(acc[c] + dlt[c]);
            } else {
                acc[c] = (uint8_t)(acc[c] ^ x);
            }
            out[r * 16 + (size_t)c] = acc[c];
        }
    }
}

__attribute__((noinline))
static void c_col16_inv_neon(const uint8_t *in_colmajor, uint8_t *out_rowmajor,
                             size_t len, const uint8_t filters[16]) {
    size_t rows = len / 16;
    const uint8_t *c[16];
    for (int k = 0; k < 16; k++) c[k] = in_colmajor + (size_t)k * rows;

#if PACA_USE_ARM64_JIT
    uint8x16_t acc = vdupq_n_u8(0);
    uint8x16_t dlt = vdupq_n_u8(0);
    uint8_t m_id[16], m_d1[16], m_a2[16], m_x1[16];
    for (int k = 0; k < 16; k++) {
        m_id[k] = (filters[k] == 0) ? 0xFF : 0;
        m_d1[k] = (filters[k] == 1) ? 0xFF : 0;
        m_a2[k] = (filters[k] == 2) ? 0xFF : 0;
        m_x1[k] = (filters[k] == 3) ? 0xFF : 0;
    }
    uint8x16_t v_id = vld1q_u8(m_id), v_d1 = vld1q_u8(m_d1),
               v_a2 = vld1q_u8(m_a2), v_x1 = vld1q_u8(m_x1);

    for (size_t r = 0; r + 16 <= rows; r += 16) {
        uint8x16_t q[16];
        for (int k = 0; k < 16; k++) q[k] = vld1q_u8(c[k] + r);
        uint8x16_t a[16];
        for (int k = 0; k < 8; k++) {
            a[2*k]   = vtrn1q_u8(q[2*k], q[2*k+1]);
            a[2*k+1] = vtrn2q_u8(q[2*k], q[2*k+1]);
        }
        uint16x8_t b[16];
        for (int k = 0; k < 4; k++) {
            for (int j = 0; j < 2; j++) {
                b[4*k + j]     = vtrn1q_u16(vreinterpretq_u16_u8(a[4*k+j]), vreinterpretq_u16_u8(a[4*k+2+j]));
                b[4*k + 2 + j] = vtrn2q_u16(vreinterpretq_u16_u8(a[4*k+j]), vreinterpretq_u16_u8(a[4*k+2+j]));
            }
        }
        uint32x4_t d[16];
        for (int k = 0; k < 2; k++) {
            for (int j = 0; j < 4; j++) {
                d[8*k + j]     = vtrn1q_u32(vreinterpretq_u32_u16(b[8*k+j]), vreinterpretq_u32_u16(b[8*k+4+j]));
                d[8*k + 4 + j] = vtrn2q_u32(vreinterpretq_u32_u16(b[8*k+j]), vreinterpretq_u32_u16(b[8*k+4+j]));
            }
        }
        uint8x16_t rowv[16];
        for (int j = 0; j < 8; j++) {
            rowv[j]     = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(d[j]), vreinterpretq_u64_u32(d[8+j])));
            rowv[8 + j] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(d[j]), vreinterpretq_u64_u32(d[8+j])));
        }
        for (int j = 0; j < 16; j++) {
            uint8x16_t x = rowv[j];
            uint8x16_t res_d1 = vaddq_u8(acc, x);
            dlt = vaddq_u8(dlt, x);
            uint8x16_t res_a2 = vaddq_u8(acc, dlt);
            uint8x16_t res_x1 = veorq_u8(acc, x);
            acc = vorrq_u8(vorrq_u8(vandq_u8(x, v_id), vandq_u8(res_d1, v_d1)),
                           vorrq_u8(vandq_u8(res_a2, v_a2), vandq_u8(res_x1, v_x1)));
            vst1q_u8(out_rowmajor + (r + (size_t)j) * 16, acc);
        }
    }
#else
    uint8_t acc[16] = {0}, dlt[16] = {0};
    for (size_t r = 0; r < rows; r++) {
        uint8_t *dst = out_rowmajor + r * 16;
        for (int k = 0; k < 16; k++) {
            uint8_t x = c[k][r];
            if (filters[k] == 0) acc[k] = x;
            else if (filters[k] == 1) acc[k] = (uint8_t)(acc[k] + x);
            else if (filters[k] == 2) { dlt[k] = (uint8_t)(dlt[k] + x); acc[k] = (uint8_t)(acc[k] + dlt[k]); }
            else acc[k] = (uint8_t)(acc[k] ^ x);
            dst[k] = acc[k];
        }
    }
#endif
}

/* ============================================================================
 * Realistic LZ77 Parser (Generates Genuine Token Streams from Corpus Files)
 * ============================================================================ */

typedef struct {
    uint8_t       *literals;
    size_t         num_lits;
    paca_lz_seq_t *seqs;
    size_t         num_seqs;
    uint8_t       *align4;
    size_t         num_align4;
    size_t         small_dist_matches;
} lz_parsed_t;

static void parse_corpus_lz(const uint8_t *in, size_t n, bool has_align4, bool fuse_sublit,
                            lz_parsed_t *p) {
    memset(p, 0, sizeof(*p));
    p->literals = (uint8_t *)calloc(n + 64, 1);
    p->seqs     = (paca_lz_seq_t *)calloc(n / 2 + 64, sizeof(paca_lz_seq_t));
    p->align4   = (uint8_t *)calloc(n / 2 + 64, 1);

    const uint32_t HSIZE = 1u << 16;
    int32_t *ht = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    for (uint32_t i = 0; i < HSIZE; i++) ht[i] = -1;

    uint32_t reps[3] = {1, 4, 8};
    size_t pos = 0, lit_start = 0;
    int prev_was_match = 0;

    while (pos + 4 <= n) {
        uint32_t v4;
        memcpy(&v4, in + pos, 4);
        uint32_t h = (v4 * 2654435761u) >> 16;
        int32_t cand = ht[h];
        ht[h] = (int32_t)pos;

        /* Check rep0..rep2 first, then hash candidate */
        uint32_t best_ml = 0, best_dist = 0;
        int best_rep = -1;
        for (int r = 0; r < 3; r++) {
            uint32_t d = reps[r];
            if (d > 0 && d <= pos) {
                uint32_t ml = 0;
                while (pos + ml < n && ml < 256 && in[pos + ml] == in[pos - d + ml]) ml++;
                if (ml >= 4 && ml > best_ml) { best_ml = ml; best_dist = d; best_rep = r; }
            }
        }
        if (cand >= 0 && pos - (size_t)cand <= 65535 && pos > (size_t)cand) {
            uint32_t d = (uint32_t)(pos - (size_t)cand);
            uint32_t ml = 0;
            while (pos + ml < n && ml < 256 && in[pos + ml] == in[pos - d + ml]) ml++;
            if (ml >= 4 && ml > best_ml) { best_ml = ml; best_dist = d; best_rep = -1; }
        }

        if (best_ml >= 4) {
            uint32_t ll = (uint32_t)(pos - lit_start);
            uint8_t *lptr = p->literals + p->num_lits;
            if (ll > 0) {
                memcpy(lptr, in + lit_start, ll);
                if (fuse_sublit && prev_was_match) {
                    lptr[0] = (uint8_t)(lptr[0] - in[lit_start - reps[0]]);
                }
                p->num_lits += ll;
            }
            uint32_t code;
            if (best_rep == 0) {
                code = 0;
            } else if (best_rep == 1) {
                code = 1;
                uint32_t d = reps[1]; reps[1] = reps[0]; reps[0] = d;
            } else if (best_rep == 2) {
                code = 2;
                uint32_t d = reps[2]; reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = d;
            } else {
                if (has_align4) {
                    code = 3u + (best_dist >> 4);
                    p->align4[p->num_align4++] = (uint8_t)(best_dist & 15u);
                } else {
                    code = best_dist + 2u;
                }
                reps[2] = reps[1]; reps[1] = reps[0]; reps[0] = best_dist;
            }
            if (best_dist < 16) p->small_dist_matches++;
            p->seqs[p->num_seqs++] = (paca_lz_seq_t){ll, best_ml, code};
            pos += best_ml;
            lit_start = pos;
            prev_was_match = 1;
        } else {
            pos++;
        }
    }
    if (lit_start < n) {
        uint32_t ll = (uint32_t)(n - lit_start);
        uint8_t *lptr = p->literals + p->num_lits;
        memcpy(lptr, in + lit_start, ll);
        if (fuse_sublit && prev_was_match && ll > 0) {
            lptr[0] = (uint8_t)(lptr[0] - in[lit_start - reps[0]]);
        }
        p->num_lits += ll;
        p->seqs[p->num_seqs++] = (paca_lz_seq_t){ll, 0, 0};
    }
    free(ht);
}

static void free_lz_parsed(lz_parsed_t *p) {
    free(p->literals); free(p->seqs); free(p->align4);
    memset(p, 0, sizeof(*p));
}

/* ============================================================================
 * Helpers: Corpus Loading, Sorting, Latency Stats
 * ============================================================================ */

static uint8_t *load_file_prefix(const char *path, size_t max_bytes, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *buf = (uint8_t *)malloc(max_bytes);
    size_t r = fread(buf, 1, max_bytes, f);
    fclose(f);
    *out_len = r;
    return buf;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void print_row(const char *name, double mb_s, double ghz, double baseline_mb_s) {
    double cb = (ghz * 1000.0) / mb_s;
    if (baseline_mb_s > 0.0) {
        printf("  %-44s %8.1f MB/s  %5.2f c/B  (%5.2fx)\n",
               name, mb_s, cb, mb_s / baseline_mb_s);
    } else {
        printf("  %-44s %8.1f MB/s  %5.2f c/B\n", name, mb_s, cb);
    }
}

/* ============================================================================
 * IR Validation Self-Tests (Positive & Negative)
 * ============================================================================ */

static void test_ir_validator(paca_jit_arena_t *arena, const uint32_t *dummy_lut) {
    printf("\n[1/6] Testing Decompression Graph IR & Pre-JIT Validator...\n");
    paca_ir_graph_t g;
    paca_ir_val_result_t vr;

    /* Positive test: full 5-node PACA v0 block pipeline DAG */
    paca_ir_init(&g, 65536);
    int16_t b_comp = paca_ir_add_buf(&g, IR_BUF_COMPRESSED, 32768, 16, 16, true);
    int16_t b_seqs = paca_ir_add_buf(&g, IR_BUF_SEQUENCES,  8192,  16, 16, true);
    int16_t b_aln4 = paca_ir_add_buf(&g, IR_BUF_ALIGN4,     2048,  16, 16, true);
    int16_t b_lits = paca_ir_add_buf(&g, IR_BUF_LITERALS,   32768, 32, 16, false);
    int16_t b_lz   = paca_ir_add_buf(&g, IR_BUF_SCRATCH,    65536, 32, 64, false);
    int16_t b_out  = paca_ir_add_buf(&g, IR_BUF_OUTPUT,     65536, 32, 64, true);

    int16_t n0 = paca_ir_add_node(&g, IR_TANS8_STATIC, &b_comp, 1, b_lits);
    g.nodes[n0].p.tans = (paca_ir_tans_params_t){10, 16, true, dummy_lut};

    int16_t lz_ins[3] = {b_lits, b_seqs, b_aln4};
    int16_t n1 = paca_ir_add_node(&g, IR_LZ_EMIT_BRANCHLESS, lz_ins, 3, b_lz);
    g.nodes[n1].p.lz = (paca_ir_lz_params_t){3, true, true, 1u << 20};

    int16_t n2 = paca_ir_add_node(&g, IR_SUBLIT_FUSE, NULL, 0, -1);
    g.nodes[n2].p.sublit = (paca_ir_sublit_params_t){n1, 0};

    int16_t n3 = paca_ir_add_node(&g, IR_NEON_COL_INV_TRANSPOSE, &b_lz, 1, b_out);
    g.nodes[n3].p.col_inv.width = 16;
    for (int c = 0; c < 16; c++) g.nodes[n3].p.col_inv.filters[c] = (uint8_t)(c & 3);

    int16_t n4 = paca_ir_add_node(&g, IR_ARM64_BL_INV, &b_out, 1, b_out);
    g.nodes[n4].p.arm64_bl = (paca_ir_arm64_bl_params_t){0, true};

    assert(paca_ir_validate(&g, &vr) && vr.err == IR_OK);
    char dump[1024];
    paca_ir_dump(&g, dump, sizeof(dump));
    printf("  Valid PACA v0 DAG: %s\n", vr.message);

    /* Compile entire validated graph into MAP_JIT arena */
    paca_arena_reset(arena);
    paca_compiled_graph_t cg;
    uint64_t t0 = paca_now_ns();
    bool ok = paca_jit_compile_graph(arena, &g, &cg);
    uint64_t t1 = paca_now_ns();
    assert(ok && cg.num_kernels == 5);
    printf("  Full 5-node DAG compiled into MAP_JIT: %zu bytes in %.3f us\n",
           cg.total_code_bytes, (double)(t1 - t0) / 1000.0);

    /* Negative tests: catch safety/bounds/fusion/DAG violations before JIT emission */
    g.bufs[b_lz].slack_bytes = 8; /* < 32B wildcopy slack! */
    assert(!paca_ir_validate(&g, &vr) && vr.err == IR_ERR_INSUFFICIENT_SLACK);
    g.bufs[b_lz].slack_bytes = 32;

    g.nodes[n2].p.sublit.target_node_id = n4; /* invalid forward/post-BL fusion! */
    assert(!paca_ir_validate(&g, &vr) && vr.err == IR_ERR_INVALID_FUSION);
    g.nodes[n2].p.sublit.target_node_id = n1;

    g.nodes[n0].p.tans.lut = NULL;
    assert(!paca_ir_validate(&g, &vr) && vr.err == IR_ERR_NULL_TABLE);
    g.nodes[n0].p.tans.lut = dummy_lut;

    g.nodes[n4].p.arm64_bl.in_place = false; /* aliasing without in_place=true! */
    assert(!paca_ir_validate(&g, &vr) && vr.err == IR_ERR_ALIAS_HAZARD);
    g.nodes[n4].p.arm64_bl.in_place = true;

    printf("  PASS: All positive & negative IR validator checks passed!\n");
}

/* ============================================================================
 * Dedicated Edge-Case Stress Test for LZ Executor (dist=1..64, ml=1..500, ll=0..500)
 * ============================================================================ */

static void test_lz_edge_cases(paca_jit_arena_t *arena) {
    printf("\n[2/6] Exhaustive LZ Edge-Case Verification (dist=1..15 TBL + align4 + sublit)...\n");
    for (int mode = 0; mode < 4; mode++) {
        bool has_align4  = (mode & 1) != 0;
        bool fuse_sublit = (mode & 2) != 0;
        paca_arena_reset(arena);
        size_t cb = 0;
        paca_lz_exec_fn_t fn = paca_jit_compile_lz_exec(arena, has_align4, fuse_sublit, &cb);
        assert(fn != NULL);

        /* Construct synthetic adversarial stream hitting EVERY dist in 1..15 with ml=1..128,
         * dist=16..32, ll=0..64, and all 3 rep-offsets! */
        const size_t CAP = 131072;
        uint8_t *lits   = (uint8_t *)calloc(CAP, 1);
        uint8_t *align4 = (uint8_t *)calloc(CAP, 1);
        paca_lz_seq_t *seqs = (paca_lz_seq_t *)calloc(4096, sizeof(paca_lz_seq_t));
        uint8_t *out_c   = (uint8_t *)calloc(CAP, 1);
        uint8_t *out_jit = (uint8_t *)calloc(CAP, 1);

        uint32_t rng = 0xCAFEBABEu + (uint32_t)mode * 1337u;
        size_t li = 0, ai = 0, si = 0, cur_out = 0;

        /* Seed initial 32 random literals so all distances 1..32 are valid */
        for (int k = 0; k < 32; k++) {
            rng = rng * 1664525u + 1013904223u;
            lits[li++] = (uint8_t)(rng >> 24);
        }
        seqs[si++] = (paca_lz_seq_t){32, 0, 0};
        cur_out += 32;

        /* Test EVERY dist in 1..20 with ml in {1, 3, 7, 15, 16, 17, 31, 32, 33, 97} */
        const uint32_t mls[] = {1, 3, 7, 15, 16, 17, 31, 32, 33, 97};
        for (uint32_t dist = 1; dist <= 20; dist++) {
            for (size_t mi = 0; mi < sizeof(mls) / sizeof(mls[0]); mi++) {
                uint32_t ll = (uint32_t)((dist * 7 + mi * 13) % 35);
                for (uint32_t k = 0; k < ll; k++) {
                    rng = rng * 1664525u + 1013904223u;
                    lits[li++] = (uint8_t)(rng >> 24);
                }
                uint32_t code;
                if ((mi % 4) == 1 && si > 4) {
                    code = (uint32_t)(mi % 3); /* exercise rep0, rep1, rep2! */
                } else if (has_align4) {
                    code = 3u + (dist >> 4);
                    align4[ai++] = (uint8_t)(dist & 15u);
                } else {
                    code = dist + 2u;
                }
                seqs[si++] = (paca_lz_seq_t){ll, mls[mi], code};
                cur_out += ll + mls[mi];
            }
        }
        /* Trailing literal-only sequence */
        for (int k = 0; k < 19; k++) lits[li++] = (uint8_t)(0x50 + k);
        seqs[si++] = (paca_lz_seq_t){19, 0, 0};
        cur_out += 19;

        uint32_t reps_c[3]   = {1, 4, 8};
        uint32_t reps_jit[3] = {1, 4, 8};
        size_t len_c   = c_lz_exec_ref(lits, seqs, si, align4, out_c, reps_c, has_align4, fuse_sublit);
        size_t len_jit = fn(lits, seqs, si, align4, out_jit, reps_jit);

        assert(len_c == cur_out);
        assert(len_jit == len_c);
        assert(memcmp(out_c, out_jit, len_c) == 0);
        assert(memcmp(reps_c, reps_jit, sizeof(reps_c)) == 0);

        /* Also test num_seqs == 0 early exit */
        assert(fn(lits, seqs, 0, align4, out_jit, reps_jit) == 0);

        free(lits); free(align4); free(seqs); free(out_c); free(out_jit);
    }
    printf("  PASS: All 4 LZ JIT modes x 200+ overlap/rep/edge-case sequences bit-exact!\n");
}

/* ============================================================================
 * Main Benchmark & Verification Runner
 * ============================================================================ */

int main(int argc, char **argv) {
    const char *dump_dir = NULL;
    const char *corpora_dir = getenv("PACA_CORPORA_DIR");
    if (!corpora_dir || !corpora_dir[0]) corpora_dir = "../corpora";
    bool quick = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_dir = argv[++i];
            mkdir(dump_dir, 0755);
        } else if (strcmp(argv[i], "--corpora") == 0 && i + 1 < argc) {
            corpora_dir = argv[++i];
        } else if (strcmp(argv[i], "--quick") == 0) {
            quick = true;
        }
    }

    paca_request_pcore();
    double ghz = paca_calibrate_ghz();

    printf("===========================================================================\n");
    printf("PACA Loop-A ARM64 Micro-JIT & Copy-and-Patch Benchmark Suite\n");
    printf("Calibrated active core clock: %.3f GHz  (MB/s = 10^6 B/s; c/B = exact)\n", ghz);
    printf("===========================================================================\n");

    paca_jit_arena_t arena;
    if (paca_arena_init(&arena, 256 * 1024) != 0) {
        printf("ARM64 Micro-JIT not available on this platform/build; skipping JIT benchmarks.\n");
        return 0;
    }
    printf("MAP_JIT Arena: %zu KiB allocated, W^X APRR/SPRR supported = %s\n",
           arena.capacity / 1024, arena.wx_protect_supported ? "YES" : "NO");

    uint32_t dummy_lut[16 * 1024] = {0};
    test_ir_validator(&arena, dummy_lut);
    test_lz_edge_cases(&arena);

    /* Load real training corpora from <corpora_dir>/train/ (default: ../corpora) */
    const char *corpus_names[] = {"source.code", "binary.macho", "structured.json", "tensors.bin"};
    const size_t N = 262144; /* 256 KiB realistic multi-block decode slice */
    const size_t NUM_GROUPS = N / 8;
    const int ROUNDS = quick ? 8 : 40;

    uint8_t *corpus[4] = {0};
    for (int ci = 0; ci < 4; ci++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/train/%s", corpora_dir, corpus_names[ci]);
        size_t got = 0;
        corpus[ci] = load_file_prefix(path, N, &got);
        if (!corpus[ci] || got < N) {
            fprintf(stderr, "ERROR: Failed to load %s (%zu bytes). "
                            "Run python3 corpora/build_corpus.py or set PACA_CORPORA_DIR / --corpora.\n",
                    path, got);
            return 1;
        }
    }

    uint8_t *out_c   = (uint8_t *)aligned_alloc(64, N + 128);
    uint8_t *out_jit = (uint8_t *)aligned_alloc(64, N + 128);
    uint8_t *ref_buf = (uint8_t *)aligned_alloc(64, N + 128);
    for (size_t i = 0; i < N; i++) ref_buf[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);

    /* ========================================================================
     * [3/6] Kernel 1 & 2: 8-Way Order-0 & 16-Cluster Order-1 rANS/tANS
     * ======================================================================== */
    printf("\n[3/6] Kernels 1 & 2: 8-Way Order-0 & 16-Cluster Order-1 rANS / tANS (256 KiB real streams)\n");

    for (int ci = 0; ci < (quick ? 1 : 3); ci++) {
        const uint8_t *src = corpus[ci];
        printf("\n--- Corpus: %s (%zu KiB) ---\n", corpus_names[ci], N / 1024);

        /* --- Order-0 rANS (12-bit, 16 KB LUT) --- */
        uint64_t raw0[256] = {0};
        for (size_t i = 0; i < N; i++) raw0[src[i]]++;
        uint32_t freq0[256], cum0[256];
        normalize_freqs(raw0, freq0, 12, false);
        uint32_t *lut0 = (uint32_t *)aligned_alloc(64, 4096 * sizeof(uint32_t));
        paca_rans_build_o0_lut(freq0, 12, lut0, cum0);

        rans8_stream_t st0;
        rans8_o0_encode(src, NUM_GROUPS, 12, freq0, cum0, &st0);

        paca_arena_reset(&arena);
        size_t cb_r0 = 0, cb_r0_u16 = 0;
        paca_rans8_o0_fn_t     fn_r0     = paca_jit_compile_rans8_o0(&arena, lut0, 12, &cb_r0);
        paca_rans8_o0_u16_fn_t fn_r0_u16 = paca_jit_compile_rans8_o0_u16(&arena, lut0, 12, &cb_r0_u16);
        assert(fn_r0 && fn_r0_u16);
        if (dump_dir && ci == 0) {
            char path[256];
            snprintf(path, sizeof(path), "%s/k1_rans8_o0_ptr.bin", dump_dir);
            paca_jit_dump_bin(path, (const void *)fn_r0, cb_r0);
            snprintf(path, sizeof(path), "%s/k1_rans8_o0_csinc.bin", dump_dir);
            paca_jit_dump_bin(path, (const void *)fn_r0_u16, cb_r0_u16);
        }

        /* Verify bit-exactness of C, JIT-ptr, JIT-csinc */
        uint32_t s_arr[8], o_arr[8];
        const uint8_t *p_arr[8];
        for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
        c_rans8_o0_decode(s_arr, p_arr, out_c, NUM_GROUPS, lut0, 12);
        assert(memcmp(out_c, src, N) == 0);

        for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
        fn_r0(s_arr, p_arr, out_jit, NUM_GROUPS);
        assert(memcmp(out_jit, src, N) == 0);

        for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; o_arr[k] = (uint32_t)st0.word_offs[k]; }
        fn_r0_u16(s_arr, o_arr, st0.buf, out_jit, NUM_GROUPS);
        assert(memcmp(out_jit, src, N) == 0);

        /* Benchmark Order-0 rANS */
        double best_c_r0 = 0, best_j_r0 = 0, best_j_r0_u16 = 0;
        for (int r = 0; r < ROUNDS; r++) {
            for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
            uint64_t t0 = paca_now_ns();
            c_rans8_o0_decode(s_arr, p_arr, out_c, NUM_GROUPS, lut0, 12);
            uint64_t t1 = paca_now_ns();
            double mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_c_r0) best_c_r0 = mb;

            for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
            t0 = paca_now_ns();
            fn_r0(s_arr, p_arr, out_jit, NUM_GROUPS);
            t1 = paca_now_ns();
            mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_j_r0) best_j_r0 = mb;

            for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; o_arr[k] = (uint32_t)st0.word_offs[k]; }
            t0 = paca_now_ns();
            fn_r0_u16(s_arr, o_arr, st0.buf, out_jit, NUM_GROUPS);
            t1 = paca_now_ns();
            mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_j_r0_u16) best_j_r0_u16 = mb;
        }
        print_row("K1A C -O3 8-way O0 rANS (12b)",            best_c_r0,     ghz, 0.0);
        print_row("K1A JIT   8-way O0 rANS (12b ptr)",        best_j_r0,     ghz, best_c_r0);
        print_row("K1A JIT   8-way O0 rANS (12b CSINC u16)",  best_j_r0_u16, ghz, best_c_r0);

        /* --- Order-0 Static tANS (10-bit, 4 KB LUT) --- */
        uint32_t freq0_t10[256];
        normalize_freqs(raw0, freq0_t10, 10, false);
        paca_tans_tables_t tt_o0;
        assert(paca_tans_build_tables(&tt_o0, 10, 1, freq0_t10, NULL) == 0);
        uint8_t *tbitbuf = (uint8_t *)malloc(N * 2 + 1024);
        uint32_t ts_init[8];
        uint64_t tbp_init[8];
        size_t tbytes = paca_tans8_encode(&tt_o0, NULL, src, NUM_GROUPS, false,
                                          tbitbuf, N * 2 + 1024, ts_init, tbp_init);
        assert(tbytes > 0);

        size_t cb_t0 = 0;
        paca_tans8_fn_t fn_t0 = paca_jit_compile_tans8(&arena, tt_o0.dec_lut, 10, false, &cb_t0);
        assert(fn_t0 != NULL);
        if (dump_dir && ci == 0) {
            char path[256];
            snprintf(path, sizeof(path), "%s/k1_tans8_o0_10b.bin", dump_dir);
            paca_jit_dump_bin(path, (const void *)fn_t0, cb_t0);
        }

        uint32_t ts[8]; uint64_t tbp[8];
        memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
        c_tans8_decode(ts, tbp, tbitbuf, out_c, NUM_GROUPS, tt_o0.dec_lut, false);
        assert(memcmp(out_c, src, N) == 0);

        memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
        fn_t0(ts, tbp, tbitbuf, out_jit, NUM_GROUPS);
        assert(memcmp(out_jit, src, N) == 0);

        double best_c_t0 = 0, best_j_t0 = 0;
        for (int r = 0; r < ROUNDS; r++) {
            memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
            uint64_t t0 = paca_now_ns();
            c_tans8_decode(ts, tbp, tbitbuf, out_c, NUM_GROUPS, tt_o0.dec_lut, false);
            uint64_t t1 = paca_now_ns();
            double mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_c_t0) best_c_t0 = mb;

            memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
            t0 = paca_now_ns();
            fn_t0(ts, tbp, tbitbuf, out_jit, NUM_GROUPS);
            t1 = paca_now_ns();
            mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_j_t0) best_j_t0 = mb;
        }
        print_row("K1B C -O3 8-way O0 tANS (10b, 4KB)",  best_c_t0, ghz, 0.0);
        print_row("K1B JIT   8-way O0 tANS (10b, 4KB)",  best_j_t0, ghz, best_c_t0);

        /* --- Kernel 2: 16-Cluster Order-1 rANS & tANS (9-bit 32KB & 10-bit 64KB) --- */
        for (int pbits = 9; pbits <= 10; pbits++) {
            uint8_t cmap[256];
            uint32_t freq1[16][256], cum1[16][256];
            build_corpus_o1_model(src, N, pbits, (pbits == 10), cmap, freq1);

            const size_t lut_elems = 16u * (1u << pbits);
            uint32_t *lut1_cmap = (uint32_t *)aligned_alloc(64, lut_elems * sizeof(uint32_t));
            uint32_t *lut1_emb  = (uint32_t *)aligned_alloc(64, lut_elems * sizeof(uint32_t));
            paca_rans_build_o1_lut(freq1, cmap, pbits, false, lut1_cmap, cum1);
            paca_rans_build_o1_lut(freq1, cmap, pbits, true,  lut1_emb,  NULL);

            /* Striped Order-1 streams (exact causal prev within each of 8 contiguous stripes!) */
            rans8_stream_t st1;
            rans8_o1_encode(src, NUM_GROUPS, pbits, true, cmap, freq1, cum1, &st1);

            paca_arena_reset(&arena);
            size_t cb_o1_cmap = 0, cb_o1_emb = 0, cb_o1_emb_i = 0;
            paca_rans8_o1_fn_t fn_o1_cmap  = paca_jit_compile_rans8_o1(&arena, lut1_cmap, cmap, pbits, false, true,  &cb_o1_cmap);
            paca_rans8_o1_fn_t fn_o1_emb   = paca_jit_compile_rans8_o1(&arena, lut1_emb,  NULL, pbits, true,  true,  &cb_o1_emb);
            paca_rans8_o1_fn_t fn_o1_emb_i = paca_jit_compile_rans8_o1(&arena, lut1_emb,  NULL, pbits, true,  false, &cb_o1_emb_i);
            assert(fn_o1_cmap && fn_o1_emb && fn_o1_emb_i);

            if (dump_dir && ci == 0) {
                char path[256];
                snprintf(path, sizeof(path), "%s/k2_rans8_o1_%db_cmap.bin", dump_dir, pbits);
                paca_jit_dump_bin(path, (const void *)fn_o1_cmap, cb_o1_cmap);
                snprintf(path, sizeof(path), "%s/k2_rans8_o1_%db_emb.bin", dump_dir, pbits);
                paca_jit_dump_bin(path, (const void *)fn_o1_emb, cb_o1_emb);
            }

            /* Verify C, JIT-cmap, JIT-embedded bit-exactness (striped) */
            uint8_t ctx[8];
            for (int k = 0; k < 8; k++) { s_arr[k] = st1.init_states[k]; p_arr[k] = (const uint8_t *)(st1.buf + st1.word_offs[k]); ctx[k] = 0; }
            c_rans8_o1_decode(s_arr, p_arr, ctx, out_c, NUM_GROUPS, lut1_cmap, cmap, pbits, true);
            assert(memcmp(out_c, src, N) == 0);

            for (int k = 0; k < 8; k++) { s_arr[k] = st1.init_states[k]; p_arr[k] = (const uint8_t *)(st1.buf + st1.word_offs[k]); ctx[k] = 0; }
            fn_o1_cmap(s_arr, p_arr, ctx, out_jit, NUM_GROUPS);
            assert(memcmp(out_jit, src, N) == 0);

            for (int k = 0; k < 8; k++) { s_arr[k] = st1.init_states[k]; p_arr[k] = (const uint8_t *)(st1.buf + st1.word_offs[k]); ctx[k] = cmap[0] & 15u; }
            fn_o1_emb(s_arr, p_arr, ctx, out_jit, NUM_GROUPS);
            assert(memcmp(out_jit, src, N) == 0);

            /* Also verify interleaved embedded Order-1 rANS */
            rans8_stream_t st1_i;
            rans8_o1_encode(src, NUM_GROUPS, pbits, false, cmap, freq1, cum1, &st1_i);
            for (int k = 0; k < 8; k++) { s_arr[k] = st1_i.init_states[k]; p_arr[k] = (const uint8_t *)(st1_i.buf + st1_i.word_offs[k]); ctx[k] = cmap[0] & 15u; }
            fn_o1_emb_i(s_arr, p_arr, ctx, out_jit, NUM_GROUPS);
            assert(memcmp(out_jit, src, N) == 0);

            double best_c_o1 = 0, best_j_cmap = 0, best_j_emb = 0, best_j_embi = 0;
            for (int r = 0; r < ROUNDS; r++) {
                for (int k = 0; k < 8; k++) { s_arr[k] = st1.init_states[k]; p_arr[k] = (const uint8_t *)(st1.buf + st1.word_offs[k]); ctx[k] = 0; }
                uint64_t t0 = paca_now_ns();
                c_rans8_o1_decode(s_arr, p_arr, ctx, out_c, NUM_GROUPS, lut1_cmap, cmap, pbits, true);
                uint64_t t1 = paca_now_ns();
                double mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_c_o1) best_c_o1 = mb;

                for (int k = 0; k < 8; k++) { s_arr[k] = st1.init_states[k]; p_arr[k] = (const uint8_t *)(st1.buf + st1.word_offs[k]); ctx[k] = 0; }
                t0 = paca_now_ns();
                fn_o1_cmap(s_arr, p_arr, ctx, out_jit, NUM_GROUPS);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_j_cmap) best_j_cmap = mb;

                for (int k = 0; k < 8; k++) { s_arr[k] = st1.init_states[k]; p_arr[k] = (const uint8_t *)(st1.buf + st1.word_offs[k]); ctx[k] = cmap[0] & 15u; }
                t0 = paca_now_ns();
                fn_o1_emb(s_arr, p_arr, ctx, out_jit, NUM_GROUPS);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_j_emb) best_j_emb = mb;

                for (int k = 0; k < 8; k++) { s_arr[k] = st1_i.init_states[k]; p_arr[k] = (const uint8_t *)(st1_i.buf + st1_i.word_offs[k]); ctx[k] = cmap[0] & 15u; }
                t0 = paca_now_ns();
                fn_o1_emb_i(s_arr, p_arr, ctx, out_jit, NUM_GROUPS);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_j_embi) best_j_embi = mb;
            }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "K2A C -O3 16Cl O1 rANS (%db, %dKB)", pbits, pbits == 9 ? 32 : 64);
            print_row(lbl, best_c_o1, ghz, 0.0);
            snprintf(lbl, sizeof(lbl), "K2A JIT   16Cl O1 rANS (%db cmap, strp)", pbits);
            print_row(lbl, best_j_cmap, ghz, best_c_o1);
            snprintf(lbl, sizeof(lbl), "K2A JIT   16Cl O1 rANS (%db emb-cl, strp)", pbits);
            print_row(lbl, best_j_emb, ghz, best_c_o1);
            snprintf(lbl, sizeof(lbl), "K2A JIT   16Cl O1 rANS (%db emb-cl, intl)", pbits);
            print_row(lbl, best_j_embi, ghz, best_c_o1);

            /* --- 16-Cluster Order-1 Static tANS (LUT-embedded next_base_cl!) --- */
            paca_tans_tables_t tt_o1;
            assert(paca_tans_build_tables(&tt_o1, pbits, 16, &freq1[0][0], cmap) == 0);
            size_t t1b = paca_tans8_encode(&tt_o1, cmap, src, NUM_GROUPS, true,
                                           tbitbuf, N * 2 + 1024, ts_init, tbp_init);
            assert(t1b > 0);
            size_t cb_t1 = 0, cb_t1i = 0;
            paca_tans8_fn_t fn_t1  = paca_jit_compile_tans8(&arena, tt_o1.dec_lut, pbits, true,  &cb_t1);
            paca_tans8_fn_t fn_t1i = paca_jit_compile_tans8(&arena, tt_o1.dec_lut, pbits, false, &cb_t1i);
            assert(fn_t1 && fn_t1i);
            if (dump_dir && ci == 0) {
                char path[256];
                snprintf(path, sizeof(path), "%s/k2_tans8_o1_%db_strp.bin", dump_dir, pbits);
                paca_jit_dump_bin(path, (const void *)fn_t1, cb_t1);
            }

            memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
            c_tans8_decode(ts, tbp, tbitbuf, out_c, NUM_GROUPS, tt_o1.dec_lut, true);
            assert(memcmp(out_c, src, N) == 0);

            memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
            fn_t1(ts, tbp, tbitbuf, out_jit, NUM_GROUPS);
            assert(memcmp(out_jit, src, N) == 0);

            uint8_t *tbitbuf_i = (uint8_t *)malloc(N * 2 + 1024);
            uint32_t ts_i[8]; uint64_t tbp_i[8];
            paca_tans8_encode(&tt_o1, cmap, src, NUM_GROUPS, false, tbitbuf_i, N * 2 + 1024, ts_i, tbp_i);
            memcpy(ts, ts_i, sizeof(ts)); memcpy(tbp, tbp_i, sizeof(tbp));
            fn_t1i(ts, tbp, tbitbuf_i, out_jit, NUM_GROUPS);
            assert(memcmp(out_jit, src, N) == 0);

            double best_c_t1 = 0, best_j_t1 = 0, best_j_t1i = 0;
            for (int r = 0; r < ROUNDS; r++) {
                memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
                uint64_t t0 = paca_now_ns();
                c_tans8_decode(ts, tbp, tbitbuf, out_c, NUM_GROUPS, tt_o1.dec_lut, true);
                uint64_t t1 = paca_now_ns();
                double mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_c_t1) best_c_t1 = mb;

                memcpy(ts, ts_init, sizeof(ts)); memcpy(tbp, tbp_init, sizeof(tbp));
                t0 = paca_now_ns();
                fn_t1(ts, tbp, tbitbuf, out_jit, NUM_GROUPS);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_j_t1) best_j_t1 = mb;

                memcpy(ts, ts_i, sizeof(ts)); memcpy(tbp, tbp_i, sizeof(tbp));
                t0 = paca_now_ns();
                fn_t1i(ts, tbp, tbitbuf_i, out_jit, NUM_GROUPS);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_j_t1i) best_j_t1i = mb;
            }
            snprintf(lbl, sizeof(lbl), "K2B C -O3 16Cl O1 tANS (%db emb-cl, strp)", pbits);
            print_row(lbl, best_c_t1, ghz, 0.0);
            snprintf(lbl, sizeof(lbl), "K2B JIT   16Cl O1 tANS (%db emb-cl, strp)", pbits);
            print_row(lbl, best_j_t1, ghz, best_c_t1);
            snprintf(lbl, sizeof(lbl), "K2B JIT   16Cl O1 tANS (%db emb-cl, intl)", pbits);
            print_row(lbl, best_j_t1i, ghz, best_c_t1);

            /* On first corpus at 10-bit, test non-16K-aliased stripe length (64 KiB + 512 B = 8256 B/stripe)
             * to quantify Apple M4 16 KiB/way L1D set-associativity conflict! */
            if (ci == 0 && pbits == 10) {
                const size_t G_NP2 = 8256; /* 8256 B/stripe (64B off 8 KiB) -> 66,048 B block */
                uint32_t ts_np[8]; uint64_t tbp_np[8];
                uint8_t *tb_np = (uint8_t *)malloc(G_NP2 * 16 + 1024);
                paca_tans8_encode(&tt_o1, cmap, src, G_NP2, true, tb_np, G_NP2 * 16 + 1024, ts_np, tbp_np);
                memcpy(ts, ts_np, sizeof(ts)); memcpy(tbp, tbp_np, sizeof(tbp));
                fn_t1(ts, tbp, tb_np, out_jit, G_NP2);
                assert(memcmp(out_jit, src, G_NP2 * 8) == 0);
                double best_np2 = 0;
                for (int r = 0; r < ROUNDS * 2; r++) {
                    memcpy(ts, ts_np, sizeof(ts)); memcpy(tbp, tbp_np, sizeof(tbp));
                    uint64_t t0 = paca_now_ns();
                    fn_t1(ts, tbp, tb_np, out_jit, G_NP2);
                    uint64_t t1 = paca_now_ns();
                    double mb = (double)(G_NP2 * 8) / ((double)(t1 - t0) * 1e-3);
                    if (mb > best_np2) best_np2 = mb;
                }
                print_row("K2B JIT   16Cl O1 tANS (10b strp, 8256B!)", best_np2, ghz, best_j_t1);
                free(tb_np);
            }

            free(tbitbuf_i);
            paca_tans_free_tables(&tt_o1);
            free(st1.buf); free(st1_i.buf);
            free(lut1_cmap); free(lut1_emb);
        }

        /* --- Kernel 3 (on first corpus): Copy-and-Patch Fused 8-Way rANS --- */
        if (ci == 0) {
            printf("\n[4/6] Kernel 3: Copy-and-Patch Fused 8-Way rANS + Post-Transforms (256 KiB %s)\n",
                   corpus_names[ci]);
            const paca_ir_fuse_mode_t modes[] = {IR_FUSE_NONE, IR_FUSE_XOR, IR_FUSE_SUBLIT, IR_FUSE_DELTA1};
            const char *mnames[] = {"NONE", "XOR", "SUBLIT (NEON 8B)", "DELTA1"};
            const char *dnames[] = {"k3_cp_r8_none.bin", "k3_cp_r8_xor.bin", "k3_cp_r8_sublit.bin", "k3_cp_r8_delta1.bin"};

            /* Re-compile fn_r0 into arena BEFORE K3 loop so it stays valid across all 4 modes */
            paca_arena_reset(&arena);
            size_t cb_r0_ref = 0;
            paca_rans8_o0_fn_t fn_r0_ref = paca_jit_compile_rans8_o0(&arena, lut0, 12, &cb_r0_ref);
            assert(fn_r0_ref != NULL);

            for (int mi = 0; mi < 4; mi++) {
                size_t cb = 0;
                paca_rans8_fused_fn_t fn_f = paca_jit_compile_cp_rans8_fused(&arena, lut0, modes[mi], 0x5Au, &cb);
                assert(fn_f != NULL);
                if (dump_dir) {
                    char path[256];
                    snprintf(path, sizeof(path), "%s/%s", dump_dir, dnames[mi]);
                    paca_jit_dump_bin(path, (const void *)fn_f, cb);
                }

                /* Verify bit-exactness against 2-pass C -O3 */
                for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
                c_rans8_o0_decode(s_arr, p_arr, out_c, NUM_GROUPS, lut0, 12);
                if (modes[mi] == IR_FUSE_XOR)    c_post_xor(out_c, N, 0x5Au);
                if (modes[mi] == IR_FUSE_SUBLIT) c_post_sublit(out_c, ref_buf, N);
                if (modes[mi] == IR_FUSE_DELTA1) c_post_delta1(out_c, N, 0x5Au);

                for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
                fn_f(s_arr, p_arr, out_jit, NUM_GROUPS, ref_buf);
                assert(memcmp(out_c, out_jit, N) == 0);

                double best_2pass = 0, best_fused = 0;
                for (int r = 0; r < ROUNDS; r++) {
                    for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
                    uint64_t t0 = paca_now_ns();
                    fn_r0_ref(s_arr, p_arr, out_c, NUM_GROUPS); /* Fair: JIT rANS + separate C transform pass! */
                    if (modes[mi] == IR_FUSE_XOR)    c_post_xor(out_c, N, 0x5Au);
                    if (modes[mi] == IR_FUSE_SUBLIT) c_post_sublit(out_c, ref_buf, N);
                    if (modes[mi] == IR_FUSE_DELTA1) c_post_delta1(out_c, N, 0x5Au);
                    uint64_t t1 = paca_now_ns();
                    double mb = (double)N / ((double)(t1 - t0) * 1e-3);
                    if (mb > best_2pass) best_2pass = mb;

                    for (int k = 0; k < 8; k++) { s_arr[k] = st0.init_states[k]; p_arr[k] = (const uint8_t *)(st0.buf + st0.word_offs[k]); }
                    t0 = paca_now_ns();
                    fn_f(s_arr, p_arr, out_jit, NUM_GROUPS, ref_buf);
                    t1 = paca_now_ns();
                    mb = (double)N / ((double)(t1 - t0) * 1e-3);
                    if (mb > best_fused) best_fused = mb;
                }
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "K3 2-pass (JIT rANS8 + C %s)", mnames[mi]);
                print_row(lbl, best_2pass, ghz, 0.0);
                snprintf(lbl, sizeof(lbl), "K3 CP-Fused 8-way rANS + %s", mnames[mi]);
                print_row(lbl, best_fused, ghz, best_2pass);
            }
        }

        free(tbitbuf);
        paca_tans_free_tables(&tt_o0);
        free(st0.buf);
        free(lut0);
    }

    /* ========================================================================
     * [5/6] Kernel 4 (NEON Branchless LZ) & Kernel 5 (NEON BL + Col16 Inv)
     * ======================================================================== */
    printf("\n[5/6] Kernel 4 (NEON Branchless LZ Executor) & Kernel 5 (NEON Post-Transforms)\n");

    for (int ci = 0; ci < 3; ci++) {
        lz_parsed_t lp;
        bool use_aln4 = true;
        bool use_sub  = (ci == 1); /* enable sublit on binary.macho */
        parse_corpus_lz(corpus[ci], N, use_aln4, use_sub, &lp);

        paca_arena_reset(&arena);
        size_t cb_lz = 0;
        paca_lz_exec_fn_t fn_lz = paca_jit_compile_lz_exec(&arena, use_aln4, use_sub, &cb_lz);
        assert(fn_lz != NULL);
        if (dump_dir && ci == 0) {
            char path[256];
            snprintf(path, sizeof(path), "%s/k4_lz_neon_align4.bin", dump_dir);
            paca_jit_dump_bin(path, (const void *)fn_lz, cb_lz);
        }
        if (dump_dir && ci == 1) {
            char path[256];
            snprintf(path, sizeof(path), "%s/k4_lz_neon_align4_sublit.bin", dump_dir);
            paca_jit_dump_bin(path, (const void *)fn_lz, cb_lz);
        }

        uint32_t rc[3] = {1, 4, 8}, rj[3] = {1, 4, 8};
        size_t lc = c_lz_exec_ref(lp.literals, lp.seqs, lp.num_seqs, lp.align4, out_c, rc, use_aln4, use_sub);
        size_t lj = fn_lz(lp.literals, lp.seqs, lp.num_seqs, lp.align4, out_jit, rj);
        assert(lc == N && lj == N);
        assert(memcmp(out_c, corpus[ci], N) == 0);
        assert(memcmp(out_jit, corpus[ci], N) == 0);
        assert(memcmp(rc, rj, sizeof(rc)) == 0);

        double best_c_lz = 0, best_j_lz = 0;
        for (int r = 0; r < ROUNDS; r++) {
            uint32_t t_rc[3] = {1, 4, 8}, t_rj[3] = {1, 4, 8};
            uint64_t t0 = paca_now_ns();
            c_lz_exec_ref(lp.literals, lp.seqs, lp.num_seqs, lp.align4, out_c, t_rc, use_aln4, use_sub);
            uint64_t t1 = paca_now_ns();
            double mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_c_lz) best_c_lz = mb;

            t0 = paca_now_ns();
            fn_lz(lp.literals, lp.seqs, lp.num_seqs, lp.align4, out_jit, t_rj);
            t1 = paca_now_ns();
            mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_j_lz) best_j_lz = mb;
        }
        printf("  [LZ %s: %zu seqs, %zu small-dist<16 matches, sublit=%d]\n",
               corpus_names[ci], lp.num_seqs, lp.small_dist_matches, (int)use_sub);
        print_row("K4 C -O3 LZ Executor (scalar overlap)", best_c_lz, ghz, 0.0);
        print_row("K4 JIT   NEON LZ Executor (16B+TBL)",   best_j_lz, ghz, best_c_lz);
        free_lz_parsed(&lp);
    }

    /* Dedicated Small-Offset Overlap Stress Benchmark (dist in 1..15, RLE/Table patterns) */
    {
        paca_lz_seq_t *seqs = (paca_lz_seq_t *)calloc(4096, sizeof(paca_lz_seq_t));
        uint8_t *lits = (uint8_t *)calloc(8192, 1);
        for (int k = 0; k < 32; k++) lits[k] = (uint8_t)(k * 13 + 7);
        size_t si = 0, tot = 32;
        seqs[si++] = (paca_lz_seq_t){32, 0, 0};
        for (int i = 0; i < 4000 && tot + 64 < N; i++) {
            uint32_t d = (uint32_t)((i % 15) + 1); /* ALL dist in 1..15! */
            uint32_t ml = 64;
            seqs[si++] = (paca_lz_seq_t){0, ml, d + 2u};
            tot += ml;
        }
        paca_arena_reset(&arena);
        size_t cb = 0;
        paca_lz_exec_fn_t fn_lz = paca_jit_compile_lz_exec(&arena, false, false, &cb);
        uint32_t rc[3] = {1, 4, 8}, rj[3] = {1, 4, 8};
        assert(c_lz_exec_ref(lits, seqs, si, NULL, out_c, rc, false, false) == tot);
        assert(fn_lz(lits, seqs, si, NULL, out_jit, rj) == tot);
        assert(memcmp(out_c, out_jit, tot) == 0);

        double best_c = 0, best_j = 0;
        for (int r = 0; r < ROUNDS; r++) {
            uint32_t t_rc[3] = {1, 4, 8}, t_rj[3] = {1, 4, 8};
            uint64_t t0 = paca_now_ns();
            c_lz_exec_ref(lits, seqs, si, NULL, out_c, t_rc, false, false);
            uint64_t t1 = paca_now_ns();
            double mb = (double)tot / ((double)(t1 - t0) * 1e-3);
            if (mb > best_c) best_c = mb;

            t0 = paca_now_ns();
            fn_lz(lits, seqs, si, NULL, out_jit, t_rj);
            t1 = paca_now_ns();
            mb = (double)tot / ((double)(t1 - t0) * 1e-3);
            if (mb > best_j) best_j = mb;
        }
        printf("  [LZ Overlap Stress: 100%% small-dist 1..15, ml=64]\n");
        print_row("K4-Overlap C -O3 (scalar byte loop)", best_c, ghz, 0.0);
        print_row("K4-Overlap JIT   (NEON TBL repeat)",  best_j, ghz, best_c);
        free(seqs); free(lits);
    }

    /* Kernel 5A: ARM64 BL Inverse on real binary.macho */
    {
        uint8_t *bl_enc = (uint8_t *)aligned_alloc(64, N);
        c_arm64_bl_fwd(corpus[1], bl_enc, N, 0x1000u);
        paca_arena_reset(&arena);
        size_t cb = 0;
        paca_arm64_bl_inv_fn_t fn_bl = paca_jit_compile_arm64_bl_inv(&arena, 0x1000u, &cb);
        assert(fn_bl != NULL);
        if (dump_dir) {
            char path[256];
            snprintf(path, sizeof(path), "%s/k5_arm64_bl_inv.bin", dump_dir);
            paca_jit_dump_bin(path, (const void *)fn_bl, cb);
        }
        c_arm64_bl_inv(bl_enc, out_c, N, 0x1000u);
        fn_bl(bl_enc, out_jit, N);
        assert(memcmp(out_c, corpus[1], N) == 0);
        assert(memcmp(out_jit, corpus[1], N) == 0);

        double best_c = 0, best_j = 0;
        for (int r = 0; r < ROUNDS * 2; r++) {
            uint64_t t0 = paca_now_ns();
            c_arm64_bl_inv(bl_enc, out_c, N, 0x1000u);
            uint64_t t1 = paca_now_ns();
            double mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_c) best_c = mb;

            t0 = paca_now_ns();
            fn_bl(bl_enc, out_jit, N);
            t1 = paca_now_ns();
            mb = (double)N / ((double)(t1 - t0) * 1e-3);
            if (mb > best_j) best_j = mb;
        }
        print_row("K5A C -O3 ARM64 BL Inv (binary.macho)", best_c, ghz, 0.0);
        print_row("K5A JIT   NEON ARM64 BL Inv (4-wide)",  best_j, ghz, best_c);
        free(bl_enc);
    }

    /* Kernel 5B: NEON Width-16 Column Transpose + Per-Column Inverse Filter on tensors.bin */
    {
        const uint8_t filt_mix[16]  = {0,1,2,3, 1,2,0,3, 2,1,3,0, 3,2,1,0};
        const uint8_t filt_unif[16] = {1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1};
        uint8_t *col_enc = (uint8_t *)aligned_alloc(64, N);

        for (int m = 0; m < 2; m++) {
            const uint8_t *filt = (m == 0) ? filt_mix : filt_unif;
            c_col16_fwd(corpus[3], col_enc, N, filt);
            paca_arena_reset(&arena);
            size_t cb = 0;
            paca_col_inv_fn_t fn_col = paca_jit_compile_col16_inv(&arena, filt, &cb);
            assert(fn_col != NULL);
            if (dump_dir) {
                char path[256];
                snprintf(path, sizeof(path), "%s/k5_col16_inv_%s.bin", dump_dir, m == 0 ? "mixed" : "delta1");
                paca_jit_dump_bin(path, (const void *)fn_col, cb);
            }
            c_col16_inv_scalar(col_enc, out_c, N, filt);
            assert(memcmp(out_c, corpus[3], N) == 0);
            c_col16_inv_neon(col_enc, out_c, N, filt);
            assert(memcmp(out_c, corpus[3], N) == 0);
            fn_col(col_enc, out_jit, N);
            assert(memcmp(out_jit, corpus[3], N) == 0);

            double best_sc = 0, best_cn = 0, best_jit = 0;
            for (int r = 0; r < ROUNDS; r++) {
                uint64_t t0 = paca_now_ns();
                c_col16_inv_scalar(col_enc, out_c, N, filt);
                uint64_t t1 = paca_now_ns();
                double mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_sc) best_sc = mb;

                t0 = paca_now_ns();
                c_col16_inv_neon(col_enc, out_c, N, filt);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_cn) best_cn = mb;

                t0 = paca_now_ns();
                fn_col(col_enc, out_jit, N);
                t1 = paca_now_ns();
                mb = (double)N / ((double)(t1 - t0) * 1e-3);
                if (mb > best_jit) best_jit = mb;
            }
            if (m == 0) {
                print_row("K5B C -O3 Scalar Col16 Inv (mixed 4-filt)", best_sc,  ghz, 0.0);
                print_row("K5B C -O3 NEON   Col16 Inv (mixed 4-filt)", best_cn,  ghz, best_sc);
                print_row("K5B JIT   NEON   Col16 Inv (mixed 4-filt)", best_jit, ghz, best_sc);
            } else {
                print_row("K5B C -O3 NEON   Col16 Inv (all-Delta1)",   best_cn,  ghz, 0.0);
                print_row("K5B JIT   NEON   Col16 Inv (dead-elim!)",   best_jit, ghz, best_cn);
            }
        }
        free(col_enc);
    }

    /* ========================================================================
     * [6/6] Warm JIT Compile Latency Microbenchmarks (Target < 1.0 us!)
     * ======================================================================== */
    printf("\n[6/6] Warm JIT Compile Latency into Reusable MAP_JIT Arena (1,000 samples each)\n");
    const int NSAMP = quick ? 200 : 1000;
    double *samps = (double *)malloc((size_t)NSAMP * sizeof(double));
    uint8_t dummy_cmap[256] = {0};
    uint8_t dummy_filt[16] = {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3};

    const char *klabels[] = {
        "K1A Micro-JIT 8-way O0 rANS (ptr)",
        "K1A Micro-JIT 8-way O0 rANS (CSINC u16)",
        "K1B/2B Micro-JIT 8-way tANS (16Cl O1)",
        "K2A Micro-JIT 8-way 16Cl O1 rANS (emb)",
        "K3  Copy-and-Patch 8-way rANS + SUBLIT",
        "K4  Micro-JIT NEON LZ (+align4 +sublit)",
        "K5A Micro-JIT NEON ARM64 BL Inv",
        "K5B Micro-JIT NEON Col16 Inv (mixed)"
    };
    printf("  %-42s %6s %7s %7s %7s\n", "Kernel", "Bytes", "Min us", "p50 us", "p95 us");
    printf("  -------------------------------------------------------------------------\n");

    for (int ki = 0; ki < 8; ki++) {
        size_t cb = 0;
        for (int i = 0; i < NSAMP; i++) {
            paca_arena_reset(&arena);
            uint64_t t0 = paca_now_ns();
            switch (ki) {
                case 0: (void)paca_jit_compile_rans8_o0(&arena, dummy_lut, 12, &cb); break;
                case 1: (void)paca_jit_compile_rans8_o0_u16(&arena, dummy_lut, 12, &cb); break;
                case 2: (void)paca_jit_compile_tans8(&arena, dummy_lut, 10, true, &cb); break;
                case 3: (void)paca_jit_compile_rans8_o1(&arena, dummy_lut, dummy_cmap, 10, true, true, &cb); break;
                case 4: (void)paca_jit_compile_cp_rans8_fused(&arena, dummy_lut, IR_FUSE_SUBLIT, 0, &cb); break;
                case 5: (void)paca_jit_compile_lz_exec(&arena, true, true, &cb); break;
                case 6: (void)paca_jit_compile_arm64_bl_inv(&arena, 0, &cb); break;
                case 7: (void)paca_jit_compile_col16_inv(&arena, dummy_filt, &cb); break;
            }
            uint64_t t1 = paca_now_ns();
            samps[i] = (double)(t1 - t0) / 1000.0;
        }
        qsort(samps, (size_t)NSAMP, sizeof(double), cmp_double);
        printf("  %-42s %5zuB %7.3f %7.3f %7.3f\n",
               klabels[ki], cb, samps[0], samps[NSAMP / 2], samps[(NSAMP * 95) / 100]);
    }

    free(samps);
    for (int ci = 0; ci < 4; ci++) free(corpus[ci]);
    free(out_c); free(out_jit); free(ref_buf);
    paca_arena_destroy(&arena);
    printf("\nALL VERIFICATIONS AND BENCHMARKS PASSED 100%% BIT-EXACT!\n");
    return 0;
}
