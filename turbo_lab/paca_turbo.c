#include "paca_turbo.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#endif

/* ============================================================================
 * PACA-Turbo v6: 2x-Unrolled SWAR NEON Decoder + Adaptive-Rep0 Hash5 Encoder
 *
 * Format: PTB5 (unchanged, 100% compatible with v5!)
 *   - Block types: RAW(0), RLE(1), NOREP(2), REP(3)
 *   - Token: [ll:4 | ml:4], decoupled [lit][off16][ext]([rep])[tok]
 *   - 2x-Unrolled SWAR fast path:
 *       Loads 2 tokens (`rd16`) + 2 offsets (`rd32`), tests ALL 4 nibbles for
 *       `== 15` simultaneously via `((t01 & 0x7777) + 0x1111) & t01 & 0x8888`,
 *       executes 2 NEON lit+match pairs back-to-back with 1 loop check!
 *   - Encoder:
 *       5-byte tagged L1D hash (`PTB_HASH_LOG`), adaptive per-block `rep0`
 *       probe (auto-disables after 64 matches when rep hits < 6.25%,
 *       eliminating all rep0 loads & dual-buffer writes on NOREP blocks!).
 * ============================================================================ */

#define PTB_MAGIC       0x35425450u /* "PTB5" LE */
#define PTB_VERSION     5u
#define PTB_HDR_BASE    16u
#define PTB_HDR_CRC     20u

#define PTB_BLK_RAW     0u
#define PTB_BLK_RLE     1u
#define PTB_BLK_NOREP   2u
#define PTB_BLK_REP     3u

#ifndef PTB_BLOCK_SIZE
#define PTB_BLOCK_SIZE  131072u      /* 128 KiB blocks */
#endif
#ifndef PTB_MAX_WINDOW
#define PTB_MAX_WINDOW  (512u << 10) /* 512 KiB cross-block sliding window */
#endif
#ifndef PTB_HASH_LOG
#define PTB_HASH_LOG    14u          /* 16K * 4B = 64 KiB -> L1D-resident! */
#endif
#define PTB_HASH_SIZE   (1u << PTB_HASH_LOG)

/* ============================================================================
 * Little-Endian & Forced-Inline NEON Copy Helpers
 * ============================================================================ */

static inline __attribute__((always_inline)) uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline __attribute__((always_inline)) uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline __attribute__((always_inline)) uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline __attribute__((always_inline)) void wr16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline __attribute__((always_inline)) void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline __attribute__((always_inline)) void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static inline __attribute__((always_inline)) void copy16(uint8_t *dst, const uint8_t *src) {
#if defined(__aarch64__)
    vst1q_u8(dst, vld1q_u8(src));
#else
    memcpy(dst, src, 16);
#endif
}

#if !defined(__aarch64__)
static inline __attribute__((always_inline)) void copy18(uint8_t *dst, const uint8_t *src) {
    memcpy(dst, src, 18);
}

static inline __attribute__((always_inline)) void wildcopy64(uint8_t *dst, const uint8_t *src, uint8_t *dst_end) {
    do { memcpy(dst, src, 16); src += 16; dst += 16; } while (dst < dst_end);
}
#endif

static inline __attribute__((always_inline)) void wildcopy16(uint8_t *dst, const uint8_t *src, uint8_t *dst_end) {
    do {
        copy16(dst, src);
        src += 16;
        dst += 16;
    } while (dst < dst_end);
}

/* ============================================================================
 * 4-Way Parallel Hardware CRC32C (ARMv8 __crc32cd + GF(2) Combine)
 * ============================================================================ */

static uint32_t ptb_crc32c_serial(uint32_t crc, const uint8_t *data, size_t len) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (i + 8 <= len) { crc = __crc32cd(crc, rd64(data + i)); i += 8; }
    while (i < len) { crc = __crc32cb(crc, data[i]); i++; }
#else
    for (; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0x82F63B78u & (0u - (crc & 1u)));
    }
#endif
    return crc;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
static uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0;
    int idx = 0;
    while (vec) { if (vec & 1u) sum ^= mat[idx]; vec >>= 1; idx++; }
    return sum;
}
static void gf2_mat_sq(uint32_t dst[32], const uint32_t src[32]) {
    for (int n = 0; n < 32; n++) dst[n] = gf2_mat_vec(src, src[n]);
}
static uint32_t g_crc_mat4096[32];
static bool     g_crc_mat_ready = false;
static void init_crc_mat4096(void) {
    if (__builtin_expect(g_crc_mat_ready, 1)) return;
    uint32_t odd[32], even[32];
    odd[0] = 0x82F63B78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; n++) { odd[n] = row; row <<= 1; }
    gf2_mat_sq(even, odd); gf2_mat_sq(odd, even); gf2_mat_sq(even, odd);
    for (int k = 0; k < 6; k++) { gf2_mat_sq(odd, even); gf2_mat_sq(even, odd); }
    memcpy(g_crc_mat4096, even, sizeof(g_crc_mat4096));
    g_crc_mat_ready = true;
}
#endif

static uint32_t ptb_crc32c_update(uint32_t crc, const uint8_t *data, size_t len) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    if (len >= 16384u) {
        init_crc_mat4096();
        while (len >= 16384u) {
            uint32_t c0 = crc, c1 = 0, c2 = 0, c3 = 0;
            const uint8_t *p0 = data, *p1 = data + 4096, *p2 = data + 8192, *p3 = data + 12288;
            for (size_t i = 0; i < 4096; i += 16) {
                c0 = __crc32cd(c0, rd64(p0 + i));     c1 = __crc32cd(c1, rd64(p1 + i));
                c2 = __crc32cd(c2, rd64(p2 + i));     c3 = __crc32cd(c3, rd64(p3 + i));
                c0 = __crc32cd(c0, rd64(p0 + i + 8)); c1 = __crc32cd(c1, rd64(p1 + i + 8));
                c2 = __crc32cd(c2, rd64(p2 + i + 8)); c3 = __crc32cd(c3, rd64(p3 + i + 8));
            }
            crc = gf2_mat_vec(g_crc_mat4096, c0) ^ c1;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ c2;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ c3;
            data += 16384; len -= 16384;
        }
    }
#endif
    return ptb_crc32c_serial(crc, data, len);
}

static uint32_t ptb_frame_crc32c(const uint8_t *hdr16, const uint8_t *payload, size_t payload_len) {
    uint32_t crc = 0xFFFFFFFFu;
    crc = ptb_crc32c_serial(crc, hdr16, 16);
    crc = ptb_crc32c_update(crc, payload, payload_len);
    return ~crc;
}

/* ============================================================================
 * NEON Small-Offset Periodic Repeat Tables (dist in 1..15)
 * ============================================================================ */

#if defined(__aarch64__)
__attribute__((aligned(64)))
static const uint8_t kRepeatTbl[16][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
    {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0},
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0},
    {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10, 0, 1, 2, 3, 4},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12, 0, 1, 2},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 0},
};
static const uint8_t kRepeatStep[16] = {
    16, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15
};
#endif

#if !defined(__aarch64__)
static inline __attribute__((always_inline)) void match_copy_small_inline(
    uint8_t *op, const uint8_t *match, uint32_t dist, uint32_t ml
) {
    (void)dist;
    for (uint32_t i = 0; i < ml; i++) op[i] = match[i];
}
#endif

/* ============================================================================
 * Framing Helpers
 * ============================================================================ */

size_t paca_max_compressed_size(size_t src_len) {
    size_t nblocks = (src_len + PTB_BLOCK_SIZE - 1u) / PTB_BLOCK_SIZE;
    if (nblocks == 0) nblocks = 1;
    return PTB_HDR_CRC + src_len + nblocks * 32u + 64u;
}

size_t paca_decompressed_size(const uint8_t *src, size_t src_len) {
    if (!src || src_len < PTB_HDR_BASE) return PACA_ERROR;
    if (rd32(src) != PTB_MAGIC) return PACA_ERROR;
    if (src[4] != PTB_VERSION) return PACA_ERROR;
    uint8_t flags = src[5];
    if (flags & ~PACA_TURBO_FLAG_CRC32C) return PACA_ERROR;
    if (rd16(src + 6) != 0) return PACA_ERROR;
    size_t hdr_sz = (flags & PACA_TURBO_FLAG_CRC32C) ? PTB_HDR_CRC : PTB_HDR_BASE;
    if (src_len < hdr_sz) return PACA_ERROR;
    uint64_t orig_len = rd64(src + 8);
    if (orig_len > (uint64_t)1024 * 1024 * 1024 * 4ULL) return PACA_ERROR;
    if (orig_len == 0 && src_len != hdr_sz) return PACA_ERROR;
    return (size_t)orig_len;
}

/* ============================================================================
 * Encoder: Ultra-Fast Adaptive-Rep0 5-Byte Tagged L1D Hash Compressor
 * ============================================================================ */

static inline bool is_constant_block(const uint8_t *buf, size_t len) {
    if (len == 0) return false;
    uint8_t c = buf[0];
    uint64_t pat = (uint64_t)c * 0x0101010101010101ULL;
    size_t i = 0;
    while (i + 8 <= len) { if (rd64(buf + i) != pat) return false; i += 8; }
    while (i < len) { if (buf[i] != c) return false; i++; }
    return true;
}

static inline __attribute__((always_inline)) size_t count_match(
    const uint8_t *p1, const uint8_t *p2, const uint8_t *p1_limit
) {
    const uint8_t *start = p1;
    while (p1 + 8 <= p1_limit) {
        uint64_t diff = rd64(p1) ^ rd64(p2);
        if (diff) return (size_t)(p1 - start) + (size_t)(__builtin_ctzll(diff) >> 3);
        p1 += 8; p2 += 8;
    }
    while (p1 < p1_limit && *p1 == *p2) { p1++; p2++; }
    return (size_t)(p1 - start);
}

static inline void emit_ext(uint8_t **ptr, uint32_t val, uint32_t thresh) {
    uint32_t rem = val - thresh;
    if (__builtin_expect(rem < 255u, 1)) {
        *(*ptr)++ = (uint8_t)rem;
    } else {
        *(*ptr)++ = 255u;
        wr32(*ptr, val);
        *ptr += 4;
    }
}

typedef struct {
    uint32_t htab[PTB_HASH_SIZE]; /* [rel_pos:22 | tag:10] */
    uint8_t  tok[PTB_BLOCK_SIZE / 3 + 64];
    uint8_t  off_rep[PTB_BLOCK_SIZE + 128];
    uint8_t  off_all[PTB_BLOCK_SIZE + 128];
    uint8_t  ext[PTB_BLOCK_SIZE + 128];
    uint8_t  rep[(PTB_BLOCK_SIZE / 24) + 64];
} ptb_enc_ctx_t;

static _Thread_local ptb_enc_ctx_t *g_tls_ctx = NULL;
static ptb_enc_ctx_t *get_enc_ctx(void) {
    if (!g_tls_ctx) g_tls_ctx = (ptb_enc_ctx_t *)malloc(sizeof(ptb_enc_ctx_t));
    return g_tls_ctx;
}

static size_t compress_block_dual44(
    ptb_enc_ctx_t *ctx,
    const uint8_t *base,
    size_t dict_base,
    size_t blk_start,
    size_t blk_len,
    uint32_t *io_rep0,
    int level,
    uint8_t *dst,
    size_t dst_cap
) {
    const size_t hdr_sz = 21u;
    if (dst_cap < 5u + blk_len) return 0;

    const uint8_t *dict_ptr = base + dict_base;
    const uint8_t *ip = base + blk_start;
    const uint8_t *blk_end = ip + blk_len;
    const uint8_t *mflimit = (blk_len >= 12) ? (blk_end - 12) : ip;
    const uint8_t *match_limit = (blk_len >= 5) ? (blk_end - 5) : ip;
    const uint8_t *anchor = ip;

    uint8_t *lit_start = dst + hdr_sz;
    uint8_t *lit_p = lit_start;
    uint8_t *lit_limit = (dst_cap > hdr_sz + 32u) ? (dst + dst_cap - 32u) : lit_start;

    uint8_t *tok_p = ctx->tok;
    uint8_t *off_rep_p = ctx->off_rep;
    uint8_t *off_all_p = ctx->off_all;
    uint8_t *ext_p = ctx->ext;
    uint8_t *rep_buf = ctx->rep;

    uint32_t *htab = ctx->htab;
    uint32_t rep0 = *io_rep0;
    size_t seq_idx = 0;
    size_t rep_hits = 0;
    uint32_t rep_byte = 0;
    bool rep_enabled = true;

    /* Pin (prime5 << 24) in register so Clang doesn't rematerialize OR shift per byte! */
    uint64_t prime5_sh24 = 889523592379ULL << 24;
#if defined(__aarch64__)
    __asm__("" : "+r"(prime5_sh24));
#endif

    if (blk_start == 0 && blk_len > 0) ip++;

    const uint32_t accel_shift = (level <= 1) ? 6u : 7u;

    while (ip < mflimit) {
        const uint8_t *ref = NULL;
        uint32_t dist = 0;
        size_t ml = 0;

        /* 0. First probe at ip (anchor): check hash5(ip); if miss & rep_enabled, check rep0 at ip+1 */
        {
            uint32_t rel = (uint32_t)(ip - dict_ptr);
            uint64_t v64 = rd64(ip);
            uint64_t mix = v64 * prime5_sh24;
            uint32_t h   = (uint32_t)(mix >> (64u - PTB_HASH_LOG));
            uint32_t tag = (uint32_t)((mix >> (64u - PTB_HASH_LOG - 10u)) & 0x3FFu);
            uint32_t entry = htab[h];
            htab[h] = (rel << 10) | tag;

            if ((entry & 0x3FFu) == tag) {
                uint32_t cand_rel = entry >> 10;
                if (cand_rel < rel) {
                    uint32_t d = rel - cand_rel;
                    if (d <= PTB_MAX_WINDOW) {
                        const uint8_t *r = dict_ptr + cand_rel;
                        if (rd32(r) == (uint32_t)v64 &&
                            (d <= 65535u || (ip + 8 <= match_limit && rd64(r) == v64))) {
                            ref = r;
                            dist = d;
                            goto found_match;
                        }
                    }
                }
            }

            if (rep_enabled && rep0 > 1u && rep0 <= 65535u &&
                rep0 <= (size_t)(ip - base) && ip + 1 < mflimit) {
                const uint8_t *p1 = ip + 1;
                const uint8_t *r1 = p1 - rep0;
                if (rd32(p1) == rd32(r1) && p1[4] == r1[4]) {
                    ip = p1;
                    ml = 5u + count_match(ip + 5, r1 + 5, match_limit);
                    dist = rep0;
                    goto emit_match;
                }
            }
            ip++;
        }

        /* 1. Pure tight L1D miss search loop — ZERO rep0 checks, ZERO constant remat! */
        {
            uint32_t step = 1u;
            uint32_t search_step = (1u << accel_shift) + 1u;
            const uint8_t *next_ip = ip;

            for (;;) {
                ip = next_ip;
                if (ip >= mflimit) goto finish_block;

                uint32_t rel = (uint32_t)(ip - dict_ptr);
                uint64_t v64 = rd64(ip);
                uint64_t mix = v64 * prime5_sh24;
                uint32_t h   = (uint32_t)(mix >> (64u - PTB_HASH_LOG));
                uint32_t tag = (uint32_t)((mix >> (64u - PTB_HASH_LOG - 10u)) & 0x3FFu);
                uint32_t entry = htab[h];
                htab[h] = (rel << 10) | tag;

                if (__builtin_expect((entry & 0x3FFu) == tag, 0)) {
                    uint32_t cand_rel = entry >> 10;
                    if (cand_rel < rel) {
                        uint32_t d = rel - cand_rel;
                        if (d <= PTB_MAX_WINDOW) {
                            const uint8_t *r = dict_ptr + cand_rel;
                            if (rd32(r) == (uint32_t)v64 &&
                                (d <= 65535u || (ip + 8 <= match_limit && rd64(r) == v64))) {
                                ref = r;
                                dist = d;
                                break;
                            }
                        }
                    }
                }

                next_ip = ip + step;
                step = search_step++ >> accel_shift;
            }
        }

    found_match:
        while (ip > anchor && ref > base && ip[-1] == ref[-1]) {
            ip--;
            ref--;
        }

        ml = 4u + count_match(ip + 4, ref + 4, match_limit);

        /* Only probe rep0 tie-break when rep_enabled! */
        if (rep_enabled && dist != rep0 && rep0 <= 65535u && rep0 <= (size_t)(ip - base)) {
            const uint8_t *r0 = ip - rep0;
            if (rd32(r0) == rd32(ip)) {
                size_t ml0 = 4u + count_match(ip + 4, r0 + 4, match_limit);
                if (ml0 + 2u >= ml) {
                    dist = rep0;
                    ml = ml0;
                }
            }
        }

    emit_match:
        {
            uint32_t ll = (uint32_t)(ip - anchor);
            if (__builtin_expect(lit_p + ll > lit_limit, 0)) goto raw_fallback;
            /* Unconditional 16B NEON literal copy (eliminates unpredictable ll>0 branch!) */
            copy16(lit_p, anchor);
            if (__builtin_expect(ll > 16u, 0)) {
                wildcopy16(lit_p + 16, anchor + 16, lit_p + ll);
            }
            lit_p += ll;

            uint32_t ll_code = (ll < 15u) ? ll : 15u;
            uint32_t ml_adj = (uint32_t)(ml - 4u);
            uint32_t ml_code = (ml_adj < 15u) ? ml_adj : 15u;

            *tok_p++ = (uint8_t)((ll_code << 4) | ml_code);

            uint16_t d16 = (dist <= 65535u) ? (uint16_t)dist : 0u;
            wr16(off_all_p, d16);
            off_all_p += 2;

            if (rep_enabled) {
                if (dist == rep0 && dist <= 65535u) {
                    rep_byte |= (1u << (seq_idx & 7u));
                    rep_hits++;
                } else {
                    wr16(off_rep_p, d16);
                    off_rep_p += 2;
                }
                if ((seq_idx & 7u) == 7u) {
                    rep_buf[seq_idx >> 3] = (uint8_t)rep_byte;
                    rep_byte = 0;
                }
                if (__builtin_expect(seq_idx == 63u && rep_hits < 4u, 0)) {
                    rep_enabled = false;
                }
            }
            seq_idx++;

            /* Single combined cold check for ll>=15 || ml_adj>=15 || dist>65535! */
            if (__builtin_expect((ll >= 15u) | (ml_adj >= 15u) | (dist > 65535u), 0)) {
                if (ll >= 15u) emit_ext(&ext_p, ll, 15u);
                if (ml_adj >= 15u) emit_ext(&ext_p, ml_adj, 15u);
                if (dist > 65535u) {
                    ext_p[0] = (uint8_t)(dist & 0xFFu);
                    ext_p[1] = (uint8_t)((dist >> 8) & 0xFFu);
                    ext_p[2] = (uint8_t)((dist >> 16) & 0xFFu);
                    ext_p += 3;
                }
            }

            rep0 = dist;
            ip += ml;
            anchor = ip;

            if (ip < mflimit) {
                uint32_t rel_ins = (uint32_t)(ip - 2 - dict_ptr);
                uint64_t m_ins = rd64(ip - 2) * prime5_sh24;
                uint32_t h_ins = (uint32_t)(m_ins >> (64u - PTB_HASH_LOG));
                uint32_t t_ins = (uint32_t)((m_ins >> (64u - PTB_HASH_LOG - 10u)) & 0x3FFu);
                htab[h_ins] = (rel_ins << 10) | t_ins;
            }
        }
    }

finish_block:
    {
        size_t trail = (size_t)(blk_end - anchor);
        if (lit_p + trail > lit_limit) goto raw_fallback;
        if (trail > 0) {
            memcpy(lit_p, anchor, trail);
            lit_p += trail;
        }
    }

    if (rep_enabled && (seq_idx & 7u)) {
        rep_buf[seq_idx >> 3] = (uint8_t)rep_byte;
    }

    *io_rep0 = rep0;

    size_t num_seqs    = seq_idx;
    size_t ext_len     = (size_t)(ext_p - ctx->ext);
    size_t lit_len     = (size_t)(lit_p - lit_start);
    size_t rep_len     = (num_seqs + 7u) >> 3;
    size_t off_rep_len = (size_t)(off_rep_p - ctx->off_rep);
    size_t off_all_len = (size_t)(off_all_p - ctx->off_all);

    bool use_rep = rep_enabled && (off_rep_len + rep_len + 256u < off_all_len);

    size_t chosen_off_len = use_rep ? off_rep_len : off_all_len;
    size_t chosen_rep_len = use_rep ? rep_len : 0u;
    size_t total_sz = hdr_sz + lit_len + chosen_off_len + ext_len + chosen_rep_len + num_seqs;

    if (total_sz + 16u >= blk_len + 5u || total_sz > dst_cap) {
    raw_fallback:
        if (5u + blk_len > dst_cap) return 0;
        dst[0] = PTB_BLK_RAW;
        wr32(dst + 1, (uint32_t)blk_len);
        memcpy(dst + 5, base + blk_start, blk_len);
        return 5u + blk_len;
    }

    dst[0] = use_rep ? PTB_BLK_REP : PTB_BLK_NOREP;
    wr32(dst + 1,  (uint32_t)blk_len);
    wr32(dst + 5,  (uint32_t)num_seqs);
    wr32(dst + 9,  (uint32_t)lit_len);
    wr32(dst + 13, (uint32_t)chosen_off_len);
    wr32(dst + 17, (uint32_t)ext_len);

    uint8_t *out = dst + hdr_sz + lit_len;
    if (use_rep) {
        if (off_rep_len) { memcpy(out, ctx->off_rep, off_rep_len); out += off_rep_len; }
        if (ext_len)     { memcpy(out, ctx->ext, ext_len);         out += ext_len; }
        if (rep_len)     { memcpy(out, ctx->rep, rep_len);         out += rep_len; }
    } else {
        if (off_all_len) { memcpy(out, ctx->off_all, off_all_len); out += off_all_len; }
        if (ext_len)     { memcpy(out, ctx->ext, ext_len);         out += ext_len; }
    }
    if (num_seqs) { memcpy(out, ctx->tok, num_seqs); out += num_seqs; }
    return total_sz;
}

size_t paca_compress_ex(const uint8_t *src, size_t src_len,
                        uint8_t *dst, size_t dst_cap, int level, uint32_t flags) {
    if (!dst) return 0;
    if (src_len > 0 && !src) return 0;

    uint32_t use_crc = (flags & PACA_TURBO_FLAG_CRC32C) ? PACA_TURBO_FLAG_CRC32C : 0u;
    size_t hdr_sz = use_crc ? PTB_HDR_CRC : PTB_HDR_BASE;
    if (dst_cap < hdr_sz) return 0;

    wr32(dst + 0, PTB_MAGIC);
    dst[4] = PTB_VERSION;
    dst[5] = (uint8_t)use_crc;
    wr16(dst + 6, 0);
    wr64(dst + 8, (uint64_t)src_len);

    if (src_len == 0) {
        if (use_crc) wr32(dst + 16, ptb_frame_crc32c(dst, dst + hdr_sz, 0));
        return hdr_sz;
    }

    ptb_enc_ctx_t *ctx = get_enc_ctx();
    if (!ctx) return 0;
    memset(ctx->htab, 0xFF, sizeof(ctx->htab));

    size_t out_pos = hdr_sz;
    size_t in_pos = 0;
    size_t dict_base = 0;
    uint32_t rep0 = 1u;

    while (in_pos < src_len) {
        size_t blk_len = src_len - in_pos;
        if (blk_len > PTB_BLOCK_SIZE) blk_len = PTB_BLOCK_SIZE;

        if (in_pos + blk_len - dict_base >= ((1u << 22) - 4096u)) {
            dict_base = in_pos;
            memset(ctx->htab, 0xFF, sizeof(ctx->htab));
        }

        if (blk_len >= 16u && is_constant_block(src + in_pos, blk_len)) {
            if (out_pos + 6u > dst_cap) return 0;
            dst[out_pos] = PTB_BLK_RLE;
            wr32(dst + out_pos + 1, (uint32_t)blk_len);
            dst[out_pos + 5] = src[in_pos];
            out_pos += 6u;
            in_pos += blk_len;
            continue;
        }

        size_t written = compress_block_dual44(
            ctx, src, dict_base, in_pos, blk_len, &rep0, level,
            dst + out_pos, dst_cap - out_pos
        );
        if (written == 0) return 0;
        out_pos += written;
        in_pos += blk_len;
    }

    if (use_crc) {
        wr32(dst + 16, ptb_frame_crc32c(dst, dst + hdr_sz, out_pos - hdr_sz));
    }
    return out_pos;
}

size_t paca_compress(const uint8_t *src, size_t src_len,
                     uint8_t *dst, size_t dst_cap, int level) {
    uint32_t flags = 0u;
    if (level >= 11) { flags = PACA_TURBO_FLAG_CRC32C; level -= 10; }
    return paca_compress_ex(src, src_len, dst, dst_cap, level, flags);
}

/* ============================================================================
 * ARM64 Hand-Scheduled NEON Decoder Kernels (turbo_dec_arm64.S)
 * ============================================================================ */

#if defined(__aarch64__)
typedef struct {
    const uint8_t *lit_p;       /* +0  */
    const uint8_t *lit_end;     /* +8  */
    const uint8_t *off_p;       /* +16 */
    const uint8_t *off_end;     /* +24 */
    const uint8_t *ext_p;       /* +32 */
    const uint8_t *ext_end;     /* +40 */
    const uint8_t *rep_p;       /* +48 */
    const uint8_t *tok_p;       /* +56 */
    const uint8_t *tok_end;     /* +64 */
    uint8_t       *dst_base;    /* +72 */
    uint8_t       *op;          /* +80 */
    uint8_t       *blk_end;     /* +88 */
    const uint8_t *repeat_tbl;  /* +96 */
    const uint8_t *repeat_step; /* +104 */
    uint32_t       rep0;        /* +112 */
} ptb_dec_state_t;

extern int ptb_decode_norep_arm64(ptb_dec_state_t *st);
extern int ptb_decode_rep_arm64(ptb_dec_state_t *st);
#endif

/* ============================================================================
 * Decoder 1: PTB_BLK_NOREP — Hand-Scheduled ARM64 NEON + Safe Tail
 * ============================================================================ */

static __attribute__((noinline)) size_t decode_block_norep(
    const uint8_t *lit_p, const uint8_t *lit_end,
    const uint8_t *off_p, const uint8_t *off_end,
    const uint8_t *ext_p, const uint8_t *ext_end,
    const uint8_t *tok_p, const uint8_t *tok_end,
    uint8_t *dst_base,
    uint8_t *op,
    uint8_t *blk_end,
    uint32_t *io_rep0
) {
    uint32_t rep0 = *io_rep0;

#if defined(__aarch64__)
    ptb_dec_state_t st = {
        lit_p, lit_end, off_p, off_end, ext_p, ext_end, NULL,
        tok_p, tok_end, dst_base, op, blk_end,
        &kRepeatTbl[0][0], kRepeatStep, rep0
    };
    if (__builtin_expect(ptb_decode_norep_arm64(&st) != 0, 0)) return PACA_ERROR;
    lit_p = st.lit_p; off_p = st.off_p; ext_p = st.ext_p;
    tok_p = st.tok_p; op = st.op; rep0 = st.rep0;
#else
    const uint8_t *tok_fast_end = (tok_end > tok_p + 32) ? (tok_end - 32) : tok_p;
    uint8_t *op_fast_end = (blk_end > op + 64) ? (blk_end - 64) : op;

    while (tok_p < tok_fast_end && op < op_fast_end && lit_p <= lit_end) {
        uint32_t tok = *tok_p++;
        uint32_t dist = rd16(off_p);
        off_p += 2;
        uint32_t ll = tok >> 4;
        uint32_t ml = tok & 15u;

        if (__builtin_expect(ll < 15u, 1)) {
            copy16(op, lit_p);
            lit_p += ll;
            op += ll;
        } else {
            if (__builtin_expect(ext_p >= ext_end, 0)) return PACA_ERROR;
            uint32_t e = *ext_p++;
            if (__builtin_expect(e < 255u, 1)) ll = 15u + e;
            else { if (ext_p + 4 > ext_end) return PACA_ERROR; ll = rd32(ext_p); ext_p += 4; }
            if (__builtin_expect(lit_p + ll > lit_end || (size_t)ll > (size_t)(blk_end - op), 0)) {
                return PACA_ERROR;
            }
            if (__builtin_expect(op + ll + 64 <= blk_end && lit_p + ll + 64 <= tok_end, 1)) {
                wildcopy64(op, lit_p, op + ll);
            } else {
                memcpy(op, lit_p, ll);
            }
            lit_p += ll;
            op += ll;
            if (__builtin_expect(op >= op_fast_end, 0)) {
                if (ml == 15u) {
                    if (ext_p >= ext_end) return PACA_ERROR;
                    uint32_t em = *ext_p++;
                    if (em < 255u) ml = 15u + em;
                    else { if (ext_p + 4 > ext_end) return PACA_ERROR; ml = rd32(ext_p); ext_p += 4; }
                }
                if (dist == 0u) {
                    if (ext_p + 3 > ext_end) return PACA_ERROR;
                    dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
                    ext_p += 3;
                }
                rep0 = dist;
                ml += 4u;
                if ((size_t)(blk_end - op) < ml || (size_t)(dist - 1u) >= (size_t)(op - dst_base)) {
                    return PACA_ERROR;
                }
                const uint8_t *m = op - dist;
                for (uint32_t i = 0; i < ml; i++) op[i] = m[i];
                op += ml;
                break;
            }
        }

        if (__builtin_expect(ml < 15u, 1)) {
            if (__builtin_expect((size_t)(dist - 1u) >= (size_t)(op - dst_base), 0)) {
                if (dist != 0u || ext_p + 3 > ext_end) return PACA_ERROR;
                dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
                ext_p += 3;
                if ((size_t)(dist - 1u) >= (size_t)(op - dst_base)) return PACA_ERROR;
            }
            rep0 = dist;
            const uint8_t *match = op - dist;
            ml += 4u;
            if (__builtin_expect(dist >= 18u, 1)) copy18(op, match);
            else match_copy_small_inline(op, match, dist, ml);
            op += ml;
        } else {
            if (__builtin_expect(ext_p >= ext_end, 0)) return PACA_ERROR;
            uint32_t e = *ext_p++;
            if (__builtin_expect(e < 255u, 1)) ml = 15u + e;
            else { if (ext_p + 4 > ext_end) return PACA_ERROR; ml = rd32(ext_p); ext_p += 4; }
            if (__builtin_expect(dist == 0u, 0)) {
                if (ext_p + 3 > ext_end) return PACA_ERROR;
                dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
                ext_p += 3;
            }
            rep0 = dist;
            ml += 4u;
            if (__builtin_expect((size_t)(dist - 1u) >= (size_t)(op - dst_base) ||
                                 (size_t)ml > (size_t)(blk_end - op), 0)) {
                return PACA_ERROR;
            }
            const uint8_t *match = op - dist;
            if (__builtin_expect(op + ml + 64 <= blk_end, 1)) {
                if (__builtin_expect(dist >= 64u, 1)) wildcopy64(op, match, op + ml);
                else if (dist >= 16u) wildcopy16(op, match, op + ml);
                else match_copy_small_inline(op, match, dist, ml);
            } else {
                for (uint32_t i = 0; i < ml; i++) op[i] = match[i];
            }
            op += ml;
        }
    }
#endif

    if (lit_p > lit_end || off_p > off_end || ext_p > ext_end) return PACA_ERROR;

    /* Safe tail loop */
    while (tok_p < tok_end) {
        uint32_t tok = *tok_p++;
        uint32_t ll = tok >> 4;
        uint32_t ml = tok & 15u;
        if (off_p + 2 > off_end) return PACA_ERROR;
        uint32_t dist = rd16(off_p);
        off_p += 2;

        if (ll == 15u) {
            if (ext_p >= ext_end) return PACA_ERROR;
            uint32_t e = *ext_p++;
            if (e < 255u) ll = 15u + e;
            else { if (ext_p + 4 > ext_end) return PACA_ERROR; ll = rd32(ext_p); ext_p += 4; }
        }
        if (ml == 15u) {
            if (ext_p >= ext_end) return PACA_ERROR;
            uint32_t e = *ext_p++;
            if (e < 255u) ml = 15u + e;
            else { if (ext_p + 4 > ext_end) return PACA_ERROR; ml = rd32(ext_p); ext_p += 4; }
        }
        if (dist == 0u) {
            if (ext_p + 3 > ext_end) return PACA_ERROR;
            dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
            ext_p += 3;
        }
        rep0 = dist;
        ml += 4u;

        if ((size_t)(lit_end - lit_p) < ll || (size_t)(blk_end - op) < ll) return PACA_ERROR;
        if (ll) { memcpy(op, lit_p, ll); lit_p += ll; op += ll; }

        if ((size_t)(blk_end - op) < ml) return PACA_ERROR;
        if ((size_t)(dist - 1u) >= (size_t)(op - dst_base)) return PACA_ERROR;
        const uint8_t *match = op - dist;
        for (uint32_t i = 0; i < ml; i++) op[i] = match[i];
        op += ml;
    }

    size_t trail = (size_t)(lit_end - lit_p);
    if (trail != (size_t)(blk_end - op) || off_p != off_end || ext_p != ext_end) return PACA_ERROR;
    if (trail > 0) { memcpy(op, lit_p, trail); op += trail; }

    *io_rep0 = rep0;
    return (size_t)(op - dst_base);
}

/* ============================================================================
 * Decoder 2: PTB_BLK_REP — 64-Bit Rep-Mask + Independent Split Fast-Path NEON
 * ============================================================================ */

static __attribute__((noinline)) size_t decode_block_rep(
    const uint8_t *lit_p, const uint8_t *lit_end,
    const uint8_t *off_p, const uint8_t *off_end,
    const uint8_t *ext_p, const uint8_t *ext_end,
    const uint8_t *rep_base,
    const uint8_t *tok_base, const uint8_t *tok_end,
    uint8_t *dst_base,
    uint8_t *op,
    uint8_t *blk_end,
    uint32_t *io_rep0
) {
    uint32_t rep0 = *io_rep0;
    const uint8_t *tok_p = tok_base;

#if defined(__aarch64__)
    ptb_dec_state_t st = {
        lit_p, lit_end, off_p, off_end, ext_p, ext_end, rep_base,
        tok_base, tok_end, dst_base, op, blk_end,
        &kRepeatTbl[0][0], kRepeatStep, rep0
    };
    if (__builtin_expect(ptb_decode_rep_arm64(&st) != 0, 0)) return PACA_ERROR;
    lit_p = st.lit_p; off_p = st.off_p; ext_p = st.ext_p;
    tok_p = st.tok_p; op = st.op; rep0 = st.rep0;
#else
    const uint8_t *rep_p = rep_base;
    const uint8_t *tok_fast_end = (tok_end > tok_base + 48) ? (tok_end - 48) : tok_base;
    uint8_t *op_fast_end = (blk_end > op + 96) ? (blk_end - 96) : op;

    while (tok_p + 64 <= tok_fast_end && op < op_fast_end && lit_p <= lit_end && off_p <= off_end) {
        uint64_t rmask = rd64(rep_p);
        rep_p += 8;
        const uint8_t *chunk_end = tok_p + 64;

        do {
            uint32_t tok = *tok_p++;
            uint32_t ll = tok >> 4;
            uint32_t ml = tok & 15u;

            uint32_t d16 = rd16(off_p);
            uint32_t is_rep = (uint32_t)(rmask & 1u);
            rmask >>= 1;
            off_p += is_rep ? 0u : 2u;
            uint32_t dist = is_rep ? rep0 : d16;
            rep0 = dist;

            if (__builtin_expect(ll < 15u, 1)) {
                copy16(op, lit_p);
                lit_p += ll;
                op += ll;
            } else {
                if (__builtin_expect(ext_p >= ext_end, 0)) return PACA_ERROR;
                uint32_t e = *ext_p++;
                if (__builtin_expect(e < 255u, 1)) ll = 15u + e;
                else { if (ext_p + 4 > ext_end) return PACA_ERROR; ll = rd32(ext_p); ext_p += 4; }
                if (__builtin_expect(lit_p + ll > lit_end || (size_t)ll > (size_t)(blk_end - op), 0)) {
                    return PACA_ERROR;
                }
                if (__builtin_expect(op + ll + 64 <= blk_end && lit_p + ll + 64 <= tok_end, 1)) {
                    wildcopy64(op, lit_p, op + ll);
                } else {
                    memcpy(op, lit_p, ll);
                }
                lit_p += ll;
                op += ll;
                if (__builtin_expect(op >= op_fast_end, 0)) {
                    if (ml == 15u) {
                        if (ext_p >= ext_end) return PACA_ERROR;
                        uint32_t em = *ext_p++;
                        if (em < 255u) ml = 15u + em;
                        else { if (ext_p + 4 > ext_end) return PACA_ERROR; ml = rd32(ext_p); ext_p += 4; }
                    }
                    if (dist == 0u) {
                        if (ext_p + 3 > ext_end) return PACA_ERROR;
                        dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
                        ext_p += 3;
                        rep0 = dist;
                    }
                    ml += 4u;
                    if ((size_t)(blk_end - op) < ml || (size_t)(dist - 1u) >= (size_t)(op - dst_base)) {
                        return PACA_ERROR;
                    }
                    const uint8_t *m = op - dist;
                    for (uint32_t i = 0; i < ml; i++) op[i] = m[i];
                    op += ml;
                    goto exit_fast_rep;
                }
            }

            if (__builtin_expect(ml < 15u, 1)) {
                if (__builtin_expect((size_t)(dist - 1u) >= (size_t)(op - dst_base), 0)) {
                    if (dist != 0u || ext_p + 3 > ext_end) return PACA_ERROR;
                    dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
                    ext_p += 3;
                    if ((size_t)(dist - 1u) >= (size_t)(op - dst_base)) return PACA_ERROR;
                    rep0 = dist;
                }
                const uint8_t *match = op - dist;
                ml += 4u;
                if (__builtin_expect(dist >= 18u, 1)) copy18(op, match);
                else match_copy_small_inline(op, match, dist, ml);
                op += ml;
            } else {
                if (__builtin_expect(ext_p >= ext_end, 0)) return PACA_ERROR;
                uint32_t e = *ext_p++;
                if (__builtin_expect(e < 255u, 1)) ml = 15u + e;
                else { if (ext_p + 4 > ext_end) return PACA_ERROR; ml = rd32(ext_p); ext_p += 4; }
                if (__builtin_expect(dist == 0u, 0)) {
                    if (ext_p + 3 > ext_end) return PACA_ERROR;
                    dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
                    ext_p += 3;
                    rep0 = dist;
                }
                ml += 4u;
                if (__builtin_expect((size_t)(dist - 1u) >= (size_t)(op - dst_base) ||
                                     (size_t)ml > (size_t)(blk_end - op), 0)) {
                    return PACA_ERROR;
                }
                const uint8_t *match = op - dist;
                if (__builtin_expect(op + ml + 64 <= blk_end, 1)) {
                    if (__builtin_expect(dist >= 64u, 1)) wildcopy64(op, match, op + ml);
                    else if (dist >= 16u) wildcopy16(op, match, op + ml);
                    else match_copy_small_inline(op, match, dist, ml);
                } else {
                    for (uint32_t i = 0; i < ml; i++) op[i] = match[i];
                }
                op += ml;
            }
        } while (tok_p < chunk_end && op < op_fast_end && lit_p <= lit_end && off_p <= off_end);
    }

exit_fast_rep:
#endif
    if (lit_p > lit_end || off_p > off_end || ext_p > ext_end) return PACA_ERROR;

    /* Safe tail loop */
    while (tok_p < tok_end) {
        size_t seq_idx = (size_t)(tok_p - tok_base);
        uint32_t tok = *tok_p++;
        uint32_t ll = tok >> 4;
        uint32_t ml = tok & 15u;

        uint32_t is_rep = (rep_base[seq_idx >> 3] >> (seq_idx & 7u)) & 1u;
        uint32_t dist;
        if (is_rep) {
            dist = rep0;
        } else {
            if (off_p + 2 > off_end) return PACA_ERROR;
            dist = rd16(off_p);
            off_p += 2;
        }

        if (ll == 15u) {
            if (ext_p >= ext_end) return PACA_ERROR;
            uint32_t e = *ext_p++;
            if (e < 255u) ll = 15u + e;
            else { if (ext_p + 4 > ext_end) return PACA_ERROR; ll = rd32(ext_p); ext_p += 4; }
        }
        if (ml == 15u) {
            if (ext_p >= ext_end) return PACA_ERROR;
            uint32_t e = *ext_p++;
            if (e < 255u) ml = 15u + e;
            else { if (ext_p + 4 > ext_end) return PACA_ERROR; ml = rd32(ext_p); ext_p += 4; }
        }
        if (dist == 0u) {
            if (ext_p + 3 > ext_end) return PACA_ERROR;
            dist = (uint32_t)ext_p[0] | ((uint32_t)ext_p[1] << 8) | ((uint32_t)ext_p[2] << 16);
            ext_p += 3;
        }
        rep0 = dist;
        ml += 4u;

        if ((size_t)(lit_end - lit_p) < ll || (size_t)(blk_end - op) < ll) return PACA_ERROR;
        if (ll) { memcpy(op, lit_p, ll); lit_p += ll; op += ll; }

        if ((size_t)(blk_end - op) < ml) return PACA_ERROR;
        if ((size_t)(dist - 1u) >= (size_t)(op - dst_base)) return PACA_ERROR;
        const uint8_t *match = op - dist;
        for (uint32_t i = 0; i < ml; i++) op[i] = match[i];
        op += ml;
    }

    size_t trail = (size_t)(lit_end - lit_p);
    if (trail != (size_t)(blk_end - op) || off_p != off_end || ext_p != ext_end) return PACA_ERROR;
    if (trail > 0) { memcpy(op, lit_p, trail); op += trail; }

    *io_rep0 = rep0;
    return (size_t)(op - dst_base);
}

size_t paca_decompress(const uint8_t *src, size_t src_len,
                       uint8_t *dst, size_t dst_cap) {
    size_t orig_len = paca_decompressed_size(src, src_len);
    if (orig_len == PACA_ERROR || orig_len > dst_cap) return PACA_ERROR;
    if (orig_len > 0 && !dst) return PACA_ERROR;

    bool has_crc = (src[5] & PACA_TURBO_FLAG_CRC32C) != 0;
    size_t hdr_sz = has_crc ? PTB_HDR_CRC : PTB_HDR_BASE;

    if (has_crc) {
        if (ptb_frame_crc32c(src, src + hdr_sz, src_len - hdr_sz) != rd32(src + 16)) {
            return PACA_ERROR;
        }
    }
    if (orig_len == 0) return 0;

    const uint8_t *ip = src + hdr_sz;
    const uint8_t *src_end = src + src_len;
    uint8_t *op = dst;
    uint8_t *dst_end = dst + orig_len;
    uint32_t rep0 = 1u;

    while (op < dst_end) {
        if (ip >= src_end) return PACA_ERROR;
        uint8_t btype = *ip++;

        if (btype == PTB_BLK_RAW) {
            if (ip + 4 > src_end) return PACA_ERROR;
            uint32_t blk_len = rd32(ip);
            ip += 4;
            if (blk_len == 0 || blk_len > (size_t)(dst_end - op) || blk_len > (size_t)(src_end - ip)) {
                return PACA_ERROR;
            }
            memcpy(op, ip, blk_len);
            ip += blk_len;
            op += blk_len;
        } else if (btype == PTB_BLK_RLE) {
            if (ip + 5 > src_end) return PACA_ERROR;
            uint32_t blk_len = rd32(ip);
            uint8_t val = ip[4];
            ip += 5;
            if (blk_len == 0 || blk_len > (size_t)(dst_end - op)) return PACA_ERROR;
            memset(op, val, blk_len);
            op += blk_len;
        } else if (btype == PTB_BLK_NOREP || btype == PTB_BLK_REP) {
            if (ip + 20 > src_end) return PACA_ERROR;
            uint32_t blk_len  = rd32(ip + 0);
            uint32_t num_seqs = rd32(ip + 4);
            uint32_t lit_len  = rd32(ip + 8);
            uint32_t off_len  = rd32(ip + 12);
            uint32_t ext_len  = rd32(ip + 16);
            ip += 20;

            if (blk_len == 0 || blk_len > (size_t)(dst_end - op)) return PACA_ERROR;
            size_t rep_len = (btype == PTB_BLK_REP) ? (((size_t)num_seqs + 7u) >> 3) : 0u;
            if (btype == PTB_BLK_NOREP && (uint64_t)off_len != (uint64_t)num_seqs * 2ULL) {
                return PACA_ERROR;
            }
            uint64_t payload_sz = (uint64_t)lit_len + (uint64_t)off_len +
                                  (uint64_t)ext_len + (uint64_t)rep_len + (uint64_t)num_seqs;
            if (payload_sz > (uint64_t)(src_end - ip)) return PACA_ERROR;

            const uint8_t *lit_p = ip;
            const uint8_t *off_p = lit_p + lit_len;
            const uint8_t *ext_p = off_p + off_len;
            const uint8_t *rep_p = ext_p + ext_len;
            const uint8_t *tok_p = rep_p + rep_len;
            const uint8_t *blk_src_end = tok_p + num_seqs;

            size_t res;
            if (btype == PTB_BLK_NOREP) {
                res = decode_block_norep(
                    lit_p, off_p, off_p, ext_p, ext_p, tok_p, tok_p, blk_src_end,
                    dst, op, op + blk_len, &rep0
                );
            } else {
                res = decode_block_rep(
                    lit_p, off_p, off_p, ext_p, ext_p, rep_p, rep_p, tok_p, blk_src_end,
                    dst, op, op + blk_len, &rep0
                );
            }
            if (res == PACA_ERROR) return PACA_ERROR;
            op += blk_len;
            ip = blk_src_end;
        } else {
            return PACA_ERROR;
        }
    }

    if (ip != src_end) return PACA_ERROR;
    return orig_len;
}
