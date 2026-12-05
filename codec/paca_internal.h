#ifndef PACA_INTERNAL_H
#define PACA_INTERNAL_H

#include "paca.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* ============================================================================
 * PACA v2 Frame & Block Constants
 * ============================================================================ */

#define PACA_MAGIC_0           'P'
#define PACA_MAGIC_1           'A'
#define PACA_MAGIC_2           'C'
#define PACA_MAGIC_3           'A'
#define PACA_FORMAT_VERSION    3u
#define PACA_FLAG_CRC32C       1u
#define PACA_HEADER_SIZE       32u
#define PACA_DEFAULT_BLK_LOG2  18u  /* 256 KiB outer blocks */
#define PACA_MIN_BLK_LOG2      12u  /* 4 KiB */
#define PACA_MAX_BLK_LOG2      20u  /* 1 MiB */
#define PACA_DEFAULT_BLK_SIZE  (1u << PACA_DEFAULT_BLK_LOG2)
#define PACA_MAX_WINDOW        (32u * 1024u * 1024u) /* 32 MiB regular sliding window */
#define PACA_LDM_MAX_WINDOW    (64u * 1024u * 1024u) /* 64 MiB rolling-hash LDM window */
#define PACA_GRAM_MAX_HIST     (32u * 1024u * 1024u) /* 32M uint16_t tokens (~80-100 MiB raw) */
#define PACA_GRAM_MAX_TOK      2048u
#define PACA_GRAM_MAX_RULES    1792u

/* Block storage modes (blk_hdr bits [0..2]) */
enum {
    PACA_BLK_RAW       = 0,
    PACA_BLK_RLE_CONST = 1,
    PACA_BLK_LZ        = 2,
    PACA_BLK_TENSOR    = 3,
    PACA_BLK_COLUMNAR  = 4,
    PACA_BLK_IMG2D     = 5, /* Zero-header 2D Grid/Image (8-band NEON + Log76Act tANS) */
    PACA_BLK_STRUCT    = 6  /* Guarded arbitrary-stride W in [2..64] + DP Field Algebra + VAL_DICT */
};

/* Stage-1 pre-transforms for PACA_BLK_LZ (blk_hdr bits [3..5]) */
enum {
    PACA_TRANS_ID        = 0,
    PACA_TRANS_GRAM512   = 1, /* Generalized Gram512/1024/2048 (up to 2048 toks, 32 KiB L1D NEON) */
    PACA_TRANS_ARM64_BCJ = 2, /* Auto-gated 16 KiB sub-block ARM64 BL+B+ADRP BCJ */
    PACA_TRANS_X86_BCJ   = 3, /* Exact bijective LZMA x86-64 E8/E9 BCJ + NEON fast-skip */
    PACA_TRANS_COLALG    = 4  /* Direction B width-W column filter */
};

/* blk_hdr flags for PACA_BLK_LZ */
#define PACA_BLK_FLAG_HISTORY  (1u << 6)
#define PACA_BLK_FLAG_POST_DLT (1u << 7)

/* Literal coding modes inside PACA_BLK_LZ (lz_flags bits [0..1]) */
enum {
    PACA_LIT_O0        = 0, /* 1-table Order-0 8-way static tANS */
    PACA_LIT_O1_CLUST  = 1, /* <=64-cl 9b or <=16-cl 10b Order-1 8-way striped static tANS */
    PACA_LIT_ALIGN4    = 2, /* 4 alignment lanes (pos&3), each O0 or <=16-cl O1 static tANS */
    PACA_LIT_O15_CLUST = 3  /* 4-class p2 x p1 (1024 ctx) -> <=64-cl 9b Order-1.5 L1D tANS */
};

/* Additional lz_flags bits [2..6] */
#define PACA_LZ_FLAG_MIN2      (1u << 2)
#define PACA_LZ_FLAG_PB2       (1u << 3) /* Binary pb=2: DCache(+-4,+-8,+-1) + ALIGN4/ALIGN2 */
#define PACA_LZ_FLAG_PB2_LL4   (1u << 4) /* 4-lane LL[pos&3] (only when PB2 set) */
#define PACA_LZ_FLAG_PB2_ML8   (1u << 5) /* 8-lane ML[(ll==0)<<2 | (pos&3)] (only when PB2 set) */
#define PACA_LZ_FLAG_PB2_DLT4  (1u << 6) /* 4-lane POST_DLT[pos&3] (only when PB2 & POST_DLT set) */

/* Column filter modes for PACA_TRANS_COLALG */
enum {
    PACA_COL_ID      = 0,
    PACA_COL_DELTA1  = 1,
    PACA_COL_AFFINE2 = 2,
    PACA_COL_XOR1    = 3
};

/* ============================================================================
 * 8-Way Static tANS Parameters (9-bit & 10-bit, up to 64 Clusters = 128 KiB L1D)
 * ============================================================================ */

#define PACA_TANS_WAYS         8u
#define PACA_TANS_MAX_CLUSTERS 64u

/* ============================================================================
 * LZ Symbol Alphabet Sizes (DCache-10 + 2-Bit Mantissa OFF up to 64 MiB)
 * ============================================================================ */

#define PACA_LEN_BINS    54u  /* Covers 0 .. >1,048,576 */
#define PACA_DCACHE_N    10u  /* 0..3 = rep0..3, 4..9 = rep0 +- {1,2,3} or {4,8,1} */
#define PACA_OFF_BINS    110u /* 10 DCache + 100 2-bit mantissa slots (up to 64 MiB) */
#define PACA_ALIGN4_BINS 16u  /* (dist - 1) & 15 */
#define PACA_ALIGN2_BINS 4u   /* (dist - 1) & 3 */

static inline int paca_ml_to_cat(uint32_t ml) {
    if (ml <= 2u) return 0;
    if (ml == 3u) return 1;
    if (ml <= 5u) return 2;
    return 3;
}

static inline void paca_fill_dcache(const uint32_t rep[4], bool is_pb2,
                                    uint32_t out_d[PACA_DCACHE_N]) {
    uint32_t r0 = rep[0];
    out_d[0] = r0;
    out_d[1] = rep[1];
    out_d[2] = rep[2];
    out_d[3] = rep[3];
    if (is_pb2) {
        out_d[4] = (r0 > 4u) ? (r0 - 4u) : 0u;
        out_d[5] = r0 + 4u;
        out_d[6] = (r0 > 8u) ? (r0 - 8u) : 0u;
        out_d[7] = r0 + 8u;
        out_d[8] = (r0 > 1u) ? (r0 - 1u) : 0u;
        out_d[9] = r0 + 1u;
    } else {
        out_d[4] = (r0 > 1u) ? (r0 - 1u) : 0u;
        out_d[5] = r0 + 1u;
        out_d[6] = (r0 > 2u) ? (r0 - 2u) : 0u;
        out_d[7] = r0 + 2u;
        out_d[8] = (r0 > 3u) ? (r0 - 3u) : 0u;
        out_d[9] = r0 + 3u;
    }
}

/* ============================================================================
 * Little-Endian & Varint Read / Write Helpers
 * ============================================================================ */

static inline uint16_t paca_read_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t paca_read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t paca_read_le64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline void paca_write_le16(uint8_t *p, uint16_t v) {
    memcpy(p, &v, 2);
}

static inline void paca_write_le32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}

static inline void paca_write_le64(uint8_t *p, uint64_t v) {
    memcpy(p, &v, 8);
}

static inline int paca_ilog2_u32(uint32_t x) {
    return x ? (31 - __builtin_clz(x)) : 0;
}

static inline size_t paca_uvarint_write(uint8_t *dst, size_t cap, uint64_t v) {
    size_t k = 0;
    while (v >= 0x80u) {
        if (k >= cap) return 0;
        dst[k++] = (uint8_t)((v & 0x7Fu) | 0x80u);
        v >>= 7;
    }
    if (k >= cap) return 0;
    dst[k++] = (uint8_t)v;
    return k;
}

static inline size_t paca_uvarint_read(const uint8_t *src, size_t len, uint64_t *out) {
    uint64_t v = 0;
    int sh = 0;
    for (size_t k = 0; k < len && k < 10; k++) {
        uint8_t b = src[k];
        if (k == 9 && b > 1u) return 0;
        v |= (uint64_t)(b & 0x7Fu) << sh;
        if (!(b & 0x80u)) {
            *out = v;
            return k + 1;
        }
        sh += 7;
    }
    return 0;
}

/* ============================================================================
 * Hardware-Accelerated Parallel CRC32C (ARMv8 __crc32cd + GF(2) combine)
 * ============================================================================ */

static inline uint32_t paca_crc32c_serial(uint32_t crc, const uint8_t *data, size_t len) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8);
        crc = __crc32cd(crc, v);
        i += 8;
    }
    while (i < len) {
        crc = __crc32cb(crc, data[i]);
        i++;
    }
#else
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)-(int32_t)(crc & 1u));
        }
    }
#endif
    return crc;
}

uint32_t paca_crc32c(const uint8_t *data, size_t len);

/* ============================================================================
 * Length & 2-Bit Mantissa Distance Slot Tables (1 .. 16 MiB)
 * ============================================================================ */

static inline uint8_t paca_len_to_bin(uint32_t v, uint32_t *out_extra_val, int *out_extra_bits) {
    if (v < 16u) {
        *out_extra_val = 0;
        *out_extra_bits = 0;
        return (uint8_t)v;
    }
    uint32_t x = v - 16u;
    int b = paca_ilog2_u32(x + 2u);
    uint32_t m = ((x + 2u) >> (b - 1)) & 1u;
    int ex = b - 1;
    uint32_t base = 16u + (((2u + m) << ex) - 2u);
    *out_extra_val = v - base;
    *out_extra_bits = ex;
    int bin = 14 + 2 * b + (int)m;
    return (uint8_t)(bin < (int)PACA_LEN_BINS ? bin : (int)PACA_LEN_BINS - 1);
}

static inline void paca_bin_to_len_info(uint8_t bin, uint32_t *out_base, int *out_extra_bits) {
    if (bin < 16u) {
        *out_base = bin;
        *out_extra_bits = 0;
        return;
    }
    int b = ((int)bin - 14) >> 1;
    uint32_t m = (uint32_t)(((int)bin - 14) & 1);
    int ex = b - 1;
    *out_base = 16u + (((2u + m) << ex) - 2u);
    *out_extra_bits = ex;
}

/* 2-bit mantissa distance slot (N_DIRECT = 8, slots 0..91 covering 1..16 MiB).
 * use_align: 0 = none, 1 = ALIGN4 (4 bits), 2 = ALIGN2 (2 bits, only when is_pb2). */
static inline uint8_t paca_dist_to_slot_v2(uint32_t dist, bool is_pb2,
                                           uint32_t *out_raw_val, int *out_raw_bits,
                                           int *out_use_align, uint8_t *out_align_sym) {
    uint32_t d = dist - 1u;
    if (d < 8u) {
        *out_raw_val = 0;
        *out_raw_bits = 0;
        *out_use_align = 0;
        *out_align_sym = 0;
        return (uint8_t)d;
    }
    int b = paca_ilog2_u32(d); /* 3..23 */
    uint32_t m = (d >> (b - 2)) & 3u;
    int ex = b - 2;            /* 1..21 */
    uint32_t base_d = (4u + m) << ex;
    uint32_t rem = d - base_d;
    if (is_pb2) {
        if (ex >= 4) {
            *out_raw_val = rem >> 4;
            *out_raw_bits = ex - 4;
            *out_use_align = 1;
            *out_align_sym = (uint8_t)(rem & 15u);
        } else if (ex >= 2) {
            *out_raw_val = rem >> 2;
            *out_raw_bits = ex - 2;
            *out_use_align = 2;
            *out_align_sym = (uint8_t)(rem & 3u);
        } else {
            *out_raw_val = rem;
            *out_raw_bits = ex;
            *out_use_align = 0;
            *out_align_sym = 0;
        }
    } else {
        *out_raw_val = rem;
        *out_raw_bits = ex;
        *out_use_align = 0;
        *out_align_sym = 0;
    }
    return (uint8_t)(4 * b - 4 + (int)m);
}

static inline void paca_slot_to_dist_v2(uint8_t slot, bool is_pb2, uint32_t *out_base_d,
                                        int *out_raw_bits, int *out_use_align) {
    if (slot < 8u) {
        *out_base_d = slot;
        *out_raw_bits = 0;
        *out_use_align = 0;
        return;
    }
    int b = ((int)slot + 4) >> 2;
    uint32_t m = (uint32_t)(((int)slot + 4) & 3);
    int ex = b - 2;
    *out_base_d = (4u + m) << ex;
    if (is_pb2) {
        if (ex >= 4) {
            *out_raw_bits = ex - 4;
            *out_use_align = 1;
        } else if (ex >= 2) {
            *out_raw_bits = ex - 2;
            *out_use_align = 2;
        } else {
            *out_raw_bits = ex;
            *out_use_align = 0;
        }
    } else {
        *out_raw_bits = ex;
        *out_use_align = 0;
    }
}

/* ============================================================================
 * Fast Little-Endian Bit Writer & Bounds-Safe Bit Reader
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    uint64_t bitbuf;
    int      bitcnt;
    bool     overflow;
} paca_bitwriter_t;

static inline void paca_bw_init(paca_bitwriter_t *bw, uint8_t *buf, size_t cap) {
    bw->buf = buf;
    bw->cap = cap;
    bw->pos = 0;
    bw->bitbuf = 0;
    bw->bitcnt = 0;
    bw->overflow = false;
}

static inline void paca_bw_put(paca_bitwriter_t *bw, uint32_t val, int nbits) {
    if (nbits <= 0) return;
    uint64_t mask = (nbits >= 32) ? 0xFFFFFFFFULL : ((1ULL << nbits) - 1ULL);
    bw->bitbuf |= ((uint64_t)val & mask) << bw->bitcnt;
    bw->bitcnt += nbits;
    if (bw->bitcnt >= 32) {
        if (__builtin_expect(bw->pos + 4u <= bw->cap, 1)) {
            paca_write_le32(bw->buf + bw->pos, (uint32_t)bw->bitbuf);
            bw->pos += 4u;
        } else {
            bw->overflow = true;
        }
        bw->bitbuf >>= 32;
        bw->bitcnt -= 32;
    }
}

static inline void paca_bw_put64(paca_bitwriter_t *bw, uint64_t val, int nbits) {
    if (nbits <= 0) return;
    if (nbits <= 31) {
        paca_bw_put(bw, (uint32_t)val, nbits);
        return;
    }
    paca_bw_put(bw, (uint32_t)(val & 0x7FFFFFFFULL), 31);
    val >>= 31;
    nbits -= 31;
    if (nbits <= 31) {
        paca_bw_put(bw, (uint32_t)val, nbits);
        return;
    }
    paca_bw_put(bw, (uint32_t)(val & 0x7FFFFFFFULL), 31);
    paca_bw_put(bw, (uint32_t)(val >> 31), nbits - 31);
}

static inline size_t paca_bw_finish(paca_bitwriter_t *bw) {
    while (bw->bitcnt >= 8) {
        if (bw->pos < bw->cap) {
            bw->buf[bw->pos++] = (uint8_t)(bw->bitbuf & 0xFFu);
        } else {
            bw->overflow = true;
        }
        bw->bitbuf >>= 8;
        bw->bitcnt -= 8;
    }
    if (bw->bitcnt > 0) {
        if (bw->pos < bw->cap) {
            bw->buf[bw->pos++] = (uint8_t)(bw->bitbuf & 0xFFu);
        } else {
            bw->overflow = true;
        }
        bw->bitbuf = 0;
        bw->bitcnt = 0;
    }
    return bw->pos;
}

typedef struct {
    const uint8_t *ptr;
    const uint8_t *end;
    uint64_t       bitbuf;
    int            bitcnt;
    bool           overread;
} paca_bitreader_t;

static inline void paca_br_init(paca_bitreader_t *br, const uint8_t *buf, size_t len) {
    br->ptr = buf;
    br->end = buf + len;
    br->bitbuf = 0;
    br->bitcnt = 0;
    br->overread = false;
}

static inline void paca_br_refill(paca_bitreader_t *br) {
    if (br->bitcnt <= 32 && br->end - br->ptr >= 4) {
        uint32_t w;
        memcpy(&w, br->ptr, 4);
        br->bitbuf |= ((uint64_t)w) << br->bitcnt;
        br->ptr += 4;
        br->bitcnt += 32;
        return;
    }
    while (br->bitcnt <= 56 && br->ptr < br->end) {
        br->bitbuf |= ((uint64_t)(*br->ptr++)) << br->bitcnt;
        br->bitcnt += 8;
    }
}

static inline uint32_t paca_br_get(paca_bitreader_t *br, int nbits) {
    if (nbits <= 0) return 0;
    if (br->bitcnt < nbits) {
        paca_br_refill(br);
        if (br->bitcnt < nbits) {
            br->overread = true;
            return 0;
        }
    }
    uint64_t mask = (nbits >= 32) ? 0xFFFFFFFFULL : ((1ULL << nbits) - 1ULL);
    uint32_t v = (uint32_t)(br->bitbuf & mask);
    br->bitbuf >>= nbits;
    br->bitcnt -= nbits;
    return v;
}

static inline uint64_t paca_br_get64(paca_bitreader_t *br, int nbits) {
    if (nbits <= 0) return 0;
    if (nbits <= 31) return (uint64_t)paca_br_get(br, nbits);
    uint64_t lo = (uint64_t)paca_br_get(br, 31);
    int rem = nbits - 31;
    if (rem <= 31) return lo | ((uint64_t)paca_br_get(br, rem) << 31);
    uint64_t mid = (uint64_t)paca_br_get(br, 31);
    uint64_t hi  = (uint64_t)paca_br_get(br, rem - 31);
    return lo | (mid << 31) | (hi << 62);
}

static inline bool paca_br_check_clean_eof(const paca_bitreader_t *br) {
    return !br->overread && br->ptr == br->end && br->bitcnt < 8 && br->bitbuf == 0;
}

/* ============================================================================
 * Cross-Block tANS Table Reuse Caches (Zero LUT Rebuild on Stationary Blocks!)
 * ============================================================================ */

typedef struct {
    bool     valid;
    int      table_log;
    uint32_t max_sym;
    uint16_t freqs[256];
    uint32_t dec_lut[1024] __attribute__((aligned(64)));
} paca_tans_o0_cache_t;

typedef struct {
    bool     valid;
    int      table_log;
    uint32_t num_clusters;
    uint8_t  ctx_lut[256];
    uint16_t freqs[PACA_TANS_MAX_CLUSTERS][256];
    uint32_t dec_lut[PACA_TANS_MAX_CLUSTERS * 512u] __attribute__((aligned(64)));
} paca_tans_o1_cache_t;

typedef struct {
    bool     valid;
    int      table_log;
    uint32_t num_clusters;
    uint8_t  p2_cls[256];
    uint8_t  ctx_lut[1024];
    uint16_t freqs[PACA_TANS_MAX_CLUSTERS][256];
    uint32_t dec_lut[PACA_TANS_MAX_CLUSTERS * 512u] __attribute__((aligned(64)));
} paca_tans_o15_cache_t;

typedef struct {
    bool     valid;
    uint16_t n_alpha;      /* 512, 1024, or 2048 */
    uint8_t  n_banks;      /* 2, 4, or 8 */
    uint8_t  kb;           /* <= 16 bank clusters */
    uint8_t  kp;           /* <= 48 payload clusters (kb + kp <= 64 -> 128 KiB L1D!) */
    uint8_t  blut[256];       /* [last_byte(prev_sym)] -> 0..kb-1 */
    uint8_t  plut[8u * 256u]; /* [(bank << 8) | last_byte(prev_sym)] -> 0..kp-1 */
    uint16_t blut_sh[256];    /* [lb] -> blut[lb] << 9 (decode fast LUT) */
    uint16_t plut_lb[256u * 8u]; /* [(lb << 3) | bk] -> plut[(bk<<8)|lb] << 9 (decode fast LUT) */
    uint16_t freqs_bk[16][8];
    uint16_t freqs_lo[48][256];
    uint32_t dec_lut_bk[16u * 512u] __attribute__((aligned(64)));
    uint32_t dec_lut_lo[48u * 512u] __attribute__((aligned(64)));
} paca_tans_gram_cache_t;

typedef struct {
    paca_tans_o1_cache_t sym_o1;
} paca_img2d_reuse_t;

/* Complete per-frame reusable table set across LZ + Img2D blocks */
typedef struct {
    paca_tans_o0_cache_t   lit_o0;
    paca_tans_o0_cache_t   lit_post[4];
    paca_tans_o0_cache_t   ll[4];
    paca_tans_o0_cache_t   ml[8];
    paca_tans_o0_cache_t   off[4];
    paca_tans_o0_cache_t   align4;
    paca_tans_o0_cache_t   align2;
    paca_tans_o0_cache_t   gram_hi;
    paca_tans_o0_cache_t   gram_bank_o0[8];
    paca_tans_o1_cache_t   gram_bank_o1[2]; /* fast O1 for 2-bank Gram512 fallback */
    paca_tans_gram_cache_t gram_joint;      /* Joint Prev-Token 8-Way Striped Static tANS! */
    paca_tans_o1_cache_t   lit_o1;
    paca_tans_o15_cache_t  lit_o15;
    paca_img2d_reuse_t     img2d;
} paca_lz_reuse_t;

/* ============================================================================
 * Module Interfaces
 * ============================================================================ */

/* --- 8-Way Static tANS + Micro-JIT Runtime (paca_tans.c) --- */

double paca_tans_estimate_bits(const uint32_t *counts, uint32_t max_sym,
                               int table_log, float *out_costs);

size_t paca_tans_encode_o0_cached(const uint8_t *in, size_t len, uint32_t max_sym,
                                  int table_log, paca_tans_o0_cache_t *cache,
                                  uint8_t *dst, size_t dst_cap);
size_t paca_tans_decode_o0_cached(const uint8_t *src, size_t src_len, uint32_t max_sym,
                                  paca_tans_o0_cache_t *cache,
                                  uint8_t *out, size_t out_len);

size_t paca_tans_encode_o0(const uint8_t *in, size_t len, uint32_t max_sym,
                           int table_log, uint8_t *dst, size_t dst_cap);
size_t paca_tans_decode_o0(const uint8_t *src, size_t src_len, uint32_t max_sym,
                           uint8_t *out, size_t out_len);

size_t paca_tans_encode_o1_cached(const uint8_t *in, size_t len,
                                  uint32_t num_clusters, int table_log,
                                  const uint8_t ctx_lut[256],
                                  paca_tans_o1_cache_t *cache, bool allow_reuse,
                                  uint8_t *dst, size_t dst_cap);
size_t paca_tans_decode_o1_cached(const uint8_t *src, size_t src_len,
                                  paca_tans_o1_cache_t *cache,
                                  uint8_t *out, size_t out_len);

size_t paca_tans_encode_o1_clust(const uint8_t *in, size_t len,
                                 uint32_t num_clusters, int table_log,
                                 const uint8_t ctx_lut[256],
                                 uint8_t *dst, size_t dst_cap);
size_t paca_tans_decode_o1_clust(const uint8_t *src, size_t src_len,
                                 uint8_t *out, size_t out_len);

size_t paca_tans_encode_o15_cached(const uint8_t *in, size_t len,
                                   uint32_t num_clusters, int table_log,
                                   const uint8_t p2_cls[256],
                                   const uint8_t ctx_lut[1024],
                                   paca_tans_o15_cache_t *cache, bool allow_reuse,
                                   uint8_t *dst, size_t dst_cap);
size_t paca_tans_decode_o15_cached(const uint8_t *src, size_t src_len,
                                   paca_tans_o15_cache_t *cache,
                                   uint8_t *out, size_t out_len);

/* Generalized KL-divergence K-means clustering of n_ctx (256 or 1024) contexts -> K <= 64 */
double paca_cluster_contexts_n(const uint32_t (*ctx_cnt)[256], uint32_t n_ctx,
                               uint32_t num_clusters, int table_log,
                               uint8_t *out_lut,
                               uint32_t out_cl_cnt[PACA_TANS_MAX_CLUSTERS][256]);

double paca_cluster_contexts(const uint32_t ctx_cnt[256][256], uint32_t num_clusters,
                             int table_log, uint8_t out_lut[256],
                             uint32_t out_cl_cnt[PACA_TANS_MAX_CLUSTERS][256]);

void paca_learn_p2_classes(const uint32_t p2_cnt[256][256], uint32_t num_classes,
                           uint8_t out_p2_cls[256]);

/* External-context 8-way static 9-bit tANS (zero serial dep, <=32 clusters = 64 KiB L1D) */
size_t paca_tans_encode_ext_ctx(const uint8_t *in, const uint8_t *ctx_arr, size_t len,
                                uint32_t num_clusters, const uint8_t ctx_lut[256],
                                uint8_t *dst, size_t dst_cap);
size_t paca_tans_decode_ext_ctx(const uint8_t *src, size_t src_len,
                                const uint8_t *ctx_arr,
                                uint8_t *out, size_t out_len);

/* Inline Prev-SYM (last_byte) Joint Static 9-Bit L1D tANS for Gram512/1024/2048 (<=128 KiB L1D!) */
size_t paca_tans_encode_gram_psym(const uint16_t *in, const uint8_t *ctx_lb,
                                  size_t len, uint32_t n_alpha,
                                  paca_tans_gram_cache_t *cache, bool try_reuse_only,
                                  uint8_t *dst, size_t dst_cap);
size_t paca_tans_gram_psym_init(const uint8_t *src, size_t src_len,
                                uint32_t n_alpha, size_t n_lits,
                                paca_tans_gram_cache_t *cache,
                                uint32_t *out_init_st, uint64_t *out_total_bits,
                                const uint8_t **out_pay_ptr, size_t *out_pay_bytes);

/* Low-level canonical tANS table helpers shared with paca_img2d.c */
typedef struct {
    uint16_t freq[256];
    uint16_t sym_off[256];
    int16_t  sym_base[256];
    uint16_t split_st[256];
    uint8_t  max_nb[256];
    uint16_t sym_x[1024];
} paca_tans_enc_tbl_t;

uint32_t paca_tans_norm_counts(const uint32_t *counts, uint32_t max_sym,
                               int table_log, uint16_t *freqs, uint8_t *single_sym);
void     paca_tans_build_enc_tbl(const uint16_t *freqs, uint32_t max_sym,
                                 int table_log, paca_tans_enc_tbl_t *et);
void     paca_tans_write_freq_bits(paca_bitwriter_t *bw, const uint16_t *freqs,
                                   uint32_t max_sym, int table_log);
bool     paca_tans_read_dec_lut(paca_bitreader_t *br, uint32_t max_sym,
                                int table_log, const uint8_t *ctx_lut, uint32_t *dec_lut);
uint16_t paca_tans_enc_step_pub(const paca_tans_enc_tbl_t *et, int table_log,
                                uint16_t state, uint8_t sym, uint16_t *out_bits, uint8_t *out_nb);
bool     paca_tans_dec_step_safe_pub(const uint32_t *lut, uint32_t *st,
                                     uint64_t *bp, uint64_t end_bp,
                                     const uint8_t *buf, size_t buf_len, uint8_t *out_sym);
bool     paca_tans_check_zero_pad_pub(const uint8_t *buf, uint64_t end_bp);

/* Shared JIT col16 compile helper */
typedef void (*paca_col16_inv_fn_t)(const uint8_t *in, uint8_t *out, size_t len);
paca_col16_inv_fn_t paca_jit_get_col16_inv(const uint8_t filters[16]);

/* --- Stage-1 Transforms (paca_transforms.c) --- */

typedef struct {
    uint8_t w_idx;       /* 0..4 => W = 2 << w_idx */
    uint8_t filters[32]; /* PACA_COL_* */
} paca_colalg_cfg_t;

double paca_byte_h0(const uint8_t *buf, size_t len);

/* Direction B ColAlg */
bool paca_colalg_find_best(const uint8_t *in, uint8_t *out, size_t len,
                           int level, double min_gain_bpb, paca_colalg_cfg_t *cfg);
void paca_colalg_forward(const uint8_t *in, uint8_t *out, size_t len,
                         const paca_colalg_cfg_t *cfg);
void paca_colalg_inverse(const uint8_t *in, uint8_t *out, size_t len,
                         const paca_colalg_cfg_t *cfg);

/* Auto-Gated 16 KiB Sub-Block Full ARM64 BCJ (BL + B + ADRP) with Global-PC */
bool paca_arm64_bcj_detect(const uint8_t *in, size_t len);
void paca_arm64_bcj_forward_gated(const uint8_t *in, uint8_t *out, size_t len,
                                  uint32_t base_pc, uint16_t *out_gate_mask);
void paca_arm64_bcj_inverse_gated(uint8_t *buf, size_t len,
                                  uint32_t base_pc, uint16_t gate_mask);

/* 100% Bijective LZMA x86/x86-64 E8/E9 BCJ + NEON 16B Fast-Skip with Global-PC */
bool paca_x86_bcj_detect(const uint8_t *in, size_t len);
void paca_x86_bcj_forward(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc);
void paca_x86_bcj_inverse(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc);

/* Generalized Gram512/1024/2048 Pre-Transform (up to 2048 toks, 32 KiB L1D NEON @ 4.6-5.6 GB/s) */
typedef struct {
    uint16_t n_rules;                       /* 0..1792 (n_tok = 256 + n_rules <= 2048) */
    uint16_t rule_a[PACA_GRAM_MAX_RULES];   /* 0..2047 */
    uint16_t rule_b[PACA_GRAM_MAX_RULES];   /* 0..2047 */
    uint8_t  exp_bytes[PACA_GRAM_MAX_TOK][16] __attribute__((aligned(64)));
    uint8_t  exp_len[PACA_GRAM_MAX_TOK]       __attribute__((aligned(64)));
} paca_gram512_table_t;

typedef struct paca_gram512_trie paca_gram512_trie_t;

bool   paca_gram512_is_candidate(const uint8_t *in, size_t len);
bool   paca_gram512_train(const uint8_t *in, size_t len, int max_rules, paca_gram512_table_t *gt);
paca_gram512_trie_t *paca_gram512_trie_build(const paca_gram512_table_t *gt);
void   paca_gram512_trie_destroy(paca_gram512_trie_t *tr);
size_t paca_gram512_apply_greedy(const uint8_t *in, size_t len, const paca_gram512_trie_t *tr,
                                 uint16_t *out, size_t out_cap);
size_t paca_gram512_apply_dp(const uint8_t *in, size_t len, const paca_gram512_trie_t *tr,
                             uint32_t n_alpha, uint16_t *out, size_t out_cap);
size_t paca_gram512_pack_hdr(const paca_gram512_table_t *gt, bool reuse_prev, uint32_t tok_len,
                             uint8_t *dst, size_t dst_cap);
size_t paca_gram512_unpack_hdr(const uint8_t *src, size_t src_len, bool has_prev_gt,
                               paca_gram512_table_t *gt, bool *out_reused, uint32_t *out_tok_len);
size_t paca_gram512_inverse(const uint16_t *in, size_t in_len,
                            uint8_t *out, size_t expected_out_len,
                            const paca_gram512_table_t *gt);

/* --- Mode 5: Zero-Header 2D Grid/Image Codec (paca_img2d.c) --- */

typedef struct {
    bool     triggered;
    uint8_t  big_endian;
    uint8_t  align;
    uint16_t row_px;
} paca_img2d_geom_t;

bool   paca_img2d_detect(const uint8_t *in, size_t len, paca_img2d_geom_t *out_geom);
size_t paca_img2d_compress_block(const uint8_t *in, size_t len,
                                 const paca_img2d_geom_t *geom, int level,
                                 paca_img2d_reuse_t *reuse,
                                 uint8_t *dst, size_t dst_cap);
size_t paca_img2d_decompress_block(const uint8_t *src, size_t src_len,
                                   paca_img2d_reuse_t *reuse,
                                   uint8_t *out, size_t raw_len);

/* --- Mode 6: Guarded Arbitrary-Stride Mixed-Type Struct Codec (paca_struct.c) --- */

int    paca_struct_detect(const uint8_t *in, size_t len);
size_t paca_struct_compress_block(const uint8_t *in, size_t len,
                                  int W, int phase, int level,
                                  uint8_t *dst, size_t dst_cap);
size_t paca_struct_decompress_block(const uint8_t *src, size_t src_len,
                                    uint8_t *out, size_t raw_len);

/* --- Mode 2: IEEE-754 Tensor Codec (paca_tensor.c) --- */

bool   paca_tensor_is_candidate(const uint8_t *in, size_t len, bool *out_low_lz);
size_t paca_tensor_compress_block(const uint8_t *in, size_t len, int level,
                                  uint8_t *dst, size_t dst_cap);
size_t paca_tensor_decompress_block(const uint8_t *src, size_t src_len,
                                    uint8_t *out, size_t raw_len);

/* --- Mode 3: Zero-Schema Delimiter-Columnar Codec (paca_columnar.c) --- */

size_t paca_columnar_compress_block(const uint8_t *in, size_t len, int level,
                                    uint8_t *dst, size_t dst_cap);
size_t paca_columnar_decompress_block(const uint8_t *src, size_t src_len,
                                      uint8_t *out, size_t raw_len);

/* --- Stage-2 LZ Engine (paca_lz.c) --- */

struct paca_mf_ctx;
struct paca_mf_u16_ctx;

size_t paca_lz_compress_block_v2(struct paca_mf_ctx *mf,
                                 const uint8_t *win_base, size_t hist_len, size_t len,
                                 int level, uint8_t transform_id, bool is_pb2,
                                 const uint8_t *trans_hdr, size_t trans_hdr_len,
                                 paca_lz_reuse_t *reuse,
                                 uint8_t *dst, size_t dst_cap);

size_t paca_lz_decompress_block_v2(const uint8_t *src, size_t src_len,
                                   uint8_t blk_hdr,
                                   paca_lz_reuse_t *reuse,
                                   uint8_t *out, size_t hist_avail, size_t raw_len);

/* Backwards-compatible wrapper used by paca_columnar.c */
size_t paca_lz_compress_block(const uint8_t *win_base, size_t hist_len, size_t len,
                              int level, uint8_t transform_id, bool allow_min2,
                              const uint8_t *trans_hdr, size_t trans_hdr_len,
                              uint8_t *dst, size_t dst_cap);
size_t paca_lz_decompress_block(const uint8_t *src, size_t src_len,
                                uint8_t blk_hdr,
                                uint8_t *out, size_t hist_avail, size_t raw_len);

/* Generalized Gram512/1024/2048 uint16_t Token LZ Engine */
size_t paca_lz_compress_gram512(struct paca_mf_u16_ctx *mf16,
                                const uint16_t *win_base, size_t hist_len, size_t tok_len,
                                uint32_t n_alpha, const uint8_t *tok_last_byte,
                                int level, const uint8_t *trans_hdr, size_t trans_hdr_len,
                                paca_lz_reuse_t *reuse,
                                uint8_t *dst, size_t dst_cap);

size_t paca_lz_decompress_gram512(const uint8_t *src, size_t src_len,
                                  uint8_t blk_hdr, uint32_t n_alpha, const uint8_t *tok_last_byte,
                                  paca_lz_reuse_t *reuse,
                                  uint16_t *out_toks, size_t hist_avail, size_t tok_len);

#endif /* PACA_INTERNAL_H */
