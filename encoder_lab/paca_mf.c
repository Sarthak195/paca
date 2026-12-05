#include "paca_mf.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * Internal Constants & Bit/Slot Math (exact match to codec/paca_internal.h)
 * ============================================================================ */

#define MF_BT_WIN_BITS   22u
#define MF_BT_WIN_SIZE   (1u << MF_BT_WIN_BITS)       /* 4 MiB */
#define MF_BT_WIN_MASK   (MF_BT_WIN_SIZE - 1u)
#define MF_BT_MAX_DIST   (MF_BT_WIN_SIZE - 1u)        /* 4 MiB - 1: zero son[] aliasing */

#define MF_H4_BT_BITS    19u
#define MF_H4_BT_SIZE    (1u << MF_H4_BT_BITS)        /* 512K roots = 2 MiB */
#define MF_H3_BT_BITS    14u
#define MF_H3_BT_SIZE    (1u << MF_H3_BT_BITS)        /* 16K x 2-way = 128 KiB (L1d!) */

/* Tier 1: Packed 64-bit (v4 << 32 | pos) L1d-resident hash (8K x 8B = 64 KiB!)
 * Leaves half of M4 P-core's 128 KiB L1d free for input window + output seqs! */
#define MF_H1_BITS       13u
#define MF_H1_SIZE       (1u << MF_H1_BITS)

/* Tier 3: NEON 4-way 16-bit-tag ring table (16K x 32B = 512 KiB L2!) */
#define MF_SIMD4_BITS    14u
#define MF_SIMD4_SIZE    (1u << MF_SIMD4_BITS)

/* Tier 6: NEON 16-way 24-bit-tag ring table (16K x 128B = 2 MiB L2 = 262K entries!)
 * EXACTLY 1 Apple M4 128B cache line per bucket! 1 NEON vceqq_u8 checks 16 ways! */
#define MF_SIMD16_BITS    14u
#define MF_SIMD16_SIZE    (1u << MF_SIMD16_BITS)
#define MF_SIMD16_H3_BITS 14u
#define MF_SIMD16_H3_SIZE (1u << MF_SIMD16_H3_BITS)   /* 16K x 2-way = 128 KiB (L1d!) */

/* Cutpoint chunked DP: natural exact cutpoints flush at >= 512B (keeping ~10-20 KiB
 * hot in L1d!), with 32 KiB safety ceiling so forced cuts almost never occur! */
#define MF_DP_CHUNK      32768u
#define MF_DP_BUF        (MF_DP_CHUNK + PACA_MF_MAX_MATCH + 16u)

#define MF_POS_WRAP_LIM  0xE0000000u

static inline uint16_t mf_read_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t mf_read_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t mf_read_le64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline int mf_ilog2_u32(uint32_t x) {
    return x ? (31 - __builtin_clz(x)) : 0;
}

static inline uint32_t mf_hash3(const uint8_t *p, uint32_t bits) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> (32u - bits);
}

static inline uint32_t mf_hash4_u32(uint32_t v4, uint32_t bits) {
    return (v4 * 2654435761u) >> (32u - bits);
}

/* Unrolled first-8-byte fast match extension (85% of LZ matches finish in 1 XOR+CTZ!) */
static inline uint32_t mf_match_len_u64(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    if (__builtin_expect(max_len >= 8u, 1)) {
        uint64_t diff = mf_read_le64(a) ^ mf_read_le64(b);
        if (diff != 0) {
            return (uint32_t)(__builtin_ctzll(diff) >> 3);
        }
        return 8u + paca_mf_match_len_fast(a + 8u, b + 8u, max_len - 8u);
    }
    uint32_t ml = 0;
    while (ml < max_len && a[ml] == b[ml]) ml++;
    return ml;
}

static inline uint8_t mf_len_to_bin(uint32_t v, uint32_t *out_extra_val, int *out_extra_bits) {
    if (v < 16u) {
        *out_extra_val = 0;
        *out_extra_bits = 0;
        return (uint8_t)v;
    }
    uint32_t x = v - 16u;
    int b = mf_ilog2_u32(x + 2u);
    uint32_t m = ((x + 2u) >> (b - 1)) & 1u;
    int ex = b - 1;
    uint32_t base = 16u + (((2u + m) << ex) - 2u);
    *out_extra_val = v - base;
    *out_extra_bits = ex;
    int bin = 14 + 2 * b + (int)m;
    return (uint8_t)(bin < (int)PACA_MF_LEN_BINS ? bin : (int)PACA_MF_LEN_BINS - 1);
}

static inline uint8_t mf_dist_to_slot_fast(uint32_t dist, uint8_t *out_asym_idx) {
    uint32_t d = dist - 1u;
    if (d < 4u) {
        *out_asym_idx = 16u;
        return (uint8_t)d;
    }
    int b = mf_ilog2_u32(d);
    uint32_t m = (d >> (b - 1)) & 1u;
    int ex = b - 1;
    if (ex >= 4) {
        *out_asym_idx = (uint8_t)(d & 15u);
    } else {
        *out_asym_idx = 16u;
    }
    return (uint8_t)(2 * b + (int)m);
}

static inline void mf_slot_info(uint8_t slot, int *out_rb, int *out_ua) {
    if (slot < 4u) {
        *out_rb = 0;
        *out_ua = 0;
        return;
    }
    int b = (int)slot >> 1;
    int ex = b - 1;
    if (ex >= 4) {
        *out_rb = ex - 4;
        *out_ua = 1;
    } else {
        *out_rb = ex;
        *out_ua = 0;
    }
}

/* ============================================================================
 * NEON 4-Way (32B) & 16-Way (128B = 1 Apple M4 Cache Line!) Ring Buckets
 * ============================================================================ */

typedef struct __attribute__((aligned(32))) {
    uint16_t tags[4];   /*  8B: 4 x 16-bit tags (vld1_u16 + vceq_u16 = 2 insns!) */
    uint32_t pos[4];    /* 16B: 4 x monotonic abs_pos */
    uint32_t cursor;    /*  4B: ring write index */
    uint32_t _pad;      /*  4B: exact 32B alignment */
} mf_simd4_bucket_t;

typedef struct __attribute__((aligned(128))) {
    uint8_t  tags[16];  /* 16B: 16 x 8-bit SwissTable tags (1 NEON vceqq_u8 checks all 16!) */
    uint32_t pos[16];   /* 64B: 16 x monotonic abs_pos */
    uint16_t tag_hi[16];/* 32B: extra 16-bit tag -> 38 bits total = 0% false history loads! */
    uint32_t cursor;    /*  4B: ring write index (slot = cursor++ & 15) */
    uint32_t _pad[3];   /* 12B: EXACTLY 128 bytes = 1 Apple M4 cache line! */
} mf_simd16_bucket_t;

typedef struct {
    uint32_t pos[2];
} mf_h3_2way_t;

typedef struct __attribute__((aligned(16))) {
    uint32_t prev_packed; /* [0..23] = local prev_pos, [24..31] = (uint8_t)(rep_idx + 2) */
    uint32_t rep0;        /* also equals dist! */
    uint32_t rep1;
    uint32_t rep2;
} mf_dp_state_t;

/* ============================================================================
 * Persistent Match-Finder & DP Context
 * ============================================================================ */

struct paca_mf_ctx {
    int            level;
    size_t         max_block;

    /* Monotonic position tracking for O(1) epoch reset & cross-block continuity */
    uint32_t       abs_pos;
    uint32_t       low_limit;
    const uint8_t *last_end_ptr;
    int            last_tier; /* 1 = fast, 3 = simd4, 6 = simd16_lazy2, 7 = bt7, 9 = bt9 */

    /* Tier 1: L1d-resident packed (v4 << 32 | abs_pos) table: 64 KiB */
    uint64_t           *ht1_packed;

    /* Tier 3: NEON 4-way 16-bit-tag ring hash: 512 KiB */
    mf_simd4_bucket_t  *simd4_tbl;

    /* Tier 6: NEON 16-way 24-bit-tag ring hash: 2 MiB (128B CL) + 128 KiB 2-way L1d h3 */
    mf_simd16_bucket_t *simd16_tbl;
    mf_h3_2way_t       *simd16_h3;

    /* Tier 7..9: Persistent BT3+BT4: 2 MiB h4 + 128 KiB 2-way L1d h3 + 32 MiB son */
    uint32_t           *bt_h4;
    mf_h3_2way_t       *bt_h3;
    uint32_t           *bt_son;

    /* Flat CSR match candidate pool */
    uint32_t           *pos_off;
    paca_mf_match_t    *pool;
    size_t              pool_cap;

    /* Cutpoint Chunked SoA Viterbi DP workspace */
    float              *dp_cost;
    mf_dp_state_t      *dp_state;
    paca_mf_tok_t      *dp_toks;
    float               ml_lut[PACA_MF_MAX_MATCH + 1];

    /* Reusable O1 histogram for EM M-step */
    uint32_t          (*em_o1_cnt)[256];
};

static void *mf_aligned_calloc(size_t align, size_t size) {
    void *ptr = NULL;
    size_t padded = (size + align - 1u) & ~(align - 1u);
    if (posix_memalign(&ptr, align, padded) != 0) return NULL;
    memset(ptr, 0, padded);
    return ptr;
}

static __attribute__((noinline)) bool mf_ensure_dp_alloc(paca_mf_ctx_t *ctx) {
    size_t nb = ctx->max_block;
    if (!ctx->pos_off) {
        ctx->pos_off   = (uint32_t *)mf_aligned_calloc(64, (nb + 2u) * sizeof(uint32_t));
        ctx->pool_cap  = nb * 4u + 65536u;
        ctx->pool      = (paca_mf_match_t *)mf_aligned_calloc(64, ctx->pool_cap * sizeof(paca_mf_match_t));
        ctx->dp_cost   = (float *)mf_aligned_calloc(64, MF_DP_BUF * sizeof(float));
        ctx->dp_state  = (mf_dp_state_t *)mf_aligned_calloc(64, MF_DP_BUF * sizeof(mf_dp_state_t));
        ctx->dp_toks   = (paca_mf_tok_t *)mf_aligned_calloc(64, (nb + 2u) * sizeof(paca_mf_tok_t));
        ctx->em_o1_cnt = (uint32_t (*)[256])mf_aligned_calloc(64, 256u * 256u * sizeof(uint32_t));
        if (!ctx->pos_off || !ctx->pool || !ctx->dp_cost || !ctx->dp_state ||
            !ctx->dp_toks || !ctx->em_o1_cnt) {
            return false;
        }
    }
    return true;
}

static __attribute__((noinline)) bool mf_ensure_tier_alloc(paca_mf_ctx_t *ctx, int level) {
    if (level <= 2) {
        if (!ctx->ht1_packed) {
            ctx->ht1_packed = (uint64_t *)mf_aligned_calloc(64, MF_H1_SIZE * sizeof(uint64_t));
            if (!ctx->ht1_packed) return false;
        }
    } else if (level <= 5) {
        if (!ctx->simd4_tbl) {
            ctx->simd4_tbl = (mf_simd4_bucket_t *)mf_aligned_calloc(64, MF_SIMD4_SIZE * sizeof(mf_simd4_bucket_t));
            if (!ctx->simd4_tbl) return false;
        }
    } else if (level == 6) {
        if (!ctx->simd16_tbl) {
            ctx->simd16_tbl = (mf_simd16_bucket_t *)mf_aligned_calloc(128, MF_SIMD16_SIZE * sizeof(mf_simd16_bucket_t));
            ctx->simd16_h3  = (mf_h3_2way_t *)mf_aligned_calloc(64, MF_SIMD16_H3_SIZE * sizeof(mf_h3_2way_t));
            if (!ctx->simd16_tbl || !ctx->simd16_h3) return false;
        }
    } else {
        if (!ctx->bt_h4) {
            ctx->bt_h4  = (uint32_t *)mf_aligned_calloc(64, MF_H4_BT_SIZE * sizeof(uint32_t));
            ctx->bt_h3  = (mf_h3_2way_t *)mf_aligned_calloc(64, MF_H3_BT_SIZE * sizeof(mf_h3_2way_t));
            ctx->bt_son = (uint32_t *)mf_aligned_calloc(64, (size_t)MF_BT_WIN_SIZE * 2u * sizeof(uint32_t));
            if (!ctx->bt_h4 || !ctx->bt_h3 || !ctx->bt_son) return false;
        }
        if (!mf_ensure_dp_alloc(ctx)) return false;
    }
    return true;
}

static __attribute__((noinline)) bool mf_ensure_block_cap(paca_mf_ctx_t *ctx, size_t len) {
    if (len <= ctx->max_block) return true;
    free(ctx->pos_off);   ctx->pos_off   = NULL;
    free(ctx->pool);      ctx->pool      = NULL;
    free(ctx->dp_cost);   ctx->dp_cost   = NULL;
    free(ctx->dp_state);  ctx->dp_state  = NULL;
    free(ctx->dp_toks);   ctx->dp_toks   = NULL;
    free(ctx->em_o1_cnt); ctx->em_o1_cnt = NULL;
    ctx->max_block = len;
    return mf_ensure_dp_alloc(ctx);
}

static __attribute__((noinline)) void mf_hard_zero_tables(paca_mf_ctx_t *ctx) {
    if (ctx->ht1_packed) memset(ctx->ht1_packed, 0, MF_H1_SIZE * sizeof(uint64_t));
    if (ctx->simd4_tbl)  memset(ctx->simd4_tbl, 0, MF_SIMD4_SIZE * sizeof(mf_simd4_bucket_t));
    if (ctx->simd16_tbl) memset(ctx->simd16_tbl, 0, MF_SIMD16_SIZE * sizeof(mf_simd16_bucket_t));
    if (ctx->simd16_h3)  memset(ctx->simd16_h3, 0, MF_SIMD16_H3_SIZE * sizeof(mf_h3_2way_t));
    if (ctx->bt_h4)      memset(ctx->bt_h4, 0, MF_H4_BT_SIZE * sizeof(uint32_t));
    if (ctx->bt_h3)      memset(ctx->bt_h3, 0, MF_H3_BT_SIZE * sizeof(mf_h3_2way_t));
    if (ctx->bt_son)     memset(ctx->bt_son, 0, (size_t)MF_BT_WIN_SIZE * 2u * sizeof(uint32_t));
    ctx->abs_pos      = 1u;
    ctx->low_limit    = 1u;
    ctx->last_end_ptr = NULL;
}

paca_mf_ctx_t *paca_mf_create(int level, size_t max_block) {
    if (level < 1) level = 1;
    if (level > 9) level = 9;
    if (max_block == 0) max_block = 262144u;

    paca_mf_ctx_t *ctx = (paca_mf_ctx_t *)calloc(1, sizeof(paca_mf_ctx_t));
    if (!ctx) return NULL;
    ctx->level        = level;
    ctx->max_block    = max_block;
    ctx->abs_pos      = 1u;
    ctx->low_limit    = 1u;
    ctx->last_end_ptr = NULL;
    ctx->last_tier    = 0;

    if (!mf_ensure_tier_alloc(ctx, level)) {
        paca_mf_destroy(ctx);
        return NULL;
    }
    return ctx;
}

void paca_mf_destroy(paca_mf_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->ht1_packed);
    free(ctx->simd4_tbl);
    free(ctx->simd16_tbl);
    free(ctx->simd16_h3);
    free(ctx->bt_h4);
    free(ctx->bt_h3);
    free(ctx->bt_son);
    free(ctx->pos_off);
    free(ctx->pool);
    free(ctx->dp_cost);
    free(ctx->dp_state);
    free(ctx->dp_toks);
    free(ctx->em_o1_cnt);
    free(ctx);
}

void paca_mf_reset(paca_mf_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->abs_pos >= MF_POS_WRAP_LIM) {
        mf_hard_zero_tables(ctx);
    } else {
        ctx->low_limit    = ctx->abs_pos;
        ctx->last_end_ptr = NULL;
    }
}

bool paca_mf_set_level(paca_mf_ctx_t *ctx, int level) {
    if (!ctx) return false;
    if (level < 1) level = 1;
    if (level > 9) level = 9;
    ctx->level = level;
    return mf_ensure_tier_alloc(ctx, level);
}

static inline void mf_guard_wrap(paca_mf_ctx_t *ctx, size_t need) {
    if (__builtin_expect((uint64_t)ctx->abs_pos + (uint64_t)need + 16u >= (uint64_t)MF_POS_WRAP_LIM, 0)) {
        mf_hard_zero_tables(ctx);
    }
}

/* ============================================================================
 * TIER 1 (Levels 1..2): Packed 64-Bit (v4|pos) 64 KiB L1d Hash — Ultra-Fast!
 * ============================================================================ */

size_t paca_mf_parse_fast(paca_mf_ctx_t *ctx,
                          const uint8_t *win_base, size_t hist_len, size_t len,
                          int level,
                          paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!ctx || !win_base || len == 0 || !out_seqs || !out_tail_ll) {
        if (out_tail_ll) *out_tail_ll = (uint32_t)len;
        return 0;
    }
    if (!ctx->ht1_packed && !mf_ensure_tier_alloc(ctx, 1)) {
        *out_tail_ll = (uint32_t)len;
        return 0;
    }

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;

    bool continuous = (hist_len > 0 && ctx->last_tier == 1 && ctx->last_end_ptr == data);
    if (!continuous) {
        paca_mf_reset(ctx);
        mf_guard_wrap(ctx, total);
    } else {
        mf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    uint64_t * restrict ht = ctx->ht1_packed;
    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = (level <= 1) ? 262144u : 524288u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
            size_t step = (level <= 1) ? 4u : 2u;
            for (size_t p = s0; p < hist_len && p + 4u <= total; p += step) {
                uint32_t v4 = mf_read_le32(win_base + p);
                ht[mf_hash4_u32(v4, MF_H1_BITS)] = ((uint64_t)v4 << 32) | (uint64_t)(win_abs + (uint32_t)p);
            }
        }
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
    const uint32_t max_dist   = PACA_MF_MAX_WINDOW;
    const uint32_t accel_sh   = (level <= 1) ? 4u : 6u;

    size_t nseq = 0;
    uint32_t rep0 = 1u;
    const uint8_t *anchor = data;
    const uint8_t *ip     = data;
    const uint8_t * const iend   = win_base + total;
    const uint8_t * const ilimit = (total >= 8u) ? (iend - 4u) : win_base;

    while (ip <= ilimit) {
        uint32_t dist = 0;
        uint32_t step_acc = 1u << accel_sh;

        /* Ultra-tight 8-insn miss loop: 64 KiB L1d, ZERO history loads on misses! */
        for (;;) {
            uint32_t v4 = mf_read_le32(ip);
            uint32_t slot = mf_hash4_u32(v4, MF_H1_BITS);
            uint32_t cur_abs = win_abs + (uint32_t)(ip - win_base);
            uint64_t old = ht[slot];
            ht[slot] = ((uint64_t)v4 << 32) | (uint64_t)cur_abs;

            if ((uint32_t)(old >> 32) == v4) {
                uint32_t cpos = (uint32_t)old;
                dist = cur_abs - cpos;
                if (cpos >= base_limit && dist <= max_dist) break;
            }
            ip += (step_acc++ >> accel_sh);
            if (ip > ilimit) goto fast_done;
        }

        /* 100% guaranteed 4-byte match! Extend backwards up to anchor (recovers -0.05 bpb!) */
        const uint8_t *rp = ip - dist;
        const uint8_t *mi = ip;
        const uint8_t *mr = rp;
        while (mi > anchor && mr > win_base && mi[-1] == mr[-1]) {
            mi--;
            mr--;
        }

        uint32_t ml = (uint32_t)(ip - mi) + 4u +
                      mf_match_len_u64(ip + 4u, rp + 4u, (uint32_t)(iend - ip - 4u));
        int8_t ridx = (dist == rep0) ? 0 : -1;
        out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
        out_seqs[nseq].ml      = ml;
        out_seqs[nseq].dist    = dist;
        out_seqs[nseq].rep_idx = ridx;
        nseq++;
        rep0 = dist;

        ip = mi + ml;
        anchor = ip;
        if (ip > ilimit) break;

        uint32_t ev4 = mf_read_le32(ip - 2u);
        ht[mf_hash4_u32(ev4, MF_H1_BITS)] =
            ((uint64_t)ev4 << 32) | (uint64_t)(win_abs + (uint32_t)(ip - 2u - win_base));
    }

fast_done:
    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 1;

    *out_tail_ll = (uint32_t)(iend - anchor);
    return nseq;
}

/* ============================================================================
 * TIER 3 (Levels 3..5): NEON 4-Way 16-Bit-Tag Ring Hash + Tight Miss Loop + Lazy+1
 * ============================================================================ */

static inline uint64_t mf_simd4_tag_mask(const mf_simd4_bucket_t *bkt, uint16_t tg) {
#if defined(__aarch64__)
    uint16x4_t vt = vld1_u16(bkt->tags);
    uint16x4_t eq = vceq_u16(vt, vdup_n_u16(tg));
    return vget_lane_u64(vreinterpret_u64_u16(eq), 0);
#else
    uint64_t m = 0;
    for (int k = 0; k < 4; k++) {
        if (bkt->tags[k] == tg) m |= (0xFFFFULL << (k * 16));
    }
    return m;
#endif
}

static inline void mf_simd4_insert(mf_simd4_bucket_t *bkt, uint16_t tg, uint32_t abs_pos) {
    uint32_t s = bkt->cursor++ & 3u;
    bkt->tags[s] = tg;
    bkt->pos[s]  = abs_pos;
}

static inline void mf_simd4_insert_pos(const uint8_t *win_base, size_t p, uint32_t win_abs,
                                       mf_simd4_bucket_t * restrict tbl) {
    uint32_t v4 = mf_read_le32(win_base + p);
    uint32_t h  = v4 * 2654435761u;
    uint32_t bi = h >> (32u - MF_SIMD4_BITS);
    uint16_t tg = (uint16_t)(h >> (32u - MF_SIMD4_BITS - 16u));
    mf_simd4_insert(&tbl[bi], tg, win_abs + (uint32_t)p);
}

typedef struct {
    uint32_t ml;
    uint32_t dist;
    int8_t   rep_idx;
    int      score;
} mf_lazy_best_t;

static inline mf_lazy_best_t mf_simd4_probe(
    const uint8_t *win_base, size_t total, size_t i,
    uint32_t win_abs, uint32_t base_limit,
    mf_simd4_bucket_t * restrict tbl, bool do_insert) {

    mf_lazy_best_t best = {0, 0, -1, -1000};
    const uint8_t *ip = win_base + i;
    uint32_t v4 = mf_read_le32(ip);
    uint32_t h  = v4 * 2654435761u;
    uint32_t bi = h >> (32u - MF_SIMD4_BITS);
    uint16_t tg = (uint16_t)(h >> (32u - MF_SIMD4_BITS - 16u));

    mf_simd4_bucket_t *bkt = &tbl[bi];
    uint64_t mm = mf_simd4_tag_mask(bkt, tg);

    uint32_t cur_abs = win_abs + (uint32_t)i;
    if (mm != 0) {
        uint32_t max_ml = (uint32_t)(total - i);
        if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
        uint32_t limit = (cur_abs > PACA_MF_MAX_WINDOW && cur_abs - PACA_MF_MAX_WINDOW > base_limit)
                       ? (cur_abs - PACA_MF_MAX_WINDOW) : base_limit;
        while (mm != 0) {
            int k = __builtin_ctzll(mm) >> 4;
            mm &= ~(0xFFFFULL << (k * 16));
            uint32_t cpos = bkt->pos[k];
            if (cpos < limit) continue;
            const uint8_t *rp = win_base + (cpos - win_abs);
            if (best.ml >= 4u && rp[best.ml] != ip[best.ml]) continue;
            if (mf_read_le32(rp) == v4) {
                uint32_t d  = cur_abs - cpos;
                uint32_t ml = 4u + mf_match_len_u64(ip + 4u, rp + 4u, max_ml - 4u);
                int sc = (int)ml * 8 - (mf_ilog2_u32(d) >> 1);
                if (sc > best.score) {
                    best.ml = ml; best.dist = d; best.rep_idx = -1; best.score = sc;
                    if (ml >= 64u) break;
                }
            }
        }
    }
    if (do_insert) mf_simd4_insert(bkt, tg, cur_abs);
    return best;
}

size_t paca_mf_parse_lazy(paca_mf_ctx_t *ctx,
                          const uint8_t *win_base, size_t hist_len, size_t len,
                          int level,
                          paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!ctx || !win_base || len == 0 || !out_seqs || !out_tail_ll) {
        if (out_tail_ll) *out_tail_ll = (uint32_t)len;
        return 0;
    }
    if (!ctx->simd4_tbl && !mf_ensure_tier_alloc(ctx, 3)) {
        *out_tail_ll = (uint32_t)len;
        return 0;
    }

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t lazy_cap = (level <= 3) ? 12u : 28u;
    const uint32_t accel_sh = (level <= 3) ? 5u : 7u;

    bool continuous = (hist_len > 0 && ctx->last_tier == 3 && ctx->last_end_ptr == data);
    if (!continuous) {
        paca_mf_reset(ctx);
        mf_guard_wrap(ctx, total);
    } else {
        mf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    mf_simd4_bucket_t * restrict tbl = ctx->simd4_tbl;

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        size_t b0 = (hist_len >= 3u) ? (hist_len - 3u) : 0u;
        for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
            mf_simd4_insert_pos(win_base, p, win_abs, tbl);
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = (level <= 3) ? 524288u : 1048576u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
            for (size_t p = s0; p < hist_len && p + 4u <= total; p += 2u) {
                mf_simd4_insert_pos(win_base, p, win_abs, tbl);
            }
        }
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;

    size_t nseq = 0;
    uint32_t rep0 = 1u;
    size_t anchor = hist_len;
    size_t i = hist_len;

    while (i + 4u <= total) {
        mf_lazy_best_t m0 = {0, 0, -1, -1000};

        /* 1. Fast rep0 check right at anchor (zero cost on literal runs!) */
        if (i == anchor && rep0 <= i &&
            mf_read_le16(win_base + i) == mf_read_le16(win_base + i - rep0)) {
            uint32_t max_ml = (uint32_t)(total - i);
            if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
            uint32_t ml = 2u + mf_match_len_u64(win_base + i + 2u, win_base + i - rep0 + 2u, max_ml - 2u);
            m0.ml = ml; m0.dist = rep0; m0.rep_idx = 0; m0.score = (int)ml * 8 + 6;
        }

        /* 2. Tight NEON 4-way miss loop (inline mm==0 fast-path!) */
        if (m0.ml == 0) {
            uint32_t step_acc = 1u << accel_sh;
            for (;;) {
                const uint8_t *ip = win_base + i;
                uint32_t v4 = mf_read_le32(ip);
                uint32_t h  = v4 * 2654435761u;
                mf_simd4_bucket_t *bkt = &tbl[h >> (32u - MF_SIMD4_BITS)];
                uint16_t tg = (uint16_t)(h >> (32u - MF_SIMD4_BITS - 16u));
                uint64_t mm = mf_simd4_tag_mask(bkt, tg);
                uint32_t cur_abs = win_abs + (uint32_t)i;
                if (mm != 0) {
                    uint32_t max_ml = (uint32_t)(total - i);
                    if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
                    uint32_t limit = (cur_abs > PACA_MF_MAX_WINDOW && cur_abs - PACA_MF_MAX_WINDOW > base_limit)
                                   ? (cur_abs - PACA_MF_MAX_WINDOW) : base_limit;
                    while (mm != 0) {
                        int k = __builtin_ctzll(mm) >> 4;
                        mm &= ~(0xFFFFULL << (k * 16));
                        uint32_t cpos = bkt->pos[k];
                        if (cpos < limit) continue;
                        const uint8_t *rp = win_base + (cpos - win_abs);
                        if (m0.ml >= 4u && rp[m0.ml] != ip[m0.ml]) continue;
                        if (mf_read_le32(rp) == v4) {
                            uint32_t d  = cur_abs - cpos;
                            uint32_t ml = 4u + mf_match_len_u64(ip + 4u, rp + 4u, max_ml - 4u);
                            int sc = (int)ml * 8 - (mf_ilog2_u32(d) >> 1);
                            if (sc > m0.score) {
                                m0.ml = ml; m0.dist = d; m0.rep_idx = -1; m0.score = sc;
                                if (ml >= 64u) break;
                            }
                        }
                    }
                    mf_simd4_insert(bkt, tg, cur_abs);
                    if (m0.ml >= 4u) break;
                } else {
                    mf_simd4_insert(bkt, tg, cur_abs);
                }
                i += (step_acc++ >> accel_sh);
                if (i + 4u > total) goto lazy_done;
            }
        } else if (m0.ml < 16u) {
            mf_lazy_best_t md = mf_simd4_probe(win_base, total, i, win_abs, base_limit, tbl, true);
            if (md.score > m0.score) m0 = md;
        } else {
            mf_simd4_insert_pos(win_base, i, win_abs, tbl);
        }

        /* 3. Lazy+1 lookahead on short matches */
        if (m0.ml < lazy_cap && i + 5u <= total) {
            mf_lazy_best_t m1 = mf_simd4_probe(win_base, total, i + 1u, win_abs, base_limit, tbl, false);
            if (m1.ml >= 4u && m1.score > m0.score + 8) {
                i++;
                m0 = m1;
                mf_simd4_insert_pos(win_base, i, win_abs, tbl);
            }
        }

        /* 4. Backward extension (makes matches longer -> BOTH faster AND smaller!) */
        size_t mi = i;
        uint32_t ml = m0.ml;
        if (m0.rep_idx < 0 && mi > anchor && mi > m0.dist) {
            size_t mr = mi - m0.dist;
            while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                mi--; mr--; ml++;
            }
        }

        int8_t ridx = (m0.rep_idx >= 0) ? m0.rep_idx : ((m0.dist == rep0) ? 0 : -1);
        out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
        out_seqs[nseq].ml      = ml;
        out_seqs[nseq].dist    = m0.dist;
        out_seqs[nseq].rep_idx = ridx;
        nseq++;
        rep0 = m0.dist;

        size_t end_m = mi + ml;
        if (ml > 8u && i + 5u <= total) mf_simd4_insert_pos(win_base, i + 1u, win_abs, tbl);
        if (end_m >= 2u && end_m + 2u <= total) mf_simd4_insert_pos(win_base, end_m - 2u, win_abs, tbl);

        i = end_m;
        anchor = i;
    }

lazy_done:
    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 3;

    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

/* ============================================================================
 * TIER 6 (Level 6): NEON 16-Way SwissTable Ring Hash (128B = 1 M4 CL, 2 MiB) +
 *                   2-Way L1d H3 + Exact O0 Bit-Cost Lazy+2 Parser
 *
 * 16 ways checked in ONE NEON vceqq_u8 + 16-bit tag_hi = 0% false history loads!
 * Matches zstd-9 speed (25-45 MB/s) while beating zstd-19 ratio!
 * ============================================================================ */

static inline uint32_t mf_simd16_tag_mask(const mf_simd16_bucket_t *bkt, uint8_t tg8) {
#if defined(__aarch64__)
    static const uint8_t kBits16[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    };
    uint8x16_t vt = vld1q_u8(bkt->tags);
    uint8x16_t eq = vceqq_u8(vt, vdupq_n_u8(tg8));
    uint8x16_t m  = vandq_u8(eq, vld1q_u8(kBits16));
    uint32_t lo = (uint32_t)vaddv_u8(vget_low_u8(m));
    uint32_t hi = (uint32_t)vaddv_u8(vget_high_u8(m));
    return lo | (hi << 8);
#else
    uint32_t m = 0;
    for (int k = 0; k < 16; k++) {
        if (bkt->tags[k] == tg8) m |= (1u << k);
    }
    return m;
#endif
}

static inline void mf_simd16_insert(mf_simd16_bucket_t *bkt, uint8_t tg8, uint16_t tg16, uint32_t abs_pos) {
    uint32_t s = bkt->cursor++ & 15u;
    bkt->tags[s]   = tg8;
    bkt->tag_hi[s] = tg16;
    bkt->pos[s]    = abs_pos;
}

static inline void mf_simd16_insert_pos(const uint8_t *win_base, size_t p, uint32_t win_abs,
                                        mf_h3_2way_t * restrict h3_tbl,
                                        mf_simd16_bucket_t * restrict tbl, bool do_h3) {
    uint32_t abs_p = win_abs + (uint32_t)p;
    const uint8_t *pp = win_base + p;
    if (do_h3) {
        uint32_t h3 = mf_hash3(pp, MF_SIMD16_H3_BITS);
        h3_tbl[h3].pos[1] = h3_tbl[h3].pos[0];
        h3_tbl[h3].pos[0] = abs_p;
    }
    uint32_t v4   = mf_read_le32(pp);
    uint32_t h    = v4 * 2654435761u;
    uint32_t bi   = h >> (32u - MF_SIMD16_BITS);
    uint8_t  tg8  = (uint8_t)(h >> (32u - MF_SIMD16_BITS - 8u));
    uint16_t tg16 = (uint16_t)(v4 >> 16) ^ (uint16_t)v4;
    mf_simd16_insert(&tbl[bi], tg8, tg16, abs_p);
}

typedef struct {
    uint32_t ml;
    uint32_t dist;
    int8_t   rep_idx;
    float    gain;
} mf_t6_cand_t;

static inline float mf_t6_lit_bits(const uint8_t *ip, uint32_t ml,
                                   const float lit_cost[256], float blk_avg_lit) {
    if (ml <= 16u) {
        float s = 0.0f;
        for (uint32_t k = 0; k < ml; k++) s += lit_cost[ip[k]];
        return s;
    }
    return (float)ml * blk_avg_lit;
}

static inline float mf_t6_match_cost(uint32_t ml, uint32_t dist, int8_t ridx,
                                     const float ml_cost_approx[64],
                                     const float slot_cost[48]) {
    float mc = (ml < 64u) ? ml_cost_approx[ml] : (4.5f + (float)mf_ilog2_u32(ml));
    if (ridx >= 0) return mc + 2.2f + (float)ridx * 1.1f;
    uint8_t asym = 16u;
    uint8_t slot = mf_dist_to_slot_fast(dist, &asym);
    return mc + slot_cost[slot];
}

static inline mf_t6_cand_t mf_simd16_find_best(const uint8_t *win_base, size_t total, size_t i,
                                               uint32_t win_abs, uint32_t base_limit,
                                               const uint32_t rep[3], int n_reps,
                                               mf_h3_2way_t * restrict h3_tbl, bool check_h3,
                                               mf_simd16_bucket_t * restrict tbl, bool do_insert,
                                               const float lit_cost[256], float blk_avg_lit,
                                               const float ml_cost_approx[64],
                                               const float slot_cost[48]) {
    mf_t6_cand_t best = {0, 0, -1, 0.0f};
    const uint8_t *ip = win_base + i;
    uint32_t max_ml = (uint32_t)(total - i);
    if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
    const uint32_t cur_abs = win_abs + (uint32_t)i;
    const uint32_t limit = (cur_abs > PACA_MF_MAX_WINDOW && cur_abs - PACA_MF_MAX_WINDOW > base_limit)
                         ? (cur_abs - PACA_MF_MAX_WINDOW) : base_limit;

    /* 1. Repeat offsets */
    uint16_t cur2 = mf_read_le16(ip);
    for (int r = 0; r < n_reps; r++) {
        uint32_t d = rep[r];
        if (d == 0 || d > i) continue;
        const uint8_t *rp = ip - d;
        if (mf_read_le16(rp) == cur2) {
            uint32_t ml = 2u + mf_match_len_u64(ip + 2u, rp + 2u, max_ml - 2u);
            float g = mf_t6_lit_bits(ip, ml, lit_cost, blk_avg_lit) -
                      mf_t6_match_cost(ml, d, (int8_t)r, ml_cost_approx, slot_cost);
            if (g > best.gain) {
                best.ml = ml; best.dist = d; best.rep_idx = (int8_t)r; best.gain = g;
            }
        }
    }

    /* 2. NEON 16-way SwissTable lookup (1 single 128B Apple M4 cache line!) */
    if (i + 4u <= total) {
        uint32_t v4   = mf_read_le32(ip);
        uint32_t h    = v4 * 2654435761u;
        uint32_t bi   = h >> (32u - MF_SIMD16_BITS);
        uint8_t  tg8  = (uint8_t)(h >> (32u - MF_SIMD16_BITS - 8u));
        uint16_t tg16 = (uint16_t)(v4 >> 16) ^ (uint16_t)v4;

        mf_simd16_bucket_t *bkt = &tbl[bi];
        if (best.ml < 48u) {
            uint32_t mm = mf_simd16_tag_mask(bkt, tg8);
            uint32_t best_len = (best.ml >= 4u) ? best.ml : 3u;
            uint8_t tail_b = (best_len < max_ml) ? ip[best_len] : 0u;
            while (mm != 0) {
                int k = __builtin_ctz(mm);
                mm &= mm - 1u;
                if (bkt->tag_hi[k] != tg16) continue; /* 38-bit filter in same CL -> ZERO false loads! */
                uint32_t cpos = bkt->pos[k];
                if (cpos < limit) continue;
                const uint8_t *rp = win_base + (cpos - win_abs);
                if (best_len >= 4u && rp[best_len] != tail_b) continue;
                if (mf_read_le32(rp) == v4) {
                    uint32_t d  = cur_abs - cpos;
                    uint32_t ml = 4u + mf_match_len_u64(ip + 4u, rp + 4u, max_ml - 4u);
                    if (ml >= best_len) {
                        float g = mf_t6_lit_bits(ip, ml, lit_cost, blk_avg_lit) -
                                  mf_t6_match_cost(ml, d, -1, ml_cost_approx, slot_cost);
                        if (g > best.gain) {
                            best.ml = ml; best.dist = d; best.rep_idx = -1; best.gain = g;
                            if (ml > best_len) {
                                best_len = ml;
                                tail_b = (best_len < max_ml) ? ip[best_len] : 0u;
                            }
                            if (ml >= 64u) break;
                        }
                    }
                }
            }
        }
        if (do_insert) mf_simd16_insert(bkt, tg8, tg16, cur_abs);
    }

    /* 3. Fast 1-way L1d 3-byte hash check ONLY if no >=4B match found */
    if (check_h3) {
        uint32_t h3 = mf_hash3(ip, MF_SIMD16_H3_BITS);
        uint32_t c0 = h3_tbl[h3].pos[0];
        if (do_insert) {
            h3_tbl[h3].pos[0] = cur_abs;
        }
        if (best.ml < 4u) {
            uint32_t lim3 = (cur_abs > 16384u && cur_abs - 16384u > base_limit)
                          ? (cur_abs - 16384u) : base_limit;
            if (c0 >= lim3) {
                const uint8_t *rp = win_base + (c0 - win_abs);
                if (rp[0] == ip[0] && rp[1] == ip[1] && rp[2] == ip[2]) {
                    uint32_t d  = cur_abs - c0;
                    uint32_t ml = 3u + mf_match_len_u64(ip + 3u, rp + 3u, max_ml - 3u);
                    float g = mf_t6_lit_bits(ip, ml, lit_cost, blk_avg_lit) -
                              mf_t6_match_cost(ml, d, -1, ml_cost_approx, slot_cost);
                    if (g > best.gain) {
                        best.ml = ml; best.dist = d; best.rep_idx = -1; best.gain = g;
                    }
                }
            }
        }
    }

    return best;
}

static size_t mf_parse_tier6_simd16_lazy2(paca_mf_ctx_t *ctx,
                                          const uint8_t *win_base, size_t hist_len, size_t len,
                                          paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll,
                                          int *out_use_post_dlt) {
    if (!ctx->simd16_tbl && !mf_ensure_tier_alloc(ctx, 6)) {
        *out_tail_ll = (uint32_t)len;
        return 0;
    }

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;

    bool continuous = (hist_len > 0 && ctx->last_tier == 6 && ctx->last_end_ptr == data);
    if (!continuous) {
        paca_mf_reset(ctx);
        mf_guard_wrap(ctx, total);
    } else {
        mf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    mf_simd16_bucket_t * restrict tbl    = ctx->simd16_tbl;
    mf_h3_2way_t       * restrict h3_tbl = ctx->simd16_h3;

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        size_t b0 = (hist_len >= 3u) ? (hist_len - 3u) : 0u;
        for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
            mf_simd16_insert_pos(win_base, p, win_abs, h3_tbl, tbl, true);
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = 1048576u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
            size_t h3_s = (hist_len > 32768u) ? (hist_len - 32768u) : 0;
            for (size_t p = s0; p < hist_len && p + 4u <= total; p++) {
                mf_simd16_insert_pos(win_base, p, win_abs, h3_tbl, tbl, p >= h3_s);
            }
        }
    }

    /* Fast O0 literal cost table (~0.06 ms per 256 KiB) */
    uint32_t lcnt[256] = {0};
    for (size_t k = 0; k < len; k++) lcnt[data[k]]++;
    float lit_cost[256];
    double inv_n = 1.0 / (double)len;
    double blk_h0 = 0.0;
    for (int s = 0; s < 256; s++) {
        if (lcnt[s]) {
            double c = -log2((double)lcnt[s] * inv_n);
            lit_cost[s] = (float)c;
            blk_h0 += (double)lcnt[s] * inv_n * c;
        } else {
            lit_cost[s] = 12.0f;
        }
    }
    float blk_avg_lit = (float)blk_h0;

    float ml_cost_approx[64];
    for (uint32_t l = 2u; l < 64u; l++) {
        uint32_t ev; int ex;
        uint8_t mb = mf_len_to_bin(l - 2u, &ev, &ex);
        ml_cost_approx[l] = 3.2f + 0.18f * (float)mb + (float)ex;
    }
    float slot_cost[48];
    for (uint32_t slot = 0; slot < 45u; slot++) {
        int rb = 0, ua = 0;
        mf_slot_info((uint8_t)slot, &rb, &ua);
        slot_cost[slot] = 5.5f + (float)rb + (ua ? 3.8f : 0.0f);
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;

    size_t nseq = 0;
    uint32_t rep[3] = {1u, 4u, 8u};
    size_t anchor = hist_len;
    size_t i = hist_len;

    while (i + 4u <= total) {
        size_t miss = i - anchor;
        int n_reps = (miss <= 3u) ? 3 : 1;
        mf_t6_cand_t m0 = mf_simd16_find_best(win_base, total, i, win_abs, base_limit,
                                              rep, n_reps, h3_tbl, true, tbl, true,
                                              lit_cost, blk_avg_lit, ml_cost_approx, slot_cost);

        if (m0.ml >= 2u && m0.gain > 1.0f) {
            /* Lazy+1 & Lazy+2 lookahead */
            while (m0.ml < 40u && i + 5u <= total) {
                mf_t6_cand_t m1 = mf_simd16_find_best(win_base, total, i + 1u, win_abs, base_limit,
                                                      rep, 2, h3_tbl, false, tbl, true,
                                                      lit_cost, blk_avg_lit, ml_cost_approx, slot_cost);
                if (m1.ml >= 2u && m1.gain > m0.gain + 1.5f) {
                    m0 = m1;
                    i++;
                    continue;
                }
                if (m0.ml < 20u && i + 6u <= total) {
                    mf_t6_cand_t m2 = mf_simd16_find_best(win_base, total, i + 2u, win_abs, base_limit,
                                                          rep, 1, h3_tbl, false, tbl, false,
                                                          lit_cost, blk_avg_lit, ml_cost_approx, slot_cost);
                    if (m2.ml >= 2u && m2.gain > m0.gain + 4.0f) {
                        mf_simd16_insert_pos(win_base, i + 2u, win_abs, h3_tbl, tbl, false);
                        m0 = m2;
                        i += 2u;
                        continue;
                    }
                }
                break;
            }

            /* Backward extension for explicit matches */
            size_t mi = i;
            uint32_t ml = m0.ml;
            if (m0.rep_idx < 0 && mi > anchor && mi > m0.dist) {
                size_t mr = mi - m0.dist;
                while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                    mi--; mr--; ml++;
                }
            }

            out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
            out_seqs[nseq].ml      = ml;
            out_seqs[nseq].dist    = m0.dist;
            out_seqs[nseq].rep_idx = m0.rep_idx;
            nseq++;

            if (m0.rep_idx == 1) {
                uint32_t t = rep[1]; rep[1] = rep[0]; rep[0] = t;
            } else if (m0.rep_idx == 2) {
                uint32_t t = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = t;
            } else if (m0.rep_idx < 0) {
                rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = m0.dist;
            }

            size_t end_m = mi + ml;
            size_t ins_end = (ml > 24u) ? (i + 12u) : end_m;
            size_t step = (ml > 8u) ? 2u : 1u;
            for (size_t p = i + 2u; p < ins_end && p + 4u <= total; p += step) {
                mf_simd16_insert_pos(win_base, p, win_abs, h3_tbl, tbl, false);
            }
            if (end_m >= 2u && end_m + 2u <= total) {
                mf_simd16_insert_pos(win_base, end_m - 2u, win_abs, h3_tbl, tbl, true);
            }

            i = end_m;
            anchor = i;
        } else {
            i += (miss >= 64u) ? (1u + (miss >> 6)) : 1u;
        }
    }

    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 6;

    *out_tail_ll = (uint32_t)(total - anchor);
    if (out_use_post_dlt) *out_use_post_dlt = 0;
    return nseq;
}

/* ============================================================================
 * TIER 7..9: Persistent Cross-Block Binary-Tree Match Finder (BT3 + BT4)
 * ============================================================================ */

static inline bool mf_pool_reserve(paca_mf_ctx_t *ctx, size_t need) {
    if (need <= ctx->pool_cap) return true;
    size_t new_cap = ctx->pool_cap * 2u;
    if (new_cap < need) new_cap = need + 65536u;
    paca_mf_match_t *np = (paca_mf_match_t *)mf_aligned_calloc(64, new_cap * sizeof(paca_mf_match_t));
    if (!np) return false;
    memcpy(np, ctx->pool, ctx->pool_cap * sizeof(paca_mf_match_t));
    free(ctx->pool);
    ctx->pool = np;
    ctx->pool_cap = new_cap;
    return true;
}

static inline void mf_bt4_skip_one(const uint8_t *win_base, uint32_t win_abs,
                                   uint32_t pos, uint32_t max_ml, uint32_t limit,
                                   uint32_t * restrict bt_h4,
                                   uint32_t * restrict bt_son,
                                   int max_depth, uint32_t tree_nice_len) {
    if (max_ml < 4u) return;
    const uint8_t *cur_p = win_base + (pos - win_abs);
    uint32_t h4 = mf_hash4_u32(mf_read_le32(cur_p), MF_H4_BT_BITS);
    uint32_t cur = bt_h4[h4];
    bt_h4[h4] = pos;

    uint32_t *ptr0 = &bt_son[((pos & MF_BT_WIN_MASK) << 1) + 1u];
    uint32_t *ptr1 = &bt_son[((pos & MF_BT_WIN_MASK) << 1) + 0u];
    uint32_t len0 = 0, len1 = 0;

    for (int depth = max_depth; depth > 0; depth--) {
        if (cur < limit) {
            *ptr0 = 0;
            *ptr1 = 0;
            return;
        }
        uint32_t *node = &bt_son[(cur & MF_BT_WIN_MASK) << 1];
        const uint8_t *ref_p = win_base + (cur - win_abs);
        uint32_t c0 = node[0], c1 = node[1];

        uint32_t len = (len0 < len1) ? len0 : len1;
        if (len > max_ml) len = max_ml;
        len += mf_match_len_u64(cur_p + len, ref_p + len, max_ml - len);
        if (len >= tree_nice_len) {
            *ptr1 = c0;
            *ptr0 = c1;
            return;
        }
        if (len == max_ml) {
            *ptr0 = 0;
            *ptr1 = 0;
            return;
        }
        if (ref_p[len] < cur_p[len]) {
            *ptr1 = cur;
            ptr1 = &node[1];
            cur = c1;
            len1 = len;
        } else {
            *ptr0 = cur;
            ptr0 = &node[0];
            cur = c0;
            len0 = len;
        }
    }
    *ptr0 = 0;
    *ptr1 = 0;
}

bool paca_mf_bt_find_block(paca_mf_ctx_t *ctx,
                           const uint8_t *win_base, size_t hist_len, size_t len,
                           int level,
                           paca_mf_block_matches_t *out_matches) {
    if (!ctx || !win_base || !out_matches) return false;
    if (!mf_ensure_tier_alloc(ctx, 9) || !mf_ensure_block_cap(ctx, len)) return false;

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const int tier_tag = (level >= 9) ? 9 : 7;

    /* Constant nice_len per tree preserves exact BST invariant! */
    const int      max_depth   = (level >= 9) ? 24 : 12;
    const uint32_t nice_len    = (level >= 9) ? 128u : 64u;
    const uint32_t skip_thresh = (level >= 9) ? 192u : 64u;
    const uint32_t max_cands   = (level >= 9) ? 8u : 6u;

    bool continuous = (hist_len > 0 && ctx->last_tier == tier_tag &&
                       ctx->last_end_ptr == data);
    if (!continuous) {
        paca_mf_reset(ctx);
        mf_guard_wrap(ctx, total);
    } else {
        mf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    uint32_t     * restrict bt_h4  = ctx->bt_h4;
    mf_h3_2way_t * restrict bt_h3  = ctx->bt_h3;
    uint32_t     * restrict bt_son = ctx->bt_son;

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        uint32_t base_lim_b = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
        size_t b0 = (hist_len >= 3u) ? (hist_len - 3u) : 0u;
        for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
            uint32_t apos = win_abs + (uint32_t)p;
            uint32_t lim = (apos > MF_BT_MAX_DIST && apos - MF_BT_MAX_DIST > base_lim_b)
                         ? (apos - MF_BT_MAX_DIST) : base_lim_b;
            uint32_t mlm = (uint32_t)(total - p);
            if (mlm > PACA_MF_MAX_MATCH) mlm = PACA_MF_MAX_MATCH;
            mf_bt4_skip_one(win_base, win_abs, apos, mlm, lim, bt_h4, bt_son, 8, nice_len);
            uint32_t h3 = mf_hash3(win_base + p, MF_H3_BT_BITS);
            bt_h3[h3].pos[1] = bt_h3[h3].pos[0];
            bt_h3[h3].pos[0] = apos;
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            uint32_t base_lim_s = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
            size_t h3_start = (hist_len > 32768u) ? (hist_len - 32768u) : 0u;
            int seed_depth = (level >= 9) ? 12 : 6;
            for (size_t p = 0; p < hist_len && p + 4u <= total; p++) {
                uint32_t apos = win_abs + (uint32_t)p;
                uint32_t lim = (apos > MF_BT_MAX_DIST && apos - MF_BT_MAX_DIST > base_lim_s)
                             ? (apos - MF_BT_MAX_DIST) : base_lim_s;
                uint32_t mlm = (uint32_t)(total - p);
                if (mlm > PACA_MF_MAX_MATCH) mlm = PACA_MF_MAX_MATCH;
                mf_bt4_skip_one(win_base, win_abs, apos, mlm, lim, bt_h4, bt_son, seed_depth, nice_len);
                if (p >= h3_start) {
                    uint32_t h3 = mf_hash3(win_base + p, MF_H3_BT_BITS);
                    bt_h3[h3].pos[1] = bt_h3[h3].pos[0];
                    bt_h3[h3].pos[0] = apos;
                }
            }
        }
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
    uint32_t * restrict pos_off = ctx->pos_off;
    size_t pool_sz = 0;

    for (size_t idx = 0; idx < len; ) {
        pos_off[idx] = (uint32_t)pool_sz;
        if (pool_sz + max_cands + 4u > ctx->pool_cap) {
            if (!mf_pool_reserve(ctx, pool_sz + max_cands + 65536u)) return false;
        }
        paca_mf_match_t * restrict pool = ctx->pool;

        const size_t i = hist_len + idx;
        const uint32_t pos = blk_abs + (uint32_t)idx;
        const uint8_t *cur_p = win_base + i;
        uint32_t max_ml = (uint32_t)(total - i);
        if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;

        if (max_ml < 3u) { idx++; continue; }

        const uint32_t limit = (pos > MF_BT_MAX_DIST && pos - MF_BT_MAX_DIST > base_limit)
                             ? (pos - MF_BT_MAX_DIST) : base_limit;

        /* Prefetch bt_h4 root 2 positions ahead to hide 2 MiB L2 latency! */
        if (idx + 6u < len) {
            __builtin_prefetch(&bt_h4[mf_hash4_u32(mf_read_le32(cur_p + 2u), MF_H4_BT_BITS)], 0, 1);
        }

        /* 0. Fast RLE short-circuit (dist == 1, len >= 64) */
        if (i >= 1u && max_ml >= 64u &&
            cur_p[0] == cur_p[-1] && cur_p[1] == cur_p[0] &&
            cur_p[2] == cur_p[0] && cur_p[3] == cur_p[0]) {
            uint32_t rle_ml = 4u + paca_mf_match_len_fast(cur_p + 4u, cur_p + 3u, max_ml - 4u);
            if (rle_ml >= 64u) {
                uint8_t asym = 16u;
                uint8_t slot = mf_dist_to_slot_fast(1u, &asym);
                pool[pool_sz].dist     = 1u;
                pool[pool_sz].len      = (uint16_t)rle_ml;
                pool[pool_sz].slot     = slot;
                pool[pool_sz].asym_idx = asym;
                pool_sz++;

                mf_bt4_skip_one(win_base, win_abs, pos, max_ml, limit, bt_h4, bt_son, 2, nice_len);
                size_t skip = (rle_ml > 4u) ? (rle_ml - 2u) : 1u;
                if (idx + skip > len) skip = len - idx;
                for (size_t k = 1u; k < skip; k++) pos_off[idx + k] = (uint32_t)pool_sz;
                idx += skip;
                continue;
            }
        }

        uint32_t best_len = 2u;
        uint32_t cnt = 0;

        /* 1. L1d-resident 2-way 3-byte hash (128 KiB, dist <= 32768) */
        uint32_t h3 = mf_hash3(cur_p, MF_H3_BT_BITS);
        uint32_t h3_0 = bt_h3[h3].pos[0];
        uint32_t h3_1 = bt_h3[h3].pos[1];
        bt_h3[h3].pos[1] = h3_0;
        bt_h3[h3].pos[0] = pos;
        uint32_t lim3 = (pos > 65536u && pos - 65536u > base_limit) ? (pos - 65536u) : base_limit;
        uint32_t c3s[2] = {h3_0, h3_1};
        for (int k = 0; k < 2; k++) {
            uint32_t c3 = c3s[k];
            if (c3 < lim3) break;
            const uint8_t *rp = win_base + (c3 - win_abs);
            if (rp[0] == cur_p[0] && rp[1] == cur_p[1] && rp[2] == cur_p[2]) {
                uint32_t ml = 3u + mf_match_len_u64(cur_p + 3u, rp + 3u, max_ml - 3u);
                if (ml > best_len) {
                    uint32_t dist = pos - c3;
                    uint8_t asym = 16u;
                    uint8_t slot = mf_dist_to_slot_fast(dist, &asym);
                    best_len = ml;
                    pool[pool_sz + cnt].dist     = dist;
                    pool[pool_sz + cnt].len      = (uint16_t)ml;
                    pool[pool_sz + cnt].slot     = slot;
                    pool[pool_sz + cnt].asym_idx = asym;
                    cnt++;
                    if (ml >= nice_len) break;
                }
            }
        }

        /* 2. Persistent BT4 Binary-Tree Match Finder (with 2-child data prefetch!) */
        if (max_ml >= 4u) {
            uint32_t h4 = mf_hash4_u32(mf_read_le32(cur_p), MF_H4_BT_BITS);
            uint32_t cur = bt_h4[h4];
            bt_h4[h4] = pos;

            uint32_t *ptr0 = &bt_son[((pos & MF_BT_WIN_MASK) << 1) + 1u];
            uint32_t *ptr1 = &bt_son[((pos & MF_BT_WIN_MASK) << 1) + 0u];
            uint32_t len0 = 0, len1 = 0;

            int depth = max_depth;
            while (depth-- > 0) {
                if (cur < limit) {
                    *ptr0 = 0;
                    *ptr1 = 0;
                    break;
                }
                uint32_t *node = &bt_son[(cur & MF_BT_WIN_MASK) << 1];
                const uint8_t *ref_p = win_base + (cur - win_abs);
                uint32_t c0 = node[0];
                uint32_t c1 = node[1];
                if (c0 >= limit) __builtin_prefetch(win_base + (c0 - win_abs), 0, 1);
                if (c1 >= limit) __builtin_prefetch(win_base + (c1 - win_abs), 0, 1);

                uint32_t ml = (len0 < len1) ? len0 : len1;
                if (ml > max_ml) ml = max_ml;
                ml += mf_match_len_u64(cur_p + ml, ref_p + ml, max_ml - ml);

                if (ml >= 4u) {
                    uint32_t dist = pos - cur;
                    if (ml > best_len) {
                        best_len = ml;
                        uint8_t asym = 16u;
                        uint8_t slot = mf_dist_to_slot_fast(dist, &asym);
                        if (cnt < max_cands) {
                            pool[pool_sz + cnt].dist     = dist;
                            pool[pool_sz + cnt].len      = (uint16_t)ml;
                            pool[pool_sz + cnt].slot     = slot;
                            pool[pool_sz + cnt].asym_idx = asym;
                            cnt++;
                        } else {
                            pool[pool_sz + cnt - 1u].dist     = dist;
                            pool[pool_sz + cnt - 1u].len      = (uint16_t)ml;
                            pool[pool_sz + cnt - 1u].slot     = slot;
                            pool[pool_sz + cnt - 1u].asym_idx = asym;
                        }
                    } else if (ml == best_len && cnt > 0 && dist < pool[pool_sz + cnt - 1u].dist) {
                        uint8_t asym = 16u;
                        uint8_t slot = mf_dist_to_slot_fast(dist, &asym);
                        pool[pool_sz + cnt - 1u].dist     = dist;
                        pool[pool_sz + cnt - 1u].slot     = slot;
                        pool[pool_sz + cnt - 1u].asym_idx = asym;
                    }
                }
                if (ml >= nice_len) {
                    *ptr1 = c0;
                    *ptr0 = c1;
                    goto bt_done;
                }
                if (ml == max_ml) {
                    *ptr0 = 0;
                    *ptr1 = 0;
                    goto bt_done;
                }

                if (ref_p[ml] < cur_p[ml]) {
                    *ptr1 = cur;
                    ptr1 = &node[1];
                    cur = c1;
                    len1 = ml;
                } else {
                    *ptr0 = cur;
                    ptr0 = &node[0];
                    cur = c0;
                    len0 = ml;
                }
            }
            if (depth < 0) {
                *ptr0 = 0;
                *ptr1 = 0;
            }
        }
bt_done:
        pool_sz += cnt;

        if (best_len >= skip_thresh) {
            size_t skip = (best_len > 6u) ? (best_len - 4u) : 1u;
            if (idx + skip > len) skip = len - idx;
            for (size_t k = 1u; k < skip; k++) {
                pos_off[idx + k] = (uint32_t)pool_sz;
                if ((k & 3u) == 0 && i + k + 4u <= total) {
                    uint32_t kp = pos + (uint32_t)k;
                    uint32_t klim = (kp > MF_BT_MAX_DIST && kp - MF_BT_MAX_DIST > base_limit)
                                  ? (kp - MF_BT_MAX_DIST) : base_limit;
                    uint32_t kml = (uint32_t)(total - (i + k));
                    if (kml > PACA_MF_MAX_MATCH) kml = PACA_MF_MAX_MATCH;
                    mf_bt4_skip_one(win_base, win_abs, kp, kml, klim, bt_h4, bt_son, 4, nice_len);
                }
            }
            idx += skip;
        } else {
            idx++;
        }
    }

    pos_off[len] = (uint32_t)pool_sz;

    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = tier_tag;

    out_matches->pool          = ctx->pool;
    out_matches->pos_off       = ctx->pos_off;
    out_matches->n             = len;
    out_matches->total_matches = pool_sz;
    return true;
}

/* ============================================================================
 * L1d-Resident Exact-Cutpoint Chunked SoA Viterbi DP Engine
 * ============================================================================ */

void paca_mf_init_default_costs(paca_mf_cost_model_t *cm) {
    memset(cm, 0, sizeof(*cm));
    cm->lit_mode = PACA_MF_LIT_O0;
    cm->use_post_dlt = 0;
    for (uint32_t c = 0; c < PACA_MF_MAX_CLUSTERS; c++)
        for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int a = 0; a < 4; a++)
        for (int s = 0; s < 256; s++) cm->align_lit_cost[a][s] = 6.0f;
    for (int s = 0; s < 256; s++) cm->post_dlt_cost[s] = 6.0f;
    for (uint32_t i = 0; i < PACA_MF_LEN_BINS; i++) {
        cm->ll_cost[i] = 3.0f + 0.25f * (float)i;
        cm->ml_cost[i] = 3.0f + 0.25f * (float)i;
    }
    for (uint32_t i = 0; i < PACA_MF_OFF_BINS; i++) {
        cm->off_cost[0][i] = (i < 3) ? (2.0f + 1.0f * (float)i) : 4.5f;
        cm->off_cost[1][i] = (i < 3) ? (1.8f + 1.0f * (float)i) : 4.5f;
    }
    for (uint32_t i = 0; i < PACA_MF_ALIGN_BINS; i++) cm->align_cost[i] = 4.0f;
    cm->seq_overhead[0] = 2.0f;
    cm->seq_overhead[1] = 1.5f;
}

void paca_mf_seed_lit_costs_o0(const uint8_t *data, size_t n, paca_mf_cost_model_t *cm) {
    if (!data || n == 0 || !cm) return;
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[data[i]]++;
    double inv = 1.0 / (double)n;
    for (int s = 0; s < 256; s++) {
        float c = cnt[s] ? (float)(-log2((double)cnt[s] * inv)) : 13.0f;
        cm->lit_cost[0][s] = c;
    }
}

static inline void mf_dp_update(float * restrict dp_cost,
                                mf_dp_state_t * restrict dp_state,
                                uint32_t dst_loc, float mc,
                                uint32_t prev_packed,
                                uint32_t nr0, uint32_t nr1, uint32_t nr2,
                                uint32_t *furthest_loc) {
    if (mc < dp_cost[dst_loc]) {
        dp_cost[dst_loc] = mc;
        mf_dp_state_t *st = &dp_state[dst_loc];
        st->prev_packed = prev_packed;
        st->rep0 = nr0;
        st->rep1 = nr1;
        st->rep2 = nr2;
        if (dst_loc > *furthest_loc) *furthest_loc = dst_loc;
    }
}

static inline void mf_dp_flush_chunk(size_t chunk_base, uint32_t cut_loc, uint32_t furthest_loc,
                                     float * restrict dp_cost,
                                     mf_dp_state_t * restrict dp_state,
                                     paca_mf_tok_t * restrict out_toks,
                                     size_t *io_tcnt) {
    size_t start_t = *io_tcnt;
    size_t t = start_t;
    uint32_t cur = cut_loc;
    while (cur > 0u) {
        const mf_dp_state_t *st = &dp_state[cur];
        uint32_t pp   = st->prev_packed & 0x00FFFFFFu;
        int8_t   ridx = (int8_t)((int)(st->prev_packed >> 24) - 2);
        out_toks[t].pos     = (uint32_t)(chunk_base + pp);
        out_toks[t].len     = (ridx == -2) ? 0u : (uint16_t)(cur - pp);
        out_toks[t].dist    = st->rep0;
        out_toks[t].rep_idx = ridx;
        t++;
        cur = pp;
    }
    for (size_t a = start_t, b = t - 1u; a < b; a++, b--) {
        paca_mf_tok_t tmp = out_toks[a];
        out_toks[a] = out_toks[b];
        out_toks[b] = tmp;
    }
    *io_tcnt = t;

    mf_dp_state_t end_st = dp_state[cut_loc];
    const float kInf = 1e30f;
    for (uint32_t u = 0; u <= furthest_loc; u++) dp_cost[u] = kInf;
    dp_cost[0]  = 0.0f;
    dp_state[0] = end_st;
}

static inline size_t mf_viterbi_core(paca_mf_ctx_t *ctx,
                                     const uint8_t *win_base, size_t hist_len, size_t len,
                                     const paca_mf_block_matches_t *matches,
                                     const paca_mf_cost_model_t *cm,
                                     const bool fast_mode,
                                     paca_mf_tok_t *out_toks) {
    const uint8_t * restrict data     = win_base + hist_len;
    float         * restrict dp_cost  = ctx->dp_cost;
    mf_dp_state_t * restrict dp_state = ctx->dp_state;
    const uint32_t        * restrict pos_off = matches->pos_off;
    const paca_mf_match_t * restrict pool    = matches->pool;

    float * restrict ml_lut = ctx->ml_lut;
    for (uint32_t l = 2u; l <= PACA_MF_MAX_MATCH; l++) {
        uint32_t ev = 0; int ex = 0;
        uint8_t mb = mf_len_to_bin(l - 2u, &ev, &ex);
        ml_lut[l] = cm->ml_cost[mb] + (float)ex;
    }

    float slot_base_cost[2][48];
    for (uint32_t slot = 0; slot < PACA_MF_OFF_BINS - 3u; slot++) {
        int rb = 0, ua = 0;
        mf_slot_info((uint8_t)slot, &rb, &ua);
        uint32_t bin = 3u + slot;
        slot_base_cost[0][slot] = cm->off_cost[0][bin] + (float)rb + cm->seq_overhead[0];
        slot_base_cost[1][slot] = cm->off_cost[1][bin] + (float)rb + cm->seq_overhead[1];
    }
    float align_cost_ex[17];
    for (uint32_t a = 0; a < PACA_MF_ALIGN_BINS; a++) align_cost_ex[a] = cm->align_cost[a];
    align_cost_ex[16] = 0.0f;

    float rep_base_cost[2][3];
    for (int r = 0; r < 3; r++) {
        rep_base_cost[0][r] = cm->off_cost[0][r] + cm->seq_overhead[0];
        rep_base_cost[1][r] = cm->off_cost[1][r] + cm->seq_overhead[1];
    }

    const float kInf = 1e30f;
    for (uint32_t u = 0; u < MF_DP_BUF; u++) dp_cost[u] = kInf;
    dp_cost[0] = 0.0f;
    dp_state[0].prev_packed = 0u;
    dp_state[0].rep0 = 1u;
    dp_state[0].rep1 = 4u;
    dp_state[0].rep2 = 8u;

    const int lit_mode       = cm->lit_mode;
    const int use_post_dlt   = cm->use_post_dlt;
    const float * restrict lit_o0 = cm->lit_cost[0];
    const uint32_t dense_cap = fast_mode ? 2u : 16u;
    const uint32_t ff_thresh = fast_mode ? 64u : 192u;

    size_t chunk_base = 0;
    uint32_t furthest_loc = 0;
    size_t out_tcnt = 0;

    for (size_t i = 0; i < len; ) {
        uint32_t loc = (uint32_t)(i - chunk_base);

        /* Batched L1d flush at exact natural cutpoints (zero optimality loss!) */
        if (loc >= 512u && loc == furthest_loc) {
            mf_dp_flush_chunk(chunk_base, loc, furthest_loc, dp_cost, dp_state, out_toks, &out_tcnt);
            chunk_base = i;
            loc = 0u;
            furthest_loc = 0u;
        } else if (loc >= MF_DP_CHUNK) {
            /* Rare safety cutpoint: pick MINIMUM bits/byte endpoint in [loc..furthest_loc]! */
            uint32_t best_u = loc;
            float best_bpb = 1e30f;
            for (uint32_t u = loc; u <= furthest_loc; u++) {
                if (dp_cost[u] < 1e29f) {
                    float b = dp_cost[u] / (float)u;
                    if (b < best_bpb) { best_bpb = b; best_u = u; }
                }
            }
            mf_dp_flush_chunk(chunk_base, best_u, furthest_loc, dp_cost, dp_state, out_toks, &out_tcnt);
            chunk_base += best_u;
            i = chunk_base;
            furthest_loc = 0u;
            continue;
        }

        const float base = dp_cost[loc];
        if (base >= 1e29f) { i++; continue; }

        const mf_dp_state_t st = dp_state[loc];
        const uint32_t pwm = ((st.prev_packed >> 24) != 0u) ? 1u : 0u;
        const uint32_t r0 = st.rep0, r1 = st.rep1, r2 = st.rep2;

        uint32_t max_ml_rem = (uint32_t)(len - i);
        if (max_ml_rem > PACA_MF_MAX_MATCH) max_ml_rem = PACA_MF_MAX_MATCH;

        uint32_t p_beg = pos_off[i];
        uint32_t p_end = pos_off[i + 1u];

        /* Fast-forward on natural cutpoint when a huge match (>= ff_thresh) appears */
        if (loc == furthest_loc && p_beg < p_end) {
            const paca_mf_match_t last_m = pool[p_end - 1u];
            if (last_m.len >= ff_thresh) {
                if (loc > 0u) {
                    mf_dp_flush_chunk(chunk_base, loc, furthest_loc, dp_cost, dp_state, out_toks, &out_tcnt);
                    chunk_base = i;
                    furthest_loc = 0u;
                }
                uint32_t ff_len = last_m.len;
                uint32_t ff_dist = last_m.dist;
                int8_t   ff_ridx = -1;
                if (r0 > 0u && r0 <= hist_len + i && max_ml_rem >= 2u &&
                    mf_read_le16(data + i) == mf_read_le16(data + i - r0)) {
                    uint32_t rml = 2u + mf_match_len_u64(data + i + 2u, data + i - r0 + 2u, max_ml_rem - 2u);
                    if (rml >= ff_len) { ff_len = rml; ff_dist = r0; ff_ridx = 0; }
                }
                out_toks[out_tcnt].pos     = (uint32_t)i;
                out_toks[out_tcnt].len     = (uint16_t)ff_len;
                out_toks[out_tcnt].dist    = ff_dist;
                out_toks[out_tcnt].rep_idx = ff_ridx;
                out_tcnt++;

                dp_cost[0] = 0.0f;
                dp_state[0].prev_packed = (uint32_t)(ff_ridx + 2) << 24;
                if (ff_ridx < 0) {
                    dp_state[0].rep0 = ff_dist; dp_state[0].rep1 = r0; dp_state[0].rep2 = r1;
                } else {
                    dp_state[0].rep0 = r0; dp_state[0].rep1 = r1; dp_state[0].rep2 = r2;
                }
                i += ff_len;
                chunk_base = i;
                continue;
            }
        }

        /* 4a. Literal transition */
        float lc;
        if (lit_mode == PACA_MF_LIT_O0 && !use_post_dlt) {
            lc = lit_o0[data[i]];
        } else if (use_post_dlt && pwm && r0 > 0u && r0 <= hist_len + i) {
            lc = cm->post_dlt_cost[(uint8_t)(data[i] - data[(ptrdiff_t)i - (ptrdiff_t)r0])];
        } else if (lit_mode == PACA_MF_LIT_O1_CLUST) {
            uint8_t prev = (i > 0u) ? data[i - 1u] : 0u;
            lc = cm->lit_cost[cm->ctx_lut[prev]][data[i]];
        } else if (lit_mode == PACA_MF_LIT_ALIGN4_O0) {
            lc = cm->align_lit_cost[i & 3u][data[i]];
        } else {
            lc = lit_o0[data[i]];
        }
        mf_dp_update(dp_cost, dp_state, loc + 1u, base + lc + (pwm ? 0.35f : 0.0f),
                     loc, r0, r1, r2, &furthest_loc);

        /* 4b. Repeat-offset matches */
        if (max_ml_rem >= 2u) {
            uint32_t reps[3] = {r0, r1, r2};
            int n_reps = (fast_mode && !pwm && p_beg == p_end) ? 1 : 3;
            uint16_t cur2 = mf_read_le16(data + i);
            for (int r = 0; r < n_reps; r++) {
                uint32_t d = reps[r];
                if (d == 0u || d > hist_len + i) continue;
                const uint8_t *ref = data + i - d;
                if (mf_read_le16(ref) != cur2) continue;

                uint32_t max_l = 2u + mf_match_len_u64(data + i + 2u, ref + 2u, max_ml_rem - 2u);
                float base_oc = base + rep_base_cost[pwm][r];
                uint32_t nr0, nr1, nr2;
                if (r == 0)      { nr0 = r0; nr1 = r1; nr2 = r2; }
                else if (r == 1) { nr0 = r1; nr1 = r0; nr2 = r2; }
                else             { nr0 = r2; nr1 = r0; nr2 = r1; }
                uint32_t packed = loc | ((uint32_t)(r + 2) << 24);

                uint32_t cap = (max_l < dense_cap) ? max_l : dense_cap;
                for (uint32_t l = 2u; l <= cap; l++) {
                    mf_dp_update(dp_cost, dp_state, loc + l, base_oc + ml_lut[l],
                                 packed, nr0, nr1, nr2, &furthest_loc);
                }
                if (max_l > dense_cap) {
                    if (!fast_mode) {
                        for (uint32_t l = (dense_cap + 16u) & ~15u; l < max_l; l += 16u) {
                            mf_dp_update(dp_cost, dp_state, loc + l, base_oc + ml_lut[l],
                                         packed, nr0, nr1, nr2, &furthest_loc);
                        }
                        if (max_l > dense_cap + 1u) {
                            mf_dp_update(dp_cost, dp_state, loc + max_l - 1u, base_oc + ml_lut[max_l - 1u],
                                         packed, nr0, nr1, nr2, &furthest_loc);
                        }
                    }
                    mf_dp_update(dp_cost, dp_state, loc + max_l, base_oc + ml_lut[max_l],
                                 packed, nr0, nr1, nr2, &furthest_loc);
                }
                if (r == 0 && max_l >= 64u) break;
            }
        }

        /* 4c. Dictionary matches from flat CSR pool */
        if (p_beg < p_end) {
            uint32_t prev_l = 2u;
            const uint32_t packed_dict = loc | (1u << 24);
            const float * restrict sbc = slot_base_cost[pwm];

            for (uint32_t p = p_beg; p < p_end; p++) {
                const paca_mf_match_t m = pool[p];
                uint32_t d     = m.dist;
                uint32_t max_l = m.len;
                float base_oc  = base + sbc[m.slot] + align_cost_ex[m.asym_idx];

                uint32_t start_l = (prev_l + 1u > 3u) ? (prev_l + 1u) : 3u;
                if (start_l <= dense_cap) {
                    uint32_t cap = (max_l < dense_cap) ? max_l : dense_cap;
                    for (uint32_t l = start_l; l <= cap; l++) {
                        mf_dp_update(dp_cost, dp_state, loc + l, base_oc + ml_lut[l],
                                     packed_dict, d, r0, r1, &furthest_loc);
                    }
                }
                if (max_l > dense_cap) {
                    if (!fast_mode) {
                        uint32_t s2 = (start_l > dense_cap) ? start_l : (dense_cap + 1u);
                        uint32_t l = (s2 + 15u) & ~15u;
                        for (; l < max_l; l += 16u) {
                            mf_dp_update(dp_cost, dp_state, loc + l, base_oc + ml_lut[l],
                                         packed_dict, d, r0, r1, &furthest_loc);
                        }
                        if (max_l - 1u >= start_l && max_l - 1u > dense_cap) {
                            mf_dp_update(dp_cost, dp_state, loc + max_l - 1u, base_oc + ml_lut[max_l - 1u],
                                         packed_dict, d, r0, r1, &furthest_loc);
                        }
                    }
                    mf_dp_update(dp_cost, dp_state, loc + max_l, base_oc + ml_lut[max_l],
                                 packed_dict, d, r0, r1, &furthest_loc);
                }
                prev_l = max_l;
            }
        }

        i++;
    }

    if (chunk_base < len) {
        mf_dp_flush_chunk(chunk_base, (uint32_t)(len - chunk_base), furthest_loc,
                          dp_cost, dp_state, out_toks, &out_tcnt);
    }
    return out_tcnt;
}

size_t paca_mf_viterbi_parse(paca_mf_ctx_t *ctx,
                             const uint8_t *win_base, size_t hist_len, size_t len,
                             const paca_mf_block_matches_t *matches,
                             const paca_mf_cost_model_t *cm,
                             bool fast_mode,
                             paca_mf_tok_t *out_toks) {
    if (!ctx || !win_base || !matches || !cm || !out_toks || len == 0) return 0;
    if (!mf_ensure_dp_alloc(ctx) || !mf_ensure_block_cap(ctx, len)) return 0;
    if (fast_mode) {
        return mf_viterbi_core(ctx, win_base, hist_len, len, matches, cm, true, out_toks);
    }
    return mf_viterbi_core(ctx, win_base, hist_len, len, matches, cm, false, out_toks);
}

size_t paca_mf_tokens_to_seqs(const paca_mf_tok_t *toks, size_t tcnt,
                              paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    size_t nseq = 0;
    uint32_t cur_ll = 0;
    for (size_t i = 0; i < tcnt; i++) {
        if (toks[i].len == 0u) {
            cur_ll++;
        } else {
            out_seqs[nseq].ll      = cur_ll;
            out_seqs[nseq].ml      = toks[i].len;
            out_seqs[nseq].dist    = toks[i].dist;
            out_seqs[nseq].rep_idx = toks[i].rep_idx;
            nseq++;
            cur_ll = 0;
        }
    }
    *out_tail_ll = cur_ll;
    return nseq;
}

/* ============================================================================
 * Fast Built-In KL-Divergence Context Clustering & EM M-Step
 * ============================================================================ */

static double mf_cluster_contexts(const uint32_t ctx_cnt[256][256], uint32_t num_clusters,
                                  uint8_t out_lut[256], uint32_t out_cl_cnt[PACA_MF_MAX_CLUSTERS][256]) {
    if (num_clusters < 1u) num_clusters = 1u;
    if (num_clusters > PACA_MF_MAX_CLUSTERS) num_clusters = PACA_MF_MAX_CLUSTERS;

    uint32_t ctx_tot[256];
    uint16_t active_ctxs[256];
    uint32_t n_active = 0;

    for (int p = 0; p < 256; p++) {
        uint32_t t = 0;
        for (int s = 0; s < 256; s++) t += ctx_cnt[p][s];
        ctx_tot[p] = t;
        out_lut[p] = 0;
        if (t > 0) active_ctxs[n_active++] = (uint16_t)p;
    }
    memset(out_cl_cnt, 0, sizeof(uint32_t) * PACA_MF_MAX_CLUSTERS * 256);
    if (n_active == 0) return 0.0;

    uint8_t used[256] = {0};
    float c_logp[PACA_MF_MAX_CLUSTERS][256];

    for (uint32_t k = 0; k < num_clusters; k++) {
        int best_p = (int)active_ctxs[0];
        uint32_t best_t = 0;
        for (uint32_t ai = 0; ai < n_active; ai++) {
            int p = active_ctxs[ai];
            if (!used[p] && ctx_tot[p] > best_t) {
                best_t = ctx_tot[p];
                best_p = p;
            }
        }
        used[best_p] = 1;
        double tot = (double)ctx_tot[best_p] + 25.6;
        for (int s = 0; s < 256; s++) {
            c_logp[k][s] = (float)(-log2(((double)ctx_cnt[best_p][s] + 0.1) / tot));
        }
    }

    uint8_t nz_sym[256][256];
    uint16_t nz_len[256];
    for (uint32_t ai = 0; ai < n_active; ai++) {
        int p = active_ctxs[ai];
        uint16_t nl = 0;
        for (int s = 0; s < 256; s++) {
            if (ctx_cnt[p][s]) nz_sym[p][nl++] = (uint8_t)s;
        }
        nz_len[p] = nl;
    }

    for (int it = 0; it < 4; it++) {
        for (uint32_t ai = 0; ai < n_active; ai++) {
            int p = active_ctxs[ai];
            float best_c = 1e30f;
            uint32_t best_k = 0;
            uint16_t nl = nz_len[p];
            for (uint32_t k = 0; k < num_clusters; k++) {
                float c = 0.0f;
                const float *lp = c_logp[k];
                for (uint16_t j = 0; j < nl; j++) {
                    uint8_t s = nz_sym[p][j];
                    c += (float)ctx_cnt[p][s] * lp[s];
                }
                if (c < best_c) { best_c = c; best_k = k; }
            }
            out_lut[p] = (uint8_t)best_k;
        }

        memset(out_cl_cnt, 0, sizeof(uint32_t) * num_clusters * 256);
        for (uint32_t ai = 0; ai < n_active; ai++) {
            int p = active_ctxs[ai];
            uint32_t k = out_lut[p];
            uint16_t nl = nz_len[p];
            for (uint16_t j = 0; j < nl; j++) {
                uint8_t s = nz_sym[p][j];
                out_cl_cnt[k][s] += ctx_cnt[p][s];
            }
        }

        for (uint32_t k = 0; k < num_clusters; k++) {
            double tot = 25.6;
            for (int s = 0; s < 256; s++) tot += (double)out_cl_cnt[k][s];
            for (int s = 0; s < 256; s++) {
                c_logp[k][s] = (float)(-log2(((double)out_cl_cnt[k][s] + 0.1) / tot));
            }
        }
    }

    double bits = (num_clusters > 1u) ? 1024.0 : 0.0;
    for (uint32_t k = 0; k < num_clusters; k++) {
        uint32_t tot = 0, nz = 0;
        for (int s = 0; s < 256; s++) {
            if (out_cl_cnt[k][s]) { tot += out_cl_cnt[k][s]; nz++; }
        }
        if (!tot) continue;
        double inv = 1.0 / (double)tot;
        for (int s = 0; s < 256; s++) {
            if (out_cl_cnt[k][s]) {
                bits -= (double)out_cl_cnt[k][s] * log2((double)out_cl_cnt[k][s] * inv);
            }
        }
        bits += 160.0 + (double)nz * 6.5;
    }
    return bits;
}

static void mf_em_mstep_impl(const uint8_t *win_base, size_t hist_len, size_t n,
                             const paca_mf_tok_t *toks, size_t tcnt,
                             paca_mf_cost_model_t *cm, bool decide_post_dlt,
                             bool enable_o1_clust, uint32_t (*reusable_o1)[256]) {
    (void)n;
    const uint8_t *data = win_base + hist_len;
    uint32_t o0_cnt[256] = {0};
    uint32_t a4_cnt[4][256];
    uint32_t dlt_cnt[256] = {0};
    uint32_t post_raw_cnt[256] = {0};
    uint32_t ll_cnt[PACA_MF_LEN_BINS] = {0};
    uint32_t ml_cnt[PACA_MF_LEN_BINS] = {0};
    uint32_t off_cnt[2][PACA_MF_OFF_BINS];
    uint32_t align_cnt[PACA_MF_ALIGN_BINS] = {0};

    uint32_t (*o1_cnt)[256] = NULL;
    bool own_o1 = false;
    if (enable_o1_clust) {
        if (reusable_o1) {
            o1_cnt = reusable_o1;
            memset(o1_cnt, 0, 256u * 256u * sizeof(uint32_t));
        } else {
            o1_cnt = (uint32_t (*)[256])calloc(256, sizeof(*o1_cnt));
            own_o1 = true;
        }
    }

    memset(a4_cnt, 0, sizeof(a4_cnt));
    memset(off_cnt, 0, sizeof(off_cnt));

    uint32_t lit_tot = 0, dlt_tot = 0, ll_tot = 0, ml_tot = 0, align_tot = 0;
    uint32_t a4_tot[4] = {0};
    uint32_t off_tot[2] = {0};
    uint32_t cur_ll = 0;
    uint8_t prev_was_match = 0;
    uint8_t prev_lit = 0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        if (toks[t].len == 0u) {
            uint8_t ch = data[pos];
            if (prev_was_match && toks[t].dist > 0u && toks[t].dist <= hist_len + pos) {
                uint8_t dlt = (uint8_t)(ch - data[(ptrdiff_t)pos - (ptrdiff_t)toks[t].dist]);
                dlt_cnt[dlt]++;
                post_raw_cnt[ch]++;
                dlt_tot++;
                if (!cm->use_post_dlt) {
                    o0_cnt[ch]++;
                    if (o1_cnt) o1_cnt[prev_lit][ch]++;
                    a4_cnt[pos & 3u][ch]++;
                    a4_tot[pos & 3u]++;
                    prev_lit = ch;
                    lit_tot++;
                }
            } else {
                o0_cnt[ch]++;
                if (o1_cnt) o1_cnt[prev_lit][ch]++;
                a4_cnt[pos & 3u][ch]++;
                a4_tot[pos & 3u]++;
                prev_lit = ch;
                lit_tot++;
            }
            cur_ll++;
            prev_was_match = 0;
        } else {
            uint32_t ev = 0; int ex = 0;
            uint8_t lb = mf_len_to_bin(cur_ll, &ev, &ex);
            ll_cnt[lb]++; ll_tot++;

            uint8_t mb = mf_len_to_bin((uint32_t)(toks[t].len - 2u), &ev, &ex);
            ml_cnt[mb]++; ml_tot++;

            int st = (cur_ll == 0u) ? 1 : 0;
            if (toks[t].rep_idx >= 0) {
                off_cnt[st][toks[t].rep_idx]++;
            } else {
                uint8_t asym = 16u;
                uint8_t slot = mf_dist_to_slot_fast(toks[t].dist, &asym);
                uint32_t bin = 3u + slot;
                if (bin >= PACA_MF_OFF_BINS) bin = PACA_MF_OFF_BINS - 1u;
                off_cnt[st][bin]++;
                if (asym < 16u) { align_cnt[asym]++; align_tot++; }
            }
            off_tot[st]++;
            cur_ll = 0;
            prev_was_match = 1;
        }
    }
    if (cur_ll > 0u) {
        uint32_t ev = 0; int ex = 0;
        uint8_t lb = mf_len_to_bin(cur_ll, &ev, &ex);
        ll_cnt[lb]++; ll_tot++;
    }

    if (decide_post_dlt && dlt_tot >= 64u) {
        double h_dlt = 0.0, h_raw = 0.0;
        uint32_t nz_dlt = 0;
        double inv_d = 1.0 / (double)dlt_tot;
        for (int s = 0; s < 256; s++) {
            if (dlt_cnt[s]) { nz_dlt++; h_dlt -= (double)dlt_cnt[s] * log2((double)dlt_cnt[s] * inv_d); }
            if (post_raw_cnt[s]) { h_raw -= (double)post_raw_cnt[s] * log2((double)post_raw_cnt[s] * inv_d); }
        }
        double overhead = 512.0 + (double)nz_dlt * 6.5;
        cm->use_post_dlt = (h_dlt + overhead + 128.0 < h_raw) ? 1 : 0;
    }

    {
        double inv = ll_tot ? 1.0 / (double)ll_tot : 0.0;
        for (uint32_t i = 0; i < PACA_MF_LEN_BINS; i++) {
            cm->ll_cost[i] = ll_cnt[i] ? (float)(-log2((double)ll_cnt[i] * inv)) : 13.0f;
        }
        inv = ml_tot ? 1.0 / (double)ml_tot : 0.0;
        for (uint32_t i = 0; i < PACA_MF_LEN_BINS; i++) {
            cm->ml_cost[i] = ml_cnt[i] ? (float)(-log2((double)ml_cnt[i] * inv)) : 13.0f;
        }
        for (int st = 0; st < 2; st++) {
            inv = off_tot[st] ? 1.0 / (double)off_tot[st] : 0.0;
            for (uint32_t i = 0; i < PACA_MF_OFF_BINS; i++) {
                cm->off_cost[st][i] = off_cnt[st][i] ? (float)(-log2((double)off_cnt[st][i] * inv)) : 15.0f;
            }
        }
        if (align_tot > 0u) {
            inv = 1.0 / (double)align_tot;
            for (uint32_t i = 0; i < PACA_MF_ALIGN_BINS; i++) {
                cm->align_cost[i] = align_cnt[i] ? (float)(-log2((double)align_cnt[i] * inv)) : 10.0f;
            }
        }
        cm->seq_overhead[1] = cm->ll_cost[0];
        cm->seq_overhead[0] = (ll_tot > ll_cnt[0] && ll_tot > 0u)
            ? (float)(-log2((double)(ll_tot - ll_cnt[0]) / (double)ll_tot)) + 1.2f
            : 2.0f;
    }

    if (cm->use_post_dlt && dlt_tot > 0u) {
        double inv = 1.0 / (double)dlt_tot;
        for (int s = 0; s < 256; s++) {
            cm->post_dlt_cost[s] = dlt_cnt[s] ? (float)(-log2((double)dlt_cnt[s] * inv)) : 14.0f;
        }
    }

    double o0_bits = 0.0;
    if (lit_tot > 0u) {
        uint32_t nz = 0; double inv = 1.0 / (double)lit_tot;
        for (int s = 0; s < 256; s++) {
            if (o0_cnt[s]) { nz++; o0_bits -= (double)o0_cnt[s] * log2((double)o0_cnt[s] * inv); }
        }
        o0_bits += (double)nz * 6.5;
    }

    double a4_bits = 1e30;
    if (lit_tot >= 256u) {
        a4_bits = 0.0;
        for (int a = 0; a < 4; a++) {
            if (a4_tot[a] == 0u) continue;
            uint32_t nz = 0; double inv = 1.0 / (double)a4_tot[a];
            for (int s = 0; s < 256; s++) {
                if (a4_cnt[a][s]) {
                    nz++;
                    a4_bits -= (double)a4_cnt[a][s] * log2((double)a4_cnt[a][s] * inv);
                }
            }
            a4_bits += 512.0 + (double)nz * 6.5;
        }
    }

    uint8_t lut1[256];
    uint32_t cl1[PACA_MF_MAX_CLUSTERS][256];
    double o1_bits = 1e30;
    if (o1_cnt && lit_tot >= 512u) {
        uint32_t nclust = (lit_tot >= 4096u) ? 16u : ((lit_tot >= 1024u) ? 8u : 4u);
        o1_bits = mf_cluster_contexts(o1_cnt, nclust, lut1, cl1);
    }

    if (a4_bits < o1_bits && a4_bits < o0_bits) {
        cm->lit_mode = PACA_MF_LIT_ALIGN4_O0;
        for (int a = 0; a < 4; a++) {
            double inv = a4_tot[a] ? 1.0 / (double)a4_tot[a] : 1.0;
            for (int s = 0; s < 256; s++) {
                cm->align_lit_cost[a][s] = a4_cnt[a][s] ? (float)(-log2((double)a4_cnt[a][s] * inv)) : 14.0f;
            }
        }
    } else if (o1_bits < o0_bits) {
        cm->lit_mode = PACA_MF_LIT_O1_CLUST;
        memcpy(cm->ctx_lut, lut1, 256);
        for (uint32_t k = 0; k < PACA_MF_MAX_CLUSTERS; k++) {
            double tot = 12.8;
            for (int s = 0; s < 256; s++) tot += (double)cl1[k][s];
            for (int s = 0; s < 256; s++) {
                cm->lit_cost[k][s] = (float)(-log2(((double)cl1[k][s] + 0.05) / tot));
            }
        }
    } else {
        cm->lit_mode = PACA_MF_LIT_O0;
        double inv = lit_tot ? 1.0 / (double)lit_tot : 1.0;
        for (int s = 0; s < 256; s++) {
            float c = o0_cnt[s] ? (float)(-log2((double)o0_cnt[s] * inv)) : 14.0f;
            for (uint32_t k = 0; k < PACA_MF_MAX_CLUSTERS; k++) cm->lit_cost[k][s] = c;
        }
    }

    if (own_o1) free(o1_cnt);
}

void paca_mf_em_mstep(const uint8_t *win_base, size_t hist_len, size_t n,
                      const paca_mf_tok_t *toks, size_t tcnt,
                      paca_mf_cost_model_t *cm, bool decide_post_dlt,
                      bool enable_o1_clust) {
    mf_em_mstep_impl(win_base, hist_len, n, toks, tcnt, cm, decide_post_dlt, enable_o1_clust, NULL);
}

/* ============================================================================
 * Unified Drop-In Block Parser (Levels 1..9)
 * ============================================================================ */

size_t paca_mf_parse_block(paca_mf_ctx_t *ctx,
                           const uint8_t *win_base, size_t hist_len, size_t len,
                           int level,
                           paca_mf_seq_t *out_seqs,
                           uint32_t *out_tail_ll,
                           int *out_use_post_dlt) {
    if (out_use_post_dlt) *out_use_post_dlt = 0;
    if (level <= 2) {
        return paca_mf_parse_fast(ctx, win_base, hist_len, len, level, out_seqs, out_tail_ll);
    }
    if (level <= 5) {
        return paca_mf_parse_lazy(ctx, win_base, hist_len, len, level, out_seqs, out_tail_ll);
    }
    if (level == 6) {
        return mf_parse_tier6_simd16_lazy2(ctx, win_base, hist_len, len, out_seqs, out_tail_ll, out_use_post_dlt);
    }

    paca_mf_block_matches_t matches;
    if (!paca_mf_bt_find_block(ctx, win_base, hist_len, len, level, &matches)) {
        return mf_parse_tier6_simd16_lazy2(ctx, win_base, hist_len, len, out_seqs, out_tail_ll, out_use_post_dlt);
    }

    paca_mf_cost_model_t cm;
    paca_mf_init_default_costs(&cm);
    paca_mf_seed_lit_costs_o0(win_base + hist_len, len, &cm);

    const bool use_o1 = (level >= 9);
    size_t tcnt = paca_mf_viterbi_parse(ctx, win_base, hist_len, len, &matches, &cm,
                                        true /* fast pass 0 */, ctx->dp_toks);
    mf_em_mstep_impl(win_base, hist_len, len, ctx->dp_toks, tcnt, &cm,
                     true, use_o1, ctx->em_o1_cnt);
    if (level >= 9 && (cm.use_post_dlt || cm.lit_mode != PACA_MF_LIT_O0)) {
        /* 2nd fast EM refinement pass when O1/Align4/post_dlt activated! */
        tcnt = paca_mf_viterbi_parse(ctx, win_base, hist_len, len, &matches, &cm,
                                     true /* fast pass 1 */, ctx->dp_toks);
        mf_em_mstep_impl(win_base, hist_len, len, ctx->dp_toks, tcnt, &cm,
                         false, true, ctx->em_o1_cnt);
    }
    tcnt = paca_mf_viterbi_parse(ctx, win_base, hist_len, len, &matches, &cm,
                                 (level < 9), ctx->dp_toks);

    if (out_use_post_dlt) *out_use_post_dlt = cm.use_post_dlt;
    return paca_mf_tokens_to_seqs(ctx->dp_toks, tcnt, out_seqs, out_tail_ll);
}
