#include "paca_mf.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * Internal Constants & Fast Helpers
 * ============================================================================ */

#define MF_H4_BT_BITS     19u
#define MF_H4_BT_SIZE     (1u << MF_H4_BT_BITS)        /* 512K roots = 2 MiB */
#define MF_H3_BT_BITS     14u
#define MF_H3_BT_SIZE     (1u << MF_H3_BT_BITS)        /* 16K x 2-way = 128 KiB (L1d!) */

/* Tier 1: Packed 64-bit (v4 << 32 | pos) L1d-resident hash (8K x 8B = 64 KiB) */
#define MF_H1_BITS        13u
#define MF_H1_SIZE        (1u << MF_H1_BITS)

/* Tier 3: NEON 4-way 16-bit-tag ring table (16K x 32B = 512 KiB L2) */
#define MF_SIMD4_BITS     14u
#define MF_SIMD4_SIZE     (1u << MF_SIMD4_BITS)

/* Tier 6: NEON 16-way 24-bit-tag ring table (16K x 128B = 2 MiB L2 = 1 M4 CL/bkt) */
#define MF_SIMD16_BITS    14u
#define MF_SIMD16_SIZE    (1u << MF_SIMD16_BITS)
#define MF_SIMD16_H3_BITS 14u
#define MF_SIMD16_H3_SIZE (1u << MF_SIMD16_H3_BITS)

#define MF_DP_CHUNK       32768u
#define MF_DP_BUF         (MF_DP_CHUNK + PACA_MF_MAX_MATCH + 16u)
#define MF_POS_WRAP_LIM   0xE0000000u

static inline uint32_t mf_hash3(const uint8_t *p, uint32_t bits) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> (32u - bits);
}

static inline uint32_t mf_hash4_u32(uint32_t v4, uint32_t bits) {
    return (v4 * 2654435761u) >> (32u - bits);
}

static inline uint32_t mf_match_len_fast(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t ml = 0;
    while (ml + 8u <= max_len) {
        uint64_t diff = paca_read_le64(a + ml) ^ paca_read_le64(b + ml);
        if (diff != 0) return ml + (uint32_t)(__builtin_ctzll(diff) >> 3);
        ml += 8u;
    }
    while (ml < max_len && a[ml] == b[ml]) ml++;
    return ml;
}

static inline uint32_t mf_match_len_u64(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    if (__builtin_expect(max_len >= 8u, 1)) {
        uint64_t diff = paca_read_le64(a) ^ paca_read_le64(b);
        if (diff != 0) return (uint32_t)(__builtin_ctzll(diff) >> 3);
        return 8u + mf_match_len_fast(a + 8u, b + 8u, max_len - 8u);
    }
    uint32_t ml = 0;
    while (ml < max_len && a[ml] == b[ml]) ml++;
    return ml;
}

static inline uint32_t mf_match_len_u16(const uint16_t *a, const uint16_t *b, uint32_t max_len) {
    uint32_t ml = 0;
    while (ml + 4u <= max_len) {
        uint64_t va, vb;
        memcpy(&va, a + ml, 8);
        memcpy(&vb, b + ml, 8);
        uint64_t diff = va ^ vb;
        if (diff != 0) return ml + (uint32_t)(__builtin_ctzll(diff) >> 4);
        ml += 4u;
    }
    while (ml < max_len && a[ml] == b[ml]) ml++;
    return ml;
}

static inline uint8_t mf_dist_to_slot_v2_fast(uint32_t dist, bool is_pb2, uint8_t *out_asym_idx) {
    uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
    uint8_t slot = paca_dist_to_slot_v2(dist, is_pb2, &rv, &rb, &ua, &asym);
    if (ua == 1)      *out_asym_idx = asym;
    else if (ua == 2) *out_asym_idx = (uint8_t)(16u + asym);
    else              *out_asym_idx = 20u;
    return slot;
}

static inline void mf_update_rep4(const uint32_t old_r[4], int8_t r, uint32_t d, uint32_t new_r[4]) {
    if (r == 0)      { new_r[0] = old_r[0]; new_r[1] = old_r[1]; new_r[2] = old_r[2]; new_r[3] = old_r[3]; }
    else if (r == 1) { new_r[0] = old_r[1]; new_r[1] = old_r[0]; new_r[2] = old_r[2]; new_r[3] = old_r[3]; }
    else if (r == 2) { new_r[0] = old_r[2]; new_r[1] = old_r[0]; new_r[2] = old_r[1]; new_r[3] = old_r[3]; }
    else if (r == 3) { new_r[0] = old_r[3]; new_r[1] = old_r[0]; new_r[2] = old_r[1]; new_r[3] = old_r[2]; }
    else             { new_r[0] = d;        new_r[1] = old_r[0]; new_r[2] = old_r[1]; new_r[3] = old_r[2]; }
}

static void *mf_aligned_calloc(size_t align, size_t size) {
    void *ptr = NULL;
    size_t padded = (size + align - 1u) & ~(align - 1u);
    if (posix_memalign(&ptr, align, padded) != 0) return NULL;
    memset(ptr, 0, padded);
    return ptr;
}

static uint32_t calc_win_bits(size_t max_window, uint32_t min_b, uint32_t max_b) {
    uint32_t b = min_b;
    while (b < max_b && ((size_t)1u << b) < max_window) b++;
    return b;
}

/* ============================================================================
 * NEON 4-Way (32B) & 16-Way (128B = 1 Apple M4 CL) Ring Buckets
 * ============================================================================ */

typedef struct __attribute__((aligned(32))) {
    uint16_t tags[4];
    uint32_t pos[4];
    uint32_t cursor;
    uint32_t _pad;
} mf_simd4_bucket_t;

typedef struct __attribute__((aligned(128))) {
    uint8_t  tags[16];
    uint32_t pos[16];
    uint16_t tag_hi[16];
    uint32_t cursor;
    uint32_t _pad[3];
} mf_simd16_bucket_t;

typedef struct {
    uint32_t pos[2];
} mf_h3_2way_t;

typedef struct {
    uint32_t prev_packed; /* [0..23]=local prev_pos, [24..31]=(uint8_t)(rep_idx + 2) */
    uint32_t rep[4];
} mf_dp_state_t;

typedef struct {
    int      lit_mode;
    int      use_post_dlt;
    bool     is_pb2;
    uint8_t  ctx_lut[256];
    float    lit_cost[PACA_TANS_MAX_CLUSTERS][256];
    float    align_lit_cost[4][256];
    float    post_dlt_cost[4][256];
    float    ll_cost[4][PACA_LEN_BINS];
    float    ml_cost[8][PACA_LEN_BINS];
    float    off_cost[4][PACA_OFF_BINS];
    float    align4_cost[PACA_ALIGN4_BINS];
    float    align2_cost[PACA_ALIGN2_BINS];
    float    seq_overhead[2][4];
} mf_cost_model_t;

/* ============================================================================
 * Byte-Stream Match-Finder & DP Context (Dynamic Window up to 16 MiB!)
 * ============================================================================ */

struct paca_mf_ctx {
    int            level;
    size_t         max_block;
    uint32_t       max_window;
    uint32_t       bt_win_bits;
    uint32_t       bt_win_size;
    uint32_t       bt_win_mask;
    uint32_t       bt_max_dist;

    uint32_t       abs_pos;
    uint32_t       low_limit;
    const uint8_t *last_end_ptr;
    int            last_tier;
    bool           last_pb2;

    uint64_t           *ht1_packed;
    mf_simd4_bucket_t  *simd4_tbl;
    mf_simd16_bucket_t *simd16_tbl;
    mf_h3_2way_t       *simd16_h3;

    uint32_t           *bt_h4;
    mf_h3_2way_t       *bt_h3;
    uint32_t           *bt_son;
    uint32_t           *ldm_tbl; /* 64B Rolling-Hash LDM (256K x 4B = 1 MiB, up to 64 MiB!) */

    uint32_t           *pos_off;
    paca_mf_match_t    *pool;
    size_t              pool_cap;

    float              *dp_cost;
    mf_dp_state_t      *dp_state;
    paca_mf_tok_t      *dp_toks;
    float               ml_lut[8][PACA_MF_MAX_MATCH + 1];
    uint32_t          (*em_o1_cnt)[256];
};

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
            ctx->bt_son = (uint32_t *)mf_aligned_calloc(64, (size_t)ctx->bt_win_size * 2u * sizeof(uint32_t));
            ctx->ldm_tbl = (uint32_t *)mf_aligned_calloc(64, (1u << 18) * sizeof(uint32_t));
            if (!ctx->bt_h4 || !ctx->bt_h3 || !ctx->bt_son || !ctx->ldm_tbl) return false;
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
    if (ctx->bt_son)     memset(ctx->bt_son, 0, (size_t)ctx->bt_win_size * 2u * sizeof(uint32_t));
    if (ctx->ldm_tbl)    memset(ctx->ldm_tbl, 0, (1u << 18) * sizeof(uint32_t));
    ctx->abs_pos      = 1u;
    ctx->low_limit    = 1u;
    ctx->last_end_ptr = NULL;
}

paca_mf_ctx_t *paca_mf_create(int level, size_t max_block, size_t max_window) {
    if (level < 1) level = 1;
    if (level > 9) level = 9;
    if (max_block == 0) max_block = 262144u;
    if (max_window == 0 || max_window > PACA_MAX_WINDOW) max_window = PACA_MAX_WINDOW;

    paca_mf_ctx_t *ctx = (paca_mf_ctx_t *)calloc(1, sizeof(paca_mf_ctx_t));
    if (!ctx) return NULL;
    ctx->level       = level;
    ctx->max_block   = max_block;
    ctx->max_window  = (uint32_t)max_window;
    ctx->bt_win_bits = calc_win_bits(max_window, 19u, 24u); /* 16 MiB BT4 + 64 MiB LDM */
    ctx->bt_win_size = 1u << ctx->bt_win_bits;
    ctx->bt_win_mask = ctx->bt_win_size - 1u;
    ctx->bt_max_dist = (ctx->bt_win_size - 1u < ctx->max_window) ? (ctx->bt_win_size - 1u) : ctx->max_window;
    ctx->abs_pos     = 1u;
    ctx->low_limit   = 1u;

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
    free(ctx->ldm_tbl);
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

static inline void mf_guard_wrap(paca_mf_ctx_t *ctx, size_t need) {
    if (__builtin_expect((uint64_t)ctx->abs_pos + (uint64_t)need + 16u >= (uint64_t)MF_POS_WRAP_LIM, 0)) {
        mf_hard_zero_tables(ctx);
    }
}

/* ============================================================================
 * TIER 1 (Levels 1..2): Packed 64-Bit (v4|pos) 64 KiB L1d Hash (440+ MB/s!)
 * ============================================================================ */

static size_t mf_parse_fast(paca_mf_ctx_t *ctx,
                            const uint8_t *win_base, size_t hist_len, size_t len,
                            int level,
                            paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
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
            for (size_t p = s0; p < hist_len && p + 8u <= total; p += step) {
                uint64_t v8 = paca_read_le64(win_base + p);
                uint32_t slot = (uint32_t)(((v8 & 0xFFFFFFFFFFULL) * 889523592379ULL) >> (40u - MF_H1_BITS)) & (MF_H1_SIZE - 1u);
                ht[slot] = ((uint64_t)(uint32_t)v8 << 32) | (uint64_t)(win_abs + (uint32_t)p);
            }
        }
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
    const uint32_t lvl_win    = 2u * 1024u * 1024u;
    const uint32_t max_dist   = (ctx->max_window < lvl_win) ? ctx->max_window : lvl_win;
    const uint32_t accel_sh   = (level <= 1) ? 4u : 5u;

    size_t nseq = 0;
    uint32_t rep0 = 1u;
    const uint8_t *anchor = data;
    const uint8_t *ip     = data;
    const uint8_t * const iend   = win_base + total;
    const uint8_t * const ilimit = (total >= 12u) ? (iend - 8u) : win_base;

    while (ip <= ilimit) {
        uint32_t dist = 0;
        uint32_t step_acc = 1u << accel_sh;

        for (;;) {
            /* 5-byte hash (Zstd-1 style mls=5): 10x fewer collisions, 2x faster enc & dec! */
            uint64_t v8 = paca_read_le64(ip);
            uint64_t v5 = v8 & 0xFFFFFFFFFFULL;
            uint32_t h  = (uint32_t)((v5 * 889523592379ULL) >> (40u - MF_H1_BITS));
            uint32_t slot = h & (MF_H1_SIZE - 1u);
            uint32_t tag  = (uint32_t)v8;
            uint32_t cur_abs = win_abs + (uint32_t)(ip - win_base);
            uint64_t old = ht[slot];
            ht[slot] = ((uint64_t)tag << 32) | (uint64_t)cur_abs;

            if ((uint32_t)(old >> 32) == tag) {
                uint32_t cpos = (uint32_t)old;
                dist = cur_abs - cpos;
                if (cpos >= base_limit && dist > 0 && dist <= max_dist) {
                    const uint8_t *rp_chk = ip - dist;
                    if (rp_chk[4] == ip[4] &&
                        (dist <= 65536u || (rp_chk[5] == ip[5] &&
                         (dist <= 524288u || rp_chk[6] == ip[6])))) {
                        break;
                    }
                }
            }
            ip += (step_acc++ >> accel_sh);
            if (ip > ilimit) goto fast_done;
        }

        const uint8_t *rp = ip - dist;
        const uint8_t *mi = ip;
        const uint8_t *mr = rp;
        while (mi > anchor && mr > win_base && mi[-1] == mr[-1]) {
            mi--;
            mr--;
        }

        uint32_t ml = (uint32_t)(ip - mi) + 5u +
                      mf_match_len_u64(ip + 5u, rp + 5u, (uint32_t)(iend - ip - 5u));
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

        uint64_t ev8 = paca_read_le64(ip - 2u);
        uint32_t eslot = (uint32_t)(((ev8 & 0xFFFFFFFFFFULL) * 889523592379ULL) >> (40u - MF_H1_BITS)) & (MF_H1_SIZE - 1u);
        ht[eslot] = ((uint64_t)(uint32_t)ev8 << 32) | (uint64_t)(win_abs + (uint32_t)(ip - 2u - win_base));
    }

fast_done:
    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 1;

    *out_tail_ll = (uint32_t)(iend - anchor);
    return nseq;
}

/* ============================================================================
 * TIER 3 (Levels 3..5): NEON 4-Way 16-Bit-Tag Ring Hash + Lazy+1 (175 MB/s!)
 * ============================================================================ */

static inline uint64_t mf_simd4_tag_mask(const mf_simd4_bucket_t *bkt, uint16_t tg) {
#if defined(__aarch64__)
    uint16x4_t vt = vld1_u16(bkt->tags);
    uint16x4_t eq = vceq_u16(vt, vdup_n_u16(tg));
    return vget_lane_u64(vreinterpret_u64_u16(eq), 0);
#else
    uint64_t m = 0;
    for (int k = 0; k < 4; k++) if (bkt->tags[k] == tg) m |= (0xFFFFULL << (k * 16));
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
    uint32_t v4 = paca_read_le32(win_base + p);
    uint32_t h  = v4 * 2654435761u;
    uint32_t bi = h >> (32u - MF_SIMD4_BITS);
    uint16_t tg = (uint16_t)(h >> (32u - MF_SIMD4_BITS - 16u));
    mf_simd4_insert(&tbl[bi], tg, win_abs + (uint32_t)p);
}

static inline void mf_simd4_insert_pos5(const uint8_t *win_base, size_t p, uint32_t win_abs,
                                        mf_simd4_bucket_t * restrict tbl) {
    uint64_t v5 = paca_read_le64(win_base + p) & 0xFFFFFFFFFFULL;
    uint32_t h  = (uint32_t)((v5 * 889523592379ULL) >> 8);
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

static inline mf_lazy_best_t mf_simd4_probe5(
    const uint8_t *win_base, size_t total, size_t i,
    uint32_t win_abs, uint32_t base_limit, uint32_t max_window,
    mf_simd4_bucket_t * restrict tbl, bool do_insert) {

    mf_lazy_best_t best = {0, 0, -1, 17};
    const uint8_t *ip = win_base + i;
    uint64_t v8 = paca_read_le64(ip);
    uint64_t v5 = v8 & 0xFFFFFFFFFFULL;
    uint32_t h  = (uint32_t)((v5 * 889523592379ULL) >> 8);
    uint32_t bi = h >> (32u - MF_SIMD4_BITS);
    uint16_t tg = (uint16_t)(h >> (32u - MF_SIMD4_BITS - 16u));

    mf_simd4_bucket_t *bkt = &tbl[bi];
    uint64_t mm = mf_simd4_tag_mask(bkt, tg);

    uint32_t cur_abs = win_abs + (uint32_t)i;
    if (mm != 0) {
        uint32_t max_ml = (uint32_t)(total - i);
        if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
        uint32_t limit = (cur_abs > max_window && cur_abs - max_window > base_limit)
                       ? (cur_abs - max_window) : base_limit;
        uint32_t v4 = (uint32_t)v8;
        uint8_t  b4 = ip[4];
        while (mm != 0) {
            int k = __builtin_ctzll(mm) >> 4;
            mm &= ~(0xFFFFULL << (k * 16));
            uint32_t cpos = bkt->pos[k];
            if (cpos < limit || cpos >= cur_abs) continue;
            const uint8_t *rp = win_base + (cpos - win_abs);
            if (best.ml >= 5u && rp[best.ml] != ip[best.ml]) continue;
            if (paca_read_le32(rp) == v4 && rp[4] == b4) {
                uint32_t d  = cur_abs - cpos;
                if (d >= 32768u && (max_ml < 6u || rp[5] != ip[5])) continue;
                uint32_t ml = 5u + mf_match_len_u64(ip + 5u, rp + 5u, max_ml - 5u);
                int sc = (int)ml * 9 - (int)paca_ilog2_u32(d) * 2;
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

static inline mf_lazy_best_t mf_simd4_probe(
    const uint8_t *win_base, size_t total, size_t i,
    uint32_t win_abs, uint32_t base_limit, uint32_t max_window,
    mf_simd4_bucket_t * restrict tbl, bool do_insert) {

    mf_lazy_best_t best = {0, 0, -1, 17};
    const uint8_t *ip = win_base + i;
    uint32_t v4 = paca_read_le32(ip);
    uint32_t h  = v4 * 2654435761u;
    uint32_t bi = h >> (32u - MF_SIMD4_BITS);
    uint16_t tg = (uint16_t)(h >> (32u - MF_SIMD4_BITS - 16u));

    mf_simd4_bucket_t *bkt = &tbl[bi];
    uint64_t mm = mf_simd4_tag_mask(bkt, tg);

    uint32_t cur_abs = win_abs + (uint32_t)i;
    if (mm != 0) {
        uint32_t max_ml = (uint32_t)(total - i);
        if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
        uint32_t limit = (cur_abs > max_window && cur_abs - max_window > base_limit)
                       ? (cur_abs - max_window) : base_limit;
        while (mm != 0) {
            int k = __builtin_ctzll(mm) >> 4;
            mm &= ~(0xFFFFULL << (k * 16));
            uint32_t cpos = bkt->pos[k];
            if (cpos < limit || cpos >= cur_abs) continue;
            const uint8_t *rp = win_base + (cpos - win_abs);
            if (best.ml >= 4u && rp[best.ml] != ip[best.ml]) continue;
            if (paca_read_le32(rp) == v4) {
                uint32_t d  = cur_abs - cpos;
                if (d >= 1024u  && (max_ml < 5u || rp[4] != ip[4])) continue;
                if (d >= 16384u && (max_ml < 6u || rp[5] != ip[5])) continue;
                uint32_t ml = 4u + mf_match_len_u64(ip + 4u, rp + 4u, max_ml - 4u);
                int sc = (int)ml * 9 - (int)paca_ilog2_u32(d) * 2;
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

static size_t mf_parse_lazy(paca_mf_ctx_t *ctx,
                            const uint8_t *win_base, size_t hist_len, size_t len,
                            int level, bool is_pb2,
                            paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!ctx->simd4_tbl && !mf_ensure_tier_alloc(ctx, 3)) {
        *out_tail_ll = (uint32_t)len;
        return 0;
    }

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const bool use_h5 = (level <= 3 && !is_pb2);
    const uint32_t lazy_cap = (level <= 3) ? 12u : 28u;
    const uint32_t accel_sh = (level <= 3) ? 5u : 7u;
    const uint32_t lvl_win  = 4u * 1024u * 1024u;
    const uint32_t max_win  = (ctx->max_window < lvl_win) ? ctx->max_window : lvl_win;

    bool continuous = (hist_len > 0 && ctx->last_tier == 3 &&
                       ctx->last_pb2 == !use_h5 && ctx->last_end_ptr == data);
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
        size_t b0 = (hist_len >= 4u) ? (hist_len - 4u) : 0u;
        if (use_h5) {
            for (size_t p = b0; p < hist_len && p + 8u <= total; p++) {
                mf_simd4_insert_pos5(win_base, p, win_abs, tbl);
            }
        } else {
            for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
                mf_simd4_insert_pos(win_base, p, win_abs, tbl);
            }
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = (level <= 3) ? 524288u : 1048576u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
            if (use_h5) {
                for (size_t p = s0; p < hist_len && p + 8u <= total; p += 2u) {
                    mf_simd4_insert_pos5(win_base, p, win_abs, tbl);
                }
            } else {
                for (size_t p = s0; p < hist_len && p + 4u <= total; p += 2u) {
                    mf_simd4_insert_pos(win_base, p, win_abs, tbl);
                }
            }
        }
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;

    size_t nseq = 0;
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    size_t anchor = hist_len;
    size_t i = hist_len;
    const size_t min_tail = use_h5 ? 8u : 4u;

    while (i + min_tail <= total) {
        mf_lazy_best_t m0 = {0, 0, -1, 17};

        if (i == anchor && rep[0] <= i && rep[0] <= max_win &&
            paca_read_le16(win_base + i) == paca_read_le16(win_base + i - rep[0])) {
            uint32_t max_ml = (uint32_t)(total - i);
            if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
            uint32_t ml = 2u + mf_match_len_u64(win_base + i + 2u, win_base + i - rep[0] + 2u, max_ml - 2u);
            m0.ml = ml; m0.dist = rep[0]; m0.rep_idx = 0; m0.score = (int)ml * 9 + 6;
        }

        if (m0.ml == 0) {
            uint32_t step_acc = 1u << accel_sh;
            if (use_h5) {
                for (;;) {
                    m0 = mf_simd4_probe5(win_base, total, i, win_abs, base_limit, max_win, tbl, true);
                    if (m0.ml >= 5u) break;
                    i += (step_acc++ >> accel_sh);
                    if (i + 8u > total) goto lazy_done;
                }
            } else {
                for (;;) {
                    m0 = mf_simd4_probe(win_base, total, i, win_abs, base_limit, max_win, tbl, true);
                    if (m0.ml >= 4u) break;
                    i += (step_acc++ >> accel_sh);
                    if (i + 4u > total) goto lazy_done;
                }
            }
        } else if (m0.ml < 16u) {
            mf_lazy_best_t md = use_h5
                ? mf_simd4_probe5(win_base, total, i, win_abs, base_limit, max_win, tbl, true)
                : mf_simd4_probe(win_base, total, i, win_abs, base_limit, max_win, tbl, true);
            if (md.score > m0.score) m0 = md;
        } else {
            if (use_h5) mf_simd4_insert_pos5(win_base, i, win_abs, tbl);
            else        mf_simd4_insert_pos(win_base, i, win_abs, tbl);
        }

        if (m0.ml < lazy_cap && i + min_tail + 1u <= total) {
            mf_lazy_best_t m1 = use_h5
                ? mf_simd4_probe5(win_base, total, i + 1u, win_abs, base_limit, max_win, tbl, false)
                : mf_simd4_probe(win_base, total, i + 1u, win_abs, base_limit, max_win, tbl, false);
            if (m1.ml >= 4u && m1.score > m0.score + 9) {
                i++;
                m0 = m1;
                if (use_h5) mf_simd4_insert_pos5(win_base, i, win_abs, tbl);
                else        mf_simd4_insert_pos(win_base, i, win_abs, tbl);
            }
        }

        size_t mi = i;
        uint32_t ml = m0.ml;
        if (m0.rep_idx < 0 && mi > anchor && mi > m0.dist) {
            size_t mr = mi - m0.dist;
            while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                mi--; mr--; ml++;
            }
        }

        int8_t ridx = m0.rep_idx;
        if (ridx < 0) {
            for (int r = 0; r < 4; r++) {
                if (m0.dist == rep[r]) { ridx = (int8_t)r; break; }
            }
        }
        out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
        out_seqs[nseq].ml      = ml;
        out_seqs[nseq].dist    = m0.dist;
        out_seqs[nseq].rep_idx = ridx;
        nseq++;

        uint32_t nrep[4];
        mf_update_rep4(rep, ridx, m0.dist, nrep);
        memcpy(rep, nrep, sizeof(rep));

        size_t end_m = mi + ml;
        if (use_h5) {
            if (ml > 8u && i + 9u <= total) mf_simd4_insert_pos5(win_base, i + 1u, win_abs, tbl);
            if (end_m >= 2u && end_m + 6u <= total) mf_simd4_insert_pos5(win_base, end_m - 2u, win_abs, tbl);
        } else {
            if (ml > 8u && i + 5u <= total) mf_simd4_insert_pos(win_base, i + 1u, win_abs, tbl);
            if (end_m >= 2u && end_m + 2u <= total) mf_simd4_insert_pos(win_base, end_m - 2u, win_abs, tbl);
        }

        i = end_m;
        anchor = i;
    }

lazy_done:
    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 3;
    ctx->last_pb2     = !use_h5;

    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

/* ============================================================================
 * TIER 6 (Level 6): NEON 16-Way SwissTable (128B CL) + DCache-10 Lazy+2 (30+ MB/s!)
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
    for (int k = 0; k < 16; k++) if (bkt->tags[k] == tg8) m |= (1u << k);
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
    uint32_t v4   = paca_read_le32(pp);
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

static inline float mf_t6_match_cost(uint32_t ml, uint32_t dist, int8_t ridx, bool is_pb2,
                                     const float ml_cost_approx[64],
                                     const float slot_cost[96]) {
    float mc = (ml < 64u) ? ml_cost_approx[ml] : (4.5f + (float)paca_ilog2_u32(ml));
    if (ridx >= 0) return mc + 2.2f + (float)ridx * 0.55f;
    uint8_t asym = 20u;
    uint8_t slot = mf_dist_to_slot_v2_fast(dist, is_pb2, &asym);
    return mc + slot_cost[slot];
}

static inline mf_t6_cand_t mf_simd16_find_best(const uint8_t *win_base, size_t total, size_t i,
                                               uint32_t win_abs, uint32_t base_limit, uint32_t max_win,
                                               const uint32_t dc[PACA_DCACHE_N], int n_dc, bool is_pb2,
                                               mf_h3_2way_t * restrict h3_tbl, bool check_h3,
                                               mf_simd16_bucket_t * restrict tbl, bool do_insert,
                                               const float lit_cost[256], float blk_avg_lit,
                                               const float ml_cost_approx[64],
                                               const float slot_cost[96]) {
    mf_t6_cand_t best = {0, 0, -1, 0.0f};
    const uint8_t *ip = win_base + i;
    uint32_t max_ml = (uint32_t)(total - i);
    if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
    const uint32_t cur_abs = win_abs + (uint32_t)i;
    const uint32_t limit = (cur_abs > max_win && cur_abs - max_win > base_limit)
                         ? (cur_abs - max_win) : base_limit;

    uint16_t cur2 = paca_read_le16(ip);
    for (int r = 0; r < n_dc; r++) {
        uint32_t d = dc[r];
        if (d == 0u || d > i || d > max_win) continue;
        const uint8_t *rp = ip - d;
        if (paca_read_le16(rp) == cur2) {
            uint32_t ml = 2u + mf_match_len_u64(ip + 2u, rp + 2u, max_ml - 2u);
            float g = mf_t6_lit_bits(ip, ml, lit_cost, blk_avg_lit) -
                      mf_t6_match_cost(ml, d, (int8_t)r, is_pb2, ml_cost_approx, slot_cost);
            if (g > best.gain) {
                best.ml = ml; best.dist = d; best.rep_idx = (int8_t)r; best.gain = g;
            }
        }
    }

    if (i + 4u <= total) {
        uint32_t v4   = paca_read_le32(ip);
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
                if (bkt->tag_hi[k] != tg16) continue;
                uint32_t cpos = bkt->pos[k];
                if (cpos < limit || cpos >= cur_abs) continue;
                const uint8_t *rp = win_base + (cpos - win_abs);
                if (best_len >= 4u && rp[best_len] != tail_b) continue;
                if (paca_read_le32(rp) == v4) {
                    uint32_t d  = cur_abs - cpos;
                    uint32_t ml = 4u + mf_match_len_u64(ip + 4u, rp + 4u, max_ml - 4u);
                    if (ml >= best_len) {
                        float g = mf_t6_lit_bits(ip, ml, lit_cost, blk_avg_lit) -
                                  mf_t6_match_cost(ml, d, -1, is_pb2, ml_cost_approx, slot_cost);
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

    if (check_h3) {
        uint32_t h3 = mf_hash3(ip, MF_SIMD16_H3_BITS);
        uint32_t c0 = h3_tbl[h3].pos[0];
        if (do_insert) h3_tbl[h3].pos[0] = cur_abs;
        if (best.ml < 4u) {
            uint32_t lim3 = (cur_abs > 16384u && cur_abs - 16384u > base_limit)
                          ? (cur_abs - 16384u) : base_limit;
            if (c0 >= lim3 && c0 < cur_abs) {
                const uint8_t *rp = win_base + (c0 - win_abs);
                if (rp[0] == ip[0] && rp[1] == ip[1] && rp[2] == ip[2]) {
                    uint32_t d  = cur_abs - c0;
                    uint32_t ml = 3u + mf_match_len_u64(ip + 3u, rp + 3u, max_ml - 3u);
                    float g = mf_t6_lit_bits(ip, ml, lit_cost, blk_avg_lit) -
                              mf_t6_match_cost(ml, d, -1, is_pb2, ml_cost_approx, slot_cost);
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
                                          bool is_pb2,
                                          paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll,
                                          int *out_use_post_dlt) {
    if (!ctx->simd16_tbl && !mf_ensure_tier_alloc(ctx, 6)) {
        *out_tail_ll = (uint32_t)len;
        return 0;
    }

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t max_win = ctx->max_window;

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
            size_t max_seed = 4u * 1024u * 1024u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
            size_t h3_s = (hist_len > 32768u) ? (hist_len - 32768u) : 0;
            for (size_t p = s0; p < hist_len && p + 4u <= total; p++) {
                mf_simd16_insert_pos(win_base, p, win_abs, h3_tbl, tbl, p >= h3_s);
            }
        }
    }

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
        uint8_t mb = paca_len_to_bin(l - 2u, &ev, &ex);
        ml_cost_approx[l] = 3.2f + 0.18f * (float)mb + (float)ex;
    }
    float slot_cost[104];
    for (uint32_t slot = 0; slot < 100u; slot++) {
        uint32_t bd = 0; int rb = 0, ua = 0;
        paca_slot_to_dist_v2((uint8_t)slot, is_pb2, &bd, &rb, &ua);
        slot_cost[slot] = 5.5f + (float)rb + (ua == 1 ? 3.8f : (ua == 2 ? 1.8f : 0.0f));
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;

    size_t nseq = 0;
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    uint32_t dc[PACA_DCACHE_N];
    size_t anchor = hist_len;
    size_t i = hist_len;

    while (i + 4u <= total) {
        size_t miss = i - anchor;
        paca_fill_dcache(rep, is_pb2, dc);
        int n_dc = (miss <= 2u) ? (int)PACA_DCACHE_N : ((miss <= 6u) ? 4 : 1);
        mf_t6_cand_t m0 = mf_simd16_find_best(win_base, total, i, win_abs, base_limit, max_win,
                                              dc, n_dc, is_pb2, h3_tbl, true, tbl, true,
                                              lit_cost, blk_avg_lit, ml_cost_approx, slot_cost);

        if (m0.ml >= 2u && m0.gain > 1.0f) {
            while (m0.ml < 40u && i + 5u <= total) {
                mf_t6_cand_t m1 = mf_simd16_find_best(win_base, total, i + 1u, win_abs, base_limit, max_win,
                                                      dc, 4, is_pb2, h3_tbl, false, tbl, true,
                                                      lit_cost, blk_avg_lit, ml_cost_approx, slot_cost);
                if (m1.ml >= 2u && m1.gain > m0.gain + 1.5f) {
                    m0 = m1;
                    i++;
                    continue;
                }
                if (m0.ml < 20u && i + 6u <= total) {
                    mf_t6_cand_t m2 = mf_simd16_find_best(win_base, total, i + 2u, win_abs, base_limit, max_win,
                                                          dc, 1, is_pb2, h3_tbl, false, tbl, false,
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

            size_t mi = i;
            uint32_t ml = m0.ml;
            if (m0.rep_idx < 0 && mi > anchor && mi > m0.dist) {
                size_t mr = mi - m0.dist;
                while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                    mi--; mr--; ml++;
                }
            }

            int8_t ridx = m0.rep_idx;
            if (ridx < 0) {
                for (int r = 0; r < (int)PACA_DCACHE_N; r++) {
                    if (dc[r] == m0.dist) { ridx = (int8_t)r; break; }
                }
            }

            out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
            out_seqs[nseq].ml      = ml;
            out_seqs[nseq].dist    = m0.dist;
            out_seqs[nseq].rep_idx = ridx;
            nseq++;

            uint32_t nrep[4];
            mf_update_rep4(rep, ridx, m0.dist, nrep);
            memcpy(rep, nrep, sizeof(rep));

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
 * TIER 7..9: Persistent Dynamic-Window BT3+BT4 + L1d Cutpoint SoA Viterbi DP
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
                                   uint32_t win_mask,
                                   uint32_t * restrict bt_h4,
                                   uint32_t * restrict bt_son,
                                   int max_depth, uint32_t tree_nice_len) {
    if (max_ml < 4u) return;
    const uint8_t *cur_p = win_base + (pos - win_abs);
    uint32_t h4 = mf_hash4_u32(paca_read_le32(cur_p), MF_H4_BT_BITS);
    uint32_t cur = bt_h4[h4];
    bt_h4[h4] = pos;

    uint32_t *ptr0 = &bt_son[((pos & win_mask) << 1) + 1u];
    uint32_t *ptr1 = &bt_son[((pos & win_mask) << 1) + 0u];
    uint32_t len0 = 0, len1 = 0;

    for (int depth = max_depth; depth > 0; depth--) {
        if (cur < limit) {
            *ptr0 = 0; *ptr1 = 0;
            return;
        }
        uint32_t *node = &bt_son[(cur & win_mask) << 1];
        const uint8_t *ref_p = win_base + (cur - win_abs);
        uint32_t c0 = node[0], c1 = node[1];

        uint32_t len = (len0 < len1) ? len0 : len1;
        if (len > max_ml) len = max_ml;
        len += mf_match_len_u64(cur_p + len, ref_p + len, max_ml - len);
        if (len >= tree_nice_len) {
            *ptr1 = c0; *ptr0 = c1;
            return;
        }
        if (len == max_ml) {
            *ptr0 = 0; *ptr1 = 0;
            return;
        }
        if (ref_p[len] < cur_p[len]) {
            *ptr1 = cur; ptr1 = &node[1]; cur = c1; len1 = len;
        } else {
            *ptr0 = cur; ptr0 = &node[0]; cur = c0; len0 = len;
        }
    }
    *ptr0 = 0; *ptr1 = 0;
}

static bool mf_bt_find_block(paca_mf_ctx_t *ctx,
                             const uint8_t *win_base, size_t hist_len, size_t len,
                             int level, bool is_pb2,
                             paca_mf_block_matches_t *out_matches) {
    if (!mf_ensure_tier_alloc(ctx, 9) || !mf_ensure_block_cap(ctx, len)) return false;

    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const int tier_tag = (level >= 9) ? 9 : 7;

    const int      max_depth   = (level >= 9) ? 24 : 12;
    const uint32_t nice_len    = (level >= 9) ? 128u : 64u;
    const uint32_t skip_thresh = (level >= 9) ? 192u : 64u;
    const uint32_t max_cands   = (level >= 9) ? 8u : 6u;
    const uint32_t win_mask    = ctx->bt_win_mask;
    const uint32_t max_dist    = ctx->bt_max_dist;

    bool continuous = (hist_len > 0 && ctx->last_tier == tier_tag &&
                       ctx->last_end_ptr == data);
    bool gap_adv    = (!continuous && hist_len > 0 && ctx->last_tier == tier_tag &&
                       ctx->last_end_ptr != NULL && data > ctx->last_end_ptr &&
                       ctx->last_end_ptr >= win_base &&
                       (size_t)(data - ctx->last_end_ptr) <= 4u * 1024u * 1024u);
    size_t gap_len  = gap_adv ? (size_t)(data - ctx->last_end_ptr) : 0u;

    if (!continuous && !gap_adv) {
        paca_mf_reset(ctx);
        mf_guard_wrap(ctx, total);
    } else {
        mf_guard_wrap(ctx, gap_len + len);
        if (ctx->last_end_ptr == NULL) { continuous = false; gap_adv = false; gap_len = 0; }
    }

    uint32_t     * restrict bt_h4  = ctx->bt_h4;
    mf_h3_2way_t * restrict bt_h3  = ctx->bt_h3;
    uint32_t     * restrict bt_son = ctx->bt_son;
    uint32_t     * restrict ldm_tbl = ctx->ldm_tbl;
    const bool use_ldm = (level >= 9 && ldm_tbl != NULL && total >= 65536u);
    const uint64_t kLdmPrime = 2654435761ULL;
    uint64_t ldm_pow64 = 1ULL;
    {
        uint64_t b = kLdmPrime;
        for (int e = 64; e > 0; e >>= 1) {
            if (e & 1) ldm_pow64 *= b;
            b *= b;
        }
    }

    uint32_t win_abs, blk_abs;
    uint64_t ldm_h = 0ULL;
    size_t   ldm_hpos = 0;

    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        uint32_t base_lim_b = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
        size_t b0 = (hist_len >= 3u) ? (hist_len - 3u) : 0u;
        for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
            uint32_t apos = win_abs + (uint32_t)p;
            uint32_t lim = (apos > max_dist && apos - max_dist > base_lim_b)
                         ? (apos - max_dist) : base_lim_b;
            uint32_t mlm = (uint32_t)(total - p);
            if (mlm > PACA_MF_MAX_MATCH) mlm = PACA_MF_MAX_MATCH;
            mf_bt4_skip_one(win_base, win_abs, apos, mlm, lim, win_mask, bt_h4, bt_son, 8, nice_len);
            uint32_t h3 = mf_hash3(win_base + p, MF_H3_BT_BITS);
            bt_h3[h3].pos[1] = bt_h3[h3].pos[0];
            bt_h3[h3].pos[0] = apos;
        }
        if (use_ldm && total >= hist_len + 64u) {
            for (size_t k = 0; k < 64u; k++) ldm_h = ldm_h * kLdmPrime + win_base[hist_len + k];
            ldm_hpos = hist_len;
        }
    } else if (gap_adv) {
        /* Incremental advance across skipped BCJ/Gram gap (saves 200+ seconds on heterogeneous mozilla!) */
        uint32_t old_end_abs = ctx->abs_pos;
        blk_abs = old_end_abs + (uint32_t)gap_len;
        win_abs = blk_abs - (uint32_t)hist_len;
        uint32_t base_lim_g = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
        size_t g_start = hist_len - gap_len;
        if (g_start >= 3u) g_start -= 3u; else g_start = 0u;
        size_t h3_start = (hist_len > 32768u) ? (hist_len - 32768u) : 0u;
        for (size_t p = g_start; p < hist_len && p + 4u <= total; p++) {
            uint32_t apos = win_abs + (uint32_t)p;
            uint32_t lim = (apos > max_dist && apos - max_dist > base_lim_g)
                         ? (apos - max_dist) : base_lim_g;
            uint32_t mlm = (uint32_t)(total - p);
            if (mlm > PACA_MF_MAX_MATCH) mlm = PACA_MF_MAX_MATCH;
            mf_bt4_skip_one(win_base, win_abs, apos, mlm, lim, win_mask, bt_h4, bt_son, 4, nice_len);
            if (p >= h3_start) {
                uint32_t h3 = mf_hash3(win_base + p, MF_H3_BT_BITS);
                bt_h3[h3].pos[1] = bt_h3[h3].pos[0];
                bt_h3[h3].pos[0] = apos;
            }
        }
        if (use_ldm && g_start + 64u <= total) {
            uint64_t sh = 0ULL;
            for (size_t k = 0; k < 64u; k++) sh = sh * kLdmPrime + win_base[g_start + k];
            for (size_t p = g_start; p < hist_len && p + 64u < total; p++) {
                if ((sh & 15ULL) == 0ULL) {
                    ldm_tbl[(uint32_t)(sh >> 46) & 0x3FFFFu] = win_abs + (uint32_t)p;
                }
                sh = sh * kLdmPrime + win_base[p + 64u] - (uint64_t)win_base[p] * ldm_pow64;
            }
            ldm_h = sh;
            ldm_hpos = hist_len;
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            uint32_t base_lim_s = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
            size_t bt_seed_cap = (max_dist < 2u * 1024u * 1024u) ? max_dist : (2u * 1024u * 1024u);
            size_t bt_start = (hist_len > bt_seed_cap) ? (hist_len - bt_seed_cap) : 0u;
            size_t h3_start = (hist_len > 32768u) ? (hist_len - 32768u) : 0u;
            int seed_depth = (level >= 9) ? 8 : 6;
            for (size_t p = bt_start; p < hist_len && p + 4u <= total; p++) {
                uint32_t apos = win_abs + (uint32_t)p;
                uint32_t lim = (apos > max_dist && apos - max_dist > base_lim_s)
                             ? (apos - max_dist) : base_lim_s;
                uint32_t mlm = (uint32_t)(total - p);
                if (mlm > PACA_MF_MAX_MATCH) mlm = PACA_MF_MAX_MATCH;
                mf_bt4_skip_one(win_base, win_abs, apos, mlm, lim, win_mask, bt_h4, bt_son, seed_depth, nice_len);
                if (p >= h3_start) {
                    uint32_t h3 = mf_hash3(win_base + p, MF_H3_BT_BITS);
                    bt_h3[h3].pos[1] = bt_h3[h3].pos[0];
                    bt_h3[h3].pos[0] = apos;
                }
            }
        }
        if (use_ldm && hist_len >= 64u) {
            uint64_t sh = 0ULL;
            for (size_t k = 0; k < 64u; k++) sh = sh * kLdmPrime + win_base[k];
            for (size_t p = 0; p + 64u < hist_len; p++) {
                if ((sh & 15ULL) == 0ULL) {
                    ldm_tbl[(uint32_t)(sh >> 46) & 0x3FFFFu] = win_abs + (uint32_t)p;
                }
                sh = sh * kLdmPrime + win_base[p + 64u] - (uint64_t)win_base[p] * ldm_pow64;
            }
            ldm_h = sh;
            ldm_hpos = hist_len - 64u;
        } else if (use_ldm && total >= hist_len + 64u) {
            for (size_t k = 0; k < 64u; k++) ldm_h = ldm_h * kLdmPrime + win_base[hist_len + k];
            ldm_hpos = hist_len;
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

        const uint32_t limit = (pos > max_dist && pos - max_dist > base_limit)
                             ? (pos - max_dist) : base_limit;

        if (idx + 6u < len) {
            __builtin_prefetch(&bt_h4[mf_hash4_u32(paca_read_le32(cur_p + 2u), MF_H4_BT_BITS)], 0, 1);
        }

        if (i >= 1u && max_ml >= 64u &&
            cur_p[0] == cur_p[-1] && cur_p[1] == cur_p[0] &&
            cur_p[2] == cur_p[0] && cur_p[3] == cur_p[0]) {
            uint32_t rle_ml = 4u + mf_match_len_fast(cur_p + 4u, cur_p + 3u, max_ml - 4u);
            if (rle_ml >= 64u) {
                uint8_t asym = 20u;
                uint8_t slot = mf_dist_to_slot_v2_fast(1u, is_pb2, &asym);
                pool[pool_sz].dist     = 1u;
                pool[pool_sz].len      = (uint16_t)rle_ml;
                pool[pool_sz].slot     = slot;
                pool[pool_sz].asym_idx = asym;
                pool_sz++;

                mf_bt4_skip_one(win_base, win_abs, pos, max_ml, limit, win_mask, bt_h4, bt_son, 2, nice_len);
                size_t skip = (rle_ml > 4u) ? (rle_ml - 2u) : 1u;
                if (idx + skip > len) skip = len - idx;
                for (size_t k = 1u; k < skip; k++) pos_off[idx + k] = (uint32_t)pool_sz;
                idx += skip;
                continue;
            }
        }

        uint32_t best_len = 2u;
        uint32_t cnt = 0;

        /* 64B Rolling-Hash LDM probe (catches long-range matches up to 64 MiB!) */
        if (use_ldm && i + 64u <= total) {
            if (ldm_hpos > i || i - ldm_hpos > 64u) {
                ldm_h = 0ULL;
                for (size_t k = 0; k < 64u; k++) ldm_h = ldm_h * kLdmPrime + cur_p[k];
                ldm_hpos = i;
            } else {
                while (ldm_hpos < i) {
                    if ((ldm_h & 15ULL) == 0ULL) {
                        ldm_tbl[(uint32_t)(ldm_h >> 46) & 0x3FFFFu] = win_abs + (uint32_t)ldm_hpos;
                    }
                    ldm_h = ldm_h * kLdmPrime + win_base[ldm_hpos + 64u] - (uint64_t)win_base[ldm_hpos] * ldm_pow64;
                    ldm_hpos++;
                }
            }
            if ((ldm_h & 15ULL) == 0ULL) {
                uint32_t bkt = (uint32_t)(ldm_h >> 46) & 0x3FFFFu;
                uint32_t c_ldm = ldm_tbl[bkt];
                ldm_tbl[bkt] = pos;
                if (c_ldm >= base_limit && c_ldm < pos && (pos - c_ldm) <= PACA_LDM_MAX_WINDOW) {
                    const uint8_t *rp = win_base + (c_ldm - win_abs);
                    if (paca_read_le64(rp) == paca_read_le64(cur_p) &&
                        paca_read_le64(rp + 8) == paca_read_le64(cur_p + 8)) {
                        uint32_t ml = 16u + mf_match_len_u64(cur_p + 16u, rp + 16u, max_ml - 16u);
                        if (ml >= 32u) {
                            uint32_t dist = pos - c_ldm;
                            uint8_t asym = 20u;
                            uint8_t slot = mf_dist_to_slot_v2_fast(dist, is_pb2, &asym);
                            best_len = ml;
                            pool[pool_sz + cnt].dist     = dist;
                            pool[pool_sz + cnt].len      = (uint16_t)ml;
                            pool[pool_sz + cnt].slot     = slot;
                            pool[pool_sz + cnt].asym_idx = asym;
                            cnt++;
                        }
                    }
                }
            }
        }

        uint32_t h3 = mf_hash3(cur_p, MF_H3_BT_BITS);
        uint32_t h3_0 = bt_h3[h3].pos[0];
        uint32_t h3_1 = bt_h3[h3].pos[1];
        bt_h3[h3].pos[1] = h3_0;
        bt_h3[h3].pos[0] = pos;
        uint32_t lim3 = (pos > 65536u && pos - 65536u > base_limit) ? (pos - 65536u) : base_limit;
        uint32_t c3s[2] = {h3_0, h3_1};
        for (int k = 0; k < 2; k++) {
            uint32_t c3 = c3s[k];
            if (c3 < lim3 || c3 >= pos) break;
            const uint8_t *rp = win_base + (c3 - win_abs);
            if (rp[0] == cur_p[0] && rp[1] == cur_p[1] && rp[2] == cur_p[2]) {
                uint32_t ml = 3u + mf_match_len_u64(cur_p + 3u, rp + 3u, max_ml - 3u);
                if (ml > best_len) {
                    uint32_t dist = pos - c3;
                    uint8_t asym = 20u;
                    uint8_t slot = mf_dist_to_slot_v2_fast(dist, is_pb2, &asym);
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

        if (max_ml >= 4u) {
            uint32_t h4 = mf_hash4_u32(paca_read_le32(cur_p), MF_H4_BT_BITS);
            uint32_t cur = bt_h4[h4];
            bt_h4[h4] = pos;

            uint32_t *ptr0 = &bt_son[((pos & win_mask) << 1) + 1u];
            uint32_t *ptr1 = &bt_son[((pos & win_mask) << 1) + 0u];
            uint32_t len0 = 0, len1 = 0;

            int depth = max_depth;
            while (depth-- > 0) {
                if (cur < limit) {
                    *ptr0 = 0; *ptr1 = 0;
                    break;
                }
                uint32_t *node = &bt_son[(cur & win_mask) << 1];
                const uint8_t *ref_p = win_base + (cur - win_abs);
                uint32_t c0 = node[0], c1 = node[1];
                if (c0 >= limit) __builtin_prefetch(win_base + (c0 - win_abs), 0, 1);
                if (c1 >= limit) __builtin_prefetch(win_base + (c1 - win_abs), 0, 1);

                uint32_t ml = (len0 < len1) ? len0 : len1;
                if (ml > max_ml) ml = max_ml;
                ml += mf_match_len_u64(cur_p + ml, ref_p + ml, max_ml - ml);

                if (ml >= 4u) {
                    uint32_t dist = pos - cur;
                    if (ml > best_len) {
                        best_len = ml;
                        uint8_t asym = 20u;
                        uint8_t slot = mf_dist_to_slot_v2_fast(dist, is_pb2, &asym);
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
                        uint8_t asym = 20u;
                        uint8_t slot = mf_dist_to_slot_v2_fast(dist, is_pb2, &asym);
                        pool[pool_sz + cnt - 1u].dist     = dist;
                        pool[pool_sz + cnt - 1u].slot     = slot;
                        pool[pool_sz + cnt - 1u].asym_idx = asym;
                    }
                }
                if (ml >= nice_len) {
                    *ptr1 = c0; *ptr0 = c1;
                    goto bt_done;
                }
                if (ml == max_ml) {
                    *ptr0 = 0; *ptr1 = 0;
                    goto bt_done;
                }
                if (ref_p[ml] < cur_p[ml]) {
                    *ptr1 = cur; ptr1 = &node[1]; cur = c1; len1 = ml;
                } else {
                    *ptr0 = cur; ptr0 = &node[0]; cur = c0; len0 = ml;
                }
            }
            if (depth < 0) {
                *ptr0 = 0; *ptr1 = 0;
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
                    uint32_t klim = (kp > max_dist && kp - max_dist > base_limit)
                                  ? (kp - max_dist) : base_limit;
                    uint32_t kml = (uint32_t)(total - (i + k));
                    if (kml > PACA_MF_MAX_MATCH) kml = PACA_MF_MAX_MATCH;
                    mf_bt4_skip_one(win_base, win_abs, kp, kml, klim, win_mask, bt_h4, bt_son, 4, nice_len);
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
    ctx->last_pb2     = is_pb2;

    out_matches->pool          = ctx->pool;
    out_matches->pos_off       = ctx->pos_off;
    out_matches->n             = len;
    out_matches->total_matches = pool_sz;
    return true;
}

static void mf_init_default_costs(mf_cost_model_t *cm, bool is_pb2) {
    memset(cm, 0, sizeof(*cm));
    cm->lit_mode = PACA_LIT_O0;
    cm->use_post_dlt = 0;
    cm->is_pb2 = is_pb2;
    for (uint32_t c = 0; c < PACA_TANS_MAX_CLUSTERS; c++)
        for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int a = 0; a < 4; a++) {
        for (int s = 0; s < 256; s++) {
            cm->align_lit_cost[a][s] = 6.0f;
            cm->post_dlt_cost[a][s] = 6.0f;
        }
        for (uint32_t i = 0; i < PACA_LEN_BINS; i++) cm->ll_cost[a][i] = 3.0f + 0.25f * (float)i;
        cm->seq_overhead[0][a] = 2.0f;
        cm->seq_overhead[1][a] = 1.5f;
    }
    for (int k = 0; k < 8; k++)
        for (uint32_t i = 0; i < PACA_LEN_BINS; i++) cm->ml_cost[k][i] = 3.0f + 0.25f * (float)i;
    for (int mc = 0; mc < 4; mc++)
        for (uint32_t i = 0; i < PACA_OFF_BINS; i++)
            cm->off_cost[mc][i] = (i < PACA_DCACHE_N) ? (2.0f + 0.45f * (float)i) : 5.0f;
    for (uint32_t i = 0; i < PACA_ALIGN4_BINS; i++) cm->align4_cost[i] = 4.0f;
    for (uint32_t i = 0; i < PACA_ALIGN2_BINS; i++) cm->align2_cost[i] = 2.0f;
}

static void mf_seed_lit_costs_o0(const uint8_t *data, size_t n, mf_cost_model_t *cm) {
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[data[i]]++;
    double inv = 1.0 / (double)n;
    for (int s = 0; s < 256; s++) {
        cm->lit_cost[0][s] = cnt[s] ? (float)(-log2((double)cnt[s] * inv)) : 13.0f;
    }
}

static inline void mf_dp_update(float * restrict dp_cost,
                                mf_dp_state_t * restrict dp_state,
                                uint32_t dst_loc, float mc,
                                uint32_t prev_packed,
                                const uint32_t nrep[4],
                                uint32_t *furthest_loc) {
    if (mc < dp_cost[dst_loc]) {
        dp_cost[dst_loc] = mc;
        mf_dp_state_t *st = &dp_state[dst_loc];
        st->prev_packed = prev_packed;
        st->rep[0] = nrep[0]; st->rep[1] = nrep[1];
        st->rep[2] = nrep[2]; st->rep[3] = nrep[3];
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
        out_toks[t].dist    = st->rep[0];
        out_toks[t].rep_idx = ridx;
        t++;
        cur = pp;
    }
    for (size_t a = start_t, b = t - 1u; a < b; a++, b--) {
        paca_mf_tok_t tmp = out_toks[a]; out_toks[a] = out_toks[b]; out_toks[b] = tmp;
    }
    *io_tcnt = t;

    mf_dp_state_t end_st = dp_state[cut_loc];
    const float kInf = 1e30f;
    for (uint32_t u = 0; u <= furthest_loc; u++) dp_cost[u] = kInf;
    dp_cost[0]  = 0.0f;
    dp_state[0] = end_st;
}

static size_t mf_viterbi_core(paca_mf_ctx_t *ctx,
                              const uint8_t *win_base, size_t hist_len, size_t len,
                              const paca_mf_block_matches_t *matches,
                              const mf_cost_model_t *cm,
                              bool fast_mode,
                              paca_mf_tok_t *out_toks) {
    const uint8_t * restrict data     = win_base + hist_len;
    float         * restrict dp_cost  = ctx->dp_cost;
    mf_dp_state_t * restrict dp_state = ctx->dp_state;
    const uint32_t        * restrict pos_off = matches->pos_off;
    const paca_mf_match_t * restrict pool    = matches->pool;
    const bool is_pb2 = cm->is_pb2;
    const uint32_t max_dist = (ctx->bt_max_dist > PACA_LDM_MAX_WINDOW) ? ctx->bt_max_dist : PACA_LDM_MAX_WINDOW;

    int n_ml_ctx = is_pb2 ? 8 : 2;
    for (int k = 0; k < n_ml_ctx; k++) {
        for (uint32_t l = 2u; l <= PACA_MF_MAX_MATCH; l++) {
            uint32_t ev = 0; int ex = 0;
            uint8_t mb = paca_len_to_bin(l - 2u, &ev, &ex);
            ctx->ml_lut[k][l] = cm->ml_cost[k][mb] + (float)ex;
        }
    }

    float slot_rb[104];
    for (uint32_t slot = 0; slot < 100u; slot++) {
        uint32_t bd = 0; int rb = 0, ua = 0;
        paca_slot_to_dist_v2((uint8_t)slot, is_pb2, &bd, &rb, &ua);
        slot_rb[slot] = (float)rb;
    }

    float align_cost_ex[21];
    for (uint32_t a = 0; a < 16u; a++) align_cost_ex[a] = cm->align4_cost[a];
    for (uint32_t a = 0; a < 4u; a++)  align_cost_ex[16u + a] = cm->align2_cost[a];
    align_cost_ex[20] = 0.0f;

    const float kInf = 1e30f;
    for (uint32_t u = 0; u < MF_DP_BUF; u++) dp_cost[u] = kInf;
    dp_cost[0] = 0.0f;
    dp_state[0].prev_packed = 0u;
    dp_state[0].rep[0] = 1u; dp_state[0].rep[1] = 4u;
    dp_state[0].rep[2] = 8u; dp_state[0].rep[3] = 16u;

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

        if (loc >= 512u && loc == furthest_loc) {
            mf_dp_flush_chunk(chunk_base, loc, furthest_loc, dp_cost, dp_state, out_toks, &out_tcnt);
            chunk_base = i;
            loc = 0u;
            furthest_loc = 0u;
        } else if (loc >= MF_DP_CHUNK) {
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
        const uint32_t lane = is_pb2 ? (uint32_t)(i & 3u) : 0u;
        const uint32_t ml_ctx = is_pb2 ? ((pwm << 2) | lane) : pwm;
        const float * restrict ml_l = ctx->ml_lut[ml_ctx];
        const float sov = cm->seq_overhead[pwm][lane];

        uint32_t max_ml_rem = (uint32_t)(len - i);
        if (max_ml_rem > PACA_MF_MAX_MATCH) max_ml_rem = PACA_MF_MAX_MATCH;

        uint32_t p_beg = pos_off[i];
        uint32_t p_end = pos_off[i + 1u];

        /* Fast-forward on natural cutpoint when huge match appears */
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
                uint32_t r0 = st.rep[0];
                if (r0 > 0u && r0 <= hist_len + i && r0 <= max_dist && max_ml_rem >= 2u &&
                    paca_read_le16(data + i) == paca_read_le16(data + i - r0)) {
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
                mf_update_rep4(st.rep, ff_ridx, ff_dist, dp_state[0].rep);
                i += ff_len;
                chunk_base = i;
                continue;
            }
        }

        /* 1. Literal transition */
        float lc;
        if (use_post_dlt && pwm && st.rep[0] > 0u && st.rep[0] <= hist_len + i) {
            lc = cm->post_dlt_cost[lane][(uint8_t)(data[i] - data[(ptrdiff_t)i - (ptrdiff_t)st.rep[0]])];
        } else if (lit_mode == PACA_LIT_O0) {
            lc = lit_o0[data[i]];
        } else if (lit_mode == PACA_LIT_O1_CLUST) {
            uint8_t prev = (i > 0u) ? data[i - 1u] : 0u;
            lc = cm->lit_cost[cm->ctx_lut[prev]][data[i]];
        } else if (lit_mode == PACA_LIT_ALIGN4) {
            lc = cm->align_lit_cost[i & 3u][data[i]];
        } else {
            lc = lit_o0[data[i]];
        }
        mf_dp_update(dp_cost, dp_state, loc + 1u, base + lc + (pwm ? 0.35f : 0.0f),
                     loc, st.rep, &furthest_loc);

        /* 2. DCache-10 matches (rep0..3 + rep0 +- {1,2,3} or {4,8,1}) */
        if (max_ml_rem >= 2u) {
            uint32_t dc[PACA_DCACHE_N];
            paca_fill_dcache(st.rep, is_pb2, dc);
            int n_dc = fast_mode ? ((!pwm && p_beg == p_end) ? 1 : 4) : (int)PACA_DCACHE_N;
            uint16_t cur2 = paca_read_le16(data + i);

            for (int r = 0; r < n_dc; r++) {
                uint32_t d = dc[r];
                if (d == 0u || d > hist_len + i || d > max_dist) continue;
                bool dup = false;
                for (int q = 0; q < r; q++) if (dc[q] == d) { dup = true; break; }
                if (dup) continue;
                const uint8_t *ref = data + i - d;
                if (paca_read_le16(ref) != cur2) continue;

                uint32_t max_l = 2u + mf_match_len_u64(data + i + 2u, ref + 2u, max_ml_rem - 2u);
                uint32_t nrep[4];
                mf_update_rep4(st.rep, (int8_t)r, d, nrep);
                uint32_t packed = loc | ((uint32_t)(r + 2) << 24);
                float base_s = base + sov;

                uint32_t cap = (max_l < dense_cap) ? max_l : dense_cap;
                for (uint32_t l = 2u; l <= cap; l++) {
                    float mc = base_s + cm->off_cost[paca_ml_to_cat(l)][r] + ml_l[l];
                    mf_dp_update(dp_cost, dp_state, loc + l, mc, packed, nrep, &furthest_loc);
                }
                if (max_l > dense_cap) {
                    if (!fast_mode) {
                        for (uint32_t l = (dense_cap + 16u) & ~15u; l < max_l; l += 16u) {
                            float mc = base_s + cm->off_cost[3][r] + ml_l[l];
                            mf_dp_update(dp_cost, dp_state, loc + l, mc, packed, nrep, &furthest_loc);
                        }
                        if (max_l > dense_cap + 1u) {
                            float mc = base_s + cm->off_cost[paca_ml_to_cat(max_l - 1u)][r] + ml_l[max_l - 1u];
                            mf_dp_update(dp_cost, dp_state, loc + max_l - 1u, mc, packed, nrep, &furthest_loc);
                        }
                    }
                    float mc = base_s + cm->off_cost[paca_ml_to_cat(max_l)][r] + ml_l[max_l];
                    mf_dp_update(dp_cost, dp_state, loc + max_l, mc, packed, nrep, &furthest_loc);
                }
                if (r == 0 && max_l >= 64u) break;
            }
        }

        /* 3. Dictionary matches from flat CSR pool */
        if (p_beg < p_end) {
            uint32_t prev_l = 2u;
            const uint32_t packed_dict = loc | (1u << 24);

            for (uint32_t p = p_beg; p < p_end; p++) {
                const paca_mf_match_t m = pool[p];
                uint32_t d     = m.dist;
                uint32_t max_l = m.len;
                uint32_t bin   = PACA_DCACHE_N + (uint32_t)m.slot;
                if (bin >= PACA_OFF_BINS) bin = PACA_OFF_BINS - 1u;
                float base_oc  = base + sov + slot_rb[m.slot] + align_cost_ex[m.asym_idx];

                uint32_t nrep[4] = {d, st.rep[0], st.rep[1], st.rep[2]};
                uint32_t start_l = (prev_l + 1u > 3u) ? (prev_l + 1u) : 3u;
                if (start_l <= dense_cap) {
                    uint32_t cap = (max_l < dense_cap) ? max_l : dense_cap;
                    for (uint32_t l = start_l; l <= cap; l++) {
                        float mc = base_oc + cm->off_cost[paca_ml_to_cat(l)][bin] + ml_l[l];
                        mf_dp_update(dp_cost, dp_state, loc + l, mc, packed_dict, nrep, &furthest_loc);
                    }
                }
                if (max_l > dense_cap) {
                    if (!fast_mode) {
                        uint32_t s2 = (start_l > dense_cap) ? start_l : (dense_cap + 1u);
                        uint32_t l = (s2 + 15u) & ~15u;
                        for (; l < max_l; l += 16u) {
                            float mc = base_oc + cm->off_cost[3][bin] + ml_l[l];
                            mf_dp_update(dp_cost, dp_state, loc + l, mc, packed_dict, nrep, &furthest_loc);
                        }
                        if (max_l - 1u >= start_l && max_l - 1u > dense_cap) {
                            float mc = base_oc + cm->off_cost[paca_ml_to_cat(max_l - 1u)][bin] + ml_l[max_l - 1u];
                            mf_dp_update(dp_cost, dp_state, loc + max_l - 1u, mc, packed_dict, nrep, &furthest_loc);
                        }
                    }
                    float mc = base_oc + cm->off_cost[paca_ml_to_cat(max_l)][bin] + ml_l[max_l];
                    mf_dp_update(dp_cost, dp_state, loc + max_l, mc, packed_dict, nrep, &furthest_loc);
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

static size_t mf_tokens_to_seqs(const paca_mf_tok_t *toks, size_t tcnt,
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

static void mf_em_mstep(const uint8_t *win_base, size_t hist_len,
                        const paca_mf_tok_t *toks, size_t tcnt,
                        mf_cost_model_t *cm, bool decide_post_dlt,
                        uint32_t (*o1_cnt)[256]) {
    const uint8_t *data = win_base + hist_len;
    const bool is_pb2 = cm->is_pb2;

    uint32_t o0_cnt[256] = {0};
    uint32_t a4_cnt[4][256];
    uint32_t dlt_cnt[4][256];
    uint32_t dlt_all[256] = {0};
    uint32_t post_raw_cnt[256] = {0};
    uint32_t ll_cnt[4][PACA_LEN_BINS];
    uint32_t ml_cnt[8][PACA_LEN_BINS];
    uint32_t off_cnt[4][PACA_OFF_BINS];
    uint32_t al4_cnt[PACA_ALIGN4_BINS] = {0};
    uint32_t al2_cnt[PACA_ALIGN2_BINS] = {0};

    memset(a4_cnt, 0, sizeof(a4_cnt));
    memset(dlt_cnt, 0, sizeof(dlt_cnt));
    memset(ll_cnt, 0, sizeof(ll_cnt));
    memset(ml_cnt, 0, sizeof(ml_cnt));
    memset(off_cnt, 0, sizeof(off_cnt));
    memset(o1_cnt, 0, 256u * 256u * sizeof(uint32_t));

    uint32_t lit_tot = 0, dlt_tot = 0, ll_tot[4] = {0};
    uint32_t cur_ll = 0, run_start = 0;
    uint8_t prev_was_match = 0;
    uint8_t prev_lit = 0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        uint32_t lane = is_pb2 ? (pos & 3u) : 0u;
        if (cur_ll == 0u) run_start = pos;

        if (toks[t].len == 0u) {
            uint8_t ch = data[pos];
            if (prev_was_match && toks[t].dist > 0u && toks[t].dist <= hist_len + pos) {
                uint8_t dlt = (uint8_t)(ch - data[(ptrdiff_t)pos - (ptrdiff_t)toks[t].dist]);
                dlt_cnt[lane][dlt]++;
                dlt_all[dlt]++;
                post_raw_cnt[ch]++;
                dlt_tot++;
                if (!cm->use_post_dlt) {
                    o0_cnt[ch]++;
                    o1_cnt[prev_lit][ch]++;
                    a4_cnt[pos & 3u][ch]++;
                    prev_lit = ch;
                    lit_tot++;
                }
            } else {
                o0_cnt[ch]++;
                o1_cnt[prev_lit][ch]++;
                a4_cnt[pos & 3u][ch]++;
                prev_lit = ch;
                lit_tot++;
            }
            cur_ll++;
            prev_was_match = 0;
        } else {
            uint32_t ev = 0; int ex = 0;
            uint32_t lctx = is_pb2 ? (run_start & 3u) : 0u;
            ll_cnt[lctx][paca_len_to_bin(cur_ll, &ev, &ex)]++;
            ll_tot[lctx]++;

            uint32_t lst = (cur_ll == 0u) ? 1u : 0u;
            uint32_t mctx = is_pb2 ? ((lst << 2) | lane) : lst;
            ml_cnt[mctx][paca_len_to_bin((uint32_t)(toks[t].len - 2u), &ev, &ex)]++;

            int mc = paca_ml_to_cat(toks[t].len);
            if (toks[t].rep_idx >= 0) {
                off_cnt[mc][toks[t].rep_idx]++;
            } else {
                uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
                uint8_t slot = paca_dist_to_slot_v2(toks[t].dist, is_pb2, &rv, &rb, &ua, &asym);
                uint32_t bin = PACA_DCACHE_N + slot;
                if (bin >= PACA_OFF_BINS) bin = PACA_OFF_BINS - 1u;
                off_cnt[mc][bin]++;
                if (ua == 1) al4_cnt[asym]++;
                else if (ua == 2) al2_cnt[asym]++;
            }
            cur_ll = 0;
            prev_was_match = 1;
        }
    }
    if (cur_ll > 0u) {
        uint32_t ev = 0; int ex = 0;
        uint32_t lctx = is_pb2 ? (run_start & 3u) : 0u;
        ll_cnt[lctx][paca_len_to_bin(cur_ll, &ev, &ex)]++;
        ll_tot[lctx]++;
    }

    if (decide_post_dlt && dlt_tot >= 64u) {
        double h_dlt = 0.0, h_raw = 0.0;
        uint32_t nz_dlt = 0;
        double inv_d = 1.0 / (double)dlt_tot;
        for (int s = 0; s < 256; s++) {
            if (dlt_all[s]) { nz_dlt++; h_dlt -= (double)dlt_all[s] * log2((double)dlt_all[s] * inv_d); }
            if (post_raw_cnt[s]) { h_raw -= (double)post_raw_cnt[s] * log2((double)post_raw_cnt[s] * inv_d); }
        }
        double overhead = 384.0 + (double)nz_dlt * 6.0;
        cm->use_post_dlt = (h_dlt + overhead + 128.0 < h_raw) ? 1 : 0;
    }

    if (is_pb2) {
        for (int l = 0; l < 4; l++) paca_tans_estimate_bits(ll_cnt[l], PACA_LEN_BINS, 9, cm->ll_cost[l]);
        for (int k = 0; k < 8; k++) paca_tans_estimate_bits(ml_cnt[k], PACA_LEN_BINS, 9, cm->ml_cost[k]);
        paca_tans_estimate_bits(al4_cnt, PACA_ALIGN4_BINS, 9, cm->align4_cost);
        paca_tans_estimate_bits(al2_cnt, PACA_ALIGN2_BINS, 9, cm->align2_cost);
    } else {
        paca_tans_estimate_bits(ll_cnt[0], PACA_LEN_BINS, 10, cm->ll_cost[0]);
        paca_tans_estimate_bits(ml_cnt[0], PACA_LEN_BINS, 9, cm->ml_cost[0]);
        paca_tans_estimate_bits(ml_cnt[1], PACA_LEN_BINS, 9, cm->ml_cost[1]);
    }
    for (int mc = 0; mc < 4; mc++) {
        paca_tans_estimate_bits(off_cnt[mc], PACA_OFF_BINS, 9, cm->off_cost[mc]);
    }

    for (int l = 0; l < (is_pb2 ? 4 : 1); l++) {
        cm->seq_overhead[1][l] = cm->ll_cost[l][0];
        cm->seq_overhead[0][l] = (ll_tot[l] > ll_cnt[l][0] && ll_tot[l] > 0)
            ? (float)(-log2((double)(ll_tot[l] - ll_cnt[l][0]) / (double)ll_tot[l])) + 1.2f
            : 2.0f;
    }

    if (cm->use_post_dlt && dlt_tot > 0u) {
        if (is_pb2) {
            for (int l = 0; l < 4; l++) paca_tans_estimate_bits(dlt_cnt[l], 256, 9, cm->post_dlt_cost[l]);
        } else {
            paca_tans_estimate_bits(dlt_all, 256, 9, cm->post_dlt_cost[0]);
        }
    }

    double o0_bits = paca_tans_estimate_bits(o0_cnt, 256, 10, NULL);
    double a4_bits = 1e30;
    if (lit_tot >= 256u) {
        a4_bits = 0.0;
        for (int a = 0; a < 4; a++) a4_bits += paca_tans_estimate_bits(a4_cnt[a], 256, 10, NULL);
    }

    uint8_t lut1[256];
    uint32_t cl1[PACA_TANS_MAX_CLUSTERS][256];
    uint32_t nclust = (lit_tot >= 8192u) ? 32u : ((lit_tot >= 2048u) ? 16u : 8u);
    int tlog = (nclust > 16u) ? 9 : 10;
    double o1_bits = (lit_tot >= 512u) ? paca_cluster_contexts(o1_cnt, nclust, tlog, lut1, cl1) : 1e30;

    if (a4_bits < o1_bits && a4_bits < o0_bits) {
        cm->lit_mode = PACA_LIT_ALIGN4;
        for (int a = 0; a < 4; a++) paca_tans_estimate_bits(a4_cnt[a], 256, 10, cm->align_lit_cost[a]);
    } else if (o1_bits < o0_bits) {
        cm->lit_mode = PACA_LIT_O1_CLUST;
        memcpy(cm->ctx_lut, lut1, 256);
        for (uint32_t k = 0; k < nclust; k++) paca_tans_estimate_bits(cl1[k], 256, tlog, cm->lit_cost[k]);
    } else {
        cm->lit_mode = PACA_LIT_O0;
        float tmp[256];
        paca_tans_estimate_bits(o0_cnt, 256, 10, tmp);
        for (uint32_t k = 0; k < PACA_TANS_MAX_CLUSTERS; k++) memcpy(cm->lit_cost[k], tmp, sizeof(tmp));
    }
}

size_t paca_mf_parse_block(paca_mf_ctx_t *ctx,
                           const uint8_t *win_base, size_t hist_len, size_t len,
                           int level, bool is_pb2,
                           paca_mf_seq_t *out_seqs,
                           uint32_t *out_tail_ll,
                           int *out_use_post_dlt) {
    if (out_use_post_dlt) *out_use_post_dlt = 0;
    if (!ctx || !win_base || !out_seqs || !out_tail_ll || len == 0) {
        if (out_tail_ll) *out_tail_ll = (uint32_t)len;
        return 0;
    }

    if (level <= 2) {
        return mf_parse_fast(ctx, win_base, hist_len, len, level, out_seqs, out_tail_ll);
    }
    if (level <= 5) {
        return mf_parse_lazy(ctx, win_base, hist_len, len, level, is_pb2, out_seqs, out_tail_ll);
    }
    if (level == 6) {
        return mf_parse_tier6_simd16_lazy2(ctx, win_base, hist_len, len, is_pb2,
                                           out_seqs, out_tail_ll, out_use_post_dlt);
    }

    /* Levels 7..9: Persistent BT3+BT4 + Cutpoint SoA Viterbi DP + Adaptive EM */
    paca_mf_block_matches_t matches;
    if (!mf_bt_find_block(ctx, win_base, hist_len, len, level, is_pb2, &matches)) {
        return mf_parse_lazy(ctx, win_base, hist_len, len, 5, is_pb2, out_seqs, out_tail_ll);
    }

    mf_cost_model_t cm;
    mf_init_default_costs(&cm, is_pb2);
    mf_seed_lit_costs_o0(win_base + hist_len, len, &cm);

    paca_mf_tok_t *toks = ctx->dp_toks;
    size_t tcnt = 0;

    if (level >= 9) {
        tcnt = mf_viterbi_core(ctx, win_base, hist_len, len, &matches, &cm, true, toks);
        mf_em_mstep(win_base, hist_len, toks, tcnt, &cm, true, ctx->em_o1_cnt);
        if (cm.use_post_dlt || cm.lit_mode != PACA_LIT_O0) {
            tcnt = mf_viterbi_core(ctx, win_base, hist_len, len, &matches, &cm, true, toks);
            mf_em_mstep(win_base, hist_len, toks, tcnt, &cm, false, ctx->em_o1_cnt);
        }
        tcnt = mf_viterbi_core(ctx, win_base, hist_len, len, &matches, &cm, false, toks);
    } else {
        tcnt = mf_viterbi_core(ctx, win_base, hist_len, len, &matches, &cm, true, toks);
        mf_em_mstep(win_base, hist_len, toks, tcnt, &cm, true, ctx->em_o1_cnt);
        tcnt = mf_viterbi_core(ctx, win_base, hist_len, len, &matches, &cm, true, toks);
    }

    if (out_use_post_dlt) *out_use_post_dlt = cm.use_post_dlt;
    return mf_tokens_to_seqs(toks, tcnt, out_seqs, out_tail_ll);
}

/* ============================================================================
 * Generalized Gram512/1024/2048 uint16_t Persistent Match-Finder & Viterbi DP
 *   - Tier 6: NEON 16-way SwissTable + H2/H3 (up to 4M tokens)
 *   - Tier 9: Exact-Hash2 (1M + 128K chain) + Hash3 (1M) + Hash4 (2M) + Hash8 (2M)
 *             up to 32M-token window (~80-100 MiB raw!) + 2-Pass SoA Viterbi DP!
 * ============================================================================ */

#define U16_H2_BITS     15u
#define U16_H2_SIZE     (1u << U16_H2_BITS)
#define U16_H3_BITS     16u
#define U16_H3_SIZE     (1u << U16_H3_BITS)

#define U16_EX_H2_BITS  20u
#define U16_EX_H2_SIZE  (1u << U16_EX_H2_BITS) /* 1M entries (exact for Gram1024!) */
#define U16_EX_P2_SIZE  (1u << 17)             /* 128K ring for H2 chain */
#define U16_EX_P2_MASK  (U16_EX_P2_SIZE - 1u)
#define U16_EX_H3_BITS  21u
#define U16_EX_H3_SIZE  (1u << U16_EX_H3_BITS) /* 2M entries */
#define U16_EX_H4_BITS  22u
#define U16_EX_H4_SIZE  (1u << U16_EX_H4_BITS) /* 4M entries */
#define U16_EX_H8_BITS  22u
#define U16_EX_H8_SIZE  (1u << U16_EX_H8_BITS) /* 4M entries */

static inline uint32_t u16_hash2(const uint16_t *p, uint32_t bits) {
    uint32_t v = ((uint32_t)p[0] << 11) | (uint32_t)p[1];
    return (v * 2654435761u) >> (32u - bits);
}

static inline uint32_t u16_exact_h2(const uint16_t *p, uint32_t n_alpha) {
    if (n_alpha <= 1024u) {
        return (((uint32_t)p[0] & 1023u) << 10) | ((uint32_t)p[1] & 1023u);
    }
    uint64_t k = (uint64_t)p[0] | ((uint64_t)p[1] << 16);
    return (uint32_t)((k * 11400714819323198485ULL) >> (64u - U16_EX_H2_BITS));
}

static inline uint32_t u16_hash3(const uint16_t *p, uint32_t bits) {
    uint64_t k = (uint64_t)p[0] | ((uint64_t)p[1] << 16) | ((uint64_t)p[2] << 32);
    return (uint32_t)((k * 11400714819323198485ULL) >> (64u - bits));
}

static inline uint32_t u16_hash4(const uint16_t *p, uint32_t bits) {
    uint64_t v;
    memcpy(&v, p, 8);
    return (uint32_t)((v * 11400714819323198485ULL) >> (64u - bits));
}

static inline uint32_t u16_hash8(const uint16_t *p, uint32_t bits) {
    uint64_t a, b;
    memcpy(&a, p, 8);
    memcpy(&b, p + 4, 8);
    return (uint32_t)(((a ^ (b * 0x9e3779b97f4a7c15ULL)) * 11400714819323198485ULL) >> (64u - bits));
}

struct paca_mf_u16_ctx {
    int             level;
    size_t          max_block;
    uint32_t        max_window;
    uint32_t        bt_win_bits;
    uint32_t        bt_win_size;
    uint32_t        bt_win_mask;
    uint32_t        bt_max_dist;

    uint32_t        abs_pos;
    uint32_t        low_limit;
    const uint16_t *last_end_ptr;
    int             last_tier;
    uint32_t        last_alpha;

    /* Tier 6 tables */
    mf_h3_2way_t       *h2;
    mf_h3_2way_t       *h3;
    mf_simd16_bucket_t *simd16_tbl;

    /* Tier 9 Exact-Hash2 + Hash3 + Hash4 + Hash8 (up to 32M-token window!) */
    uint32_t           *ex_head2;
    uint32_t           *ex_prev2;
    uint32_t           *ex_head3;
    uint32_t           *ex_head4;
    uint32_t           *ex_prev4;
    uint32_t           *ex_head8;
    uint32_t           *ex_prev8;

    uint32_t           *pos_off;
    paca_mf_match_t    *pool;
    size_t              pool_cap;

    float              *dp_cost;
    mf_dp_state_t      *dp_state;
    paca_mf_tok_t      *dp_toks;
    float               ml_lut[2][PACA_MF_MAX_MATCH + 1];
};

static bool u16_ensure_dp_alloc(paca_mf_u16_ctx_t *ctx) {
    size_t nb = ctx->max_block;
    if (!ctx->pos_off) {
        ctx->pos_off  = (uint32_t *)mf_aligned_calloc(64, (nb + 2u) * sizeof(uint32_t));
        ctx->pool_cap = nb * 5u + 65536u;
        ctx->pool     = (paca_mf_match_t *)mf_aligned_calloc(64, ctx->pool_cap * sizeof(paca_mf_match_t));
        ctx->dp_cost  = (float *)mf_aligned_calloc(64, MF_DP_BUF * sizeof(float));
        ctx->dp_state = (mf_dp_state_t *)mf_aligned_calloc(64, MF_DP_BUF * sizeof(mf_dp_state_t));
        ctx->dp_toks  = (paca_mf_tok_t *)mf_aligned_calloc(64, (nb + 2u) * sizeof(paca_mf_tok_t));
        if (!ctx->pos_off || !ctx->pool || !ctx->dp_cost || !ctx->dp_state || !ctx->dp_toks) return false;
    }
    return true;
}

static bool u16_ensure_tier_alloc(paca_mf_u16_ctx_t *ctx, int level) {
    if (level <= 6) {
        if (!ctx->h2) {
            ctx->h2 = (mf_h3_2way_t *)mf_aligned_calloc(64, U16_H2_SIZE * sizeof(mf_h3_2way_t));
            ctx->h3 = (mf_h3_2way_t *)mf_aligned_calloc(64, U16_H3_SIZE * sizeof(mf_h3_2way_t));
            if (!ctx->h2 || !ctx->h3) return false;
        }
        if (!ctx->simd16_tbl) {
            ctx->simd16_tbl = (mf_simd16_bucket_t *)mf_aligned_calloc(128, MF_SIMD16_SIZE * sizeof(mf_simd16_bucket_t));
            if (!ctx->simd16_tbl) return false;
        }
    } else {
        if (!ctx->ex_head4) {
            ctx->ex_head2 = (uint32_t *)mf_aligned_calloc(64, U16_EX_H2_SIZE * sizeof(uint32_t));
            ctx->ex_prev2 = (uint32_t *)mf_aligned_calloc(64, U16_EX_P2_SIZE * sizeof(uint32_t));
            ctx->ex_head3 = (uint32_t *)mf_aligned_calloc(64, U16_EX_H3_SIZE * sizeof(uint32_t));
            ctx->ex_head4 = (uint32_t *)mf_aligned_calloc(64, U16_EX_H4_SIZE * sizeof(uint32_t));
            ctx->ex_prev4 = (uint32_t *)mf_aligned_calloc(64, (size_t)ctx->bt_win_size * sizeof(uint32_t));
            ctx->ex_head8 = (uint32_t *)mf_aligned_calloc(64, U16_EX_H8_SIZE * sizeof(uint32_t));
            ctx->ex_prev8 = (uint32_t *)mf_aligned_calloc(64, (size_t)ctx->bt_win_size * sizeof(uint32_t));
            if (!ctx->ex_head2 || !ctx->ex_prev2 || !ctx->ex_head3 ||
                !ctx->ex_head4 || !ctx->ex_prev4 || !ctx->ex_head8 || !ctx->ex_prev8) {
                return false;
            }
        }
        if (!u16_ensure_dp_alloc(ctx)) return false;
    }
    return true;
}

paca_mf_u16_ctx_t *paca_mf_u16_create(int level, size_t max_block, size_t max_window_toks) {
    if (level < 6) level = 6;
    if (level > 9) level = 9;
    if (max_block == 0) max_block = 262144u;
    if (max_window_toks == 0 || max_window_toks > PACA_GRAM_MAX_HIST) max_window_toks = PACA_GRAM_MAX_HIST;

    paca_mf_u16_ctx_t *ctx = (paca_mf_u16_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->level       = level;
    ctx->max_block   = max_block;
    ctx->max_window  = (uint32_t)max_window_toks;
    ctx->bt_win_bits = calc_win_bits(max_window_toks, 18u, 25u);
    ctx->bt_win_size = 1u << ctx->bt_win_bits;
    ctx->bt_win_mask = ctx->bt_win_size - 1u;
    ctx->bt_max_dist = (ctx->bt_win_size - 1u < ctx->max_window) ? (ctx->bt_win_size - 1u) : ctx->max_window;
    ctx->abs_pos     = 1u;
    ctx->low_limit   = 1u;

    if (!u16_ensure_tier_alloc(ctx, level)) {
        paca_mf_u16_destroy(ctx);
        return NULL;
    }
    return ctx;
}

void paca_mf_u16_destroy(paca_mf_u16_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->h2);
    free(ctx->h3);
    free(ctx->simd16_tbl);
    free(ctx->ex_head2);
    free(ctx->ex_prev2);
    free(ctx->ex_head3);
    free(ctx->ex_head4);
    free(ctx->ex_prev4);
    free(ctx->ex_head8);
    free(ctx->ex_prev8);
    free(ctx->pos_off);
    free(ctx->pool);
    free(ctx->dp_cost);
    free(ctx->dp_state);
    free(ctx->dp_toks);
    free(ctx);
}

static void u16_hard_zero(paca_mf_u16_ctx_t *ctx) {
    if (ctx->h2)         memset(ctx->h2, 0, U16_H2_SIZE * sizeof(mf_h3_2way_t));
    if (ctx->h3)         memset(ctx->h3, 0, U16_H3_SIZE * sizeof(mf_h3_2way_t));
    if (ctx->simd16_tbl) memset(ctx->simd16_tbl, 0, MF_SIMD16_SIZE * sizeof(mf_simd16_bucket_t));
    if (ctx->ex_head2)   memset(ctx->ex_head2, 0, U16_EX_H2_SIZE * sizeof(uint32_t));
    if (ctx->ex_prev2)   memset(ctx->ex_prev2, 0, U16_EX_P2_SIZE * sizeof(uint32_t));
    if (ctx->ex_head3)   memset(ctx->ex_head3, 0, U16_EX_H3_SIZE * sizeof(uint32_t));
    if (ctx->ex_head4)   memset(ctx->ex_head4, 0, U16_EX_H4_SIZE * sizeof(uint32_t));
    if (ctx->ex_prev4)   memset(ctx->ex_prev4, 0, (size_t)ctx->bt_win_size * sizeof(uint32_t));
    if (ctx->ex_head8)   memset(ctx->ex_head8, 0, U16_EX_H8_SIZE * sizeof(uint32_t));
    if (ctx->ex_prev8)   memset(ctx->ex_prev8, 0, (size_t)ctx->bt_win_size * sizeof(uint32_t));
    ctx->abs_pos      = 1u;
    ctx->low_limit    = 1u;
    ctx->last_end_ptr = NULL;
}

void paca_mf_u16_reset(paca_mf_u16_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->abs_pos >= MF_POS_WRAP_LIM) {
        u16_hard_zero(ctx);
    } else {
        ctx->low_limit    = ctx->abs_pos;
        ctx->last_end_ptr = NULL;
    }
}

static inline void u16_guard_wrap(paca_mf_u16_ctx_t *ctx, size_t need) {
    if (__builtin_expect((uint64_t)ctx->abs_pos + (uint64_t)need + 16u >= (uint64_t)MF_POS_WRAP_LIM, 0)) {
        u16_hard_zero(ctx);
    }
}

static inline void u16_simd16_insert_pos(const uint16_t *win_base, size_t p, uint32_t win_abs,
                                         mf_h3_2way_t * restrict h2, mf_h3_2way_t * restrict h3,
                                         mf_simd16_bucket_t * restrict tbl, bool do_h23) {
    uint32_t abs_p = win_abs + (uint32_t)p;
    const uint16_t *pp = win_base + p;
    if (do_h23) {
        uint32_t k2 = u16_hash2(pp, U16_H2_BITS);
        h2[k2].pos[1] = h2[k2].pos[0]; h2[k2].pos[0] = abs_p;
        uint32_t k3 = u16_hash3(pp, U16_H3_BITS);
        h3[k3].pos[1] = h3[k3].pos[0]; h3[k3].pos[0] = abs_p;
    }
    uint64_t v8; memcpy(&v8, pp, 8);
    uint64_t h = v8 * 11400714819323198485ULL;
    uint32_t bi = (uint32_t)(h >> (64u - MF_SIMD16_BITS));
    uint8_t  tg8  = (uint8_t)(h >> (64u - MF_SIMD16_BITS - 8u));
    uint16_t tg16 = (uint16_t)(h >> (64u - MF_SIMD16_BITS - 24u));
    mf_simd16_insert(&tbl[bi], tg8, tg16, abs_p);
}

static inline mf_t6_cand_t u16_simd16_find_best(const uint16_t *win_base, size_t total, size_t i,
                                                uint32_t win_abs, uint32_t base_limit, uint32_t max_win,
                                                const uint32_t dc[PACA_DCACHE_N], int n_dc,
                                                mf_h3_2way_t * restrict h2, mf_h3_2way_t * restrict h3,
                                                mf_simd16_bucket_t * restrict tbl, bool do_insert,
                                                const float tok_cost[PACA_GRAM_MAX_TOK], float avg_tok,
                                                const float ml_cost_approx[64], const float slot_cost[104]) {
    mf_t6_cand_t best = {0, 0, -1, 0.0f};
    const uint16_t *ip = win_base + i;
    uint32_t max_ml = (uint32_t)(total - i);
    if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
    const uint32_t cur_abs = win_abs + (uint32_t)i;
    const uint32_t limit = (cur_abs > max_win && cur_abs - max_win > base_limit)
                         ? (cur_abs - max_win) : base_limit;

    #define U16_LIT_BITS(ML) ({ \
        float _s = 0.0f; \
        if ((ML) <= 12u) { for (uint32_t _k = 0; _k < (ML); _k++) _s += tok_cost[ip[_k] & 2047u]; } \
        else { _s = (float)(ML) * avg_tok; } \
        _s; \
    })

    for (int r = 0; r < n_dc; r++) {
        uint32_t d = dc[r];
        if (d == 0u || d > i || d > max_win) continue;
        const uint16_t *rp = ip - d;
        if (rp[0] == ip[0] && rp[1] == ip[1]) {
            uint32_t ml = 2u + mf_match_len_u16(ip + 2u, rp + 2u, max_ml - 2u);
            float mc = ((ml < 64u) ? ml_cost_approx[ml] : (4.5f + (float)paca_ilog2_u32(ml))) + 2.2f + (float)r * 0.5f;
            float g = U16_LIT_BITS(ml) - mc;
            if (g > best.gain) { best.ml = ml; best.dist = d; best.rep_idx = (int8_t)r; best.gain = g; }
        }
    }

    if (i + 4u <= total) {
        uint64_t v8; memcpy(&v8, ip, 8);
        uint64_t h = v8 * 11400714819323198485ULL;
        uint32_t bi = (uint32_t)(h >> (64u - MF_SIMD16_BITS));
        uint8_t  tg8  = (uint8_t)(h >> (64u - MF_SIMD16_BITS - 8u));
        uint16_t tg16 = (uint16_t)(h >> (64u - MF_SIMD16_BITS - 24u));
        mf_simd16_bucket_t *bkt = &tbl[bi];
        if (best.ml < 48u) {
            uint32_t mm = mf_simd16_tag_mask(bkt, tg8);
            while (mm != 0) {
                int k = __builtin_ctz(mm);
                mm &= mm - 1u;
                if (bkt->tag_hi[k] != tg16) continue;
                uint32_t cpos = bkt->pos[k];
                if (cpos < limit || cpos >= cur_abs) continue;
                const uint16_t *rp = win_base + (cpos - win_abs);
                uint64_t r8; memcpy(&r8, rp, 8);
                if (r8 == v8) {
                    uint32_t d = cur_abs - cpos;
                    uint32_t ml = 4u + mf_match_len_u16(ip + 4u, rp + 4u, max_ml - 4u);
                    uint8_t asym = 20u;
                    uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                    float mc = ((ml < 64u) ? ml_cost_approx[ml] : (4.5f + (float)paca_ilog2_u32(ml))) + slot_cost[slot];
                    float g = U16_LIT_BITS(ml) - mc;
                    if (g > best.gain) {
                        best.ml = ml; best.dist = d; best.rep_idx = -1; best.gain = g;
                        if (ml >= 48u) break;
                    }
                }
            }
        }
        if (do_insert) mf_simd16_insert(bkt, tg8, tg16, cur_abs);
    }

    if (i + 3u <= total) {
        uint32_t k3 = u16_hash3(ip, U16_H3_BITS);
        uint32_t c3s[2] = {h3[k3].pos[0], h3[k3].pos[1]};
        if (do_insert) { h3[k3].pos[1] = c3s[0]; h3[k3].pos[0] = cur_abs; }
        if (best.ml < 4u) {
            uint32_t lim3 = (cur_abs > 131072u && cur_abs - 131072u > base_limit) ? (cur_abs - 131072u) : base_limit;
            for (int k = 0; k < 2; k++) {
                uint32_t c = c3s[k];
                if (c < lim3 || c >= cur_abs) break;
                const uint16_t *rp = win_base + (c - win_abs);
                if (rp[0] == ip[0] && rp[1] == ip[1] && rp[2] == ip[2]) {
                    uint32_t d = cur_abs - c;
                    uint32_t ml = 3u + mf_match_len_u16(ip + 3u, rp + 3u, max_ml - 3u);
                    uint8_t asym = 20u;
                    uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                    float mc = ((ml < 64u) ? ml_cost_approx[ml] : (4.5f + (float)paca_ilog2_u32(ml))) + slot_cost[slot];
                    float g = U16_LIT_BITS(ml) - mc;
                    if (g > best.gain) { best.ml = ml; best.dist = d; best.rep_idx = -1; best.gain = g; }
                }
            }
        }
    }

    if (i + 2u <= total) {
        uint32_t k2 = u16_hash2(ip, U16_H2_BITS);
        uint32_t c2s[2] = {h2[k2].pos[0], h2[k2].pos[1]};
        if (do_insert) { h2[k2].pos[1] = c2s[0]; h2[k2].pos[0] = cur_abs; }
        if (best.ml < 3u) {
            uint32_t lim2 = (cur_abs > 32768u && cur_abs - 32768u > base_limit) ? (cur_abs - 32768u) : base_limit;
            for (int k = 0; k < 2; k++) {
                uint32_t c = c2s[k];
                if (c < lim2 || c >= cur_abs) break;
                const uint16_t *rp = win_base + (c - win_abs);
                if (rp[0] == ip[0] && rp[1] == ip[1]) {
                    uint32_t d = cur_abs - c;
                    uint32_t ml = 2u + mf_match_len_u16(ip + 2u, rp + 2u, max_ml - 2u);
                    uint8_t asym = 20u;
                    uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                    float mc = ((ml < 64u) ? ml_cost_approx[ml] : (4.5f + (float)paca_ilog2_u32(ml))) + slot_cost[slot];
                    float g = U16_LIT_BITS(ml) - mc;
                    if (g > best.gain) { best.ml = ml; best.dist = d; best.rep_idx = -1; best.gain = g; }
                }
            }
        }
    }
    #undef U16_LIT_BITS
    return best;
}

static size_t u16_parse_tier6(paca_mf_u16_ctx_t *ctx,
                              const uint16_t *win_base, size_t hist_len, size_t len,
                              uint32_t n_alpha,
                              paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!u16_ensure_tier_alloc(ctx, 6)) { *out_tail_ll = (uint32_t)len; return 0; }
    if (n_alpha > PACA_GRAM_MAX_TOK) n_alpha = PACA_GRAM_MAX_TOK;
    const uint16_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t max_win = ctx->max_window;

    bool continuous = (hist_len > 0 && ctx->last_tier == 6 && ctx->last_alpha == n_alpha && ctx->last_end_ptr == data);
    if (!continuous) {
        paca_mf_u16_reset(ctx);
        u16_guard_wrap(ctx, total);
    } else {
        u16_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        size_t b0 = (hist_len >= 3u) ? (hist_len - 3u) : 0u;
        for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
            u16_simd16_insert_pos(win_base, p, win_abs, ctx->h2, ctx->h3, ctx->simd16_tbl, true);
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = 524288u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
            size_t h2_s = (hist_len > 65536u) ? (hist_len - 65536u) : 0;
            for (size_t p = s0; p < hist_len && p + 4u <= total; p++) {
                u16_simd16_insert_pos(win_base, p, win_abs, ctx->h2, ctx->h3, ctx->simd16_tbl, p >= h2_s);
            }
        }
    }

    uint32_t tcnt[PACA_GRAM_MAX_TOK];
    memset(tcnt, 0, n_alpha * sizeof(uint32_t));
    for (size_t k = 0; k < len; k++) if (data[k] < n_alpha) tcnt[data[k]]++;
    float tok_cost[PACA_GRAM_MAX_TOK];
    double inv_n = 1.0 / (double)len, h0 = 0.0;
    for (uint32_t s = 0; s < PACA_GRAM_MAX_TOK; s++) {
        if (s < n_alpha && tcnt[s]) {
            double c = -log2((double)tcnt[s] * inv_n);
            tok_cost[s] = (float)c;
            h0 += (double)tcnt[s] * inv_n * c;
        } else {
            tok_cost[s] = 13.0f;
        }
    }
    float avg_tok = (float)h0;

    float ml_cost_approx[64];
    for (uint32_t l = 2u; l < 64u; l++) {
        uint32_t ev; int ex;
        uint8_t mb = paca_len_to_bin(l - 2u, &ev, &ex);
        ml_cost_approx[l] = 3.0f + 0.18f * (float)mb + (float)ex;
    }
    float slot_cost[104];
    for (uint32_t slot = 0; slot < 100u; slot++) {
        uint32_t bd = 0; int rb = 0, ua = 0;
        paca_slot_to_dist_v2((uint8_t)slot, false, &bd, &rb, &ua);
        slot_cost[slot] = 5.5f + (float)rb;
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
    size_t nseq = 0;
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    uint32_t dc[PACA_DCACHE_N];
    size_t anchor = hist_len, i = hist_len;

    while (i + 2u <= total) {
        size_t miss = i - anchor;
        paca_fill_dcache(rep, false, dc);
        int n_dc = (miss <= 2u) ? (int)PACA_DCACHE_N : 4;
        mf_t6_cand_t m0 = u16_simd16_find_best(win_base, total, i, win_abs, base_limit, max_win,
                                               dc, n_dc, ctx->h2, ctx->h3, ctx->simd16_tbl, true,
                                               tok_cost, avg_tok, ml_cost_approx, slot_cost);
        if (m0.ml >= 2u && m0.gain > 0.8f) {
            if (m0.ml < 24u && i + 3u <= total) {
                mf_t6_cand_t m1 = u16_simd16_find_best(win_base, total, i + 1u, win_abs, base_limit, max_win,
                                                       dc, 4, ctx->h2, ctx->h3, ctx->simd16_tbl, true,
                                                       tok_cost, avg_tok, ml_cost_approx, slot_cost);
                if (m1.ml >= 2u && m1.gain > m0.gain + 1.5f) {
                    m0 = m1;
                    i++;
                }
            }
            size_t mi = i; uint32_t ml = m0.ml;
            if (m0.rep_idx < 0 && mi > anchor && mi > m0.dist) {
                size_t mr = mi - m0.dist;
                while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) { mi--; mr--; ml++; }
            }
            int8_t ridx = m0.rep_idx;
            if (ridx < 0) {
                for (int r = 0; r < (int)PACA_DCACHE_N; r++) if (dc[r] == m0.dist) { ridx = (int8_t)r; break; }
            }
            out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
            out_seqs[nseq].ml      = ml;
            out_seqs[nseq].dist    = m0.dist;
            out_seqs[nseq].rep_idx = ridx;
            nseq++;

            uint32_t nrep[4];
            mf_update_rep4(rep, ridx, m0.dist, nrep);
            memcpy(rep, nrep, sizeof(rep));

            size_t end_m = mi + ml;
            size_t ins_end = (ml > 20u) ? (i + 10u) : end_m;
            for (size_t p = i + 2u; p < ins_end && p + 4u <= total; p++) {
                u16_simd16_insert_pos(win_base, p, win_abs, ctx->h2, ctx->h3, ctx->simd16_tbl, true);
            }
            i = end_m;
            anchor = i;
        } else {
            i++;
        }
    }

    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 6;
    ctx->last_alpha   = n_alpha;
    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

static bool u16_pool_reserve(paca_mf_u16_ctx_t *ctx, size_t need) {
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

static inline void u16_ex_insert_one(paca_mf_u16_ctx_t *ctx, const uint16_t *win_base,
                                     size_t p, size_t total, uint32_t win_abs, uint32_t n_alpha) {
    uint32_t apos = win_abs + (uint32_t)p;
    const uint16_t *cp = win_base + p;
    if (p + 2u <= total) {
        uint32_t h2 = u16_exact_h2(cp, n_alpha);
        ctx->ex_prev2[apos & U16_EX_P2_MASK] = ctx->ex_head2[h2];
        ctx->ex_head2[h2] = apos;
    }
    if (p + 3u <= total) {
        ctx->ex_head3[u16_hash3(cp, U16_EX_H3_BITS)] = apos;
    }
    if (p + 4u <= total) {
        uint32_t h4 = u16_hash4(cp, U16_EX_H4_BITS);
        ctx->ex_prev4[apos & ctx->bt_win_mask] = ctx->ex_head4[h4];
        ctx->ex_head4[h4] = apos;
    }
    if (p + 8u <= total) {
        uint32_t h8 = u16_hash8(cp, U16_EX_H8_BITS);
        ctx->ex_prev8[apos & ctx->bt_win_mask] = ctx->ex_head8[h8];
        ctx->ex_head8[h8] = apos;
    }
}

size_t paca_mf_parse_block_u16(paca_mf_u16_ctx_t *ctx,
                               const uint16_t *win_base, size_t hist_len, size_t len,
                               uint32_t n_alpha, int level,
                               paca_mf_seq_t *out_seqs,
                               uint32_t *out_tail_ll) {
    if (!ctx || !win_base || !out_seqs || !out_tail_ll || len == 0) {
        if (out_tail_ll) *out_tail_ll = (uint32_t)len;
        return 0;
    }
    if (n_alpha > PACA_GRAM_MAX_TOK) n_alpha = PACA_GRAM_MAX_TOK;
    if (level <= 6) {
        return u16_parse_tier6(ctx, win_base, hist_len, len, n_alpha, out_seqs, out_tail_ll);
    }

    if (!u16_ensure_tier_alloc(ctx, 9)) {
        return u16_parse_tier6(ctx, win_base, hist_len, len, n_alpha, out_seqs, out_tail_ll);
    }
    if (len > ctx->max_block) {
        free(ctx->pos_off); ctx->pos_off = NULL;
        free(ctx->pool);    ctx->pool = NULL;
        free(ctx->dp_cost); ctx->dp_cost = NULL;
        free(ctx->dp_state);ctx->dp_state = NULL;
        free(ctx->dp_toks); ctx->dp_toks = NULL;
        ctx->max_block = len;
        if (!u16_ensure_dp_alloc(ctx)) return u16_parse_tier6(ctx, win_base, hist_len, len, n_alpha, out_seqs, out_tail_ll);
    }

    const uint16_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t win_mask = ctx->bt_win_mask;
    const uint32_t max_dist = ctx->bt_max_dist;
    const uint32_t max_cands = 12u;

    bool continuous = (hist_len > 0 && ctx->last_tier == 9 && ctx->last_alpha == n_alpha && ctx->last_end_ptr == data);
    if (!continuous) {
        paca_mf_u16_reset(ctx);
        u16_guard_wrap(ctx, total);
    } else {
        u16_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        size_t b0 = (hist_len >= 7u) ? (hist_len - 7u) : 0u;
        for (size_t p = b0; p < hist_len; p++) {
            u16_ex_insert_one(ctx, win_base, p, total, win_abs, n_alpha);
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        for (size_t p = 0; p < hist_len; p++) {
            u16_ex_insert_one(ctx, win_base, p, total, win_abs, n_alpha);
        }
    }

    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
    uint32_t * restrict pos_off  = ctx->pos_off;
    uint32_t * restrict ex_head2 = ctx->ex_head2;
    uint32_t * restrict ex_prev2 = ctx->ex_prev2;
    uint32_t * restrict ex_head3 = ctx->ex_head3;
    uint32_t * restrict ex_head4 = ctx->ex_head4;
    uint32_t * restrict ex_prev4 = ctx->ex_prev4;
    uint32_t * restrict ex_head8 = ctx->ex_head8;
    uint32_t * restrict ex_prev8 = ctx->ex_prev8;
    size_t pool_sz = 0;

    for (size_t idx = 0; idx < len; ) {
        pos_off[idx] = (uint32_t)pool_sz;
        if (pool_sz + max_cands + 4u > ctx->pool_cap) {
            if (!u16_pool_reserve(ctx, pool_sz + max_cands + 65536u)) {
                return u16_parse_tier6(ctx, win_base, hist_len, len, n_alpha, out_seqs, out_tail_ll);
            }
        }
        paca_mf_match_t * restrict pool = ctx->pool;
        const size_t i = hist_len + idx;
        const uint32_t pos = blk_abs + (uint32_t)idx;
        const uint16_t *cur_p = win_base + i;
        uint32_t max_ml = (uint32_t)(total - i);
        if (max_ml > PACA_MF_MAX_MATCH) max_ml = PACA_MF_MAX_MATCH;
        if (max_ml < 2u) { idx++; continue; }

        const uint32_t limit = (pos > max_dist && pos - max_dist > base_limit) ? (pos - max_dist) : base_limit;
        uint32_t best_len = 1u;
        uint32_t cnt = 0;

        /* 1. Exact-Hash2 (1M table + 128K chain, 4 steps, up to 64K token dist!) */
        {
            uint32_t h2 = u16_exact_h2(cur_p, n_alpha);
            uint32_t cur = ex_head2[h2];
            ex_prev2[pos & U16_EX_P2_MASK] = cur;
            ex_head2[h2] = pos;
            uint32_t lim2 = (pos > 65536u && pos - 65536u > base_limit) ? (pos - 65536u) : base_limit;
            int st = 0;
            while (cur >= lim2 && cur < pos && st < 4) {
                const uint16_t *rp = win_base + (cur - win_abs);
                if (rp[0] == cur_p[0] && rp[1] == cur_p[1]) {
                    uint32_t ml = 2u + mf_match_len_u16(cur_p + 2u, rp + 2u, max_ml - 2u);
                    if (ml > best_len) {
                        uint32_t d = pos - cur;
                        uint8_t asym = 20u;
                        uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                        best_len = ml;
                        pool[pool_sz + cnt].dist = d; pool[pool_sz + cnt].len = (uint16_t)ml;
                        pool[pool_sz + cnt].slot = slot; pool[pool_sz + cnt].asym_idx = 20u;
                        cnt++;
                        if (ml >= 128u) break;
                    }
                }
                uint32_t nxt = ex_prev2[cur & U16_EX_P2_MASK];
                if (nxt >= cur) break;
                cur = nxt; st++;
            }
        }

        /* 2. Hash3 (1M 1-deep, up to 1M token dist) */
        if (max_ml >= 3u) {
            uint32_t h3 = u16_hash3(cur_p, U16_EX_H3_BITS);
            uint32_t cur = ex_head3[h3];
            ex_head3[h3] = pos;
            uint32_t lim3 = (pos > 1048576u && pos - 1048576u > base_limit) ? (pos - 1048576u) : base_limit;
            if (cur >= lim3 && cur < pos && best_len < 64u) {
                const uint16_t *rp = win_base + (cur - win_abs);
                if (rp[0] == cur_p[0] && rp[1] == cur_p[1] && rp[2] == cur_p[2]) {
                    uint32_t ml = 3u + mf_match_len_u16(cur_p + 3u, rp + 3u, max_ml - 3u);
                    if (ml > best_len) {
                        uint32_t d = pos - cur;
                        uint8_t asym = 20u;
                        uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                        best_len = ml;
                        if (cnt < max_cands) {
                            pool[pool_sz + cnt].dist = d; pool[pool_sz + cnt].len = (uint16_t)ml;
                            pool[pool_sz + cnt].slot = slot; pool[pool_sz + cnt].asym_idx = 20u;
                            cnt++;
                        }
                    }
                }
            }
        }

        /* 3. Hash4 chain (2M roots, full window up to 32M tokens, 28 steps!) */
        if (max_ml >= 4u) {
            uint64_t k4; memcpy(&k4, cur_p, 8);
            uint32_t h4 = (uint32_t)((k4 * 11400714819323198485ULL) >> (64u - U16_EX_H4_BITS));
            uint32_t cur = ex_head4[h4];
            ex_prev4[pos & win_mask] = cur;
            ex_head4[h4] = pos;
            int st = 0;
            while (cur >= limit && cur < pos && st < 28 && best_len < max_ml) {
                const uint16_t *rp = win_base + (cur - win_abs);
                uint64_t rk; memcpy(&rk, rp, 8);
                if (rk == k4 && (best_len < 4u || rp[best_len] == cur_p[best_len])) {
                    uint32_t ml = 4u + mf_match_len_u16(cur_p + 4u, rp + 4u, max_ml - 4u);
                    if (ml > best_len) {
                        uint32_t d = pos - cur;
                        uint8_t asym = 20u;
                        uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                        best_len = ml;
                        if (cnt < max_cands) {
                            pool[pool_sz + cnt].dist = d; pool[pool_sz + cnt].len = (uint16_t)ml;
                            pool[pool_sz + cnt].slot = slot; pool[pool_sz + cnt].asym_idx = 20u;
                            cnt++;
                        } else {
                            pool[pool_sz + cnt - 1u].dist = d; pool[pool_sz + cnt - 1u].len = (uint16_t)ml;
                            pool[pool_sz + cnt - 1u].slot = slot;
                        }
                        if (ml >= 128u) break;
                    }
                }
                uint32_t nxt = ex_prev4[cur & win_mask];
                if (nxt >= cur) break;
                cur = nxt; st++;
            }
        }

        /* 4. Hash8 chain (2M roots, full 32M-token window long-range matches, 16 steps!) */
        if (max_ml >= 8u) {
            uint32_t h8 = u16_hash8(cur_p, U16_EX_H8_BITS);
            uint32_t cur = ex_head8[h8];
            ex_prev8[pos & win_mask] = cur;
            ex_head8[h8] = pos;
            int st = 0;
            while (cur >= limit && cur < pos && st < 16 && best_len < max_ml) {
                const uint16_t *rp = win_base + (cur - win_abs);
                if (memcmp(rp, cur_p, 16) == 0 && (best_len < 8u || rp[best_len] == cur_p[best_len])) {
                    uint32_t ml = 8u + mf_match_len_u16(cur_p + 8u, rp + 8u, max_ml - 8u);
                    if (ml > best_len) {
                        uint32_t d = pos - cur;
                        uint8_t asym = 20u;
                        uint8_t slot = mf_dist_to_slot_v2_fast(d, false, &asym);
                        best_len = ml;
                        if (cnt < max_cands) {
                            pool[pool_sz + cnt].dist = d; pool[pool_sz + cnt].len = (uint16_t)ml;
                            pool[pool_sz + cnt].slot = slot; pool[pool_sz + cnt].asym_idx = 20u;
                            cnt++;
                        } else {
                            pool[pool_sz + cnt - 1u].dist = d; pool[pool_sz + cnt - 1u].len = (uint16_t)ml;
                            pool[pool_sz + cnt - 1u].slot = slot;
                        }
                        if (ml >= 256u) break;
                    }
                }
                uint32_t nxt = ex_prev8[cur & win_mask];
                if (nxt >= cur) break;
                cur = nxt; st++;
            }
        }

        pool_sz += cnt;
        if (best_len >= 192u) {
            size_t skip = (best_len > 6u) ? (best_len - 4u) : 1u;
            if (idx + skip > len) skip = len - idx;
            for (size_t k = 1u; k < skip; k++) {
                pos_off[idx + k] = (uint32_t)pool_sz;
                if ((k & 3u) == 0u) u16_ex_insert_one(ctx, win_base, i + k, total, win_abs, n_alpha);
            }
            idx += skip;
        } else {
            idx++;
        }
    }
    pos_off[len] = (uint32_t)pool_sz;
    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 9;
    ctx->last_alpha   = n_alpha;

    /* 2-Pass L1d Cutpoint SoA Viterbi DP over uint16_t Gram512/1024/2048 tokens */
    float tok_cost[PACA_GRAM_MAX_TOK];
    float ll_cost[PACA_LEN_BINS], ml_cost[2][PACA_LEN_BINS], off_cost[4][PACA_OFF_BINS];
    float seq_ov[2] = {2.0f, 1.5f};
    {
        uint32_t tc[PACA_GRAM_MAX_TOK];
        memset(tc, 0, n_alpha * sizeof(uint32_t));
        for (size_t i = 0; i < len; i++) if (data[i] < n_alpha) tc[data[i]]++;
        double inv = 1.0 / (double)(len + n_alpha);
        for (uint32_t s = 0; s < PACA_GRAM_MAX_TOK; s++) {
            float c = (s < n_alpha) ? (float)(-log2(((double)tc[s] + 1.0) * inv)) : 13.0f;
            /* Discount calibrated to prev_SYM last_byte O1 predictability (~0.45 bits!) */
            if (c > 2.2f) c -= 0.45f;
            tok_cost[s] = c;
        }
        for (uint32_t i = 0; i < PACA_LEN_BINS; i++) {
            ll_cost[i] = ml_cost[0][i] = ml_cost[1][i] = 3.0f + 0.25f * (float)i;
        }
        for (int mc = 0; mc < 4; mc++)
            for (uint32_t i = 0; i < PACA_OFF_BINS; i++)
                off_cost[mc][i] = (i < PACA_DCACHE_N) ? (2.0f + 0.45f * (float)i) : 5.0f;
    }

    float slot_rb[104];
    for (uint32_t slot = 0; slot < 100u; slot++) {
        uint32_t bd = 0; int rb = 0, ua = 0;
        paca_slot_to_dist_v2((uint8_t)slot, false, &bd, &rb, &ua);
        slot_rb[slot] = (float)rb;
    }

    paca_mf_tok_t *toks = ctx->dp_toks;
    size_t out_tcnt = 0;

    for (int pass = 0; pass < 2; pass++) {
        bool fast_mode = (pass == 0);
        uint32_t dense_cap = fast_mode ? 4u : 12u;
        for (int k = 0; k < 2; k++) {
            for (uint32_t l = 2u; l <= PACA_MF_MAX_MATCH; l++) {
                uint32_t ev = 0; int ex = 0;
                uint8_t mb = paca_len_to_bin(l - 2u, &ev, &ex);
                ctx->ml_lut[k][l] = ml_cost[k][mb] + (float)ex;
            }
        }

        float         * restrict dp_cost  = ctx->dp_cost;
        mf_dp_state_t * restrict dp_state = ctx->dp_state;
        const paca_mf_match_t * restrict pool = ctx->pool;
        for (uint32_t u = 0; u < MF_DP_BUF; u++) dp_cost[u] = 1e30f;
        dp_cost[0] = 0.0f;
        dp_state[0].prev_packed = 0u;
        dp_state[0].rep[0] = 1u; dp_state[0].rep[1] = 4u;
        dp_state[0].rep[2] = 8u; dp_state[0].rep[3] = 16u;

        size_t chunk_base = 0;
        uint32_t furthest_loc = 0;
        out_tcnt = 0;

        for (size_t i = 0; i < len; ) {
            uint32_t loc = (uint32_t)(i - chunk_base);
            if (loc >= 512u && loc == furthest_loc) {
                mf_dp_flush_chunk(chunk_base, loc, furthest_loc, dp_cost, dp_state, toks, &out_tcnt);
                chunk_base = i; loc = 0u; furthest_loc = 0u;
            } else if (loc >= MF_DP_CHUNK) {
                uint32_t best_u = loc; float best_b = 1e30f;
                for (uint32_t u = loc; u <= furthest_loc; u++) {
                    if (dp_cost[u] < 1e29f && dp_cost[u] / (float)u < best_b) {
                        best_b = dp_cost[u] / (float)u; best_u = u;
                    }
                }
                mf_dp_flush_chunk(chunk_base, best_u, furthest_loc, dp_cost, dp_state, toks, &out_tcnt);
                chunk_base += best_u; i = chunk_base; furthest_loc = 0u;
                continue;
            }

            float base = dp_cost[loc];
            if (base >= 1e29f) { i++; continue; }

            const mf_dp_state_t st = dp_state[loc];
            uint32_t pwm = ((st.prev_packed >> 24) != 0u) ? 1u : 0u;
            const float * restrict ml_l = ctx->ml_lut[pwm];
            float sov = seq_ov[pwm];
            uint32_t max_ml_rem = (uint32_t)(len - i);
            if (max_ml_rem > PACA_MF_MAX_MATCH) max_ml_rem = PACA_MF_MAX_MATCH;

            mf_dp_update(dp_cost, dp_state, loc + 1u,
                         base + tok_cost[data[i] & 2047u] + (pwm ? 0.35f : 0.0f),
                         loc, st.rep, &furthest_loc);

            if (max_ml_rem >= 2u) {
                uint32_t dc[PACA_DCACHE_N];
                paca_fill_dcache(st.rep, false, dc);
                int n_dc = fast_mode ? 4 : (int)PACA_DCACHE_N;
                for (int r = 0; r < n_dc; r++) {
                    uint32_t d = dc[r];
                    if (d == 0u || d > hist_len + i || d > max_dist) continue;
                    bool dup = false;
                    for (int q = 0; q < r; q++) if (dc[q] == d) { dup = true; break; }
                    if (dup) continue;
                    const uint16_t *ref = data + i - d;
                    if (ref[0] != data[i] || ref[1] != data[i + 1u]) continue;
                    uint32_t max_l = 2u + mf_match_len_u16(data + i + 2u, ref + 2u, max_ml_rem - 2u);
                    uint32_t nrep[4]; mf_update_rep4(st.rep, (int8_t)r, d, nrep);
                    uint32_t packed = loc | ((uint32_t)(r + 2) << 24);
                    uint32_t cap = (max_l < dense_cap) ? max_l : dense_cap;
                    for (uint32_t l = 2u; l <= cap; l++) {
                        mf_dp_update(dp_cost, dp_state, loc + l,
                                     base + sov + off_cost[paca_ml_to_cat(l)][r] + ml_l[l],
                                     packed, nrep, &furthest_loc);
                    }
                    if (max_l > dense_cap) {
                        if (max_l - 1u > dense_cap) {
                            mf_dp_update(dp_cost, dp_state, loc + max_l - 1u,
                                         base + sov + off_cost[paca_ml_to_cat(max_l - 1u)][r] + ml_l[max_l - 1u],
                                         packed, nrep, &furthest_loc);
                        }
                        mf_dp_update(dp_cost, dp_state, loc + max_l,
                                     base + sov + off_cost[paca_ml_to_cat(max_l)][r] + ml_l[max_l],
                                     packed, nrep, &furthest_loc);
                    }
                }
            }

            uint32_t p_beg = pos_off[i], p_end = pos_off[i + 1u];
            if (p_beg < p_end) {
                uint32_t prev_l = 1u;
                const uint32_t packed_dict = loc | (1u << 24);
                for (uint32_t p = p_beg; p < p_end; p++) {
                    const paca_mf_match_t m = pool[p];
                    uint32_t d = m.dist, max_l = m.len;
                    uint32_t bin = PACA_DCACHE_N + (uint32_t)m.slot;
                    if (bin >= PACA_OFF_BINS) bin = PACA_OFF_BINS - 1u;
                    float base_oc = base + sov + slot_rb[m.slot];
                    uint32_t nrep[4] = {d, st.rep[0], st.rep[1], st.rep[2]};
                    uint32_t sl = (prev_l + 1u > 2u) ? (prev_l + 1u) : 2u;
                    if (sl <= dense_cap) {
                        uint32_t cap = (max_l < dense_cap) ? max_l : dense_cap;
                        for (uint32_t l = sl; l <= cap; l++) {
                            mf_dp_update(dp_cost, dp_state, loc + l,
                                         base_oc + off_cost[paca_ml_to_cat(l)][bin] + ml_l[l],
                                         packed_dict, nrep, &furthest_loc);
                        }
                    }
                    if (max_l > dense_cap) {
                        if (max_l - 1u > dense_cap) {
                            mf_dp_update(dp_cost, dp_state, loc + max_l - 1u,
                                         base_oc + off_cost[paca_ml_to_cat(max_l - 1u)][bin] + ml_l[max_l - 1u],
                                         packed_dict, nrep, &furthest_loc);
                        }
                        mf_dp_update(dp_cost, dp_state, loc + max_l,
                                     base_oc + off_cost[paca_ml_to_cat(max_l)][bin] + ml_l[max_l],
                                     packed_dict, nrep, &furthest_loc);
                    }
                    prev_l = max_l;
                }
            }
            i++;
        }
        if (chunk_base < len) {
            mf_dp_flush_chunk(chunk_base, (uint32_t)(len - chunk_base), furthest_loc,
                              dp_cost, dp_state, toks, &out_tcnt);
        }

        if (pass == 0) {
            /* Update empirical costs for Pass 1 */
            uint32_t tc[PACA_GRAM_MAX_TOK];
            memset(tc, 0, n_alpha * sizeof(uint32_t));
            uint32_t ltot = 0, llc[PACA_LEN_BINS] = {0}, mlc[2][PACA_LEN_BINS];
            uint32_t ofc[4][PACA_OFF_BINS];
            memset(mlc, 0, sizeof(mlc)); memset(ofc, 0, sizeof(ofc));
            uint32_t cll = 0, lltot = 0;
            for (size_t t = 0; t < out_tcnt; t++) {
                if (toks[t].len == 0u) {
                    uint16_t tk = data[toks[t].pos];
                    if (tk < n_alpha) tc[tk]++;
                    ltot++; cll++;
                } else {
                    uint32_t ev; int ex;
                    llc[paca_len_to_bin(cll, &ev, &ex)]++; lltot++;
                    mlc[cll == 0u ? 1 : 0][paca_len_to_bin((uint32_t)(toks[t].len - 2u), &ev, &ex)]++;
                    int mc = paca_ml_to_cat(toks[t].len);
                    if (toks[t].rep_idx >= 0) ofc[mc][toks[t].rep_idx]++;
                    else {
                        uint8_t asym = 20u;
                        uint32_t bin = PACA_DCACHE_N + mf_dist_to_slot_v2_fast(toks[t].dist, false, &asym);
                        if (bin >= PACA_OFF_BINS) bin = PACA_OFF_BINS - 1u;
                        ofc[mc][bin]++;
                    }
                    cll = 0;
                }
            }
            if (cll > 0u) { uint32_t ev; int ex; llc[paca_len_to_bin(cll, &ev, &ex)]++; lltot++; }
            if (ltot > 0u) {
                double inv = 1.0 / (double)(ltot + n_alpha);
                for (uint32_t s = 0; s < PACA_GRAM_MAX_TOK; s++) {
                    float c = (s < n_alpha) ? (float)(-log2(((double)tc[s] + 1.0) * inv)) : 13.0f;
                    if (c > 2.2f) c -= 0.45f;
                    tok_cost[s] = c;
                }
            }
            paca_tans_estimate_bits(llc, PACA_LEN_BINS, 10, ll_cost);
            paca_tans_estimate_bits(mlc[0], PACA_LEN_BINS, 9, ml_cost[0]);
            paca_tans_estimate_bits(mlc[1], PACA_LEN_BINS, 9, ml_cost[1]);
            for (int mc = 0; mc < 4; mc++) paca_tans_estimate_bits(ofc[mc], PACA_OFF_BINS, 9, off_cost[mc]);
            seq_ov[1] = ll_cost[0];
            seq_ov[0] = (lltot > llc[0] && lltot > 0)
                ? (float)(-log2((double)(lltot - llc[0]) / (double)lltot)) + 1.2f : 2.0f;
        }
    }

    return mf_tokens_to_seqs(toks, out_tcnt, out_seqs, out_tail_ll);
}
