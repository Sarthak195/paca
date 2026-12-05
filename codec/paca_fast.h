#ifndef PACA_FAST_H
#define PACA_FAST_H

#include "paca.h"
#include "paca_internal.h"
#include "arm64_emit.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * PACA Fast Mid-Tier Codec Constants & Structures
 * ============================================================================ */

#define PF_BLK_FAST_LZ    7u   /* Register-Fused 4-Way Sequence + 8-Way Lit Micro-JIT LZ */
#define PF_OFF_BINS       104u /* 0..3 = rep0..3, 4..103 = 2-bit mantissa slots (up to 64 MiB) */
#define PF_LL_LOG         9
#define PF_ML_LOG         9
#define PF_OF_LOG         10
#define PF_MAX_WINDOW     (64u * 1024u * 1024u)
#define PF_TILE_SEQS      256u /* 64 groups * 4 lanes = 4 KiB L1D tile */

/* Sequence item decoded directly into L1D tile by pf_jit_seq4_fused */
typedef struct {
    uint32_t ll;
    uint32_t ml;
    uint32_t dist; /* Before MTF: raw dist_base+extra+1; After MTF: resolved dist */
    uint32_t rc;   /* Before MTF: 0..3=rep, 4=new; After MTF: match_pos in block */
} pf_tile_seq_t;

/* State struct passed to ARM64 Micro-JIT 4-way fused sequence decoder */
typedef struct {
    uint32_t s_ll[4];          /* offset  0 */
    uint32_t s_ml[4];          /* offset 16 */
    uint32_t s_of[4];          /* offset 32 */
    uint64_t bp[4];            /* offset 48 */
    const uint64_t *lut_ll;    /* offset 80 */
    const uint64_t *lut_ml;    /* offset 88 */
    const uint64_t *lut_of;    /* offset 96 */
    const uint8_t  *pay;       /* offset 104 */
} pf_seq4_ctx_t;

/* Match-finder sequence output */
typedef struct {
    uint32_t ll;
    uint32_t ml;
    uint32_t dist;
    int8_t   rep_idx; /* 0..3 = rep0..3, -1 = explicit dist */
} pf_mf_seq_t;

/* Reusable table caches for PF_BLK_FAST_LZ across blocks */
typedef struct {
    bool     valid;
    uint32_t max_sym;
    int      table_log;
    uint16_t freqs[256];
    PACA_ALIGN(64) uint64_t dec_lut64[1024];
} pf_seq_tans_cache_t;

typedef struct {
    paca_tans_o0_cache_t lit_o0;
    paca_tans_o1_cache_t lit_o1;
    pf_seq_tans_cache_t  seq_ll;
    pf_seq_tans_cache_t  seq_ml;
    pf_seq_tans_cache_t  seq_of;
    paca_img2d_reuse_t   img2d;
} pf_reuse_t;

/* ============================================================================
 * Micro-JIT Kernel Signatures & Runtime (paca_fast_jit.c)
 * ============================================================================ */

typedef void (*pf_jit_seq4_fn_t)(pf_seq4_ctx_t *ctx, pf_tile_seq_t *tile, size_t num_groups);

typedef void (*pf_jit_tans8_o0_fn_t)(uint32_t *states,
                                     uint64_t *bit_pos,
                                     const uint8_t *bitbuf,
                                     uint8_t *out,
                                     size_t num_groups,
                                     const uint32_t *lut);

typedef void (*pf_jit_tans8_o1_fn_t)(uint32_t *states,
                                     uint64_t *bit_pos,
                                     const uint8_t *bitbuf,
                                     uint8_t *out,
                                     size_t num_groups,
                                     size_t stride,
                                     const uint32_t *lut);

pf_jit_seq4_fn_t    pf_jit_get_seq4(void);
pf_jit_tans8_o0_fn_t pf_jit_get_tans8_o0(void);
pf_jit_tans8_o1_fn_t pf_jit_get_tans8_o1(void);

/* Exact C reference fallback for pf_jit_seq4_fused (also used on non-ARM64) */
void pf_seq4_c_decode(pf_seq4_ctx_t *ctx, pf_tile_seq_t *tile, size_t num_groups);

/* ============================================================================
 * Fast Match-Finder Interface (paca_fast_mf.c)
 * ============================================================================ */

typedef struct pf_mf_ctx pf_mf_ctx_t;

pf_mf_ctx_t *pf_mf_create(int level, size_t max_window);
void         pf_mf_destroy(pf_mf_ctx_t *ctx);
void         pf_mf_reset(pf_mf_ctx_t *ctx);

size_t pf_mf_parse_block(pf_mf_ctx_t *ctx,
                         const uint8_t *win_base, size_t hist_len, size_t len,
                         int level,
                         pf_mf_seq_t *out_seqs,
                         uint32_t *out_tail_ll);

/* ============================================================================
 * Fused LZ Block Compress & Decompress (paca_fast_lz.c)
 * ============================================================================ */

void pf_reuse_reset(pf_reuse_t *r);
void pf_reuse_copy_enc(pf_reuse_t *dst, const pf_reuse_t *src);

size_t pf_lz_compress_block(pf_mf_ctx_t *mf,
                            const uint8_t *win_base, size_t hist_len, size_t len,
                            int level, uint8_t trans_id,
                            const uint8_t *trans_hdr, size_t trans_hdr_len,
                            pf_reuse_t *reuse,
                            uint8_t *dst, size_t dst_cap);

size_t pf_lz_compress_block_dp(struct paca_mf_ctx *v3_mf,
                               const uint8_t *win_base, size_t hist_len, size_t len,
                               int level, uint8_t trans_id,
                               const uint8_t *trans_hdr, size_t trans_hdr_len,
                               pf_reuse_t *reuse,
                               uint8_t *dst, size_t dst_cap);

size_t pf_lz_decompress_block(const uint8_t *src, size_t src_len,
                              uint8_t blk_hdr,
                              pf_reuse_t *reuse,
                              uint8_t *out, size_t hist_avail, size_t raw_len);

#endif /* PACA_FAST_H */
