#ifndef PACA_MF_H
#define PACA_MF_H

/*
 * PACA v2 Fast Match-Finder & SoA Viterbi DP Engine (Byte + Gram512 uint16_t)
 *
 * - Dynamic sliding window up to 16 MiB (2 MiB at -1, 4 MiB at -3, 8 MiB at -6, 16 MiB at -9)
 * - Exact PACA v2 DCache-10 + 2-bit mantissa OFF_SLOT (102 bins) + pb=2 support
 * - O(1) epoch-stamped cross-block persistence (zero per-block re-hashing!)
 * - Dedicated persistent uint16_t engine for Gram512 token streams (up to 8M tokens)
 */

#include "paca_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PACA_MF_MAX_MATCH 4096u

typedef struct {
    uint32_t ll;
    uint32_t ml;       /* >= 2 */
    uint32_t dist;     /* >= 1 */
    int8_t   rep_idx;  /* 0..9 = DCache-10, -1 = explicit distance */
} paca_mf_seq_t;

typedef struct {
    uint32_t pos;
    uint16_t len;      /* 0 = literal, >= 2 = match */
    uint32_t dist;
    int8_t   rep_idx;  /* -2 = literal, -1 = explicit dist, 0..9 = DCache-10 */
} paca_mf_tok_t;

/* Compact 8-byte match candidate with pre-decoded 2-bit mantissa distance slot */
typedef struct {
    uint32_t dist;
    uint16_t len;
    uint8_t  slot;     /* 0..91 */
    uint8_t  asym_idx; /* 0..15 = ALIGN4, 16..19 = ALIGN2 (sym=idx-16), 20 = none */
} paca_mf_match_t;

typedef struct {
    const paca_mf_match_t *pool;
    const uint32_t        *pos_off;
    size_t                 n;
    size_t                 total_matches;
} paca_mf_block_matches_t;

typedef struct paca_mf_ctx     paca_mf_ctx_t;
typedef struct paca_mf_u16_ctx paca_mf_u16_ctx_t;

/* Byte-stream match-finder lifecycle */
paca_mf_ctx_t *paca_mf_create(int level, size_t max_block, size_t max_window);
void           paca_mf_destroy(paca_mf_ctx_t *ctx);
void           paca_mf_reset(paca_mf_ctx_t *ctx);

/* Unified byte-stream block parser (levels 1..9) */
size_t paca_mf_parse_block(paca_mf_ctx_t *ctx,
                           const uint8_t *win_base, size_t hist_len, size_t len,
                           int level, bool is_pb2,
                           paca_mf_seq_t *out_seqs,
                           uint32_t *out_tail_ll,
                           int *out_use_post_dlt);

/* Gram512 uint16_t token match-finder lifecycle */
paca_mf_u16_ctx_t *paca_mf_u16_create(int level, size_t max_block, size_t max_window_toks);
void               paca_mf_u16_destroy(paca_mf_u16_ctx_t *ctx);
void               paca_mf_u16_reset(paca_mf_u16_ctx_t *ctx);

/* Generalized Gram512/1024/2048 uint16_t block parser (levels 6..9, min_match=2) */
size_t paca_mf_parse_block_u16(paca_mf_u16_ctx_t *ctx,
                               const uint16_t *win_base, size_t hist_len, size_t len,
                               uint32_t n_alpha, int level,
                               paca_mf_seq_t *out_seqs,
                               uint32_t *out_tail_ll);

#ifdef __cplusplus
}
#endif

#endif /* PACA_MF_H */
