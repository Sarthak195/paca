#ifndef PACA_MF_H
#define PACA_MF_H

/*
 * PACA Fast Match-Finder & Viterbi DP Parsing Engine (C11, Apple M4 / ARM64 NEON)
 *
 * Standalone, zero-dependency drop-in module for codec/paca_lz.c.
 * Provides four persistent cross-block match-finding & parsing tiers:
 *   - Tier 1 (levels 1..2): L1-resident persistent hash + backward ext + miss acceleration
 *   - Tier 3 (levels 3..5): NEON 8-way 16-bit-tag + 6B pre-filter hash + lazy+1
 *   - Tier 6 (levels 6..8): Persistent BT4 + skip-ahead + fast SoA Viterbi DP
 *   - Tier 9 (level 9)    : Persistent BT3+BT4 + prefetch + full SoA Viterbi DP + EM
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants (exact match to codec/paca_internal.h)
 * ============================================================================ */

#define PACA_MF_MAX_WINDOW    (4u * 1024u * 1024u) /* 4 MiB sliding window */
#define PACA_MF_MAX_BLOCK     (1u * 1024u * 1024u) /* Up to 1 MiB blocks (default 256 KiB) */
#define PACA_MF_MAX_MATCH     4096u
#define PACA_MF_MAX_CLUSTERS  16u
#define PACA_MF_LEN_BINS      54u
#define PACA_MF_OFF_BINS      48u
#define PACA_MF_ALIGN_BINS    16u

/* Literal coding modes (matching PACA_LIT_* in paca_internal.h) */
enum {
    PACA_MF_LIT_O0        = 0,
    PACA_MF_LIT_O1_CLUST  = 1,
    PACA_MF_LIT_ALIGN4_O0 = 2,
    PACA_MF_LIT_ALIGN4_O1 = 3
};

/* ============================================================================
 * Sequence, Token, Match Candidate & Cost Model Types
 * ============================================================================ */

/* Matches lz_seq_t in codec/paca_lz.c field-for-field */
typedef struct {
    uint32_t ll;       /* literal run length before match */
    uint32_t ml;       /* match length (>= 2) */
    uint32_t dist;     /* match distance (>= 1) */
    int8_t   rep_idx;  /* 0..2 for rep0..2, -1 for explicit distance */
} paca_mf_seq_t;

/* Matches lz_tok_t in codec/paca_lz.c field-for-field */
typedef struct {
    uint32_t pos;      /* relative to block start (0..len-1) */
    uint16_t len;      /* 0 = literal, >= 2 = match */
    uint32_t dist;     /* match distance (or rep0 for post-match delta literal) */
    int8_t   rep_idx;  /* -2 = literal, -1 = explicit dist, 0..2 = rep */
} paca_mf_tok_t;

/* Compact 8-byte match candidate with pre-decoded distance slot metadata.
 * Eliminates repeated dist_to_slot() calls across EM DP iterations. */
typedef struct {
    uint32_t dist;     /* match distance (>= 1) */
    uint16_t len;      /* match length (3..PACA_MF_MAX_MATCH) */
    uint8_t  slot;     /* distance slot [0..44] */
    uint8_t  asym_idx; /* align symbol [0..15] if use_align, else 16 (cost 0.0f) */
} paca_mf_match_t;

/* Flat CSR-style precomputed match table for a block of length n.
 * Matches for position i are pool[pos_off[i] .. pos_off[i+1]), strictly length-increasing. */
typedef struct {
    const paca_mf_match_t *pool;
    const uint32_t        *pos_off;  /* length n + 1 */
    size_t                 n;
    size_t                 total_matches;
} paca_mf_block_matches_t;

/* Matches dp_cost_model_t in codec/paca_lz.c */
typedef struct {
    int      lit_mode;
    int      use_post_dlt;
    uint8_t  ctx_lut[256];
    float    lit_cost[PACA_MF_MAX_CLUSTERS][256];
    float    align_lit_cost[4][256];
    float    post_dlt_cost[256];
    float    ll_cost[PACA_MF_LEN_BINS];
    float    ml_cost[PACA_MF_LEN_BINS];
    float    off_cost[2][PACA_MF_OFF_BINS];
    float    align_cost[PACA_MF_ALIGN_BINS];
    float    seq_overhead[2];
} paca_mf_cost_model_t;

/* Opaque persistent match-finder & DP workspace context.
 * Reuse across consecutive blocks of a stream to avoid rebuilding tables! */
typedef struct paca_mf_ctx paca_mf_ctx_t;

/* ============================================================================
 * Lifecycle API
 * ============================================================================ */

/* Create a persistent match-finder context configured for `level` (1..9)
 * and maximum block size `max_block` (0 -> default 256 KiB).
 * Returns NULL on allocation failure. */
paca_mf_ctx_t *paca_mf_create(int level, size_t max_block);

/* Free all memory owned by `ctx`. */
void paca_mf_destroy(paca_mf_ctx_t *ctx);

/* O(1) epoch-based logical reset (no large memset!) for starting a new file
 * or an independent 0-history transformed block. */
void paca_mf_reset(paca_mf_ctx_t *ctx);

/* Reconfigure level on an existing context (allocating BT4/DP buffers lazily
 * if promoted to a higher tier). Returns true on success. */
bool paca_mf_set_level(paca_mf_ctx_t *ctx, int level);

/* ============================================================================
 * Fast Greedy & Lazy SIMD Parsers (Levels 1..5)
 * ============================================================================ */

/* Tier 1 (levels 1..2): Ultra-fast persistent L1 hash + backward extension +
 * miss-skip acceleration. Automatically detects cross-block continuity when
 * `win_base + hist_len` continues from the previous block! */
size_t paca_mf_parse_fast(paca_mf_ctx_t *ctx,
                          const uint8_t *win_base, size_t hist_len, size_t len,
                          int level,
                          paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll);

/* Tier 3 (levels 3..5): Persistent NEON 8-way 16-bit-tag + 6-byte pre-filtered
 * hash table + L1 3-byte hash + lazy+1 lookahead. */
size_t paca_mf_parse_lazy(paca_mf_ctx_t *ctx,
                          const uint8_t *win_base, size_t hist_len, size_t len,
                          int level,
                          paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll);

/* ============================================================================
 * Persistent BT3+BT4 Match Finder & Fast SoA Viterbi DP (Levels 6..9)
 * ============================================================================ */

/* Run persistent cross-block BT3+BT4 match-finding ONCE for the block
 * `win_base[hist_len .. hist_len + len)`, populating `out_matches` pointing
 * into `ctx`'s reusable flat candidate pool.
 *
 * Continuity:
 *   - If `hist_len > 0` and `win_base + hist_len` immediately follows the
 *     previous block processed by `ctx`, ZERO history re-seeding occurs!
 *   - If `hist_len == 0`, performs O(1) epoch reset (no memset!).
 *   - If `hist_len > 0` on a non-contiguous buffer, seeds the history window once.
 *
 * Returns true on success. */
bool paca_mf_bt_find_block(paca_mf_ctx_t *ctx,
                           const uint8_t *win_base, size_t hist_len, size_t len,
                           int level,
                           paca_mf_block_matches_t *out_matches);

/* Initialize default heuristic DP costs (matching codec/paca_lz.c). */
void paca_mf_init_default_costs(paca_mf_cost_model_t *cm);

/* Fast Order-0 histogram initialization of literal costs for 1-pass / initial DP
 * (~0.08 ms per 256 KiB block; substantially improves pass-0 parse quality!). */
void paca_mf_seed_lit_costs_o0(const uint8_t *data, size_t n, paca_mf_cost_model_t *cm);

/* Fast SoA Viterbi forward DP pass over precomputed `matches` using cost model `cm`.
 * Writes optimal token stream into `out_toks` (capacity >= len + 1) and returns token count.
 *   `fast_mode`: false = full optimal length stepping (level 9, matches v0 exact grid),
 *                true  = pruned length stepping (level 6..8, ~2x faster DP). */
size_t paca_mf_viterbi_parse(paca_mf_ctx_t *ctx,
                             const uint8_t *win_base, size_t hist_len, size_t len,
                             const paca_mf_block_matches_t *matches,
                             const paca_mf_cost_model_t *cm,
                             bool fast_mode,
                             paca_mf_tok_t *out_toks);

/* Convert token array into LZ sequence array + trailing literal count. */
size_t paca_mf_tokens_to_seqs(const paca_mf_tok_t *toks, size_t tcnt,
                              paca_mf_seq_t *out_seqs, uint32_t *out_tail_ll);

/* Update DP cost model from token stream (EM M-step, fast version with optional
 * Order-1 context clustering callback; if `cluster_fn == NULL`, uses built-in
 * fast KL-means clustering matching codec/paca_rans.c). */
void paca_mf_em_mstep(const uint8_t *win_base, size_t hist_len, size_t n,
                      const paca_mf_tok_t *toks, size_t tcnt,
                      paca_mf_cost_model_t *cm, bool decide_post_dlt,
                      bool enable_o1_clust);

/* ============================================================================
 * Unified Drop-In Block Parser (All Levels 1..9)
 * ============================================================================ */

/* Single drop-in entry point replacing parse_fast_greedy / parse_lazy /
 * precompute_matches + EM Viterbi DP in codec/paca_lz.c.
 * Writes LZ sequences to `out_seqs` (cap >= len/2 + 16), sets `*out_tail_ll`
 * and `*out_use_post_dlt` (if non-NULL), and returns `nseq`. */
size_t paca_mf_parse_block(paca_mf_ctx_t *ctx,
                           const uint8_t *win_base, size_t hist_len, size_t len,
                           int level,
                           paca_mf_seq_t *out_seqs,
                           uint32_t *out_tail_ll,
                           int *out_use_post_dlt);

/* ============================================================================
 * Inline Helpers (exposed for zero-overhead integration / verification)
 * ============================================================================ */

static inline uint32_t paca_mf_match_len_fast(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t ml = 0;
    while (ml + 8u <= max_len) {
        uint64_t va, vb;
        __builtin_memcpy(&va, a + ml, 8);
        __builtin_memcpy(&vb, b + ml, 8);
        uint64_t diff = va ^ vb;
        if (diff != 0) {
            return ml + (uint32_t)(__builtin_ctzll(diff) >> 3);
        }
        ml += 8u;
    }
    while (ml < max_len && a[ml] == b[ml]) ml++;
    return ml;
}

#ifdef __cplusplus
}
#endif

#endif /* PACA_MF_H */
