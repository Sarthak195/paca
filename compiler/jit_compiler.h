#ifndef PACA_JIT_COMPILER_H
#define PACA_JIT_COMPILER_H

#include "arm64_emit.h"
#include "paca_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * PACA Loop-A Micro-JIT & Copy-and-Patch Compiler Public API
 *
 * Designed for direct linking by `codec/` via `compiler/libpaca_jit.a`.
 * ============================================================================ */

#define PACA_RANS_L 65536u

/* --- Kernel Function Pointer Signatures --- */

/* Kernel 1A: 8-way Order-0 rANS (pointer-per-stream mode) */
typedef void (*paca_rans8_o0_fn_t)(uint32_t *states,
                                   const uint8_t **ptrs,
                                   uint8_t *out,
                                   size_t num_groups);

/* Kernel 1A-fast: 8-way Order-0 rANS (uint16_t CSINC offset mode, -1 insn/lane) */
typedef void (*paca_rans8_o0_u16_fn_t)(uint32_t *states,
                                       uint32_t *word_offs,
                                       const uint16_t *bitbuf,
                                       uint8_t *out,
                                       size_t num_groups);

/* Kernel 1B / 2B: 8-way Branchless Static tANS (Order-0 OR 16-Cluster Order-1)
 * - states[8]:  initial/final packed states = (cl << table_log) | tans_state
 * - bit_pos[8]: bit cursors into `bitbuf` (updated in-place)
 * - out:        output buffer (writes 8 * num_groups bytes, interleaved or striped) */
typedef void (*paca_tans8_fn_t)(uint32_t *states,
                                uint64_t *bit_pos,
                                const uint8_t *bitbuf,
                                uint8_t *out,
                                size_t num_groups);

/* Kernel 2A: 8-way 16-Cluster Order-1 rANS (explicit cmap OR LUT-embedded next_cl)
 * - states[8]:  rANS states (updated in-place)
 * - ptrs[8]:    compressed stream pointers (updated in-place)
 * - ctx[8]:     initial/final context per lane (prev_byte if !embedded, cluster 0..15 if embedded)
 * - out:        output buffer (writes 8 * num_groups bytes) */
typedef void (*paca_rans8_o1_fn_t)(uint32_t *states,
                                   const uint8_t **ptrs,
                                   uint8_t *ctx,
                                   uint8_t *out,
                                   size_t num_groups);

/* Kernel 3: Copy-and-Patch Fused 8-way rANS + Post-Decode Transform
 * - ref: optional reference buffer for IR_FUSE_SUBLIT (NULL otherwise) */
typedef void (*paca_rans8_fused_fn_t)(uint32_t *states,
                                      const uint8_t **ptrs,
                                      uint8_t *out,
                                      size_t num_groups,
                                      const uint8_t *ref);

/* Kernel 4: Branchless ARM64 NEON LZ Token-Stream Executor */
typedef struct {
    uint32_t ll;        /* literal run length */
    uint32_t ml;        /* match length (0 for trailing literal-only sequence) */
    uint32_t off_code;  /* 0=rep0, 1=rep1, 2=rep2, >=3: direct (off_code-2) or ((off_code-3)<<4)|align4 */
} paca_lz_seq_t;

typedef size_t (*paca_lz_exec_fn_t)(const uint8_t *literals,
                                    const paca_lz_seq_t *seqs,
                                    size_t num_seqs,
                                    const uint8_t *align4,
                                    uint8_t *out,
                                    uint32_t reps[3]);

/* Kernel 5A: Branchless NEON ARM64 BL Inverse PC-Linearization */
typedef void (*paca_arm64_bl_inv_fn_t)(const uint8_t *in,
                                       uint8_t *out,
                                       size_t len_bytes);

/* Kernel 5B: Specialized NEON Width-16 Column Transpose + Per-Column Inverse Filter */
typedef void (*paca_col_inv_fn_t)(const uint8_t *in_colmajor,
                                  uint8_t *out_rowmajor,
                                  size_t len_bytes);

/* ============================================================================
 * Compilation API (Sub-Microsecond Warm Specialization into Reusable MAP_JIT)
 * ============================================================================ */

typedef struct {
    void  *code;
    size_t code_bytes;
} paca_compiled_kernel_t;

/* Kernel 1A: Specialized 8-way Order-0 rANS (pointer mode) */
paca_rans8_o0_fn_t paca_jit_compile_rans8_o0(paca_jit_arena_t *arena,
                                             const uint32_t *lut,
                                             int prob_bits,
                                             size_t *out_code_bytes);

/* Kernel 1A-CSINC: Specialized 8-way Order-0 rANS (uint16_t offset CSINC mode) */
paca_rans8_o0_u16_fn_t paca_jit_compile_rans8_o0_u16(paca_jit_arena_t *arena,
                                                     const uint32_t *lut,
                                                     int prob_bits,
                                                     size_t *out_code_bytes);

/* Kernel 1B & 2B: Specialized 8-way Branchless Static tANS (Order-0 or 16-Cluster Order-1) */
paca_tans8_fn_t paca_jit_compile_tans8(paca_jit_arena_t *arena,
                                       const uint32_t *lut,
                                       int table_log,
                                       bool striped_output,
                                       size_t *out_code_bytes);

/* Kernel 2A: Specialized 8-way 16-Cluster Order-1 rANS */
paca_rans8_o1_fn_t paca_jit_compile_rans8_o1(paca_jit_arena_t *arena,
                                             const uint32_t *lut,
                                             const uint8_t *cmap, /* NULL if embedded_cluster */
                                             int prob_bits,       /* 9 or 10 */
                                             bool embedded_cluster,
                                             bool striped_output,
                                             size_t *out_code_bytes);

/* Kernel 3: Copy-and-Patch Fused 8-way rANS (PROB_BITS=12) + Post-Transform */
paca_rans8_fused_fn_t paca_jit_compile_cp_rans8_fused(paca_jit_arena_t *arena,
                                                      const uint32_t *lut,
                                                      paca_ir_fuse_mode_t fuse_mode,
                                                      uint8_t fuse_key,
                                                      size_t *out_code_bytes);

/* Kernel 4: Hand-Emitted ARM64 NEON Branchless LZ Executor */
paca_lz_exec_fn_t paca_jit_compile_lz_exec(paca_jit_arena_t *arena,
                                           bool has_align4,
                                           bool fuse_sublit,
                                           size_t *out_code_bytes);

/* Kernel 5A: Hand-Emitted NEON ARM64 BL Inverse */
paca_arm64_bl_inv_fn_t paca_jit_compile_arm64_bl_inv(paca_jit_arena_t *arena,
                                                     uint32_t base_pc,
                                                     size_t *out_code_bytes);

/* Kernel 5B: Specialized NEON Width-16 Column Transpose + Per-Column Filter Inverse */
paca_col_inv_fn_t paca_jit_compile_col16_inv(paca_jit_arena_t *arena,
                                             const uint8_t filters[16],
                                             size_t *out_code_bytes);

/* Unified IR Graph Compiler: validates graph and compiles all nodes into arena */
typedef struct {
    paca_ir_val_result_t   val;
    uint16_t               num_kernels;
    paca_compiled_kernel_t kernels[PACA_IR_MAX_NODES];
    size_t                 total_code_bytes;
} paca_compiled_graph_t;

bool paca_jit_compile_graph(paca_jit_arena_t *arena,
                            const paca_ir_graph_t *graph,
                            paca_compiled_graph_t *out);

/* Utility: Dump raw emitted ARM64 machine code to a binary file for inspect_asm.py */
int paca_jit_dump_bin(const char *path, const void *code, size_t code_bytes);

/* ============================================================================
 * Packed Table Builders & Encoders (Bit-Exact Reference Support for codec/ & tests)
 * ============================================================================ */

/* Pack Order-0 rANS LUT: entry = (freq << 20) | (bias << 8) | sym */
void paca_rans_build_o0_lut(const uint32_t freq[256], int prob_bits,
                            uint32_t *lut, uint32_t cum_out[256]);

/* Pack 16-Cluster Order-1 rANS LUT (9-bit or 10-bit).
 * If embedded_cluster=true:
 *   9-bit:  [next_cl:4 (27..30) | freq:10 (17..26) | bias:9 (8..16) | sym:8 (0..7)]
 *   10-bit: [next_cl:4 (28..31) | freq:10 (18..27) | bias:10 (8..17) | sym:8 (0..7)]
 * If embedded_cluster=false:
 *   same layout as Order-0: [freq:12 (20..31) | bias:12 (8..19) | sym:8 (0..7)] */
void paca_rans_build_o1_lut(const uint32_t freq[16][256],
                            const uint8_t cmap[256],
                            int prob_bits,
                            bool embedded_cluster,
                            uint32_t *lut,
                            uint32_t cum_out[16][256]);

/* Pack Static tANS LUT (Order-0: num_clusters=1, or 16-Cluster Order-1: num_clusters=16).
 * Entry layout (32-bit):
 *   bits  0..7:  sym
 *   bits  8..11: nbits (0..table_log)
 *   bits 18..31: next_base_with_cl = (cmap[sym] << table_log) | base
 * Also builds exact bijection encode tables if enc_state/enc_nb/enc_base != NULL. */
typedef struct {
    int       table_log;
    int       num_clusters;
    uint32_t *dec_lut;     /* num_clusters * (1 << table_log) */
    uint16_t *enc_next;    /* num_clusters * 256 * (1 << table_log) */
    uint8_t  *enc_nbits;   /* num_clusters * 256 * (1 << table_log) */
    uint16_t *enc_base;    /* num_clusters * (1 << table_log) */
} paca_tans_tables_t;

int  paca_tans_build_tables(paca_tans_tables_t *t,
                            int table_log,
                            int num_clusters,
                            const uint32_t *freqs_flat, /* num_clusters * 256 */
                            const uint8_t cmap[256]);   /* NULL if num_clusters == 1 */
void paca_tans_free_tables(paca_tans_tables_t *t);

/* Encode 8 stripes using exact tANS tables into `bitbuf` (returns total bytes written).
 * Sets `init_states[8]` (packed with initial cluster) and `init_bitpos[8]`. */
size_t paca_tans8_encode(const paca_tans_tables_t *t,
                         const uint8_t cmap[256],
                         const uint8_t *in,
                         size_t num_groups,
                         bool striped_input,
                         uint8_t *bitbuf,
                         size_t bitbuf_cap,
                         uint32_t init_states[8],
                         uint64_t init_bitpos[8]);

#ifdef __cplusplus
}
#endif

#endif /* PACA_JIT_COMPILER_H */
