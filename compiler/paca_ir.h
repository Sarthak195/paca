#ifndef PACA_IR_H
#define PACA_IR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * PACA Decompression Graph IR
 *
 * Compact, verifiable DAG IR describing a block's decompression pipeline for
 * the Loop-A ARM64 Micro-JIT & Copy-and-Patch Stencil Compiler.
 * ============================================================================ */

#define PACA_IR_MAX_NODES   16
#define PACA_IR_MAX_BUFS    16
#define PACA_IR_MAX_INPUTS  4
#define PACA_IR_MAX_COLS    32
#define PACA_IR_WILDCOPY_SLACK 32u

typedef enum {
    IR_OP_INVALID = 0,

    /* Entropy decoding stages (8-way parallel, L1-resident static tables) */
    IR_RANS8_ORDER0,            /* 8-way branchless Order-0 rANS (prob_bits 8..12) */
    IR_RANS8_CLUSTER16_ORDER1,  /* 8-way 16-cluster Order-1 rANS (9-bit 32KB / 10-bit 64KB) */
    IR_TANS8_STATIC,            /* 8-way branchless static tANS (Order-0 or 16-cluster Order-1) */

    /* Fused literal & LZ execution stages */
    IR_SUBLIT_FUSE,             /* Fused sub-literal transform: lit + out[pos - rep0] (or lit + ref) */
    IR_LZ_EMIT_BRANCHLESS,      /* 3-rep MTF + (dist & 15) align4 + 16B NEON wildcopy + TBL overlap */

    /* Post-LZ inverse algebraic / ISA transforms */
    IR_NEON_COL_INV_TRANSPOSE,  /* Width-W transpose + per-column {Id, Delta1, Affine2, XOR1} */
    IR_ARM64_BL_INV,            /* Branchless NEON ARM64 BL (0x94000000) PC-delinearization */

    IR_OP_COUNT
} paca_ir_op_t;

typedef enum {
    IR_FUSE_NONE   = 0,
    IR_FUSE_XOR    = 1,
    IR_FUSE_DELTA1 = 2,
    IR_FUSE_SUBLIT = 3
} paca_ir_fuse_mode_t;

typedef enum {
    IR_COL_ID      = 0,
    IR_COL_DELTA1  = 1,
    IR_COL_AFFINE2 = 2,
    IR_COL_XOR1    = 3
} paca_ir_col_filter_t;

typedef enum {
    IR_BUF_COMPRESSED = 0,
    IR_BUF_LITERALS,
    IR_BUF_SEQUENCES,
    IR_BUF_ALIGN4,
    IR_BUF_REF,
    IR_BUF_SCRATCH,
    IR_BUF_OUTPUT
} paca_ir_buf_kind_t;

typedef struct {
    uint16_t           id;
    paca_ir_buf_kind_t kind;
    size_t             size_bytes;   /* Logical payload size */
    size_t             slack_bytes;  /* Extra readable/writable wildcopy padding past size_bytes */
    uint16_t           alignment;    /* Required byte alignment (power of 2, >= 1) */
    bool               is_external;  /* True if caller-supplied input/output buffer */
} paca_ir_buf_t;

typedef struct {
    uint8_t             prob_bits;        /* 8..12 for rANS */
    uint8_t             post_fuse;        /* paca_ir_fuse_mode_t */
    uint8_t             fuse_key;         /* XOR key or initial delta seed */
    bool                use_cp_stencils;  /* Prefer Copy-and-Patch stencil stitching */
    const uint32_t     *lut;              /* Packed 32-bit decode LUT (non-null) */
} paca_ir_rans0_params_t;

typedef struct {
    uint8_t             prob_bits;        /* 9 (32KB) or 10 (64KB) */
    uint8_t             num_clusters;     /* Must be 16 */
    bool                embedded_cluster; /* True: next_cl packed in LUT entry; False: cmap[prev] load */
    bool                striped_output;   /* True: 8 contiguous stripes; False: interleaved 8B groups */
    const uint32_t     *lut;              /* 16 * (1 << prob_bits) entries */
    const uint8_t      *cmap;             /* 256-byte prev -> cluster map (required if !embedded_cluster) */
} paca_ir_rans1_params_t;

typedef struct {
    uint8_t             table_log;        /* 9 (2KB/32KB) or 10 (4KB/64KB) */
    uint8_t             num_clusters;     /* 1 (Order-0) or 16 (Order-1 embedded cluster) */
    bool                striped_output;   /* True: 8 contiguous stripes; False: interleaved 8B groups */
    const uint32_t     *lut;              /* num_clusters * (1 << table_log) packed entries */
} paca_ir_tans_params_t;

typedef struct {
    int16_t             target_node_id;   /* Node to fuse into (entropy or LZ) */
    uint8_t             mode;             /* 0 = post-match rep0 sublit, 1 = ref-buffer byte add */
} paca_ir_sublit_params_t;

typedef struct {
    uint8_t             num_reps;         /* Must be 3 (rep0, rep1, rep2) */
    bool                has_align4;       /* Fuse (dist & 15) from align4 stream */
    bool                fuse_sublit;      /* Fuse first post-match literal += out[pos - rep0] */
    uint32_t            max_window;       /* Max allowed match distance (e.g. 1..4MB) */
} paca_ir_lz_params_t;

typedef struct {
    uint8_t             width;                      /* 2, 4, 8, 16, or 32 */
    uint8_t             filters[PACA_IR_MAX_COLS];  /* Per-column paca_ir_col_filter_t */
} paca_ir_col_inv_params_t;

typedef struct {
    uint32_t            base_pc;          /* Initial PC byte offset (usually 0) */
    bool                in_place;         /* True if out_buf == in_buf[0] */
} paca_ir_arm64_bl_params_t;

typedef struct {
    int16_t             id;
    paca_ir_op_t        op;
    uint8_t             num_inputs;
    int16_t             in_bufs[PACA_IR_MAX_INPUTS];
    int16_t             out_buf;          /* -1 if fused modifier node (IR_SUBLIT_FUSE) */
    int16_t             fused_parent;     /* -1 if standalone */
    union {
        paca_ir_rans0_params_t     rans0;
        paca_ir_rans1_params_t     rans1;
        paca_ir_tans_params_t      tans;
        paca_ir_sublit_params_t    sublit;
        paca_ir_lz_params_t        lz;
        paca_ir_col_inv_params_t   col_inv;
        paca_ir_arm64_bl_params_t  arm64_bl;
    } p;
} paca_ir_node_t;

typedef struct {
    uint32_t       block_raw_size;
    uint16_t       num_bufs;
    uint16_t       num_nodes;
    paca_ir_buf_t  bufs[PACA_IR_MAX_BUFS];
    paca_ir_node_t nodes[PACA_IR_MAX_NODES];
} paca_ir_graph_t;

typedef enum {
    IR_OK = 0,
    IR_ERR_NULL_GRAPH,
    IR_ERR_EMPTY_GRAPH,
    IR_ERR_LIMIT_EXCEEDED,
    IR_ERR_BAD_OPCODE,
    IR_ERR_BAD_BUF_ID,
    IR_ERR_BAD_BUF_BOUNDS,
    IR_ERR_INSUFFICIENT_SLACK,
    IR_ERR_BAD_ALIGNMENT,
    IR_ERR_BAD_PARAM,
    IR_ERR_NULL_TABLE,
    IR_ERR_INVALID_FUSION,
    IR_ERR_ALIAS_HAZARD,
    IR_ERR_DAG_ORDER_OR_CYCLE,
    IR_ERR_REG_PRESSURE
} paca_ir_err_t;

typedef struct {
    paca_ir_err_t err;
    int16_t       failing_node;
    int16_t       failing_buf;
    uint8_t       max_gprs_needed;
    uint8_t       max_simd_needed;
    char          message[160];
} paca_ir_val_result_t;

/* Graph construction helpers */
void    paca_ir_init(paca_ir_graph_t *g, uint32_t block_raw_size);
int16_t paca_ir_add_buf(paca_ir_graph_t *g, paca_ir_buf_kind_t kind,
                        size_t size_bytes, size_t slack_bytes,
                        uint16_t alignment, bool is_external);
int16_t paca_ir_add_node(paca_ir_graph_t *g, paca_ir_op_t op,
                         const int16_t *in_bufs, uint8_t num_inputs,
                         int16_t out_buf);

/* Strict pre-JIT IR verification */
bool paca_ir_validate(const paca_ir_graph_t *g, paca_ir_val_result_t *res);

/* Human-readable diagnostics */
const char *paca_ir_op_name(paca_ir_op_t op);
const char *paca_ir_err_name(paca_ir_err_t err);
void        paca_ir_dump(const paca_ir_graph_t *g, char *out_str, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* PACA_IR_H */
