#include "paca_ir.h"

#include <stdio.h>
#include <string.h>

void paca_ir_init(paca_ir_graph_t *g, uint32_t block_raw_size) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    g->block_raw_size = block_raw_size;
}

int16_t paca_ir_add_buf(paca_ir_graph_t *g, paca_ir_buf_kind_t kind,
                        size_t size_bytes, size_t slack_bytes,
                        uint16_t alignment, bool is_external) {
    if (!g || g->num_bufs >= PACA_IR_MAX_BUFS) return -1;
    uint16_t id = g->num_bufs++;
    paca_ir_buf_t *b = &g->bufs[id];
    b->id = id;
    b->kind = kind;
    b->size_bytes = size_bytes;
    b->slack_bytes = slack_bytes;
    b->alignment = alignment ? alignment : 1;
    b->is_external = is_external;
    return (int16_t)id;
}

int16_t paca_ir_add_node(paca_ir_graph_t *g, paca_ir_op_t op,
                         const int16_t *in_bufs, uint8_t num_inputs,
                         int16_t out_buf) {
    if (!g || g->num_nodes >= PACA_IR_MAX_NODES) return -1;
    if (num_inputs > PACA_IR_MAX_INPUTS) return -1;
    uint16_t id = g->num_nodes++;
    paca_ir_node_t *n = &g->nodes[id];
    memset(n, 0, sizeof(*n));
    n->id = (int16_t)id;
    n->op = op;
    n->num_inputs = num_inputs;
    for (uint8_t i = 0; i < num_inputs; i++) {
        n->in_bufs[i] = in_bufs ? in_bufs[i] : -1;
    }
    for (uint8_t i = num_inputs; i < PACA_IR_MAX_INPUTS; i++) {
        n->in_bufs[i] = -1;
    }
    n->out_buf = out_buf;
    n->fused_parent = -1;
    return (int16_t)id;
}

static bool is_pow2_u16(uint16_t x) {
    return x != 0 && (x & (x - 1u)) == 0;
}

static bool set_err(paca_ir_val_result_t *res, paca_ir_err_t err,
                    int16_t node, int16_t buf, const char *msg) {
    if (res) {
        res->err = err;
        res->failing_node = node;
        res->failing_buf = buf;
        snprintf(res->message, sizeof(res->message), "%s", msg ? msg : "");
    }
    return false;
}

static bool is_entropy_op(paca_ir_op_t op) {
    return op == IR_RANS8_ORDER0 ||
           op == IR_RANS8_CLUSTER16_ORDER1 ||
           op == IR_TANS8_STATIC;
}

bool paca_ir_validate(const paca_ir_graph_t *g, paca_ir_val_result_t *res) {
    if (res) {
        memset(res, 0, sizeof(*res));
        res->failing_node = -1;
        res->failing_buf = -1;
    }
    if (!g) return set_err(res, IR_ERR_NULL_GRAPH, -1, -1, "IR graph pointer is NULL");
    if (g->num_nodes == 0) return set_err(res, IR_ERR_EMPTY_GRAPH, -1, -1, "IR graph has 0 nodes");
    if (g->num_nodes > PACA_IR_MAX_NODES || g->num_bufs > PACA_IR_MAX_BUFS) {
        return set_err(res, IR_ERR_LIMIT_EXCEEDED, -1, -1, "IR node/buffer count exceeds limit");
    }

    /* 1. Validate buffer descriptors */
    bool buf_ready[PACA_IR_MAX_BUFS];
    int16_t buf_writer[PACA_IR_MAX_BUFS];
    for (uint16_t i = 0; i < g->num_bufs; i++) {
        const paca_ir_buf_t *b = &g->bufs[i];
        if (b->id != i) {
            return set_err(res, IR_ERR_BAD_BUF_ID, -1, (int16_t)i, "Buffer ID mismatch");
        }
        if (!is_pow2_u16(b->alignment)) {
            return set_err(res, IR_ERR_BAD_ALIGNMENT, -1, (int16_t)i, "Buffer alignment must be power of 2");
        }
        if (b->size_bytes == 0 && b->kind != IR_BUF_ALIGN4) {
            return set_err(res, IR_ERR_BAD_BUF_BOUNDS, -1, (int16_t)i, "Buffer size must be > 0");
        }
        buf_ready[i] = b->is_external && (b->kind != IR_BUF_OUTPUT && b->kind != IR_BUF_SCRATCH);
        buf_writer[i] = -1;
    }

    /* 2. Validate nodes in topological order (edges must strictly flow forward) */
    uint8_t max_gprs = 0;
    uint8_t max_simd = 0;

    for (uint16_t ni = 0; ni < g->num_nodes; ni++) {
        const paca_ir_node_t *n = &g->nodes[ni];
        if (n->id != (int16_t)ni) {
            return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "Node ID mismatch");
        }
        if (n->op <= IR_OP_INVALID || n->op >= IR_OP_COUNT) {
            return set_err(res, IR_ERR_BAD_OPCODE, (int16_t)ni, -1, "Unknown IR opcode");
        }
        if (n->num_inputs > PACA_IR_MAX_INPUTS) {
            return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "Too many node inputs");
        }

        /* Verify all input buffers exist and are already produced (DAG acyclicity) */
        for (uint8_t k = 0; k < n->num_inputs; k++) {
            int16_t bid = n->in_bufs[k];
            if (bid < 0 || bid >= (int16_t)g->num_bufs) {
                return set_err(res, IR_ERR_BAD_BUF_ID, (int16_t)ni, bid, "Invalid input buffer ID");
            }
            if (!buf_ready[bid]) {
                return set_err(res, IR_ERR_DAG_ORDER_OR_CYCLE, (int16_t)ni, bid,
                               "Input buffer consumed before being produced");
            }
        }

        /* Verify output buffer ID */
        if (n->op != IR_SUBLIT_FUSE) {
            if (n->out_buf < 0 || n->out_buf >= (int16_t)g->num_bufs) {
                return set_err(res, IR_ERR_BAD_BUF_ID, (int16_t)ni, n->out_buf, "Invalid output buffer ID");
            }
        }

        uint8_t gprs = 8;
        uint8_t simd = 0;

        switch (n->op) {
            case IR_RANS8_ORDER0: {
                if (n->num_inputs < 1) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "RANS8_ORDER0 requires >=1 input");
                }
                if (n->p.rans0.prob_bits < 8 || n->p.rans0.prob_bits > 12) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "RANS8_ORDER0 prob_bits must be 8..12");
                }
                if (!n->p.rans0.lut) {
                    return set_err(res, IR_ERR_NULL_TABLE, (int16_t)ni, -1, "RANS8_ORDER0 LUT is NULL");
                }
                if (n->p.rans0.post_fuse > IR_FUSE_SUBLIT) {
                    return set_err(res, IR_ERR_INVALID_FUSION, (int16_t)ni, -1, "Invalid RANS8_ORDER0 fuse mode");
                }
                if (n->p.rans0.post_fuse == IR_FUSE_SUBLIT && n->num_inputs < 2) {
                    return set_err(res, IR_ERR_INVALID_FUSION, (int16_t)ni, -1,
                                   "RANS8_ORDER0 with SUBLIT fuse requires ref input buffer");
                }
                if (n->out_buf == n->in_bufs[0]) {
                    return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                                   "RANS8_ORDER0 cannot decode in-place over compressed stream");
                }
                gprs = 26; /* 8 states + 8 ptrs + lut + out + cnt + scratch (x18 untouched) */
                simd = (n->p.rans0.post_fuse == IR_FUSE_SUBLIT) ? 2 : 0;
                break;
            }

            case IR_RANS8_CLUSTER16_ORDER1: {
                if (n->num_inputs < 1) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "RANS8_ORDER1 requires compressed input");
                }
                if (n->p.rans1.prob_bits != 9 && n->p.rans1.prob_bits != 10) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "RANS8_ORDER1 prob_bits must be 9 or 10");
                }
                if (n->p.rans1.num_clusters != 16) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "RANS8_ORDER1 requires 16 clusters");
                }
                if (!n->p.rans1.lut) {
                    return set_err(res, IR_ERR_NULL_TABLE, (int16_t)ni, -1, "RANS8_ORDER1 LUT is NULL");
                }
                if (!n->p.rans1.embedded_cluster && !n->p.rans1.cmap) {
                    return set_err(res, IR_ERR_NULL_TABLE, (int16_t)ni, -1,
                                   "RANS8_ORDER1 requires cmap when embedded_cluster=false");
                }
                if (n->out_buf == n->in_bufs[0]) {
                    return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                                   "RANS8_ORDER1 cannot alias compressed input and output");
                }
                gprs = 28; /* 8 states + 8 ptrs + 4 packed cluster regs + lut + out + cnt + scratch */
                simd = 0;
                break;
            }

            case IR_TANS8_STATIC: {
                if (n->num_inputs < 1) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "TANS8_STATIC requires compressed input");
                }
                if (n->p.tans.table_log != 9 && n->p.tans.table_log != 10) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "TANS8_STATIC table_log must be 9 or 10");
                }
                if (n->p.tans.num_clusters != 1 && n->p.tans.num_clusters != 16) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1, "TANS8_STATIC clusters must be 1 or 16");
                }
                if (!n->p.tans.lut) {
                    return set_err(res, IR_ERR_NULL_TABLE, (int16_t)ni, -1, "TANS8_STATIC LUT is NULL");
                }
                if (n->out_buf == n->in_bufs[0]) {
                    return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                                   "TANS8_STATIC cannot alias compressed input and output");
                }
                gprs = 27; /* 8 states + 8 bitpos + tbl + buf + ones + out + cnt + scratch */
                simd = 0;
                break;
            }

            case IR_SUBLIT_FUSE: {
                int16_t tgt = n->p.sublit.target_node_id;
                if (tgt < 0 || tgt >= (int16_t)ni) {
                    return set_err(res, IR_ERR_INVALID_FUSION, (int16_t)ni, -1,
                                   "SUBLIT_FUSE must target an earlier node in DAG");
                }
                paca_ir_op_t top = g->nodes[tgt].op;
                if (!is_entropy_op(top) && top != IR_LZ_EMIT_BRANCHLESS) {
                    return set_err(res, IR_ERR_INVALID_FUSION, (int16_t)ni, -1,
                                   "SUBLIT_FUSE only valid with entropy or LZ_EMIT_BRANCHLESS node");
                }
                gprs = 10;
                simd = 2;
                break;
            }

            case IR_LZ_EMIT_BRANCHLESS: {
                if (n->num_inputs < 2) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                   "LZ_EMIT_BRANCHLESS requires literals + sequences inputs");
                }
                if (n->p.lz.num_reps != 3) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                   "LZ_EMIT_BRANCHLESS requires num_reps == 3");
                }
                if (n->p.lz.has_align4 && n->num_inputs < 3) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                   "LZ_EMIT_BRANCHLESS with align4 requires 3rd input buffer");
                }
                const paca_ir_buf_t *litb = &g->bufs[n->in_bufs[0]];
                const paca_ir_buf_t *outb = &g->bufs[n->out_buf];
                if (litb->slack_bytes < 16u) {
                    return set_err(res, IR_ERR_INSUFFICIENT_SLACK, (int16_t)ni, n->in_bufs[0],
                                   "LZ literal buffer requires >= 16B readable slack for NEON LDR Q");
                }
                if (outb->slack_bytes < PACA_IR_WILDCOPY_SLACK) {
                    return set_err(res, IR_ERR_INSUFFICIENT_SLACK, (int16_t)ni, n->out_buf,
                                   "LZ output buffer requires >= 32B wildcopy slack for NEON STR Q");
                }
                if (n->out_buf == n->in_bufs[0] || n->out_buf == n->in_bufs[1]) {
                    return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                                   "LZ_EMIT_BRANCHLESS output cannot alias literal/sequence input");
                }
                gprs = 20;
                simd = 4; /* Q0, Q1, Q2, Q3 for 32B wildcopy + TBL repeat */
                break;
            }

            case IR_NEON_COL_INV_TRANSPOSE: {
                if (n->num_inputs != 1) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                   "NEON_COL_INV_TRANSPOSE requires exactly 1 input buffer");
                }
                uint8_t w = n->p.col_inv.width;
                if (w != 2 && w != 4 && w != 8 && w != 16 && w != 32) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                   "NEON_COL_INV_TRANSPOSE width must be 2, 4, 8, 16, or 32");
                }
                for (uint8_t c = 0; c < w; c++) {
                    if (n->p.col_inv.filters[c] > IR_COL_XOR1) {
                        return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                       "Invalid column filter code (must be 0..3)");
                    }
                }
                const paca_ir_buf_t *inb  = &g->bufs[n->in_bufs[0]];
                const paca_ir_buf_t *outb = &g->bufs[n->out_buf];
                if (inb->size_bytes != outb->size_bytes || (inb->size_bytes % w) != 0) {
                    return set_err(res, IR_ERR_BAD_BUF_BOUNDS, (int16_t)ni, n->out_buf,
                                   "NEON_COL_INV_TRANSPOSE buffer sizes must match and divide by width");
                }
                if (n->out_buf == n->in_bufs[0]) {
                    return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                                   "NEON_COL_INV_TRANSPOSE requires distinct input and output buffers");
                }
                gprs = 18;
                simd = 24; /* 16 tile regs + acc + dlt + 4 masks + temps */
                break;
            }

            case IR_ARM64_BL_INV: {
                if (n->num_inputs != 1) {
                    return set_err(res, IR_ERR_BAD_PARAM, (int16_t)ni, -1,
                                   "ARM64_BL_INV requires exactly 1 input buffer");
                }
                const paca_ir_buf_t *inb  = &g->bufs[n->in_bufs[0]];
                const paca_ir_buf_t *outb = &g->bufs[n->out_buf];
                if (inb->size_bytes != outb->size_bytes || (inb->size_bytes & 3u) != 0) {
                    return set_err(res, IR_ERR_BAD_BUF_BOUNDS, (int16_t)ni, n->out_buf,
                                   "ARM64_BL_INV buffer size must be 4-byte aligned and match");
                }
                if (!n->p.arm64_bl.in_place && n->out_buf == n->in_bufs[0]) {
                    return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                                   "ARM64_BL_INV aliasing without in_place=true");
                }
                gprs = 8;
                simd = 8;
                break;
            }

            default:
                return set_err(res, IR_ERR_BAD_OPCODE, (int16_t)ni, -1, "Unhandled IR opcode");
        }

        if (gprs > 28 || simd > 32) {
            return set_err(res, IR_ERR_REG_PRESSURE, (int16_t)ni, -1,
                           "Node exceeds Apple Silicon ARM64 register budget (28 GPR / 32 NEON)");
        }
        if (gprs > max_gprs) max_gprs = gprs;
        if (simd > max_simd) max_simd = simd;

        if (n->out_buf >= 0) {
            if (buf_writer[n->out_buf] >= 0 && !(n->op == IR_ARM64_BL_INV && n->p.arm64_bl.in_place)) {
                return set_err(res, IR_ERR_ALIAS_HAZARD, (int16_t)ni, n->out_buf,
                               "Multiple non-inplace nodes write to the same buffer");
            }
            buf_writer[n->out_buf] = (int16_t)ni;
            buf_ready[n->out_buf] = true;
        }
    }

    if (res) {
        res->err = IR_OK;
        res->max_gprs_needed = max_gprs;
        res->max_simd_needed = max_simd;
        snprintf(res->message, sizeof(res->message),
                 "OK (%u nodes, %u bufs, peak %u GPR / %u NEON)",
                 g->num_nodes, g->num_bufs, max_gprs, max_simd);
    }
    return true;
}

const char *paca_ir_op_name(paca_ir_op_t op) {
    switch (op) {
        case IR_RANS8_ORDER0:           return "IR_RANS8_ORDER0";
        case IR_RANS8_CLUSTER16_ORDER1: return "IR_RANS8_CLUSTER16_ORDER1";
        case IR_TANS8_STATIC:           return "IR_TANS8_STATIC";
        case IR_SUBLIT_FUSE:            return "IR_SUBLIT_FUSE";
        case IR_LZ_EMIT_BRANCHLESS:     return "IR_LZ_EMIT_BRANCHLESS";
        case IR_NEON_COL_INV_TRANSPOSE: return "IR_NEON_COL_INV_TRANSPOSE";
        case IR_ARM64_BL_INV:           return "IR_ARM64_BL_INV";
        default:                        return "IR_OP_INVALID";
    }
}

const char *paca_ir_err_name(paca_ir_err_t err) {
    switch (err) {
        case IR_OK:                     return "IR_OK";
        case IR_ERR_NULL_GRAPH:         return "IR_ERR_NULL_GRAPH";
        case IR_ERR_EMPTY_GRAPH:        return "IR_ERR_EMPTY_GRAPH";
        case IR_ERR_LIMIT_EXCEEDED:     return "IR_ERR_LIMIT_EXCEEDED";
        case IR_ERR_BAD_OPCODE:         return "IR_ERR_BAD_OPCODE";
        case IR_ERR_BAD_BUF_ID:         return "IR_ERR_BAD_BUF_ID";
        case IR_ERR_BAD_BUF_BOUNDS:     return "IR_ERR_BAD_BUF_BOUNDS";
        case IR_ERR_INSUFFICIENT_SLACK: return "IR_ERR_INSUFFICIENT_SLACK";
        case IR_ERR_BAD_ALIGNMENT:      return "IR_ERR_BAD_ALIGNMENT";
        case IR_ERR_BAD_PARAM:          return "IR_ERR_BAD_PARAM";
        case IR_ERR_NULL_TABLE:         return "IR_ERR_NULL_TABLE";
        case IR_ERR_INVALID_FUSION:     return "IR_ERR_INVALID_FUSION";
        case IR_ERR_ALIAS_HAZARD:       return "IR_ERR_ALIAS_HAZARD";
        case IR_ERR_DAG_ORDER_OR_CYCLE: return "IR_ERR_DAG_ORDER_OR_CYCLE";
        case IR_ERR_REG_PRESSURE:       return "IR_ERR_REG_PRESSURE";
        default:                        return "IR_ERR_UNKNOWN";
    }
}

void paca_ir_dump(const paca_ir_graph_t *g, char *out_str, size_t out_cap) {
    if (!g || !out_str || out_cap == 0) return;
    size_t pos = 0;
    pos += (size_t)snprintf(out_str + pos, out_cap - pos,
                            "PACA_IR_GRAPH(raw=%u B, bufs=%u, nodes=%u):\n",
                            g->block_raw_size, g->num_bufs, g->num_nodes);
    for (uint16_t i = 0; i < g->num_nodes && pos < out_cap; i++) {
        const paca_ir_node_t *n = &g->nodes[i];
        pos += (size_t)snprintf(out_str + pos, out_cap - pos,
                                "  [%u] %-26s in=[", i, paca_ir_op_name(n->op));
        for (uint8_t k = 0; k < n->num_inputs && pos < out_cap; k++) {
            pos += (size_t)snprintf(out_str + pos, out_cap - pos, "%s%d",
                                    k ? "," : "", n->in_bufs[k]);
        }
        pos += (size_t)snprintf(out_str + pos, out_cap - pos, "] -> out=%d\n", n->out_buf);
    }
}
