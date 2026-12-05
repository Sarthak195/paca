#ifndef PACA_MICROJIT_H
#define PACA_MICROJIT_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * High-Resolution Timing & Apple Silicon Cycle Calibration
 * ============================================================================ */

/* Monotonic wall-clock time in nanoseconds via mach_absolute_time(). */
uint64_t jit_now_ns(void);

/* Raw ARM64 virtual counter (cntvct_el0) and its frequency (cntfrq_el0). */
static inline uint64_t jit_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t jit_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

/* Request macOS XNU Performance-core scheduling (QOS_CLASS_USER_INTERACTIVE). */
void jit_request_pcore(void);

/* Measure active P-core clock frequency in GHz using a calibrated 1-cycle/insn
 * dependent ADD chain (no root/kpc privileges required). */
double jit_calibrate_ghz(void);

/* ============================================================================
 * macOS ARM64 MAP_JIT Executable Memory Arena
 * ============================================================================ */

typedef struct {
    uint8_t *base;
    size_t   capacity;
    size_t   used;
    bool     wx_protect_supported;
} jit_arena_t;

/* Allocate an RWX MAP_JIT arena (rounded up to page size). Returns 0 on success. */
int  jit_arena_init(jit_arena_t *arena, size_t min_bytes);
void jit_arena_reset(jit_arena_t *arena);
void jit_arena_destroy(jit_arena_t *arena);

/* Toggle thread W^X JIT write protection (Apple Silicon APRR/SPRR). */
void jit_begin_write(jit_arena_t *arena);
void jit_end_write_and_flush(jit_arena_t *arena, void *code_ptr, size_t byte_len);

/* ============================================================================
 * ARM64 Instruction Emitter
 * ============================================================================ */

/* ARM64 Condition Codes */
enum {
    ARM64_COND_EQ = 0x0,
    ARM64_COND_NE = 0x1,
    ARM64_COND_CS = 0x2, /* HS: unsigned >= */
    ARM64_COND_HS = 0x2,
    ARM64_COND_CC = 0x3, /* LO: unsigned <  */
    ARM64_COND_LO = 0x3,
    ARM64_COND_MI = 0x4,
    ARM64_COND_PL = 0x5,
    ARM64_COND_HI = 0x8, /* unsigned > */
    ARM64_COND_LS = 0x9, /* unsigned <= */
    ARM64_COND_GE = 0xA,
    ARM64_COND_LT = 0xB,
    ARM64_COND_GT = 0xC,
    ARM64_COND_LE = 0xD,
    ARM64_COND_AL = 0xE
};

enum {
    ARM64_SP  = 31,
    ARM64_XZR = 31,
    ARM64_WZR = 31,
    ARM64_LR  = 30,
    ARM64_FP  = 29
};

typedef struct {
    uint32_t *code;
    size_t    count;
    size_t    cap_insns;
    bool      overflow;
} jit_buf_t;

/* Carve a writable instruction buffer out of a MAP_JIT arena.
 * Caller must wrap emission with jit_begin_write / jit_end_write_and_flush. */
int   jit_buf_init(jit_buf_t *b, jit_arena_t *arena, size_t max_insns);
void *jit_buf_finalize(jit_buf_t *b, jit_arena_t *arena, size_t *out_bytes);

static inline size_t jit_pos(const jit_buf_t *b) { return b->count; }

static inline void jit_emit32(jit_buf_t *b, uint32_t insn) {
    if (b->count < b->cap_insns) {
        b->code[b->count++] = insn;
    } else {
        b->overflow = true;
    }
}

/* Data movement & immediates */
void jit_movz_x(jit_buf_t *b, int rd, uint16_t imm16, int hw);
void jit_movk_x(jit_buf_t *b, int rd, uint16_t imm16, int hw);
void jit_movz_w(jit_buf_t *b, int rd, uint16_t imm16, int hw);
void jit_movk_w(jit_buf_t *b, int rd, uint16_t imm16, int hw);
void jit_mov_imm64(jit_buf_t *b, int rd, uint64_t val);
void jit_mov_x(jit_buf_t *b, int rd, int rm);
void jit_mov_w(jit_buf_t *b, int rd, int rm);

/* Arithmetic & Logic */
void jit_add_x_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12);
void jit_sub_x_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12);
void jit_subs_x_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12);
void jit_add_w_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12);
void jit_sub_w_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12);
void jit_add_x_reg(jit_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void jit_add_w_reg(jit_buf_t *b, int rd, int rn, int rm);
void jit_sub_w_reg(jit_buf_t *b, int rd, int rn, int rm);
void jit_eor_w_reg(jit_buf_t *b, int rd, int rn, int rm);
void jit_orr_w_lsl(jit_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void jit_cmp_w_imm(jit_buf_t *b, int rn, uint16_t imm12, bool shift12);
void jit_cmp_x_reg(jit_buf_t *b, int rn, int rm);
void jit_cmp_w_reg(jit_buf_t *b, int rn, int rm);
void jit_csel_w(jit_buf_t *b, int rd, int rn, int rm, int cond);
void jit_csel_x(jit_buf_t *b, int rd, int rn, int rm, int cond);

/* Bitfields & Multiply-Add */
void jit_ubfm_w(jit_buf_t *b, int rd, int rn, int immr, int imms);
void jit_ubfx_w(jit_buf_t *b, int rd, int rn, int lsb, int width);
void jit_lsr_w_imm(jit_buf_t *b, int rd, int rn, int shift);
void jit_madd_w(jit_buf_t *b, int rd, int rn, int rm, int ra);

/* Loads & Stores */
void jit_ldr_w_reg_lsl2(jit_buf_t *b, int rt, int rn, int rm);
void jit_ldrh_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off);
void jit_ldr_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off);
void jit_str_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off);
void jit_ldr_x_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off);
void jit_str_x_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off);
void jit_strb_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off);
void jit_strb_w_post(jit_buf_t *b, int rt, int rn, int simm9);
void jit_stp_x_pre(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off);
void jit_ldp_x_post(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off);
void jit_stp_x_off(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off);
void jit_ldp_x_off(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off);

/* Branches & Patching */
void jit_nop(jit_buf_t *b);
void jit_ret(jit_buf_t *b);
size_t jit_b_placeholder(jit_buf_t *b);
size_t jit_b_cond_placeholder(jit_buf_t *b, int cond);
size_t jit_cbz_x_placeholder(jit_buf_t *b, int rt);
size_t jit_cbnz_x_placeholder(jit_buf_t *b, int rt);
void jit_patch_b(jit_buf_t *b, size_t insn_idx, size_t target_idx);
void jit_patch_b_cond(jit_buf_t *b, size_t insn_idx, size_t target_idx);
void jit_patch_cbz(jit_buf_t *b, size_t insn_idx, size_t target_idx);

/* ============================================================================
 * Copy-and-Patch Stencil Stitcher
 * ============================================================================ */

typedef enum {
    JIT_PATCH_MOV64_4INSN = 0, /* 4 consecutive MOVZ/MOVK x instructions */
    JIT_PATCH_MOV16_IMM,       /* Single MOVZ/MOVK imm16 slot */
    JIT_PATCH_B_REL26,         /* Unconditional B relative target (insn delta) */
    JIT_PATCH_BCOND_REL19      /* Conditional B.cond relative target (insn delta) */
} jit_patch_kind_t;

typedef struct {
    uint16_t         insn_offset; /* Offset inside stencil in instructions */
    jit_patch_kind_t kind;
    uint16_t         hole_id;     /* Semantic hole ID */
} jit_patch_site_t;

typedef struct {
    const char             *name;
    const uint32_t         *insns;
    size_t                  num_insns;
    const jit_patch_site_t *patches;
    size_t                  num_patches;
} jit_stencil_t;

/* Copy a pre-assembled ARM64 stencil verbatim into buf, returning its base insn index. */
size_t jit_copy_stencil(jit_buf_t *b, const jit_stencil_t *stencil);

/* Patch a semantic hole inside a previously copied stencil instance. */
void jit_patch_stencil_u64(jit_buf_t *b, size_t base_idx, const jit_stencil_t *stencil,
                           uint16_t hole_id, uint64_t value);
void jit_patch_stencil_branch(jit_buf_t *b, size_t base_idx, const jit_stencil_t *stencil,
                              uint16_t hole_id, size_t target_idx);

/* Pre-assembled ARM64 stencils (defined in real executable assembly labels)
 * for Copy-and-Patch demonstration:
 *   - Stencil A: Prologue + load 64-bit constant LUT pointer (MOVZ/MOVK x4 hole)
 *   - Stencil B: Post-decode byte transform stage (XOR with constant OR Delta prefix sum)
 *   - Stencil C: 4-way rANS decode step (single-step stencil)
 */
enum {
    CP_TRANSFORM_NONE  = 0,
    CP_TRANSFORM_XOR   = 1,
    CP_TRANSFORM_DELTA = 2
};

/* Prototype for Copy-and-Patch stitched array kernel:
 *   uint64_t fn(const uint8_t *in, uint8_t *out, size_t n)
 * Applies fused patched affine/XOR/delta transform stitched from ARM64 asm stencils. */
typedef uint64_t (*cp_transform_fn_t)(const uint8_t *in, uint8_t *out, size_t n);

/* Build a stitched Copy-and-Patch transform function (measuring compile speed). */
cp_transform_fn_t jit_compile_cp_pipeline(jit_arena_t *arena,
                                          uint8_t xor_key,
                                          uint8_t add_bias,
                                          bool enable_delta,
                                          size_t *out_code_bytes);

/* ============================================================================
 * Micro-JIT Specialized rANS Decoders (Constant-Folded ARM64 Kernels)
 * ============================================================================ */

/* Runtime signature for JIT-compiled 4-way & 8-way multi-stream rANS decoders:
 *   void decode(uint32_t *states, const uint8_t **ptrs, uint8_t *out, size_t num_groups)
 *   - states:     array of N (4 or 8) uint32_t rANS states (updated in-place)
 *   - ptrs:       array of N (4 or 8) compressed byte stream pointers (updated in-place)
 *   - out:        output buffer (writes N * num_groups bytes)
 *   - num_groups: number of N-byte iterations
 * The LUT pointer, PROB_BITS, PROB_MASK, and RANS_L are baked into the JIT code! */
typedef void (*jit_rans_decode_fn_t)(uint32_t *states,
                                     const uint8_t **ptrs,
                                     uint8_t *out,
                                     size_t num_groups);

/* Compile a specialized 4-way or 8-way rANS decoder with hardcoded LUT pointer,
 * prob_bits, and optional fused post-decode XOR/Delta transform! */
jit_rans_decode_fn_t jit_compile_rans_decoder(jit_arena_t *arena,
                                              int ways, /* 4 or 8 */
                                              const uint32_t *lut,
                                              int prob_bits,
                                              int post_transform, /* CP_TRANSFORM_* */
                                              uint8_t transform_key,
                                              size_t *out_code_bytes);

/* Compile a Copy-and-Patch stitched 4-way rANS decoder from pre-assembled ARM64
 * stencils (patching LUT pointer, loop back-edge, and optional post-transform). */
jit_rans_decode_fn_t jit_compile_cp_rans4_decoder(jit_arena_t *arena,
                                                  const uint32_t *lut,
                                                  int post_transform,
                                                  uint8_t transform_key,
                                                  size_t *out_code_bytes);

#ifdef __cplusplus
}
#endif

#endif /* PACA_MICROJIT_H */
