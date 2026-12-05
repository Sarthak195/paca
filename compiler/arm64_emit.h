#ifndef PACA_ARM64_EMIT_H
#define PACA_ARM64_EMIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef PACA_USE_ARM64_JIT
#  if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(PACA_PORTABLE_C) && !defined(_WIN32)
#    define PACA_USE_ARM64_JIT 1
#  else
#    define PACA_USE_ARM64_JIT 0
#  endif
#endif

#ifndef PACA_JIT_ALIGN
#  if defined(_MSC_VER)
#    define PACA_JIT_ALIGN(n) __declspec(align(n))
#  elif defined(__GNUC__) || defined(__clang__)
#    define PACA_JIT_ALIGN(n) __attribute__((aligned(n)))
#  else
#    define PACA_JIT_ALIGN(n) _Alignas(n)
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * High-Resolution Timing & Apple Silicon Clock Calibration
 * ============================================================================ */

uint64_t paca_now_ns(void);
void     paca_request_pcore(void);
double   paca_calibrate_ghz(void);

/* ============================================================================
 * macOS ARM64 MAP_JIT Arena (APRR/SPRR W^X + icache flush)
 * ============================================================================ */

typedef struct {
    uint8_t *base;
    size_t   capacity;
    size_t   used;
    bool     wx_protect_supported;
} paca_jit_arena_t;

int  paca_arena_init(paca_jit_arena_t *arena, size_t min_bytes);
void paca_arena_reset(paca_jit_arena_t *arena);
void paca_arena_destroy(paca_jit_arena_t *arena);
void paca_arena_begin_write(paca_jit_arena_t *arena);
void paca_arena_end_write(paca_jit_arena_t *arena, void *code_ptr, size_t byte_len);

/* ============================================================================
 * ARM64 & NEON Instruction Emitter Buffer
 * ============================================================================ */

enum {
    A64_COND_EQ = 0x0,
    A64_COND_NE = 0x1,
    A64_COND_HS = 0x2, /* CS: unsigned >= */
    A64_COND_LO = 0x3, /* CC: unsigned <  */
    A64_COND_MI = 0x4,
    A64_COND_PL = 0x5,
    A64_COND_HI = 0x8, /* unsigned > */
    A64_COND_LS = 0x9, /* unsigned <= */
    A64_COND_GE = 0xA,
    A64_COND_LT = 0xB,
    A64_COND_GT = 0xC,
    A64_COND_LE = 0xD,
    A64_COND_AL = 0xE
};

enum {
    A64_FP  = 29,
    A64_LR  = 30,
    A64_SP  = 31,
    A64_XZR = 31,
    A64_WZR = 31
};

typedef struct {
    uint32_t *code;
    size_t    count;
    size_t    cap_insns;
    bool      overflow;
} a64_buf_t;

int   a64_buf_init(a64_buf_t *b, paca_jit_arena_t *arena, size_t max_insns);
void *a64_buf_finalize(a64_buf_t *b, paca_jit_arena_t *arena, size_t *out_bytes);

static inline size_t a64_pos(const a64_buf_t *b) { return b->count; }

static inline void a64_emit32(a64_buf_t *b, uint32_t insn) {
    if (b->count < b->cap_insns) {
        b->code[b->count++] = insn;
    } else {
        b->overflow = true;
    }
}

/* --- Data Movement & Immediates --- */
void a64_movz_x(a64_buf_t *b, int rd, uint16_t imm16, int hw);
void a64_movk_x(a64_buf_t *b, int rd, uint16_t imm16, int hw);
void a64_movn_x(a64_buf_t *b, int rd, uint16_t imm16, int hw);
void a64_movz_w(a64_buf_t *b, int rd, uint16_t imm16, int hw);
void a64_movk_w(a64_buf_t *b, int rd, uint16_t imm16, int hw);
void a64_mov_imm64(a64_buf_t *b, int rd, uint64_t val);
void a64_mov_imm32(a64_buf_t *b, int rd, uint32_t val);
void a64_mov_x(a64_buf_t *b, int rd, int rm);
void a64_mov_w(a64_buf_t *b, int rd, int rm);

/* --- Integer Arithmetic, Logic & Bitfields --- */
void a64_add_x_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12);
void a64_sub_x_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12);
void a64_subs_x_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12);
void a64_add_w_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12);
void a64_sub_w_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12);
void a64_subs_w_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12);

void a64_add_x_reg(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void a64_add_x_uxtw(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void a64_sub_x_reg(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void a64_sub_x_uxtw(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void a64_add_w_reg(a64_buf_t *b, int rd, int rn, int rm);
void a64_add_w_lsr(a64_buf_t *b, int rd, int rn, int rm, int lsr_shift);
void a64_sub_w_reg(a64_buf_t *b, int rd, int rn, int rm);
void a64_subs_w_reg(a64_buf_t *b, int rd, int rn, int rm);

void a64_and_w_maskbits(a64_buf_t *b, int rd, int rn, int width); /* rd = rn & ((1<<width)-1) */
void a64_bic_w_reg(a64_buf_t *b, int rd, int rn, int rm);
void a64_bic_x_reg(a64_buf_t *b, int rd, int rn, int rm);
void a64_eor_w_reg(a64_buf_t *b, int rd, int rn, int rm);
void a64_eor_x_reg(a64_buf_t *b, int rd, int rn, int rm);
void a64_orr_w_lsl(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift);
void a64_orr_x_lsl(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift);

void a64_lslv_w(a64_buf_t *b, int rd, int rn, int rm);
void a64_lslv_x(a64_buf_t *b, int rd, int rn, int rm);
void a64_lsrv_w(a64_buf_t *b, int rd, int rn, int rm);
void a64_lsrv_x(a64_buf_t *b, int rd, int rn, int rm);

void a64_ubfm_w(a64_buf_t *b, int rd, int rn, int immr, int imms);
void a64_ubfx_w(a64_buf_t *b, int rd, int rn, int lsb, int width);
void a64_lsr_w_imm(a64_buf_t *b, int rd, int rn, int shift);
void a64_lsl_w_imm(a64_buf_t *b, int rd, int rn, int shift);
void a64_lsr_x_imm(a64_buf_t *b, int rd, int rn, int shift);
void a64_lsl_x_imm(a64_buf_t *b, int rd, int rn, int shift);
void a64_bfi_w(a64_buf_t *b, int rd, int rn, int lsb, int width);
void a64_bfi_x(a64_buf_t *b, int rd, int rn, int lsb, int width);
void a64_madd_w(a64_buf_t *b, int rd, int rn, int rm, int ra);

void a64_cmp_w_imm(a64_buf_t *b, int rn, uint16_t imm12, bool shift12);
void a64_cmp_x_imm(a64_buf_t *b, int rn, uint16_t imm12, bool shift12);
void a64_cmp_w_reg(a64_buf_t *b, int rn, int rm);
void a64_cmp_x_reg(a64_buf_t *b, int rn, int rm);
void a64_csel_w(a64_buf_t *b, int rd, int rn, int rm, int cond);
void a64_csel_x(a64_buf_t *b, int rd, int rn, int rm, int cond);
void a64_csinc_w(a64_buf_t *b, int rd, int rn, int rm, int cond);
void a64_csinc_x(a64_buf_t *b, int rd, int rn, int rm, int cond);

/* --- Scalar Loads & Stores --- */
void a64_ldrb_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_ldrb_w_reg(a64_buf_t *b, int rt, int rn, int rm);
void a64_ldrb_w_post(a64_buf_t *b, int rt, int rn, int simm9);
void a64_strb_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_strb_w_reg(a64_buf_t *b, int rt, int rn, int rm);
void a64_strb_w_post(a64_buf_t *b, int rt, int rn, int simm9);

void a64_ldrh_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_ldrh_w_reg_lsl1(a64_buf_t *b, int rt, int rn, int rm);
void a64_ldr_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_ldr_w_post(a64_buf_t *b, int rt, int rn, int simm9);
void a64_ldr_w_reg(a64_buf_t *b, int rt, int rn, int rm);
void a64_ldr_w_reg_lsl2(a64_buf_t *b, int rt, int rn, int rm);
void a64_str_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_str_w_post(a64_buf_t *b, int rt, int rn, int simm9);
void a64_ldr_x_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_str_x_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off);
void a64_str_x_post(a64_buf_t *b, int rt, int rn, int simm9);

void a64_stp_x_pre(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off);
void a64_ldp_x_post(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off);
void a64_stp_x_off(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off);
void a64_ldp_x_off(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off);

/* --- NEON / SIMD 64-bit & 128-bit --- */
void a64_ldr_q_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off);
void a64_str_q_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off);
void a64_ldr_q_post(a64_buf_t *b, int vt, int rn, int simm9);
void a64_str_q_post(a64_buf_t *b, int vt, int rn, int simm9);
void a64_ldr_q_reg_lsl4(a64_buf_t *b, int vt, int rn, int rm);
void a64_ldr_d_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off);
void a64_str_d_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off);
void a64_ldr_d_post(a64_buf_t *b, int vt, int rn, int simm9);
void a64_str_d_post(a64_buf_t *b, int vt, int rn, int simm9);
void a64_ldp_q_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_stp_q_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_ldp_q_post(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_stp_q_post(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_stp_d_pre(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_stp_d_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_ldp_d_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);
void a64_ldp_d_post(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off);

void a64_fmov_d_x(a64_buf_t *b, int vd, int xn);
void a64_fmov_x_d(a64_buf_t *b, int xd, int vn);
void a64_tbl1_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_add_8b(a64_buf_t *b, int vd, int vn, int vm);
void a64_add_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_add_4s(a64_buf_t *b, int vd, int vn, int vm);
void a64_sub_4s(a64_buf_t *b, int vd, int vn, int vm);
void a64_and_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_orr_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_eor_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_bsl_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_cmeq_4s(a64_buf_t *b, int vd, int vn, int vm);
void a64_dup_4s(a64_buf_t *b, int vd, int wn);
void a64_movi_16b_zero(a64_buf_t *b, int vd);
void a64_trn1_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn2_16b(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn1_8h(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn2_8h(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn1_4s(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn2_4s(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn1_2d(a64_buf_t *b, int vd, int vn, int vm);
void a64_trn2_2d(a64_buf_t *b, int vd, int vn, int vm);

/* --- Branches & Patching --- */
void   a64_nop(a64_buf_t *b);
void   a64_ret(a64_buf_t *b);
size_t a64_b_placeholder(a64_buf_t *b);
size_t a64_b_cond_placeholder(a64_buf_t *b, int cond);
size_t a64_cbz_x_placeholder(a64_buf_t *b, int rt);
size_t a64_cbnz_x_placeholder(a64_buf_t *b, int rt);
size_t a64_cbz_w_placeholder(a64_buf_t *b, int rt);
size_t a64_cbnz_w_placeholder(a64_buf_t *b, int rt);
void   a64_patch_b(a64_buf_t *b, size_t insn_idx, size_t target_idx);
void   a64_patch_b_cond(a64_buf_t *b, size_t insn_idx, size_t target_idx);
void   a64_patch_cbz(a64_buf_t *b, size_t insn_idx, size_t target_idx);

/* ============================================================================
 * Copy-and-Patch Stencil Stitcher
 * ============================================================================ */

typedef enum {
    A64_PATCH_MOV64_4INSN = 0, /* 4 consecutive MOVZ/MOVK x instructions */
    A64_PATCH_MOV16_IMM,       /* Single MOVZ/MOVK imm16 slot */
    A64_PATCH_B_REL26,         /* Unconditional B relative target */
    A64_PATCH_BCOND_REL19      /* Conditional B.cond / CBZ / CBNZ relative target */
} a64_patch_kind_t;

typedef struct {
    uint16_t         insn_offset;
    a64_patch_kind_t kind;
    uint16_t         hole_id;
} a64_patch_site_t;

typedef struct {
    const char             *name;
    const uint32_t         *insns;
    size_t                  num_insns;
    const a64_patch_site_t *patches;
    size_t                  num_patches;
} a64_stencil_t;

size_t a64_copy_stencil(a64_buf_t *b, const a64_stencil_t *stencil);
void   a64_patch_stencil_u64(a64_buf_t *b, size_t base_idx, const a64_stencil_t *stencil,
                             uint16_t hole_id, uint64_t value);
void   a64_patch_stencil_branch(a64_buf_t *b, size_t base_idx, const a64_stencil_t *stencil,
                                uint16_t hole_id, size_t target_idx);

#ifdef __cplusplus
}
#endif

#endif /* PACA_ARM64_EMIT_H */
