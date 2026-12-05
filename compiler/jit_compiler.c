#include "jit_compiler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Static Constant Tables for NEON Kernels (64-byte aligned, L1D-resident)
 * ============================================================================ */

/* Small-offset (dist = 1..15) repeat shuffle patterns for ARM64 NEON TBL */
static PACA_JIT_ALIGN(64) const uint8_t k_repeat_tbl[16][16] = {
    {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0}, /* d=0 (unused) */
    {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0}, /* d=1  step=16 */
    {0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1}, /* d=2  step=16 */
    {0,1,2,0, 1,2,0,1, 2,0,1,2, 0,1,2,0}, /* d=3  step=15 */
    {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3}, /* d=4  step=16 */
    {0,1,2,3, 4,0,1,2, 3,4,0,1, 2,3,4,0}, /* d=5  step=15 */
    {0,1,2,3, 4,5,0,1, 2,3,4,5, 0,1,2,3}, /* d=6  step=12 */
    {0,1,2,3, 4,5,6,0, 1,2,3,4, 5,6,0,1}, /* d=7  step=14 */
    {0,1,2,3, 4,5,6,7, 0,1,2,3, 4,5,6,7}, /* d=8  step=16 */
    {0,1,2,3, 4,5,6,7, 8,0,1,2, 3,4,5,6}, /* d=9  step=9  */
    {0,1,2,3, 4,5,6,7, 8,9,0,1, 2,3,4,5}, /* d=10 step=10 */
    {0,1,2,3, 4,5,6,7, 8,9,10,0,1,2,3,4}, /* d=11 step=11 */
    {0,1,2,3, 4,5,6,7, 8,9,10,11,0,1,2,3},/* d=12 step=12 */
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,0,1,2},/* d=13 step=13 */
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,13,0,1},/* d=14 step=14 */
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,13,14,0}/* d=15 step=15 */
};

static PACA_JIT_ALIGN(16) const uint8_t k_repeat_step[16] = {
    16, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15
};

/* NEON constants for ARM64 BL inverse */
static PACA_JIT_ALIGN(16) const uint32_t k_bl_lane_idx[4] = {0, 1, 2, 3};

/* ============================================================================
 * Kernel 1A: Specialized 8-Way Order-0 rANS (Pointer Mode & CSINC u16 Mode)
 * ============================================================================ */

static void emit_rans0_quad(a64_buf_t *b, const int s_regs[4], const int p_regs[4],
                            int reg_lut, int reg_out, int out_base, int prob_bits) {
    for (int pair = 0; pair < 2; pair++) {
        int i0 = pair * 2;
        int i1 = pair * 2 + 1;
        int s0 = s_regs[i0], s1 = s_regs[i1];
        int p0 = p_regs[i0], p1 = p_regs[i1];

        /* Dual-issue LUT + speculative u16 loads to hide M4 4-cycle L1D latency */
        a64_ubfx_w(b, 13, s0, 0, prob_bits);
        a64_ubfx_w(b, 14, s1, 0, prob_bits);
        a64_ldr_w_reg_lsl2(b, 13, reg_lut, 13);
        a64_ldr_w_reg_lsl2(b, 14, reg_lut, 14);
        a64_ldrh_w_imm(b, 15, p0, 0);
        a64_ldrh_w_imm(b, 16, p1, 0);

        a64_strb_w_imm(b, 13, reg_out, (uint16_t)(out_base + i0));
        a64_strb_w_imm(b, 14, reg_out, (uint16_t)(out_base + i1));

        /* Lane i0 branchless CMP + dual CSEL refill */
        a64_ubfx_w(b, 17, 13, 8, 12);
        a64_lsr_w_imm(b, 13, 13, 20);
        a64_lsr_w_imm(b, s0, s0, prob_bits);
        a64_madd_w(b, s0, 13, s0, 17);
        a64_orr_w_lsl(b, 15, 15, s0, 16);
        a64_add_x_imm(b, 17, p0, 2);
        a64_cmp_w_imm(b, s0, 16, true);
        a64_csel_w(b, s0, 15, s0, A64_COND_LO);
        a64_csel_x(b, p0, 17, p0, A64_COND_LO);

        /* Lane i1 branchless CMP + dual CSEL refill */
        a64_ubfx_w(b, 17, 14, 8, 12);
        a64_lsr_w_imm(b, 14, 14, 20);
        a64_lsr_w_imm(b, s1, s1, prob_bits);
        a64_madd_w(b, s1, 14, s1, 17);
        a64_orr_w_lsl(b, 16, 16, s1, 16);
        a64_add_x_imm(b, 17, p1, 2);
        a64_cmp_w_imm(b, s1, 16, true);
        a64_csel_w(b, s1, 16, s1, A64_COND_LO);
        a64_csel_x(b, p1, 17, p1, A64_COND_LO);
    }
}

paca_rans8_o0_fn_t paca_jit_compile_rans8_o0(paca_jit_arena_t *arena,
                                             const uint32_t *lut,
                                             int prob_bits,
                                             size_t *out_code_bytes) {
    if (!arena || !lut || prob_bits < 8 || prob_bits > 12) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 256) != 0) return NULL;
    paca_arena_begin_write(arena);

    a64_stp_x_pre(&b, 19, 20, A64_SP, -80);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);
    a64_stp_x_off(&b, 27, 28, A64_SP, 64);

    size_t early_exit = a64_cbz_x_placeholder(&b, 3);
    a64_mov_imm64(&b, 4, (uint64_t)(uintptr_t)lut);

    const int s_regs[8] = {5, 6, 7, 8, 19, 20, 21, 22};
    const int p_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_ldr_x_imm(&b, p_regs[i], 1, (uint16_t)(i * 8));

    size_t loop_top = a64_pos(&b);
    emit_rans0_quad(&b, &s_regs[0], &p_regs[0], 4, 2, 0, prob_bits);
    emit_rans0_quad(&b, &s_regs[4], &p_regs[4], 4, 2, 4, prob_bits);
    a64_add_x_imm(&b, 2, 2, 8);
    a64_subs_x_imm(&b, 3, 3, 1);
    size_t back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, back, loop_top);

    for (int i = 0; i < 8; i++) a64_str_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_str_x_imm(&b, p_regs[i], 1, (uint16_t)(i * 8));

    size_t exit_lbl = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, exit_lbl);

    a64_ldp_x_off(&b, 27, 28, A64_SP, 64);
    a64_ldp_x_off(&b, 25, 26, A64_SP, 48);
    a64_ldp_x_off(&b, 23, 24, A64_SP, 32);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 80);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_rans8_o0_fn_t)fn;
}

/* Kernel 1A-CSINC: 12 insns/lane using uint16_t scaled index + CSINC!
 * Signature: (x0=states, x1=word_offs, x2=bitbuf, x3=out, x4=num_groups) */
paca_rans8_o0_u16_fn_t paca_jit_compile_rans8_o0_u16(paca_jit_arena_t *arena,
                                                     const uint32_t *lut,
                                                     int prob_bits,
                                                     size_t *out_code_bytes) {
    if (!arena || !lut || prob_bits < 8 || prob_bits > 12) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 256) != 0) return NULL;
    paca_arena_begin_write(arena);

    a64_stp_x_pre(&b, 19, 20, A64_SP, -80);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);
    a64_stp_x_off(&b, 27, 28, A64_SP, 64);

    size_t early_exit = a64_cbz_x_placeholder(&b, 4);
    a64_mov_imm64(&b, 27, (uint64_t)(uintptr_t)lut); /* x27 = lut */

    const int s_regs[8] = {5, 6, 7, 8, 19, 20, 21, 22};
    const int o_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, o_regs[i], 1, (uint16_t)(i * 4));

    size_t loop_top = a64_pos(&b);
    for (int pair = 0; pair < 4; pair++) {
        int i0 = pair * 2;
        int i1 = pair * 2 + 1;
        int s0 = s_regs[i0], s1 = s_regs[i1];
        int o0 = o_regs[i0], o1 = o_regs[i1];

        a64_ubfx_w(&b, 13, s0, 0, prob_bits);
        a64_ubfx_w(&b, 14, s1, 0, prob_bits);
        a64_ldr_w_reg_lsl2(&b, 13, 27, 13);
        a64_ldr_w_reg_lsl2(&b, 14, 27, 14);
        a64_ldrh_w_reg_lsl1(&b, 15, 2, o0);
        a64_ldrh_w_reg_lsl1(&b, 16, 2, o1);

        a64_strb_w_imm(&b, 13, 3, (uint16_t)i0);
        a64_strb_w_imm(&b, 14, 3, (uint16_t)i1);

        /* Lane i0: NO `add x17, p, #2` — uses CSINC directly! (12 insns/lane!) */
        a64_ubfx_w(&b, 17, 13, 8, 12);
        a64_lsr_w_imm(&b, 13, 13, 20);
        a64_lsr_w_imm(&b, s0, s0, prob_bits);
        a64_madd_w(&b, s0, 13, s0, 17);
        a64_orr_w_lsl(&b, 15, 15, s0, 16);
        a64_cmp_w_imm(&b, s0, 16, true);
        a64_csel_w(&b, s0, 15, s0, A64_COND_LO);
        a64_csinc_w(&b, o0, o0, o0, A64_COND_HS);

        /* Lane i1 */
        a64_ubfx_w(&b, 17, 14, 8, 12);
        a64_lsr_w_imm(&b, 14, 14, 20);
        a64_lsr_w_imm(&b, s1, s1, prob_bits);
        a64_madd_w(&b, s1, 14, s1, 17);
        a64_orr_w_lsl(&b, 16, 16, s1, 16);
        a64_cmp_w_imm(&b, s1, 16, true);
        a64_csel_w(&b, s1, 16, s1, A64_COND_LO);
        a64_csinc_w(&b, o1, o1, o1, A64_COND_HS);
    }
    a64_add_x_imm(&b, 3, 3, 8);
    a64_subs_x_imm(&b, 4, 4, 1);
    size_t back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, back, loop_top);

    for (int i = 0; i < 8; i++) a64_str_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_str_w_imm(&b, o_regs[i], 1, (uint16_t)(i * 4));

    size_t exit_lbl = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, exit_lbl);

    a64_ldp_x_off(&b, 27, 28, A64_SP, 64);
    a64_ldp_x_off(&b, 25, 26, A64_SP, 48);
    a64_ldp_x_off(&b, 23, 24, A64_SP, 32);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 80);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_rans8_o0_u16_fn_t)fn;
}

/* ============================================================================
 * Kernel 1B & 2B: 8-Way Branchless Static tANS (Order-0 & 16-Cluster Order-1)
 *
 * Breakthrough: `next_base_with_cl = (cmap[sym] << table_log) | base` is packed
 * directly into bits [18..31] of each 32-bit LUT entry.
 * Result: 16-Cluster Order-1 tANS executes in the EXACT SAME 11 instructions/byte
 * as Order-0 tANS — ZERO cmap load, ZERO multiply, ZERO branches, ZERO CSEL!
 *
 * Signature: (x0=states, x1=bit_pos, x2=bitbuf, x3=out, x4=num_groups)
 * ============================================================================ */

paca_tans8_fn_t paca_jit_compile_tans8(paca_jit_arena_t *arena,
                                       const uint32_t *lut,
                                       int table_log,
                                       bool striped_output,
                                       size_t *out_code_bytes) {
    if (!arena || !lut || (table_log != 9 && table_log != 10)) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 256) != 0) return NULL;
    paca_arena_begin_write(arena);

    /* Save x19..x28 + x30 + (x0, x1) on stack = 112 bytes (16B aligned) */
    a64_stp_x_pre(&b, 19, 20, A64_SP, -112);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);
    a64_stp_x_off(&b, 27, 28, A64_SP, 64);
    a64_stp_x_off(&b, 0,  1,  A64_SP, 80);
    a64_str_x_imm(&b, 30, A64_SP, 96); /* save LR (x30) */

    size_t early_exit = a64_cbz_x_placeholder(&b, 4);

    const int s_regs[8]  = {5, 6, 7, 8, 19, 20, 21, 22};
    const int bp_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_ldr_x_imm(&b, bp_regs[i], 1, (uint16_t)(i * 8));

    a64_mov_imm64(&b, 27, (uint64_t)(uintptr_t)lut); /* x27 = LUT base */
    a64_movn_x(&b, 28, 0, 0);                        /* x28 = -1ULL (all ones for BIC mask) */

    /* If striped_output:
     *   x3 = out_0 (advances +1)
     *   x0 = out_4 = out_0 + 4*stride (advances +1)
     *   x1 = stride (num_groups)
     *   x30 = 2*stride
     *   (lane 3 uses out_0 + 3*stride? Use x17 = x1 + x30 inside? Wait: we only need 3*stride in a temp OR
     *    even better: x0 = out_4, x1 = stride, x30 = 2*stride, and lane 3/7 do `add x17, x1, x30`? No,
     *    precompute x30 = out_0 + 2*stride and advance? Even better:
     *    Keep x1 = stride, x30 = 3*stride, and for 2*stride use `add x17, x_out, x1, lsl #1`! Or:
     *    Wait: x0 = out_4, x1 = stride, x30 = 2*stride: lane 3/7 = add x17, x30, x1 -> strb [x_out, x17].
     *    Only 2 extra insns per 8 bytes = 0.25 insns/byte!) */
    if (striped_output) {
        a64_mov_x(&b, 1, 4);                 /* x1 = stride = num_groups */
        a64_add_x_reg(&b, 30, 1, 1, 0);      /* x30 = 2 * stride */
        a64_add_x_reg(&b, 0, 3, 1, 2);       /* x0 = out + 4 * stride */
    }

    size_t loop_top = a64_pos(&b);

    /* Unroll 4 pairs of lanes, dual-issuing table + bitbuf loads! */
    for (int pair = 0; pair < 4; pair++) {
        int i0 = pair * 2;
        int i1 = pair * 2 + 1;
        int s0 = s_regs[i0], s1 = s_regs[i1];
        int b0 = bp_regs[i0], b1 = bp_regs[i1];

        /* Issue both LUT loads and both bitbuf byte-offset calculations + loads */
        a64_ldr_w_reg_lsl2(&b, 13, 27, s0);  /* w13 = entry0 */
        a64_ldr_w_reg_lsl2(&b, 14, 27, s1);  /* w14 = entry1 */
        a64_lsr_x_imm(&b, 15, b0, 3);        /* x15 = bp0 >> 3 */
        a64_lsr_x_imm(&b, 16, b1, 3);        /* x16 = bp1 >> 3 */
        a64_ldr_w_reg(&b, 15, 2, 15);        /* w15 = *(u32*)(bitbuf + (bp0 >> 3)) */
        a64_ldr_w_reg(&b, 16, 2, 16);        /* w16 = *(u32*)(bitbuf + (bp1 >> 3)) */

        /* Store decoded symbols */
        if (!striped_output) {
            a64_strb_w_imm(&b, 13, 3, (uint16_t)i0);
            a64_strb_w_imm(&b, 14, 3, (uint16_t)i1);
        } else {
            int base0 = (i0 < 4) ? 3 : 0;
            int rem0  = i0 & 3;
            if (rem0 == 0) {
                a64_strb_w_imm(&b, 13, base0, 0);
                a64_strb_w_reg(&b, 14, base0, 1); /* rem1 == 1 */
            } else { /* rem0 == 2, rem1 == 3 */
                a64_strb_w_reg(&b, 13, base0, 30);
                a64_add_x_reg(&b, 17, 30, 1, 0);  /* 3 * stride */
                a64_strb_w_reg(&b, 14, base0, 17);
            }
        }

        /* Lane i0: extract bits & update (s0, b0) — ZERO branches, ZERO multiplies! */
        a64_and_w_maskbits(&b, 17, b0, 3);   /* w17 = bp0 & 7 */
        a64_lsrv_w(&b, 15, 15, 17);          /* w15 = raw0 >> (bp0 & 7) */
        a64_ubfx_w(&b, 17, 13, 8, 4);        /* w17 = nbits0 */
        a64_add_x_reg(&b, b0, b0, 17, 0);    /* bp0 += nbits0 */
        a64_lslv_x(&b, 17, 28, 17);          /* x17 = (-1ULL) << nbits0 */
        a64_bic_w_reg(&b, 15, 15, 17);       /* w15 = raw0 & ((1 << nbits0) - 1) */
        a64_add_w_lsr(&b, s0, 15, 13, 18);   /* s0 = bits0 + (entry0 >> 18) */

        /* Lane i1 */
        a64_and_w_maskbits(&b, 17, b1, 3);
        a64_lsrv_w(&b, 16, 16, 17);
        a64_ubfx_w(&b, 17, 14, 8, 4);
        a64_add_x_reg(&b, b1, b1, 17, 0);
        a64_lslv_x(&b, 17, 28, 17);
        a64_bic_w_reg(&b, 16, 16, 17);
        a64_add_w_lsr(&b, s1, 16, 14, 18);
    }

    if (!striped_output) {
        a64_add_x_imm(&b, 3, 3, 8);
    } else {
        a64_add_x_imm(&b, 3, 3, 1);
        a64_add_x_imm(&b, 0, 0, 1);
    }
    a64_subs_x_imm(&b, 4, 4, 1);
    size_t back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, back, loop_top);

    /* Reload states/bit_pos base pointers and store updated values */
    a64_ldp_x_off(&b, 0, 1, A64_SP, 80);
    for (int i = 0; i < 8; i++) a64_str_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_str_x_imm(&b, bp_regs[i], 1, (uint16_t)(i * 8));

    size_t exit_lbl = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, exit_lbl);

    a64_ldr_x_imm(&b, 30, A64_SP, 96);
    a64_ldp_x_off(&b, 27, 28, A64_SP, 64);
    a64_ldp_x_off(&b, 25, 26, A64_SP, 48);
    a64_ldp_x_off(&b, 23, 24, A64_SP, 32);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 112);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_tans8_fn_t)fn;
}

/* ============================================================================
 * Kernel 2A: Specialized 8-Way 16-Cluster Order-1 rANS (9-bit & 10-bit)
 *
 * Benchmarks two microarchitectural designs:
 *   1. embedded_cluster=false: explicit `LDRB cl, [cmap, prev]` per lane
 *   2. embedded_cluster=true:  `next_cl` pre-packed in LUT entry top 4 bits (ZERO cmap load!)
 *
 * Uses 4 independent packed context registers (w0, w1, w27, w28) for pairs
 * (0,4), (1,5), (2,6), (3,7) so lanes 0..3 and 4..7 have ZERO cross-lane hazards!
 *
 * Signature: (x0=states, x1=ptrs, x2=ctx, x3=out, x4=num_groups)
 * ============================================================================ */

paca_rans8_o1_fn_t paca_jit_compile_rans8_o1(paca_jit_arena_t *arena,
                                             const uint32_t *lut,
                                             const uint8_t *cmap,
                                             int prob_bits,
                                             bool embedded_cluster,
                                             bool striped_output,
                                             size_t *out_code_bytes) {
    if (!arena || !lut || (prob_bits != 9 && prob_bits != 10)) return NULL;
    if (!embedded_cluster && !cmap) return NULL;

    a64_buf_t b;
    if (a64_buf_init(&b, arena, 384) != 0) return NULL;
    paca_arena_begin_write(arena);

    /* Stack frame: 128 bytes (16B aligned)
     * [0..79]:  x19..x28
     * [80..95]: x0 (states), x1 (ptrs)
     * [96..111]: x2 (ctx), x30 (LR)
     * [112..127]: x_stride (num_groups copy for striped stores), spare */
    a64_stp_x_pre(&b, 19, 20, A64_SP, -128);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);
    a64_stp_x_off(&b, 27, 28, A64_SP, 64);
    a64_stp_x_off(&b, 0,  1,  A64_SP, 80);
    a64_stp_x_off(&b, 2,  30, A64_SP, 96);

    size_t early_exit = a64_cbz_x_placeholder(&b, 4);

    if (striped_output) {
        a64_str_x_imm(&b, 4, A64_SP, 112);       /* [sp, #112] = 1 * stride */
        a64_lsl_x_imm(&b, 13, 4, 3);             /* 8 * stride */
        a64_sub_x_reg(&b, 13, 13, 4, 0);         /* 7 * stride */
        a64_str_x_imm(&b, 13, A64_SP, 120);      /* [sp, #120] = 7 * stride */
    }

    const int s_regs[8] = {5, 6, 7, 8, 19, 20, 21, 22};
    const int p_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};
    const int c_regs[4] = {0, 1, 27, 28}; /* pair (0,4), (1,5), (2,6), (3,7) */

    /* Load states & ptrs */
    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_ldr_x_imm(&b, p_regs[i], 1, (uint16_t)(i * 8));

    /* Load initial ctx[0..7] into packed c_regs[0..3]: low byte=lane k, byte2 (bit 16)=lane k+4 */
    for (int k = 0; k < 4; k++) {
        a64_ldrb_w_imm(&b, c_regs[k], 2, (uint16_t)k);
        a64_ldrb_w_imm(&b, 13, 2, (uint16_t)(k + 4));
        a64_orr_w_lsl(&b, c_regs[k], c_regs[k], 13, 16);
    }

    /* Materialize LUT in x2 (we already saved original x2=ctx on stack!),
     * cmap in x30 if !embedded_cluster, OR stride in x30 if embedded_cluster && striped_output! */
    a64_mov_imm64(&b, 2, (uint64_t)(uintptr_t)lut);
    if (!embedded_cluster) {
        a64_mov_imm64(&b, 30, (uint64_t)(uintptr_t)cmap);
    } else if (striped_output) {
        a64_mov_x(&b, 30, 4); /* x30 = stride (ZERO stack reloads in hot loop!) */
    }

    const int bias_width = embedded_cluster ? prob_bits : 12;
    const int freq_lsb   = embedded_cluster ? (8 + prob_bits) : 20;
    const int freq_width = embedded_cluster ? 10 : 12;
    const int cl_shift   = (prob_bits == 9) ? 27 : 28;

    size_t loop_top = a64_pos(&b);

    /* Process 2 halves (lanes 0..3 then lanes 4..7), in pairs for dual-issue L1D loads */
    for (int half = 0; half < 2; half++) {
        int ctx_lsb = half * 16;
        for (int p = 0; p < 2; p++) {
            int k0 = p * 2;
            int k1 = p * 2 + 1;
            int i0 = half * 4 + k0;
            int i1 = half * 4 + k1;
            int s0 = s_regs[i0], s1 = s_regs[i1];
            int p0 = p_regs[i0], p1 = p_regs[i1];
            int c0 = c_regs[k0], c1 = c_regs[k1];

            /* Extract cluster (or prev -> cmap[prev]) and combine with slot = s & mask */
            a64_ubfx_w(&b, 13, s0, 0, prob_bits);
            a64_ubfx_w(&b, 14, s1, 0, prob_bits);

            if (embedded_cluster) {
                if (half == 0) {
                    /* Fast 1-insn BFI directly from low 4 bits of c0/c1! */
                    a64_bfi_w(&b, 13, c0, prob_bits, 4);
                    a64_bfi_w(&b, 14, c1, prob_bits, 4);
                } else {
                    a64_ubfx_w(&b, 15, c0, ctx_lsb, 4);
                    a64_ubfx_w(&b, 16, c1, ctx_lsb, 4);
                    a64_orr_w_lsl(&b, 13, 13, 15, prob_bits);
                    a64_orr_w_lsl(&b, 14, 14, 16, prob_bits);
                }
            } else {
                a64_ubfx_w(&b, 15, c0, ctx_lsb, 8);
                a64_ubfx_w(&b, 16, c1, ctx_lsb, 8);
                a64_ldrb_w_reg(&b, 15, 30, 15); /* extra 4-cycle L1 load! */
                a64_ldrb_w_reg(&b, 16, 30, 16);
                a64_orr_w_lsl(&b, 13, 13, 15, prob_bits);
                a64_orr_w_lsl(&b, 14, 14, 16, prob_bits);
            }

            /* LUT loads + speculative u16 refill loads */
            a64_ldr_w_reg_lsl2(&b, 13, 2, 13);
            a64_ldr_w_reg_lsl2(&b, 14, 2, 14);
            a64_ldrh_w_imm(&b, 15, p0, 0);
            a64_ldrh_w_imm(&b, 16, p1, 0);

            /* Store decoded symbols */
            if (!striped_output) {
                a64_strb_w_imm(&b, 13, 3, (uint16_t)i0);
                a64_strb_w_imm(&b, 14, 3, (uint16_t)i1);
            } else if (embedded_cluster) {
                /* x30 holds stride directly — ZERO stack loads! */
                if (i0 == 0) {
                    a64_strb_w_imm(&b, 13, 3, 0);
                    a64_strb_w_reg(&b, 14, 3, 30);
                } else if (i0 == 2) {
                    a64_lsl_x_imm(&b, 17, 30, 1);         /* 2*S */
                    a64_strb_w_reg(&b, 13, 3, 17);
                    a64_add_x_reg(&b, 17, 30, 30, 1);     /* 3*S */
                    a64_strb_w_reg(&b, 14, 3, 17);
                } else if (i0 == 4) {
                    a64_lsl_x_imm(&b, 17, 30, 2);         /* 4*S */
                    a64_strb_w_reg(&b, 13, 3, 17);
                    a64_add_x_reg(&b, 17, 30, 30, 2);     /* 5*S */
                    a64_strb_w_reg(&b, 14, 3, 17);
                } else { /* i0 == 6, i1 == 7 */
                    a64_add_x_reg(&b, 17, 30, 30, 1);     /* 3*S */
                    a64_lsl_x_imm(&b, 17, 17, 1);         /* 6*S */
                    a64_strb_w_reg(&b, 13, 3, 17);
                    a64_add_x_reg(&b, 17, 17, 30, 0);     /* 7*S */
                    a64_strb_w_reg(&b, 14, 3, 17);
                }
            } else {
                /* Load stride from [sp, #112] (L1 hot) and compute out + i * stride */
                a64_ldr_x_imm(&b, 17, A64_SP, 112);
                if (i0 == 0) {
                    a64_strb_w_imm(&b, 13, 3, 0);
                    a64_strb_w_reg(&b, 14, 3, 17);
                } else if (i0 == 2) {
                    a64_lsl_x_imm(&b, 17, 17, 1);
                    a64_strb_w_reg(&b, 13, 3, 17);
                    a64_ldr_x_imm(&b, 17, A64_SP, 112);
                    a64_add_x_reg(&b, 17, 17, 17, 1);
                    a64_strb_w_reg(&b, 14, 3, 17);
                } else if (i0 == 4) {
                    a64_lsl_x_imm(&b, 17, 17, 2);
                    a64_strb_w_reg(&b, 13, 3, 17);
                    a64_ldr_x_imm(&b, 17, A64_SP, 112);
                    a64_add_x_reg(&b, 17, 17, 17, 2);
                    a64_strb_w_reg(&b, 14, 3, 17);
                } else {
                    a64_add_x_reg(&b, 17, 17, 17, 1);
                    a64_lsl_x_imm(&b, 17, 17, 1);
                    a64_strb_w_reg(&b, 13, 3, 17);
                    a64_ldr_x_imm(&b, 17, A64_SP, 120);
                    a64_strb_w_reg(&b, 14, 3, 17);
                }
            }

            /* Update context registers (NO cross-lane dependency: c0 != c1!) */
            if (embedded_cluster) {
                a64_lsr_w_imm(&b, 17, 13, cl_shift);
                a64_bfi_w(&b, c0, 17, ctx_lsb, 4);
                a64_lsr_w_imm(&b, 17, 14, cl_shift);
                a64_bfi_w(&b, c1, 17, ctx_lsb, 4);
            } else {
                a64_bfi_w(&b, c0, 13, ctx_lsb, 8);
                a64_bfi_w(&b, c1, 14, ctx_lsb, 8);
            }

            /* Update lane i0 rANS state + branchless refill */
            a64_ubfx_w(&b, 17, 13, 8, bias_width);
            a64_ubfx_w(&b, 13, 13, freq_lsb, freq_width);
            a64_lsr_w_imm(&b, s0, s0, prob_bits);
            a64_madd_w(&b, s0, 13, s0, 17);
            a64_orr_w_lsl(&b, 15, 15, s0, 16);
            a64_add_x_imm(&b, 17, p0, 2);
            a64_cmp_w_imm(&b, s0, 16, true);
            a64_csel_w(&b, s0, 15, s0, A64_COND_LO);
            a64_csel_x(&b, p0, 17, p0, A64_COND_LO);

            /* Update lane i1 rANS state + branchless refill */
            a64_ubfx_w(&b, 17, 14, 8, bias_width);
            a64_ubfx_w(&b, 14, 14, freq_lsb, freq_width);
            a64_lsr_w_imm(&b, s1, s1, prob_bits);
            a64_madd_w(&b, s1, 14, s1, 17);
            a64_orr_w_lsl(&b, 16, 16, s1, 16);
            a64_add_x_imm(&b, 17, p1, 2);
            a64_cmp_w_imm(&b, s1, 16, true);
            a64_csel_w(&b, s1, 16, s1, A64_COND_LO);
            a64_csel_x(&b, p1, 17, p1, A64_COND_LO);
        }
    }

    a64_add_x_imm(&b, 3, 3, striped_output ? 1 : 8);
    a64_subs_x_imm(&b, 4, 4, 1);
    size_t back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, back, loop_top);

    /* Store updated ctx[0..7] first (while c_regs still hold them, load orig x2 into x13) */
    a64_ldr_x_imm(&b, 13, A64_SP, 96); /* x13 = orig ctx ptr */
    for (int k = 0; k < 4; k++) {
        a64_strb_w_imm(&b, c_regs[k], 13, (uint16_t)k);
        a64_lsr_w_imm(&b, 14, c_regs[k], 16);
        a64_strb_w_imm(&b, 14, 13, (uint16_t)(k + 4));
    }

    /* Reload orig x0 (states) and x1 (ptrs) and write back */
    a64_ldp_x_off(&b, 0, 1, A64_SP, 80);
    for (int i = 0; i < 8; i++) a64_str_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    for (int i = 0; i < 8; i++) a64_str_x_imm(&b, p_regs[i], 1, (uint16_t)(i * 8));

    size_t exit_lbl = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, exit_lbl);

    a64_ldr_x_imm(&b, 30, A64_SP, 104);
    a64_ldp_x_off(&b, 27, 28, A64_SP, 64);
    a64_ldp_x_off(&b, 25, 26, A64_SP, 48);
    a64_ldp_x_off(&b, 23, 24, A64_SP, 32);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 128);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_rans8_o1_fn_t)fn;
}

/* ============================================================================
 * Kernel 3: Copy-and-Patch Fused 8-Way rANS (PROB_BITS=12) + Post-Transform
 *
 * Pre-assembled real ARM64 stencils stitched via memcpy + hole patching (<0.4 us).
 * Packs all 8 decoded bytes into x28 and executes fused XOR (1 insn / 8B),
 * fused NEON Sub-Literal byte-add (4 insns / 8B), or fused Delta1 prefix sum
 * before a single 64-bit `STR X28, [x2], #8` store!
 * ============================================================================ */

#if PACA_USE_ARM64_JIT
#  if defined(__APPLE__)
#    define PACA_ASM_LBL(name) "_" #name ":\n"
#  else
#    define PACA_ASM_LBL(name) #name ":\n"
#  endif

__asm__(
    ".text\n"
    ".p2align 2\n"

    /* Args: x0=states, x1=ptrs, x2=out, x3=num_groups, x4=ref */
    PACA_ASM_LBL(paca_st_r8_pro_start)
    "stp x19, x20, [sp, #-96]!\n"
    "stp x21, x22, [sp, #16]\n"
    "stp x23, x24, [sp, #32]\n"
    "stp x25, x26, [sp, #48]\n"
    "stp x27, x28, [sp, #64]\n"
    "stp x0,  x1,  [sp, #80]\n"
    "1: cbz x3, 1b\n"                  /* insn 6: BCOND_REL19 hole 1 (early_exit) */
    "ldr w5,  [x0, #0]\n"
    "ldr w6,  [x0, #4]\n"
    "ldr w7,  [x0, #8]\n"
    "ldr w8,  [x0, #12]\n"
    "ldr w19, [x0, #16]\n"
    "ldr w20, [x0, #20]\n"
    "ldr w21, [x0, #24]\n"
    "ldr w22, [x0, #28]\n"
    "ldr x9,  [x1, #0]\n"
    "ldr x10, [x1, #8]\n"
    "ldr x11, [x1, #16]\n"
    "ldr x12, [x1, #24]\n"
    "ldr x23, [x1, #32]\n"
    "ldr x24, [x1, #40]\n"
    "ldr x25, [x1, #48]\n"
    "ldr x26, [x1, #56]\n"
    "movz x0, #0, lsl #0\n"            /* insn 23..26: MOV64 hole 2 (lut ptr) */
    "movk x0, #0, lsl #16\n"
    "movk x0, #0, lsl #32\n"
    "movk x0, #0, lsl #48\n"
    "movz x1, #0, lsl #0\n"            /* insn 27..30: MOV64 hole 3 (tf_key64 or delta seed) */
    "movk x1, #0, lsl #16\n"
    "movk x1, #0, lsl #32\n"
    "movk x1, #0, lsl #48\n"
    PACA_ASM_LBL(paca_st_r8_pro_end)

    /* 8-way branchless rANS decode (PROB_BITS=12, RANS_L=65536), packing 8 bytes into x28 */
    PACA_ASM_LBL(paca_st_r8_body_start)
    /* Pair 0,1 */
    "ubfx w13, w5, #0, #12\n"
    "ubfx w14, w6, #0, #12\n"
    "ldr  w13, [x0, x13, lsl #2]\n"
    "ldr  w14, [x0, x14, lsl #2]\n"
    "ldrh w15, [x9]\n"
    "ldrh w16, [x10]\n"
    "and  x28, x13, #0xff\n"
    "bfi  x28, x14, #8, #8\n"
    "ubfx w17, w13, #8, #12\n"
    "lsr  w13, w13, #20\n"
    "lsr  w5,  w5,  #12\n"
    "madd w5,  w13, w5, w17\n"
    "orr  w15, w15, w5, lsl #16\n"
    "add  x17, x9,  #2\n"
    "cmp  w5,  #16, lsl #12\n"
    "csel w5,  w15, w5, lo\n"
    "csel x9,  x17, x9, lo\n"
    "ubfx w17, w14, #8, #12\n"
    "lsr  w14, w14, #20\n"
    "lsr  w6,  w6,  #12\n"
    "madd w6,  w14, w6, w17\n"
    "orr  w16, w16, w6, lsl #16\n"
    "add  x17, x10, #2\n"
    "cmp  w6,  #16, lsl #12\n"
    "csel w6,  w16, w6, lo\n"
    "csel x10, x17, x10, lo\n"

    /* Pair 2,3 */
    "ubfx w13, w7, #0, #12\n"
    "ubfx w14, w8, #0, #12\n"
    "ldr  w13, [x0, x13, lsl #2]\n"
    "ldr  w14, [x0, x14, lsl #2]\n"
    "ldrh w15, [x11]\n"
    "ldrh w16, [x12]\n"
    "bfi  x28, x13, #16, #8\n"
    "bfi  x28, x14, #24, #8\n"
    "ubfx w17, w13, #8, #12\n"
    "lsr  w13, w13, #20\n"
    "lsr  w7,  w7,  #12\n"
    "madd w7,  w13, w7, w17\n"
    "orr  w15, w15, w7, lsl #16\n"
    "add  x17, x11, #2\n"
    "cmp  w7,  #16, lsl #12\n"
    "csel w7,  w15, w7, lo\n"
    "csel x11, x17, x11, lo\n"
    "ubfx w17, w14, #8, #12\n"
    "lsr  w14, w14, #20\n"
    "lsr  w8,  w8,  #12\n"
    "madd w8,  w14, w8, w17\n"
    "orr  w16, w16, w8, lsl #16\n"
    "add  x17, x12, #2\n"
    "cmp  w8,  #16, lsl #12\n"
    "csel w8,  w16, w8, lo\n"
    "csel x12, x17, x12, lo\n"

    /* Pair 4,5 */
    "ubfx w13, w19, #0, #12\n"
    "ubfx w14, w20, #0, #12\n"
    "ldr  w13, [x0, x13, lsl #2]\n"
    "ldr  w14, [x0, x14, lsl #2]\n"
    "ldrh w15, [x23]\n"
    "ldrh w16, [x24]\n"
    "bfi  x28, x13, #32, #8\n"
    "bfi  x28, x14, #40, #8\n"
    "ubfx w17, w13, #8, #12\n"
    "lsr  w13, w13, #20\n"
    "lsr  w19, w19, #12\n"
    "madd w19, w13, w19, w17\n"
    "orr  w15, w15, w19, lsl #16\n"
    "add  x17, x23, #2\n"
    "cmp  w19, #16, lsl #12\n"
    "csel w19, w15, w19, lo\n"
    "csel x23, x17, x23, lo\n"
    "ubfx w17, w14, #8, #12\n"
    "lsr  w14, w14, #20\n"
    "lsr  w20, w20, #12\n"
    "madd w20, w14, w20, w17\n"
    "orr  w16, w16, w20, lsl #16\n"
    "add  x17, x24, #2\n"
    "cmp  w20, #16, lsl #12\n"
    "csel w20, w16, w20, lo\n"
    "csel x24, x17, x24, lo\n"

    /* Pair 6,7 */
    "ubfx w13, w21, #0, #12\n"
    "ubfx w14, w22, #0, #12\n"
    "ldr  w13, [x0, x13, lsl #2]\n"
    "ldr  w14, [x0, x14, lsl #2]\n"
    "ldrh w15, [x25]\n"
    "ldrh w16, [x26]\n"
    "bfi  x28, x13, #48, #8\n"
    "bfi  x28, x14, #56, #8\n"
    "ubfx w17, w13, #8, #12\n"
    "lsr  w13, w13, #20\n"
    "lsr  w21, w21, #12\n"
    "madd w21, w13, w21, w17\n"
    "orr  w15, w15, w21, lsl #16\n"
    "add  x17, x25, #2\n"
    "cmp  w21, #16, lsl #12\n"
    "csel w21, w15, w21, lo\n"
    "csel x25, x17, x25, lo\n"
    "ubfx w17, w14, #8, #12\n"
    "lsr  w14, w14, #20\n"
    "lsr  w22, w22, #12\n"
    "madd w22, w14, w22, w17\n"
    "orr  w16, w16, w22, lsl #16\n"
    "add  x17, x26, #2\n"
    "cmp  w22, #16, lsl #12\n"
    "csel w22, w16, w22, lo\n"
    "csel x26, x17, x26, lo\n"
    PACA_ASM_LBL(paca_st_r8_body_end)

    /* Fused 8-byte XOR: 1 instruction! */
    PACA_ASM_LBL(paca_st_r8_xor_start)
    "eor x28, x28, x1\n"
    PACA_ASM_LBL(paca_st_r8_xor_end)

    /* Fused 8-byte NEON Sub-Literal mod-256 byte-add: out[i] = dec[i] + ref[i] */
    PACA_ASM_LBL(paca_st_r8_sublit_start)
    "fmov d0, x28\n"
    "ldr  d1, [x4], #8\n"
    "add  v0.8b, v0.8b, v1.8b\n"
    "fmov x28, d0\n"
    PACA_ASM_LBL(paca_st_r8_sublit_end)

    /* Fused 8-byte Delta1 prefix sum using carry w1 */
    PACA_ASM_LBL(paca_st_r8_delta_start)
    "and  w13, w28, #0xff\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #0,  #8\n"
    "ubfx x13, x28, #8,  #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #8,  #8\n"
    "ubfx x13, x28, #16, #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #16, #8\n"
    "ubfx x13, x28, #24, #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #24, #8\n"
    "ubfx x13, x28, #32, #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #32, #8\n"
    "ubfx x13, x28, #40, #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #40, #8\n"
    "ubfx x13, x28, #48, #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #48, #8\n"
    "ubfx x13, x28, #56, #8\n"
    "add  w1,  w1,  w13\n"
    "bfi  x28, x1,  #56, #8\n"
    PACA_ASM_LBL(paca_st_r8_delta_end)

    PACA_ASM_LBL(paca_st_r8_latch_start)
    "str  x28, [x2], #8\n"
    "subs x3,  x3, #1\n"
    "2: b.ne 2b\n"                     /* insn 2: BCOND_REL19 hole 1 (loop_top) */
    PACA_ASM_LBL(paca_st_r8_latch_end)

    PACA_ASM_LBL(paca_st_r8_epi_start)
    "ldp x0,  x1,  [sp, #80]\n"
    "str w5,  [x0, #0]\n"
    "str w6,  [x0, #4]\n"
    "str w7,  [x0, #8]\n"
    "str w8,  [x0, #12]\n"
    "str w19, [x0, #16]\n"
    "str w20, [x0, #20]\n"
    "str w21, [x0, #24]\n"
    "str w22, [x0, #28]\n"
    "str x9,  [x1, #0]\n"
    "str x10, [x1, #8]\n"
    "str x11, [x1, #16]\n"
    "str x12, [x1, #24]\n"
    "str x23, [x1, #32]\n"
    "str x24, [x1, #40]\n"
    "str x25, [x1, #48]\n"
    "str x26, [x1, #56]\n"
    "ldp x27, x28, [sp, #64]\n"
    "ldp x25, x26, [sp, #48]\n"
    "ldp x23, x24, [sp, #32]\n"
    "ldp x21, x22, [sp, #16]\n"
    "ldp x19, x20, [sp], #96\n"
    "ret\n"
    PACA_ASM_LBL(paca_st_r8_epi_end)

    PACA_ASM_LBL(paca_st_r8_exit_start)
    "ldp x27, x28, [sp, #64]\n"
    "ldp x25, x26, [sp, #48]\n"
    "ldp x23, x24, [sp, #32]\n"
    "ldp x21, x22, [sp, #16]\n"
    "ldp x19, x20, [sp], #96\n"
    "ret\n"
    PACA_ASM_LBL(paca_st_r8_exit_end)
);

#undef PACA_ASM_LBL

extern const uint32_t paca_st_r8_pro_start[],    paca_st_r8_pro_end[];
extern const uint32_t paca_st_r8_body_start[],   paca_st_r8_body_end[];
extern const uint32_t paca_st_r8_xor_start[],    paca_st_r8_xor_end[];
extern const uint32_t paca_st_r8_sublit_start[], paca_st_r8_sublit_end[];
extern const uint32_t paca_st_r8_delta_start[],  paca_st_r8_delta_end[];
extern const uint32_t paca_st_r8_latch_start[],  paca_st_r8_latch_end[];
extern const uint32_t paca_st_r8_epi_start[],    paca_st_r8_epi_end[];
extern const uint32_t paca_st_r8_exit_start[],   paca_st_r8_exit_end[];

paca_rans8_fused_fn_t paca_jit_compile_cp_rans8_fused(paca_jit_arena_t *arena,
                                                      const uint32_t *lut,
                                                      paca_ir_fuse_mode_t fuse_mode,
                                                      uint8_t fuse_key,
                                                      size_t *out_code_bytes) {
    if (!arena || !lut) return NULL;
    static const a64_patch_site_t p_pro[] = {
        {6,  A64_PATCH_BCOND_REL19, 1},
        {23, A64_PATCH_MOV64_4INSN, 2},
        {27, A64_PATCH_MOV64_4INSN, 3},
    };
    static const a64_patch_site_t p_lat[] = {
        {2,  A64_PATCH_BCOND_REL19, 1},
    };

    a64_stencil_t st_pro = {"r8_pro",    paca_st_r8_pro_start,    (size_t)(paca_st_r8_pro_end - paca_st_r8_pro_start),       p_pro, 3};
    a64_stencil_t st_bod = {"r8_body",   paca_st_r8_body_start,   (size_t)(paca_st_r8_body_end - paca_st_r8_body_start),     NULL,  0};
    a64_stencil_t st_xor = {"r8_xor",    paca_st_r8_xor_start,    (size_t)(paca_st_r8_xor_end - paca_st_r8_xor_start),       NULL,  0};
    a64_stencil_t st_sub = {"r8_sublit", paca_st_r8_sublit_start, (size_t)(paca_st_r8_sublit_end - paca_st_r8_sublit_start), NULL,  0};
    a64_stencil_t st_del = {"r8_delta",  paca_st_r8_delta_start,  (size_t)(paca_st_r8_delta_end - paca_st_r8_delta_start),   NULL,  0};
    a64_stencil_t st_lat = {"r8_latch",  paca_st_r8_latch_start,  (size_t)(paca_st_r8_latch_end - paca_st_r8_latch_start),   p_lat, 1};
    a64_stencil_t st_epi = {"r8_epi",    paca_st_r8_epi_start,    (size_t)(paca_st_r8_epi_end - paca_st_r8_epi_start),       NULL,  0};
    a64_stencil_t st_ext = {"r8_exit",   paca_st_r8_exit_start,   (size_t)(paca_st_r8_exit_end - paca_st_r8_exit_start),     NULL,  0};

    a64_buf_t b;
    if (a64_buf_init(&b, arena, 256) != 0) return NULL;
    paca_arena_begin_write(arena);

    size_t pro_base = a64_copy_stencil(&b, &st_pro);
    a64_patch_stencil_u64(&b, pro_base, &st_pro, 2, (uint64_t)(uintptr_t)lut);
    if (fuse_mode == IR_FUSE_XOR) {
        uint64_t key64 = (uint64_t)fuse_key * 0x0101010101010101ULL;
        a64_patch_stencil_u64(&b, pro_base, &st_pro, 3, key64);
    } else if (fuse_mode == IR_FUSE_DELTA1) {
        a64_patch_stencil_u64(&b, pro_base, &st_pro, 3, (uint64_t)fuse_key);
    } else {
        a64_patch_stencil_u64(&b, pro_base, &st_pro, 3, 0);
    }

    size_t loop_top = a64_copy_stencil(&b, &st_bod);
    if (fuse_mode == IR_FUSE_XOR) {
        a64_copy_stencil(&b, &st_xor);
    } else if (fuse_mode == IR_FUSE_SUBLIT) {
        a64_copy_stencil(&b, &st_sub);
    } else if (fuse_mode == IR_FUSE_DELTA1) {
        a64_copy_stencil(&b, &st_del);
    }
    size_t lat_base = a64_copy_stencil(&b, &st_lat);
    a64_copy_stencil(&b, &st_epi);
    size_t ext_base = a64_copy_stencil(&b, &st_ext);

    a64_patch_stencil_branch(&b, pro_base, &st_pro, 1, ext_base);
    a64_patch_stencil_branch(&b, lat_base, &st_lat, 1, loop_top);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_rans8_fused_fn_t)fn;
}

#else

paca_rans8_fused_fn_t paca_jit_compile_cp_rans8_fused(paca_jit_arena_t *arena,
                                                      const uint32_t *lut,
                                                      paca_ir_fuse_mode_t fuse_mode,
                                                      uint8_t fuse_key,
                                                      size_t *out_code_bytes) {
    (void)arena;
    (void)lut;
    (void)fuse_mode;
    (void)fuse_key;
    if (out_code_bytes) *out_code_bytes = 0;
    return NULL;
}

#endif

/* ============================================================================
 * Kernel 4: Hand-Emitted ARM64 NEON Branchless LZ Token-Stream Executor
 *
 * Features:
 *   - 100% branchless 3-rep MTF update (CMP + CSEL)
 *   - Optional branchless `dist & 15` align4 stream fusion (CSINC)
 *   - Optional fused post-match Sub-Literal (`lit[0] += out[pos - rep0]`)
 *   - 16B NEON LDR Q / STR Q fast-path for literals & matches (dist >= 16)
 *   - Small-offset (dist < 16) NEON `TBL` periodic repeat-pattern shuffle
 *     with zero scalar byte-by-byte overlap loops!
 *
 * Signature:
 *   size_t fn(x0=literals, x1=seqs, x2=num_seqs, x3=align4, x4=out, x5=reps[3])
 *   Returns total output bytes written (out_ptr - out_start).
 * ============================================================================ */

paca_lz_exec_fn_t paca_jit_compile_lz_exec(paca_jit_arena_t *arena,
                                           bool has_align4,
                                           bool fuse_sublit,
                                           size_t *out_code_bytes) {
    if (!arena) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 256) != 0) return NULL;
    paca_arena_begin_write(arena);

    /* Save x19..x26 (64 bytes, 16B aligned) */
    a64_stp_x_pre(&b, 19, 20, A64_SP, -64);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);

    a64_mov_x(&b, 24, 4); /* x24 = out_start */
    size_t early_exit = a64_cbz_x_placeholder(&b, 2);

    /* Load reps[0..2] into w19, w20, w21 */
    a64_ldr_w_imm(&b, 19, 5, 0);
    a64_ldr_w_imm(&b, 20, 5, 4);
    a64_ldr_w_imm(&b, 21, 5, 8);

    /* Constant-fold repeat TBL & step table pointers into x22, x23 */
    a64_mov_imm64(&b, 22, (uint64_t)(uintptr_t)k_repeat_tbl);
    a64_mov_imm64(&b, 23, (uint64_t)(uintptr_t)k_repeat_step);
    if (fuse_sublit) {
        a64_movz_w(&b, 25, 0, 0); /* w25 = prev_was_match (0 initially) */
    }

    size_t seq_loop = a64_pos(&b);

    /* Load sequence: w6=ll, w7=ml, w8=off_code (12 bytes per paca_lz_seq_t) */
    a64_ldr_w_imm(&b, 6, 1, 0);
    a64_ldr_w_imm(&b, 7, 1, 4);
    a64_ldr_w_imm(&b, 8, 1, 8);
    a64_add_x_imm(&b, 1, 1, 12);

    /* --- 1. Literal copy (16B NEON wildcopy fast-path; branchless for ll <= 16!) --- */
    if (fuse_sublit) {
        a64_mov_x(&b, 26, 4); /* save dst_start for potential sublit fixup */
    }
    a64_ldr_q_imm(&b, 0, 0, 0);          /* Q0 = *(u128*)lit */
    a64_str_q_imm(&b, 0, 4, 0);          /* *(u128*)dst = Q0 */
    a64_cmp_w_imm(&b, 6, 16, false);
    size_t br_lit_long = a64_b_cond_placeholder(&b, A64_COND_HI);

    a64_add_x_uxtw(&b, 0, 0, 6, 0);      /* lit += ll */
    a64_add_x_uxtw(&b, 4, 4, 6, 0);      /* dst += ll */
    size_t br_after_lit = a64_b_placeholder(&b);

    /* Long literal copy (ll > 16): 32B unrolled or 16B NEON loop */
    size_t lbl_lit_long = a64_pos(&b);
    a64_add_x_uxtw(&b, 9,  0, 6, 0);     /* x9  = lit_end */
    a64_add_x_uxtw(&b, 10, 4, 6, 0);     /* x10 = dst_end */
    a64_add_x_imm(&b, 0, 0, 16);
    a64_add_x_imm(&b, 4, 4, 16);
    size_t lbl_lit_loop = a64_pos(&b);
    a64_ldr_q_post(&b, 0, 0, 16);
    a64_str_q_post(&b, 0, 4, 16);
    a64_cmp_x_reg(&b, 4, 10);
    size_t br_lit_back = a64_b_cond_placeholder(&b, A64_COND_LO);
    a64_patch_b_cond(&b, br_lit_back, lbl_lit_loop);
    a64_mov_x(&b, 0, 9);
    a64_mov_x(&b, 4, 10);

    size_t lbl_after_lit = a64_pos(&b);
    a64_patch_b_cond(&b, br_lit_long, lbl_lit_long);
    a64_patch_b(&b, br_after_lit, lbl_after_lit);

    /* Optional fused Sub-Literal fixup: branchless wrt ll==0!
     * Only checks prev_was_match (taken once on seq 0, 100% predicted thereafter).
     * When ll==0 && ml>0, the immediately following match copy overwrites dst_start[0]. */
    if (fuse_sublit) {
        size_t br_no_sub1 = a64_cbz_w_placeholder(&b, 25);
        a64_sub_x_uxtw(&b, 11, 26, 19, 0); /* x11 = dst_start - rep0 */
        a64_ldrb_w_imm(&b, 12, 11, 0);     /* w12 = out[pos - rep0] */
        a64_ldrb_w_imm(&b, 13, 26, 0);     /* w13 = lit[0] */
        a64_add_w_reg(&b, 13, 13, 12);
        a64_strb_w_imm(&b, 13, 26, 0);
        size_t lbl_sub_done = a64_pos(&b);
        a64_patch_cbz(&b, br_no_sub1, lbl_sub_done);
    }

    /* --- 2. Check ml == 0 (trailing literals) --- */
    size_t br_skip_match = a64_cbz_w_placeholder(&b, 7);

    /* --- 3. 100% Branchless 3-Rep MTF + optional align4 offset decode --- */
    if (has_align4) {
        a64_ldrb_w_imm(&b, 15, 3, 0);             /* speculative align4 byte */
        a64_sub_w_imm(&b, 13, 8, 3);              /* code - 3 */
        a64_orr_w_lsl(&b, 13, 15, 13, 4);         /* direct_dist = ((code - 3) << 4) | align4 */
        a64_cmp_w_imm(&b, 8, 3, false);
        a64_csinc_x(&b, 3, 3, 3, A64_COND_LO);    /* advance align4 iff code >= 3 */
    } else {
        a64_sub_w_imm(&b, 13, 8, 2);              /* direct_dist = code - 2 */
    }
    a64_cmp_w_imm(&b, 8, 2, false);
    a64_csel_w(&b, 14, 21, 13, A64_COND_EQ);      /* (code == 2) ? rep2 : direct_dist */
    a64_cmp_w_imm(&b, 8, 1, false);
    a64_csel_w(&b, 14, 20, 14, A64_COND_EQ);      /* (code == 1) ? rep1 : w14 */
    a64_cmp_w_imm(&b, 8, 0, false);
    a64_csel_w(&b, 14, 19, 14, A64_COND_EQ);      /* w14 = dist */

    a64_cmp_w_imm(&b, 8, 2, false);
    a64_csel_w(&b, 21, 20, 21, A64_COND_HS);      /* rep2 = (code >= 2) ? rep1 : rep2 */
    a64_cmp_w_imm(&b, 8, 1, false);
    a64_csel_w(&b, 20, 19, 20, A64_COND_HS);      /* rep1 = (code >= 1) ? rep0 : rep1 */
    a64_mov_w(&b, 19, 14);                        /* rep0 = dist */
    if (fuse_sublit) {
        a64_movz_w(&b, 25, 1, 0);                 /* prev_was_match = 1 */
    }

    /* --- 4. NEON Match Copy: 16B wildcopy (dist >= 16) + TBL repeat (dist < 16) --- */
    a64_sub_x_uxtw(&b, 15, 4, 14, 0);             /* x15 = src = dst - dist */
    a64_cmp_w_imm(&b, 14, 16, false);
    size_t br_small_dist = a64_b_cond_placeholder(&b, A64_COND_LO);

    /* Fast path: dist >= 16 */
    a64_ldr_q_imm(&b, 0, 15, 0);
    a64_str_q_imm(&b, 0, 4, 0);
    a64_cmp_w_imm(&b, 7, 16, false);
    size_t br_match_long = a64_b_cond_placeholder(&b, A64_COND_HI);
    a64_add_x_uxtw(&b, 4, 4, 7, 0);
    size_t br_done_fast = a64_b_placeholder(&b);

    /* Match long (dist >= 16, ml > 16): 16B NEON overlapping wildcopy loop */
    size_t lbl_match_long = a64_pos(&b);
    a64_add_x_uxtw(&b, 16, 4, 7, 0);              /* x16 = dst_end */
    a64_add_x_imm(&b, 4, 4, 16);
    a64_add_x_imm(&b, 15, 15, 16);
    size_t lbl_mloop16 = a64_pos(&b);
    a64_ldr_q_post(&b, 0, 15, 16);
    a64_str_q_post(&b, 0, 4, 16);
    a64_cmp_x_reg(&b, 4, 16);
    size_t br_mloop16 = a64_b_cond_placeholder(&b, A64_COND_LO);
    a64_patch_b_cond(&b, br_mloop16, lbl_mloop16);
    a64_mov_x(&b, 4, 16);
    size_t br_done_long = a64_b_placeholder(&b);

    /* Small-offset path (dist in 1..15): NEON TBL periodic pattern, ZERO scalar loop! */
    size_t lbl_small_dist = a64_pos(&b);
    a64_ldr_q_imm(&b, 0, 15, 0);                  /* Q0 = src[0..15] */
    a64_ldr_q_reg_lsl4(&b, 1, 22, 14);            /* Q1 = k_repeat_tbl[dist] */
    a64_tbl1_16b(&b, 0, 0, 1);                    /* Q0 = periodic repeat of src[0..dist-1] */
    a64_str_q_imm(&b, 0, 4, 0);                   /* write first 16 bytes */
    a64_cmp_w_imm(&b, 7, 16, false);
    size_t br_small_long = a64_b_cond_placeholder(&b, A64_COND_HI);
    a64_add_x_uxtw(&b, 4, 4, 7, 0);
    size_t br_done_small = a64_b_placeholder(&b);

    /* Small-offset long (ml > 16): pure STR Q0 loop (ZERO loads inside loop!) */
    size_t lbl_small_long = a64_pos(&b);
    a64_ldrb_w_reg(&b, 17, 23, 14);               /* w17 = step[dist] in [9..16] */
    a64_add_x_uxtw(&b, 16, 4, 7, 0);              /* x16 = dst_end */
    a64_add_x_uxtw(&b, 4, 4, 17, 0);              /* dst += step */
    size_t lbl_sloop = a64_pos(&b);
    a64_str_q_imm(&b, 0, 4, 0);
    a64_add_x_uxtw(&b, 4, 4, 17, 0);
    a64_cmp_x_reg(&b, 4, 16);
    size_t br_sloop = a64_b_cond_placeholder(&b, A64_COND_LO);
    a64_patch_b_cond(&b, br_sloop, lbl_sloop);
    a64_mov_x(&b, 4, 16);

    /* Sequence loop latch */
    size_t lbl_seq_next = a64_pos(&b);
    a64_patch_cbz(&b, br_skip_match, lbl_seq_next);
    a64_patch_b_cond(&b, br_small_dist, lbl_small_dist);
    a64_patch_b_cond(&b, br_match_long, lbl_match_long);
    a64_patch_b_cond(&b, br_small_long, lbl_small_long);
    a64_patch_b(&b, br_done_fast, lbl_seq_next);
    a64_patch_b(&b, br_done_long, lbl_seq_next);
    a64_patch_b(&b, br_done_small, lbl_seq_next);

    a64_subs_x_imm(&b, 2, 2, 1);
    size_t br_seq_back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, br_seq_back, seq_loop);

    /* Store updated reps[0..2] */
    a64_str_w_imm(&b, 19, 5, 0);
    a64_str_w_imm(&b, 20, 5, 4);
    a64_str_w_imm(&b, 21, 5, 8);

    size_t lbl_exit = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, lbl_exit);

    a64_sub_x_reg(&b, 0, 4, 24, 0); /* return dst - out_start */
    a64_ldp_x_off(&b, 25, 26, A64_SP, 48);
    a64_ldp_x_off(&b, 23, 24, A64_SP, 32);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 64);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_lz_exec_fn_t)fn;
}

/* ============================================================================
 * Kernel 5A: Hand-Emitted Branchless NEON ARM64 BL Inverse (4 insns/iter)
 *
 * Signature: void fn(x0=in, x1=out, x2=len_bytes)
 * ============================================================================ */

paca_arm64_bl_inv_fn_t paca_jit_compile_arm64_bl_inv(paca_jit_arena_t *arena,
                                                     uint32_t base_pc,
                                                     size_t *out_code_bytes) {
    if (!arena) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 128) != 0) return NULL;
    paca_arena_begin_write(arena);

    /* Constants in caller-saved NEON regs v16..v20 (no FP saves needed!):
     * v16 = {0xFC000000}x4
     * v17 = {0x94000000}x4
     * v18 = {0x03FFFFFF}x4
     * v19 = {4}x4
     * v20 = {base_pc/4 + 0, +1, +2, +3} */
    a64_mov_imm32(&b, 3, 0xFC000000u);
    a64_dup_4s(&b, 16, 3);
    a64_mov_imm32(&b, 4, 0x94000000u);
    a64_dup_4s(&b, 17, 4);
    a64_mov_imm32(&b, 5, 0x03FFFFFFu);
    a64_dup_4s(&b, 18, 5);
    a64_movz_w(&b, 6, 4, 0);
    a64_dup_4s(&b, 19, 6);

    a64_mov_imm32(&b, 7, base_pc >> 2);
    a64_dup_4s(&b, 20, 7);
    a64_mov_imm64(&b, 8, (uint64_t)(uintptr_t)k_bl_lane_idx);
    a64_ldr_q_imm(&b, 21, 8, 0);
    a64_add_4s(&b, 20, 20, 21);

    a64_lsr_x_imm(&b, 9, 2, 4); /* x9 = num_16B_chunks = len_bytes >> 4 */
    size_t br_skip_vec = a64_cbz_x_placeholder(&b, 9);

    size_t vec_loop = a64_pos(&b);
    a64_ldr_q_post(&b, 0, 0, 16);
    a64_and_16b(&b, 1, 0, 16);        /* v1 = insn & 0xFC000000 */
    a64_cmeq_4s(&b, 1, 1, 17);        /* v1 = mask (insn is BL) */
    a64_sub_4s(&b, 2, 0, 20);         /* v2 = insn - pc_words */
    a64_and_16b(&b, 2, 2, 18);        /* v2 = (imm26 - pc) & 0x03FFFFFF */
    a64_orr_16b(&b, 2, 2, 17);        /* v2 = 0x94000000 | new_imm26 */
    a64_bsl_16b(&b, 1, 2, 0);         /* v1 = is_bl ? v2 : v0 */
    a64_str_q_post(&b, 1, 1, 16);
    a64_add_4s(&b, 20, 20, 19);       /* pc_words += 4 */
    a64_subs_x_imm(&b, 9, 9, 1);
    size_t br_vec_back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, br_vec_back, vec_loop);

    /* Scalar tail for remaining 0..3 32-bit instructions */
    size_t lbl_tail = a64_pos(&b);
    a64_patch_cbz(&b, br_skip_vec, lbl_tail);

    /* x10 = remaining words = (len_bytes >> 2) & 3; w7 = pc_word = (base_pc>>2) + ((len_bytes>>4)<<2) */
    a64_lsr_x_imm(&b, 10, 2, 2);
    a64_and_w_maskbits(&b, 10, 10, 2);
    size_t br_exit = a64_cbz_w_placeholder(&b, 10);
    a64_lsr_x_imm(&b, 11, 2, 4);
    a64_add_w_reg(&b, 7, 7, 11);
    a64_add_w_reg(&b, 7, 7, 11);
    a64_add_w_reg(&b, 7, 7, 11);
    a64_add_w_reg(&b, 7, 7, 11);

    size_t tail_loop = a64_pos(&b);
    a64_ldr_w_post(&b, 12, 0, 4);
    a64_ubfx_w(&b, 13, 12, 26, 6);
    a64_sub_w_reg(&b, 14, 12, 7);
    a64_ubfx_w(&b, 14, 14, 0, 26);
    a64_orr_w_lsl(&b, 14, 14, 4, 0);
    a64_cmp_w_imm(&b, 13, 0x25, false); /* 0b100101 == 0x25 == BL opcode */
    a64_csel_w(&b, 12, 14, 12, A64_COND_EQ);
    a64_str_w_post(&b, 12, 1, 4);
    a64_add_w_imm(&b, 7, 7, 1);
    a64_subs_w_imm(&b, 10, 10, 1);
    size_t br_tail_back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, br_tail_back, tail_loop);

    size_t lbl_exit = a64_pos(&b);
    a64_patch_cbz(&b, br_exit, lbl_exit);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_arm64_bl_inv_fn_t)fn;
}

/* ============================================================================
 * Kernel 5B: Specialized NEON Width-16 Column Transpose + Per-Column Filter Inverse
 *
 * Dead-filter elimination at JIT compile time: only emits instructions for
 * filter types actually present in `filters[0..15]`!
 * Uses only caller-saved NEON v0..v7, v16..v31 (ZERO FP callee-saves!).
 * Wait: 16x16 transpose needs 16 tile regs + temps -> we use v0..v7 (8) + v16..v23 (8)
 * = 16 tile regs, plus v24..v31 (8) for acc, dlt, masks & temps = 24 caller-saved NEON regs!
 *
 * Signature: void fn(x0=in_colmajor, x1=out_rowmajor, x2=len_bytes)
 * ============================================================================ */

/* Storage for up to 4 mask vectors in static ring (each 64 bytes) for JIT constant pointers */
static PACA_JIT_ALIGN(64) uint8_t g_col16_masks[4][16];

paca_col_inv_fn_t paca_jit_compile_col16_inv(paca_jit_arena_t *arena,
                                             const uint8_t filters[16],
                                             size_t *out_code_bytes) {
    if (!arena || !filters) return NULL;
    bool has_id = false, has_d1 = false, has_a2 = false, has_x1 = false;
    for (int c = 0; c < 16; c++) {
        g_col16_masks[0][c] = (filters[c] == IR_COL_ID)      ? 0xFF : 0;
        g_col16_masks[1][c] = (filters[c] == IR_COL_DELTA1)  ? 0xFF : 0;
        g_col16_masks[2][c] = (filters[c] == IR_COL_AFFINE2) ? 0xFF : 0;
        g_col16_masks[3][c] = (filters[c] == IR_COL_XOR1)    ? 0xFF : 0;
        if (filters[c] == IR_COL_ID)      has_id = true;
        if (filters[c] == IR_COL_DELTA1)  has_d1 = true;
        if (filters[c] == IR_COL_AFFINE2) has_a2 = true;
        if (filters[c] == IR_COL_XOR1)    has_x1 = true;
    }
    int n_active = (int)has_id + (int)has_d1 + (int)has_a2 + (int)has_x1;

    a64_buf_t b;
    if (a64_buf_init(&b, arena, 512) != 0) return NULL;
    paca_arena_begin_write(arena);

    /* Save x19..x22 (32B) + callee-saved FP d8..d15 (64B) so we have ALL 32 NEON
     * registers available for a ZERO-MOV ping-pong 16x16 matrix transpose! */
    a64_stp_x_pre(&b, 19, 20, A64_SP, -32);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_d_pre(&b, 8,  9,  A64_SP, -64);
    a64_stp_d_off(&b, 10, 11, A64_SP, 16);
    a64_stp_d_off(&b, 12, 13, A64_SP, 32);
    a64_stp_d_off(&b, 14, 15, A64_SP, 48);

    a64_lsr_x_imm(&b, 21, 2, 4);   /* x21 = rows = len_bytes / 16 */
    a64_lsr_x_imm(&b, 20, 21, 4);  /* x20 = tiles = rows / 16 */
    size_t early_exit = a64_cbz_x_placeholder(&b, 20);

    const int col_r[16] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19};
    a64_mov_x(&b, col_r[0], 0);
    for (int c = 1; c < 16; c++) {
        a64_add_x_reg(&b, col_r[c], col_r[c - 1], 21, 0);
    }

    /* Register plan (32 NEON regs):
     *   During 16x16 transpose: ping-pong A={v0..v15} <-> B={v16..v31} (ZERO MOVs!)
     *   Wait: acc/dlt/masks need to stay live across tiles!
     *   How many live regs across tiles?
     *     - uniform filter: acc (1) + optional dlt (1) = 1..2 regs -> keep acc in v24, dlt in v25?
     *       No, during ping-pong v0..v15 <-> v16..v31 uses all 32!
     *     - Solution: spill acc (and dlt if has_a2) only ONCE per 256-byte tile (1 STR Q / 1 LDR Q = 0.004 c/B!),
     *       and load masks from L1 (or keep masks in v26..v29 after Stage 4!).
     *       Wait: Stage 4 outputs the 16 transposed rows into v0..v15, leaving v16..v31 (16 regs!)
     *       100% FREE for acc, dlt, masks, and scratch across all 16 rows of the tile!
     *       Cost of saving acc/dlt to stack once per 256 bytes = 2 insns / 256 B = 0.008 insns/B!
     *       Savings from ZERO-MOV transpose = 64 insns / 256 B = 0.25 insns/B (31x bigger win!) */
    a64_sub_x_imm(&b, A64_SP, A64_SP, 32); /* [sp+0]=acc, [sp+16]=dlt */
    a64_movi_16b_zero(&b, 16);
    a64_str_q_imm(&b, 16, A64_SP, 0);
    if (has_a2) a64_str_q_imm(&b, 16, A64_SP, 16);
    if (n_active > 1) {
        a64_mov_imm64(&b, 22, (uint64_t)(uintptr_t)g_col16_masks);
    }

    size_t tile_loop = a64_pos(&b);

    /* Load 16x16 tile into v0..v15 */
    for (int c = 0; c < 16; c++) {
        a64_ldr_q_post(&b, c, col_r[c], 16);
    }

    /* ZERO-MOV 4-stage ping-pong 16x16 NEON transpose (64 insns total, down from 128!):
     * Stage 1: v0..v15 -> v16..v31 (8-bit TRN) */
    for (int k = 0; k < 8; k++) {
        a64_trn1_16b(&b, 16 + 2 * k,     2 * k, 2 * k + 1);
        a64_trn2_16b(&b, 16 + 2 * k + 1, 2 * k, 2 * k + 1);
    }
    /* Stage 2: v16..v31 -> v0..v15 (16-bit TRN) */
    for (int k = 0; k < 4; k++) {
        for (int j = 0; j < 2; j++) {
            a64_trn1_8h(&b, 4 * k + j,     16 + 4 * k + j, 16 + 4 * k + 2 + j);
            a64_trn2_8h(&b, 4 * k + 2 + j, 16 + 4 * k + j, 16 + 4 * k + 2 + j);
        }
    }
    /* Stage 3: v0..v15 -> v16..v31 (32-bit TRN) */
    for (int k = 0; k < 2; k++) {
        for (int j = 0; j < 4; j++) {
            a64_trn1_4s(&b, 16 + 8 * k + j,     8 * k + j, 8 * k + 4 + j);
            a64_trn2_4s(&b, 16 + 8 * k + 4 + j, 8 * k + j, 8 * k + 4 + j);
        }
    }
    /* Stage 4: v16..v31 -> v0..v15 (64-bit TRN) => v0..v15 hold the 16 transposed rows! */
    for (int j = 0; j < 8; j++) {
        a64_trn1_2d(&b, j,     16 + j, 16 + 8 + j);
        a64_trn2_2d(&b, 8 + j, 16 + j, 16 + 8 + j);
    }

    /* Reload acc (v24), dlt (v25), and active masks (v26..v29) once per 256B tile */
    if (!(n_active == 1 && has_id)) {
        a64_ldr_q_imm(&b, 24, A64_SP, 0);
        if (has_a2) a64_ldr_q_imm(&b, 25, A64_SP, 16);
    }
    if (n_active > 1) {
        if (has_id) a64_ldr_q_imm(&b, 26, 22, 0);
        if (has_d1) a64_ldr_q_imm(&b, 27, 22, 16);
        if (has_a2) a64_ldr_q_imm(&b, 28, 22, 32);
        if (has_x1) a64_ldr_q_imm(&b, 29, 22, 48);
    }

    /* Vertical prefix-sum across all 16 columns simultaneously (v16..v23 free as temps!) */
    for (int r = 0; r < 16; r++) {
        int x = r; /* v0..v15 */
        if (n_active == 1) {
            if (has_id) {
                a64_str_q_post(&b, x, 1, 16);
                continue;
            } else if (has_d1) {
                a64_add_16b(&b, 24, 24, x);
            } else if (has_a2) {
                a64_add_16b(&b, 25, 25, x);
                a64_add_16b(&b, 24, 24, 25);
            } else {
                a64_eor_16b(&b, 24, 24, x);
            }
            a64_str_q_post(&b, 24, 1, 16);
        } else {
            /* Compute active filter results in parallel into v16..v19, then combine */
            if (has_d1) a64_add_16b(&b, 17, 24, x);
            if (has_a2) { a64_add_16b(&b, 25, 25, x); a64_add_16b(&b, 18, 24, 25); }
            if (has_x1) a64_eor_16b(&b, 19, 24, x);

            bool acc_init = false;
            if (has_id) {
                a64_and_16b(&b, 30, x, 26);
                acc_init = true;
            }
            if (has_d1) {
                a64_and_16b(&b, 17, 17, 27);
                if (!acc_init) { a64_orr_16b(&b, 30, 17, 17); acc_init = true; }
                else           { a64_orr_16b(&b, 30, 30, 17); }
            }
            if (has_a2) {
                a64_and_16b(&b, 18, 18, 28);
                if (!acc_init) { a64_orr_16b(&b, 30, 18, 18); acc_init = true; }
                else           { a64_orr_16b(&b, 30, 30, 18); }
            }
            if (has_x1) {
                a64_and_16b(&b, 19, 19, 29);
                if (!acc_init) { a64_orr_16b(&b, 30, 19, 19); acc_init = true; }
                else           { a64_orr_16b(&b, 30, 30, 19); }
            }
            a64_orr_16b(&b, 24, 30, 30);
            a64_str_q_post(&b, 24, 1, 16);
        }
    }

    if (!(n_active == 1 && has_id)) {
        a64_str_q_imm(&b, 24, A64_SP, 0);
        if (has_a2) a64_str_q_imm(&b, 25, A64_SP, 16);
    }

    a64_subs_x_imm(&b, 20, 20, 1);
    size_t br_back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, br_back, tile_loop);

    a64_add_x_imm(&b, A64_SP, A64_SP, 32);

    size_t lbl_exit = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, lbl_exit);

    a64_ldp_d_off(&b, 14, 15, A64_SP, 48);
    a64_ldp_d_off(&b, 12, 13, A64_SP, 32);
    a64_ldp_d_off(&b, 10, 11, A64_SP, 16);
    a64_ldp_d_post(&b, 8,  9,  A64_SP, 64);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 32);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (paca_col_inv_fn_t)fn;
}

/* ============================================================================
 * Unified IR Graph Compiler & Binary Dump Helper
 * ============================================================================ */

bool paca_jit_compile_graph(paca_jit_arena_t *arena,
                            const paca_ir_graph_t *graph,
                            paca_compiled_graph_t *out) {
    if (!arena || !graph || !out) return false;
    memset(out, 0, sizeof(*out));
    if (!paca_ir_validate(graph, &out->val)) {
        return false;
    }

    for (uint16_t i = 0; i < graph->num_nodes; i++) {
        const paca_ir_node_t *n = &graph->nodes[i];
        void *fn = NULL;
        size_t bytes = 0;

        switch (n->op) {
            case IR_RANS8_ORDER0:
                if (n->p.rans0.use_cp_stencils && n->p.rans0.prob_bits == 12) {
                    fn = (void *)paca_jit_compile_cp_rans8_fused(
                        arena, n->p.rans0.lut, (paca_ir_fuse_mode_t)n->p.rans0.post_fuse,
                        n->p.rans0.fuse_key, &bytes);
                } else {
                    fn = (void *)paca_jit_compile_rans8_o0(
                        arena, n->p.rans0.lut, n->p.rans0.prob_bits, &bytes);
                }
                break;

            case IR_RANS8_CLUSTER16_ORDER1:
                fn = (void *)paca_jit_compile_rans8_o1(
                    arena, n->p.rans1.lut, n->p.rans1.cmap, n->p.rans1.prob_bits,
                    n->p.rans1.embedded_cluster, n->p.rans1.striped_output, &bytes);
                break;

            case IR_TANS8_STATIC:
                fn = (void *)paca_jit_compile_tans8(
                    arena, n->p.tans.lut, n->p.tans.table_log,
                    n->p.tans.striped_output, &bytes);
                break;

            case IR_SUBLIT_FUSE:
                /* Fused modifier node — no standalone code emitted */
                fn = NULL;
                bytes = 0;
                break;

            case IR_LZ_EMIT_BRANCHLESS:
                fn = (void *)paca_jit_compile_lz_exec(
                    arena, n->p.lz.has_align4, n->p.lz.fuse_sublit, &bytes);
                break;

            case IR_NEON_COL_INV_TRANSPOSE:
                if (n->p.col_inv.width == 16) {
                    fn = (void *)paca_jit_compile_col16_inv(arena, n->p.col_inv.filters, &bytes);
                }
                break;

            case IR_ARM64_BL_INV:
                fn = (void *)paca_jit_compile_arm64_bl_inv(arena, n->p.arm64_bl.base_pc, &bytes);
                break;

            default:
                return false;
        }

        if (n->op != IR_SUBLIT_FUSE &&
            !(n->op == IR_NEON_COL_INV_TRANSPOSE && n->p.col_inv.width != 16) &&
            !fn) {
            return false;
        }
        out->kernels[i].code = fn;
        out->kernels[i].code_bytes = bytes;
        out->total_code_bytes += bytes;
        out->num_kernels++;
    }
    return true;
}

int paca_jit_dump_bin(const char *path, const void *code, size_t code_bytes) {
    if (!path || !code || code_bytes == 0) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(code, 1, code_bytes, f);
    fclose(f);
    return (w == code_bytes) ? 0 : -1;
}

/* ============================================================================
 * Packed Table Builders & Exact Bit-for-Bit Encoders (rANS & tANS)
 * ============================================================================ */

void paca_rans_build_o0_lut(const uint32_t freq[256], int prob_bits,
                            uint32_t *lut, uint32_t cum_out[256]) {
    uint32_t cum = 0;
    for (int s = 0; s < 256; s++) {
        if (cum_out) cum_out[s] = cum;
        uint32_t f = freq[s];
        for (uint32_t j = 0; j < f; j++) {
            lut[cum + j] = (f << 20) | (j << 8) | (uint32_t)s;
        }
        cum += f;
    }
    (void)prob_bits;
}

void paca_rans_build_o1_lut(const uint32_t freq[16][256],
                            const uint8_t cmap[256],
                            int prob_bits,
                            bool embedded_cluster,
                            uint32_t *lut,
                            uint32_t cum_out[16][256]) {
    const uint32_t scale = 1u << prob_bits;
    const int freq_lsb = (prob_bits == 9) ? 17 : 18;
    const int cl_lsb   = (prob_bits == 9) ? 27 : 28;

    for (int cl = 0; cl < 16; cl++) {
        uint32_t cum = 0;
        uint32_t *cl_lut = lut + (size_t)cl * scale;
        for (int s = 0; s < 256; s++) {
            if (cum_out) cum_out[cl][s] = cum;
            uint32_t f = freq[cl][s];
            uint32_t next_cl = cmap ? (uint32_t)(cmap[s] & 15u) : 0u;
            for (uint32_t j = 0; j < f; j++) {
                if (embedded_cluster) {
                    cl_lut[cum + j] = (next_cl << cl_lsb) | (f << freq_lsb) | (j << 8) | (uint32_t)s;
                } else {
                    cl_lut[cum + j] = (f << 20) | (j << 8) | (uint32_t)s;
                }
            }
            cum += f;
        }
    }
}

int paca_tans_build_tables(paca_tans_tables_t *t,
                           int table_log,
                           int num_clusters,
                           const uint32_t *freqs_flat,
                           const uint8_t cmap[256]) {
    if (!t || !freqs_flat || (table_log != 9 && table_log != 10) ||
        (num_clusters != 1 && num_clusters != 16)) {
        return -1;
    }
    memset(t, 0, sizeof(*t));
    t->table_log = table_log;
    t->num_clusters = num_clusters;

    const uint32_t M = 1u << table_log;
    const uint32_t mask = M - 1u;
    const uint32_t step = (M >> 1) + (M >> 3) + 3u;

#if defined(_WIN32)
    t->dec_lut   = (uint32_t *)malloc((size_t)num_clusters * M * sizeof(uint32_t));
#else
    t->dec_lut   = (uint32_t *)aligned_alloc(64, (size_t)num_clusters * M * sizeof(uint32_t));
#endif
    t->enc_next  = (uint16_t *)calloc((size_t)num_clusters * 256u * M, sizeof(uint16_t));
    t->enc_nbits = (uint8_t *)calloc((size_t)num_clusters * 256u * M, sizeof(uint8_t));
    t->enc_base  = (uint16_t *)calloc((size_t)num_clusters * M, sizeof(uint16_t));
    if (!t->dec_lut || !t->enc_next || !t->enc_nbits || !t->enc_base) {
        paca_tans_free_tables(t);
        return -1;
    }

    uint8_t *slot_sym = (uint8_t *)malloc(M);
    if (!slot_sym) { paca_tans_free_tables(t); return -1; }

    for (int cl = 0; cl < num_clusters; cl++) {
        const uint32_t *freq = freqs_flat + (size_t)cl * 256u;
        uint32_t pos = 0;
        uint32_t occ[256];
        for (int s = 0; s < 256; s++) {
            occ[s] = freq[s];
            for (uint32_t k = 0; k < freq[s]; k++) {
                slot_sym[pos] = (uint8_t)s;
                pos = (pos + step) & mask;
            }
        }

        uint32_t *cl_dec  = t->dec_lut + (size_t)cl * M;
        uint16_t *cl_base = t->enc_base + (size_t)cl * M;
        uint16_t *cl_enxt = t->enc_next + (size_t)cl * 256u * M;
        uint8_t  *cl_enb  = t->enc_nbits + (size_t)cl * 256u * M;

        for (uint32_t x = 0; x < M; x++) {
            uint8_t s = slot_sym[x];
            uint32_t v = occ[s]++;
            uint8_t nb = 0;
            while (v < M) { v <<= 1; nb++; }
            uint32_t base = v - M;
            uint32_t next_cl = (num_clusters == 16 && cmap) ? (uint32_t)(cmap[s] & 15u) : 0u;
            uint32_t next_base_cl = (next_cl << table_log) | base;

            cl_dec[x]  = (next_base_cl << 18) | ((uint32_t)nb << 8) | (uint32_t)s;
            cl_base[x] = (uint16_t)base;

            uint32_t span = 1u << nb;
            for (uint32_t b = 0; b < span; b++) {
                uint32_t st = base + b;
                cl_enxt[(size_t)s * M + st] = (uint16_t)x;
                cl_enb[(size_t)s * M + st]  = nb;
            }
        }
    }

    free(slot_sym);
    return 0;
}

void paca_tans_free_tables(paca_tans_tables_t *t) {
    if (!t) return;
    free(t->dec_lut);
    free(t->enc_next);
    free(t->enc_nbits);
    free(t->enc_base);
    memset(t, 0, sizeof(*t));
}

size_t paca_tans8_encode(const paca_tans_tables_t *t,
                         const uint8_t cmap[256],
                         const uint8_t *in,
                         size_t num_groups,
                         bool striped_input,
                         uint8_t *bitbuf,
                         size_t bitbuf_cap,
                         uint32_t init_states[8],
                         uint64_t init_bitpos[8]) {
    const uint32_t M = 1u << t->table_log;
    uint16_t *b_vals = (uint16_t *)malloc(num_groups * sizeof(uint16_t));
    uint8_t  *b_lens = (uint8_t *)malloc(num_groups * sizeof(uint8_t));
    if (!b_vals || !b_lens) { free(b_vals); free(b_lens); return 0; }

    memset(bitbuf, 0, bitbuf_cap);
    uint64_t cur_bit = 0;

    for (int lane = 0; lane < 8; lane++) {
        uint32_t st = 0; /* final state after last symbol */
        for (size_t i = num_groups; i > 0; i--) {
            size_t idx = i - 1;
            uint8_t sym = striped_input ? in[(size_t)lane * num_groups + idx]
                                        : in[idx * 8u + (size_t)lane];
            uint32_t cl = 0;
            if (t->num_clusters == 16 && cmap) {
                uint8_t prev = 0;
                if (idx > 0) {
                    prev = striped_input ? in[(size_t)lane * num_groups + (idx - 1)]
                                         : in[(idx - 1) * 8u + (size_t)lane];
                }
                cl = cmap[prev] & 15u;
            }
            const uint16_t *cl_enxt = t->enc_next + (size_t)cl * 256u * M;
            const uint8_t  *cl_enb  = t->enc_nbits + (size_t)cl * 256u * M;
            const uint16_t *cl_base = t->enc_base + (size_t)cl * M;

            uint16_t x  = cl_enxt[(size_t)sym * M + st];
            uint8_t  nb = cl_enb[(size_t)sym * M + st];
            uint16_t bv = (uint16_t)(st - cl_base[x]);

            b_vals[idx] = bv;
            b_lens[idx] = nb;
            st = x;
        }

        uint32_t cl0 = (t->num_clusters == 16 && cmap) ? (uint32_t)(cmap[0] & 15u) : 0u;
        init_states[lane] = (cl0 << t->table_log) | st;
        init_bitpos[lane] = cur_bit;

        /* Write lane's bits in forward decode order (LSB-first) into bitbuf */
        for (size_t idx = 0; idx < num_groups; idx++) {
            uint32_t bv = b_vals[idx];
            uint32_t nb = b_lens[idx];
            for (uint32_t k = 0; k < nb; k++) {
                if ((bv >> k) & 1u) {
                    size_t byte_i = (size_t)(cur_bit >> 3);
                    if (byte_i < bitbuf_cap) {
                        bitbuf[byte_i] |= (uint8_t)(1u << (cur_bit & 7u));
                    }
                }
                cur_bit++;
            }
        }
        /* Align next lane to 8-byte boundary + 8B padding for safe unaligned LDR W */
        cur_bit = (cur_bit + 63u) & ~63ULL;
    }

    free(b_vals);
    free(b_lens);
    return (size_t)((cur_bit >> 3) + 8u);
}
