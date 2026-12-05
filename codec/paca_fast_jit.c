#include "paca_fast.h"

#include <stddef.h>
#include <string.h>

_Static_assert(offsetof(pf_seq4_ctx_t, s_ll)   == 0,   "s_ll offset");
_Static_assert(offsetof(pf_seq4_ctx_t, s_ml)   == 16,  "s_ml offset");
_Static_assert(offsetof(pf_seq4_ctx_t, s_of)   == 32,  "s_of offset");
_Static_assert(offsetof(pf_seq4_ctx_t, bp)     == 48,  "bp offset");
_Static_assert(offsetof(pf_seq4_ctx_t, lut_ll) == 80,  "lut_ll offset");
_Static_assert(offsetof(pf_seq4_ctx_t, lut_ml) == 88,  "lut_ml offset");
_Static_assert(offsetof(pf_seq4_ctx_t, lut_of) == 96,  "lut_of offset");
_Static_assert(offsetof(pf_seq4_ctx_t, pay)    == 104, "pay offset");
_Static_assert(sizeof(pf_tile_seq_t)           == 16,  "pf_tile_seq_t size");

/* ============================================================================
 * Portable C Reference for 4-Way Fused Sequence Decode
 * ============================================================================ */

void pf_seq4_c_decode(pf_seq4_ctx_t *ctx, pf_tile_seq_t *tile, size_t num_groups) {
    uint32_t s_ll[4], s_ml[4], s_of[4];
    uint64_t bp[4];
    for (int m = 0; m < 4; m++) {
        s_ll[m] = ctx->s_ll[m];
        s_ml[m] = ctx->s_ml[m];
        s_of[m] = ctx->s_of[m];
        bp[m]   = ctx->bp[m];
    }
    const uint64_t *lut_ll = ctx->lut_ll;
    const uint64_t *lut_ml = ctx->lut_ml;
    const uint64_t *lut_of = ctx->lut_of;
    const uint8_t  *pay    = ctx->pay;

    for (size_t g = 0; g < num_groups; g++) {
        for (int m = 0; m < 4; m++) {
            uint64_t e_ll = lut_ll[s_ll[m]];
            uint64_t e_ml = lut_ml[s_ml[m]];
            uint64_t e_of = lut_of[s_of[m]];

            uint64_t w;
            memcpy(&w, pay + (bp[m] >> 3), 8);
            w >>= (bp[m] & 7u);

            uint32_t nb_ll = (uint32_t)(e_ll & 15u);
            s_ll[m] = (uint32_t)((e_ll >> 9) & 1023u) + (uint32_t)(w & ((1ULL << nb_ll) - 1ULL));
            w >>= nb_ll;
            bp[m] += nb_ll;

            uint32_t nb_ml = (uint32_t)(e_ml & 15u);
            s_ml[m] = (uint32_t)((e_ml >> 9) & 1023u) + (uint32_t)(w & ((1ULL << nb_ml) - 1ULL));
            w >>= nb_ml;
            bp[m] += nb_ml;

            uint32_t nb_of = (uint32_t)(e_of & 15u);
            s_of[m] = (uint32_t)((e_of >> 9) & 1023u) + (uint32_t)(w & ((1ULL << nb_of) - 1ULL));
            bp[m] += nb_of;

            memcpy(&w, pay + (bp[m] >> 3), 8);
            w >>= (bp[m] & 7u);

            uint32_t ex_ll = (uint32_t)((e_ll >> 4) & 31u);
            uint32_t ll = (uint32_t)(e_ll >> 32) + (uint32_t)(w & ((1ULL << ex_ll) - 1ULL));
            w >>= ex_ll;
            bp[m] += ex_ll;

            uint32_t ex_ml = (uint32_t)((e_ml >> 4) & 31u);
            uint32_t ml = (uint32_t)(e_ml >> 32) + (uint32_t)(w & ((1ULL << ex_ml) - 1ULL));
            w >>= ex_ml;
            bp[m] += ex_ml;

            uint32_t ex_of = (uint32_t)((e_of >> 4) & 31u);
            uint32_t dist = (uint32_t)(e_of >> 32) + (uint32_t)(w & ((1ULL << ex_of) - 1ULL));
            bp[m] += ex_of;

            tile->ll   = ll;
            tile->ml   = ml;
            tile->dist = dist;
            tile->rc   = (uint32_t)((e_of >> 19) & 7u);
            tile++;
        }
    }

    for (int m = 0; m < 4; m++) {
        ctx->s_ll[m] = s_ll[m];
        ctx->s_ml[m] = s_ml[m];
        ctx->s_of[m] = s_of[m];
        ctx->bp[m]   = bp[m];
    }
}

#if PACA_USE_ARM64_JIT

/* Extra ARM64 emitters for 64-bit indexed loads and 32-bit pair stores */
static inline void emit_ldr_x_reg(a64_buf_t *b, int xt, int xn, int xm) {
    /* LDR Xt, [Xn, Xm] */
    a64_emit32(b, 0xF8606800u | ((uint32_t)(xm & 31) << 16) |
                                ((uint32_t)(xn & 31) << 5) |
                                (uint32_t)(xt & 31));
}

static inline void emit_ldr_x_uxtw3(a64_buf_t *b, int xt, int xn, int wm) {
    /* LDR Xt, [Xn, Wm, UXTW #3] */
    a64_emit32(b, 0xF8605800u | ((uint32_t)(wm & 31) << 16) |
                                ((uint32_t)(xn & 31) << 5) |
                                (uint32_t)(xt & 31));
}

static inline void emit_stp_w_off(a64_buf_t *b, int wt1, int wt2, int xn, int byte_off) {
    /* STP Wt1, Wt2, [Xn, #byte_off] (byte_off in [-256, 252], multiple of 4) */
    uint32_t imm7 = (uint32_t)((byte_off >> 2) & 0x7F);
    a64_emit32(b, 0x29000000u | (imm7 << 15) |
                                ((uint32_t)(wt2 & 31) << 10) |
                                ((uint32_t)(xn  & 31) << 5) |
                                (uint32_t)(wt1 & 31));
}

/* ============================================================================
 * Kernel A: 4-Way Interleaved Register-Fused (LL + ML + OF) tANS + Extra Bits
 *
 * ABI: x0 = pf_seq4_ctx_t *ctx, x1 = pf_tile_seq_t *tile, x2 = num_groups
 * ZERO stack spills inside the hot loop, ZERO branches inside the hot loop!
 * ============================================================================ */
static pf_jit_seq4_fn_t compile_seq4_fused(paca_jit_arena_t *arena) {
    if (!arena) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 512) != 0) return NULL;
    paca_arena_begin_write(arena);

    /* Prologue: save x19..x28, x0 (ctx), x30 (LR) on 112-byte stack frame */
    a64_stp_x_pre(&b, 19, 20, A64_SP, -112);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);
    a64_stp_x_off(&b, 27, 28, A64_SP, 64);
    a64_stp_x_off(&b, 0,  30, A64_SP, 80);

    size_t early_exit = a64_cbz_x_placeholder(&b, 2);

    /* Load base pointers from ctx (x0) */
    a64_ldr_x_imm(&b, 19, 0, 80);   /* x19 = lut_ll */
    a64_ldr_x_imm(&b, 20, 0, 88);   /* x20 = lut_ml */
    a64_ldr_x_imm(&b, 21, 0, 96);   /* x21 = lut_of */
    a64_ldr_x_imm(&b, 22, 0, 104);  /* x22 = pay */
    a64_movn_x(&b, 27, 0, 0);       /* x27 = -1ULL */

    /* Load 4 bit positions into x23..x26 */
    const int bp_r[4] = {23, 24, 25, 26};
    for (int m = 0; m < 4; m++) {
        a64_ldr_x_imm(&b, bp_r[m], 0, (uint16_t)(48 + m * 8));
    }

    /* Load 12 tANS states into w3..w14 */
    const int sl_r[4] = {3, 6, 9,  12};
    const int sm_r[4] = {4, 7, 10, 13};
    const int so_r[4] = {5, 8, 11, 14};
    for (int m = 0; m < 4; m++) {
        a64_ldr_w_imm(&b, sl_r[m], 0, (uint16_t)(0  + m * 4));
        a64_ldr_w_imm(&b, sm_r[m], 0, (uint16_t)(16 + m * 4));
        a64_ldr_w_imm(&b, so_r[m], 0, (uint16_t)(32 + m * 4));
    }

    /* Hot loop: 4 completely independent lanes per iteration (4x ILP!) */
    size_t loop_top = a64_pos(&b);

    for (int m = 0; m < 4; m++) {
        int sL = sl_r[m];
        int sM = sm_r[m];
        int sO = so_r[m];
        int bp = bp_r[m];

        /* 1. Issue all 3 LUT loads + 64-bit bitstream load in parallel */
        emit_ldr_x_uxtw3(&b, 15, 19, sL);      /* x15 = lut_ll[sL] */
        emit_ldr_x_uxtw3(&b, 16, 20, sM);      /* x16 = lut_ml[sM] */
        emit_ldr_x_uxtw3(&b, 17, 21, sO);      /* x17 = lut_of[sO] */
        a64_lsr_x_imm(&b, 0, bp, 3);
        emit_ldr_x_reg(&b, 0, 22, 0);          /* x0 = *(uint64_t*)(pay + (bp>>3)) */
        a64_and_w_maskbits(&b, 30, bp, 3);     /* w30 = bp & 7 */
        a64_lsrv_x(&b, 0, 0, 30);              /* x0 = aligned tANS bits */

        /* 2. Update sL (sL is dead now, used as mask scratch!) */
        a64_and_w_maskbits(&b, 30, 15, 4);     /* w30 = nb_ll */
        a64_add_x_reg(&b, bp, bp, 30, 0);      /* bp += nb_ll */
        a64_lslv_x(&b, sL, 27, 30);            /* x_sL = -1ULL << nb_ll */
        a64_bic_w_reg(&b, sL, 0, sL);          /* w_sL = bits & mask */
        a64_lsrv_x(&b, 0, 0, 30);              /* shift out nb_ll */
        a64_ubfx_w(&b, 30, 15, 9, 10);         /* w30 = ll_next_base */
        a64_add_w_reg(&b, sL, sL, 30);         /* sL updated! */

        /* 3. Update sM */
        a64_and_w_maskbits(&b, 30, 16, 4);     /* w30 = nb_ml */
        a64_add_x_reg(&b, bp, bp, 30, 0);      /* bp += nb_ml */
        a64_lslv_x(&b, sM, 27, 30);
        a64_bic_w_reg(&b, sM, 0, sM);
        a64_lsrv_x(&b, 0, 0, 30);
        a64_ubfx_w(&b, 30, 16, 9, 10);
        a64_add_w_reg(&b, sM, sM, 30);         /* sM updated! */

        /* 4. Update sO */
        a64_and_w_maskbits(&b, 30, 17, 4);     /* w30 = nb_of */
        a64_add_x_reg(&b, bp, bp, 30, 0);      /* bp += nb_of */
        a64_lslv_x(&b, sO, 27, 30);
        a64_bic_w_reg(&b, sO, 0, sO);
        a64_ubfx_w(&b, 30, 17, 9, 10);
        a64_add_w_reg(&b, sO, sO, 30);         /* sO updated! */

        /* 5. Refill 64-bit window for extra bits (always <= 54 bits!) */
        a64_lsr_x_imm(&b, 0, bp, 3);
        emit_ldr_x_reg(&b, 0, 22, 0);
        a64_and_w_maskbits(&b, 30, bp, 3);
        a64_lsrv_x(&b, 0, 0, 30);

        /* 6. Extract ll = (e_ll >> 32) + extra(ll_ex) */
        a64_ubfx_w(&b, 30, 15, 4, 5);          /* w30 = ex_ll */
        a64_add_x_reg(&b, bp, bp, 30, 0);
        a64_lslv_x(&b, 28, 27, 30);
        a64_bic_w_reg(&b, 28, 0, 28);          /* w28 = ll_ev */
        a64_lsrv_x(&b, 0, 0, 30);
        a64_lsr_x_imm(&b, 15, 15, 32);         /* w15 = ll_base */
        a64_add_w_reg(&b, 15, 15, 28);         /* w15 = ll */

        /* 7. Extract ml = (e_ml >> 32) + extra(ml_ex) */
        a64_ubfx_w(&b, 30, 16, 4, 5);          /* w30 = ex_ml */
        a64_add_x_reg(&b, bp, bp, 30, 0);
        a64_lslv_x(&b, 28, 27, 30);
        a64_bic_w_reg(&b, 28, 0, 28);          /* w28 = ml_ev */
        a64_lsrv_x(&b, 0, 0, 30);
        a64_lsr_x_imm(&b, 16, 16, 32);         /* w16 = ml_base */
        a64_add_w_reg(&b, 16, 16, 28);         /* w16 = ml */

        emit_stp_w_off(&b, 15, 16, 1, m * 16); /* tile[m].ll, tile[m].ml */

        /* 8. Extract dist = (e_of >> 32) + extra(of_ex) and rep_code */
        a64_ubfx_w(&b, 30, 17, 4, 5);          /* w30 = ex_of */
        a64_add_x_reg(&b, bp, bp, 30, 0);
        a64_lslv_x(&b, 28, 27, 30);
        a64_bic_w_reg(&b, 28, 0, 28);          /* w28 = of_ev */
        a64_ubfx_w(&b, 15, 17, 19, 3);         /* w15 = rep_code (0..4) */
        a64_lsr_x_imm(&b, 17, 17, 32);         /* w17 = dist_base */
        a64_add_w_reg(&b, 17, 17, 28);         /* w17 = dist */

        emit_stp_w_off(&b, 17, 15, 1, m * 16 + 8); /* tile[m].dist, tile[m].rc */
    }

    a64_add_x_imm(&b, 1, 1, 64);               /* tile += 4 */
    a64_subs_x_imm(&b, 2, 2, 1);
    size_t back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, back, loop_top);

    /* Write back final states & bit positions to ctx */
    a64_ldr_x_imm(&b, 0, A64_SP, 80);          /* reload ctx */
    for (int m = 0; m < 4; m++) {
        a64_str_w_imm(&b, sl_r[m], 0, (uint16_t)(0  + m * 4));
        a64_str_w_imm(&b, sm_r[m], 0, (uint16_t)(16 + m * 4));
        a64_str_w_imm(&b, so_r[m], 0, (uint16_t)(32 + m * 4));
        a64_str_x_imm(&b, bp_r[m], 0, (uint16_t)(48 + m * 8));
    }

    size_t exit_lbl = a64_pos(&b);
    a64_patch_cbz(&b, early_exit, exit_lbl);

    a64_ldr_x_imm(&b, 30, A64_SP, 88);
    a64_ldp_x_off(&b, 27, 28, A64_SP, 64);
    a64_ldp_x_off(&b, 25, 26, A64_SP, 48);
    a64_ldp_x_off(&b, 23, 24, A64_SP, 32);
    a64_ldp_x_off(&b, 21, 22, A64_SP, 16);
    a64_ldp_x_post(&b, 19, 20, A64_SP, 112);
    a64_ret(&b);

    size_t bytes = 0;
    void *fn = a64_buf_finalize(&b, arena, &bytes);
    paca_arena_end_write(arena, fn, bytes);
    return (pf_jit_seq4_fn_t)fn;
}

/* ============================================================================
 * Kernel B: Upgraded 8-Way O0 tANS Micro-JIT (Single 64-bit STR X per 8 bytes!)
 * ABI: x0=states, x1=bp, x2=bitbuf, x3=out, x4=num_groups, x5=lut
 * ============================================================================ */
static pf_jit_tans8_o0_fn_t compile_tans8_o0_fast(paca_jit_arena_t *arena) {
    if (!arena) return NULL;
    a64_buf_t b;
    if (a64_buf_init(&b, arena, 256) != 0) return NULL;
    paca_arena_begin_write(arena);

    a64_stp_x_pre(&b, 19, 20, A64_SP, -112);
    a64_stp_x_off(&b, 21, 22, A64_SP, 16);
    a64_stp_x_off(&b, 23, 24, A64_SP, 32);
    a64_stp_x_off(&b, 25, 26, A64_SP, 48);
    a64_stp_x_off(&b, 27, 28, A64_SP, 64);
    a64_stp_x_off(&b, 0,  1,  A64_SP, 80);
    a64_str_x_imm(&b, 30, A64_SP, 96);

    size_t early_exit = a64_cbz_x_placeholder(&b, 4);

    a64_mov_x(&b, 27, 5);     /* x27 = lut */
    a64_movn_x(&b, 28, 0, 0); /* x28 = -1ULL */

    const int s_regs[8]  = {5, 6, 7, 8, 19, 20, 21, 22};
    const int bp_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    for (int i = 0; i < 8; i++) a64_ldr_x_imm(&b, bp_regs[i], 1, (uint16_t)(i * 8));
    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i],  0, (uint16_t)(i * 4));

    size_t loop_top = a64_pos(&b);

    /* Pack all 8 bytes into x0 via BFI, then emit ONE single 64-bit STR X! */
    for (int pair = 0; pair < 4; pair++) {
        int i0 = pair * 2;
        int i1 = pair * 2 + 1;
        int s0 = s_regs[i0], s1 = s_regs[i1];
        int b0 = bp_regs[i0], b1 = bp_regs[i1];

        a64_ldr_w_reg_lsl2(&b, 13, 27, s0);
        a64_ldr_w_reg_lsl2(&b, 14, 27, s1);
        a64_lsr_x_imm(&b, 15, b0, 3);
        a64_lsr_x_imm(&b, 16, b1, 3);
        a64_ldr_w_reg(&b, 15, 2, 15);
        a64_ldr_w_reg(&b, 16, 2, 16);

        if (i0 == 0) {
            a64_and_w_maskbits(&b, 0, 13, 8);
        } else {
            a64_bfi_x(&b, 0, 13, i0 * 8, 8);
        }
        a64_bfi_x(&b, 0, 14, i1 * 8, 8);

        a64_and_w_maskbits(&b, 17, b0, 3);
        a64_lsrv_w(&b, 15, 15, 17);
        a64_ubfx_w(&b, 17, 13, 8, 4);
        a64_add_x_reg(&b, b0, b0, 17, 0);
        a64_lslv_x(&b, 17, 28, 17);
        a64_bic_w_reg(&b, 15, 15, 17);
        a64_add_w_lsr(&b, s0, 15, 13, 16);

        a64_and_w_maskbits(&b, 17, b1, 3);
        a64_lsrv_w(&b, 16, 16, 17);
        a64_ubfx_w(&b, 17, 14, 8, 4);
        a64_add_x_reg(&b, b1, b1, 17, 0);
        a64_lslv_x(&b, 17, 28, 17);
        a64_bic_w_reg(&b, 16, 16, 17);
        a64_add_w_lsr(&b, s1, 16, 14, 16);
    }

    a64_str_x_post(&b, 0, 3, 8); /* Single 64-bit post-increment store! */
    a64_subs_x_imm(&b, 4, 4, 1);
    size_t back = a64_b_cond_placeholder(&b, A64_COND_NE);
    a64_patch_b_cond(&b, back, loop_top);

    a64_ldp_x_off(&b, 0, 1, A64_SP, 80);
    for (int i = 0; i < 8; i++) a64_str_w_imm(&b, s_regs[i],  0, (uint16_t)(i * 4));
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
    return (pf_jit_tans8_o0_fn_t)fn;
}

typedef struct {
    bool                inited;
    bool                ok;
    paca_jit_arena_t    arena;
    pf_jit_seq4_fn_t    fn_seq4;
    pf_jit_tans8_o0_fn_t fn_o0;
} pf_jit_rt_t;

static PACA_THREAD_LOCAL pf_jit_rt_t g_pf_jit;

static void pf_jit_init_once(void) {
    if (__builtin_expect(g_pf_jit.inited, 1)) return;
    g_pf_jit.inited = true;
    g_pf_jit.ok = false;
    if (paca_arena_init(&g_pf_jit.arena, 65536) != 0) return;
    g_pf_jit.fn_seq4 = compile_seq4_fused(&g_pf_jit.arena);
    g_pf_jit.fn_o0   = compile_tans8_o0_fast(&g_pf_jit.arena);
    if (g_pf_jit.fn_seq4 && g_pf_jit.fn_o0) {
        g_pf_jit.ok = true;
    }
}

pf_jit_seq4_fn_t pf_jit_get_seq4(void) {
    pf_jit_init_once();
    return g_pf_jit.ok ? g_pf_jit.fn_seq4 : pf_seq4_c_decode;
}

pf_jit_tans8_o0_fn_t pf_jit_get_tans8_o0(void) {
    pf_jit_init_once();
    return g_pf_jit.ok ? g_pf_jit.fn_o0 : NULL;
}

pf_jit_tans8_o1_fn_t pf_jit_get_tans8_o1(void) {
    return NULL; /* Uses paca_tans_decode_o1_cached directly */
}

#else

pf_jit_seq4_fn_t pf_jit_get_seq4(void) { return pf_seq4_c_decode; }
pf_jit_tans8_o0_fn_t pf_jit_get_tans8_o0(void) { return NULL; }
pf_jit_tans8_o1_fn_t pf_jit_get_tans8_o1(void) { return NULL; }

#endif
