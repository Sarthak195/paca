#include "paca_internal.h"

#include <math.h>
#include <stdlib.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include "jit_compiler.h"
#define PACA_HAVE_JIT 1
#else
#define PACA_HAVE_JIT 0
#endif

/* ============================================================================
 * Thread-Local Fallback LUTs, Reusable Encoder Scratch & Persistent Micro-JIT
 *
 * Shift-16 LUT layout (32-bit entry):
 *   bits  0..7 : sym (0..255)
 *   bits  8..11: nb  (0..10)
 *   bits 16..31: next_state_base = (next_cl << table_log) | base
 *                Supports up to 64 clusters x 512 (32,768 = 15 bits) with zero overflow!
 * Dynamic `lut` pointer passed in x5 (O0) / x6 (O1) -> ZERO memcpy on table reuse!
 * ============================================================================ */

static _Thread_local uint32_t g_tans_lut_o0[1024]                          __attribute__((aligned(64)));
static _Thread_local uint32_t g_tans_lut_o1[PACA_TANS_MAX_CLUSTERS * 512u] __attribute__((aligned(64)));

typedef struct {
    uint16_t *bvals;
    uint8_t  *blens;
    size_t    lane_cap;
    uint8_t  *payload;
    size_t    payload_cap;
} tans_enc_scratch_t;

static _Thread_local tans_enc_scratch_t g_enc_scr;

static bool ensure_enc_scratch(size_t need_lane, size_t need_pay) {
    if (need_lane > g_enc_scr.lane_cap) {
        size_t nc = need_lane + 4096u;
        uint16_t *bv = (uint16_t *)realloc(g_enc_scr.bvals, nc * sizeof(uint16_t));
        if (!bv) return false;
        g_enc_scr.bvals = bv;
        uint8_t *bl = (uint8_t *)realloc(g_enc_scr.blens, nc);
        if (!bl) return false;
        g_enc_scr.blens = bl;
        g_enc_scr.lane_cap = nc;
    }
    if (need_pay > g_enc_scr.payload_cap) {
        size_t nc = need_pay + 16384u;
        uint8_t *p = (uint8_t *)realloc(g_enc_scr.payload, nc);
        if (!p) return false;
        g_enc_scr.payload = p;
        g_enc_scr.payload_cap = nc;
    }
    return true;
}

#if PACA_HAVE_JIT

/* Dynamic-LUT O0 8-way tANS: (x0=states, x1=bp, x2=bitbuf, x3=out, x4=count, x5=lut) */
typedef void (*paca_tans8_o0_dyn_fn_t)(uint32_t *states,
                                       uint64_t *bit_pos,
                                       const uint8_t *bitbuf,
                                       uint8_t *out,
                                       size_t count,
                                       const uint32_t *lut);

/* Dynamic-LUT Strided O1 8-way tANS: (x0=states, x1=bp, x2=bitbuf, x3=out, x4=count, x5=stride, x6=lut) */
typedef void (*paca_tans8_o1_dyn_fn_t)(uint32_t *states,
                                       uint64_t *bit_pos,
                                       const uint8_t *bitbuf,
                                       uint8_t *out,
                                       size_t count,
                                       size_t stride,
                                       const uint32_t *lut);

static paca_tans8_o0_dyn_fn_t compile_tans8_o0_dyn(paca_jit_arena_t *arena) {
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

    a64_mov_x(&b, 27, 5); /* x27 = lut (saved BEFORE loading states into w5..w8!) */
    a64_movn_x(&b, 28, 0, 0); /* x28 = -1ULL */

    const int s_regs[8]  = {5, 6, 7, 8, 19, 20, 21, 22};
    const int bp_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    for (int i = 0; i < 8; i++) a64_ldr_x_imm(&b, bp_regs[i], 1, (uint16_t)(i * 8));
    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i],  0, (uint16_t)(i * 4));

    size_t loop_top = a64_pos(&b);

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

        a64_strb_w_imm(&b, 13, 3, (uint16_t)i0);
        a64_strb_w_imm(&b, 14, 3, (uint16_t)i1);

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

    a64_add_x_imm(&b, 3, 3, 8);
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
    return (paca_tans8_o0_dyn_fn_t)fn;
}

static paca_tans8_o1_dyn_fn_t compile_tans8_o1_dyn(paca_jit_arena_t *arena) {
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

    /* Save lut (x6) -> x27 and stride (x5) -> x1 BEFORE loading states into w5..w8! */
    a64_mov_x(&b, 27, 6);                   /* x27 = lut */
    a64_mov_x(&b, 1, 5);                    /* x1 = stride */
    a64_add_x_reg(&b, 30, 1, 1, 0);         /* x30 = 2 * stride */

    const int s_regs[8]  = {5, 6, 7, 8, 19, 20, 21, 22};
    const int bp_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    a64_ldr_x_imm(&b, 13, A64_SP, 88);      /* orig x1 = bp */
    for (int i = 0; i < 8; i++) a64_ldr_x_imm(&b, bp_regs[i], 13, (uint16_t)(i * 8));
    for (int i = 0; i < 8; i++) a64_ldr_w_imm(&b, s_regs[i],  0,  (uint16_t)(i * 4));

    a64_add_x_reg(&b, 0, 3, 1, 2);          /* x0 = out + 4 * stride */
    a64_movn_x(&b, 28, 0, 0);               /* x28 = -1ULL */

    size_t loop_top = a64_pos(&b);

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

        int base0 = (i0 < 4) ? 3 : 0;
        if ((i0 & 3) == 0) {
            a64_strb_w_imm(&b, 13, base0, 0);
            a64_strb_w_reg(&b, 14, base0, 1);
        } else {
            a64_strb_w_reg(&b, 13, base0, 30);
            a64_add_x_reg(&b, 17, 30, 1, 0);
            a64_strb_w_reg(&b, 14, base0, 17);
        }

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

    a64_add_x_imm(&b, 3, 3, 1);
    a64_add_x_imm(&b, 0, 0, 1);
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
    return (paca_tans8_o1_dyn_fn_t)fn;
}

typedef struct {
    bool                   inited;
    bool                   available;
    paca_jit_arena_t       tans_arena;
    paca_tans8_o0_dyn_fn_t fn_o0;
    paca_tans8_o1_dyn_fn_t fn_o1;
    paca_jit_arena_t       col16_arena;
    bool                   col16_valid;
    uint8_t                col16_filters[16];
    paca_col_inv_fn_t      col16_fn;
} paca_jit_rt_t;

static _Thread_local paca_jit_rt_t g_jit_rt;

static void ensure_jit_rt(void) {
    if (__builtin_expect(g_jit_rt.inited, 1)) return;
    g_jit_rt.inited = true;
    g_jit_rt.available = false;

    if (paca_arena_init(&g_jit_rt.tans_arena, 65536) != 0) return;
    if (paca_arena_init(&g_jit_rt.col16_arena, 16384) != 0) {
        paca_arena_destroy(&g_jit_rt.tans_arena);
        return;
    }

    g_jit_rt.fn_o0 = compile_tans8_o0_dyn(&g_jit_rt.tans_arena);
    g_jit_rt.fn_o1 = compile_tans8_o1_dyn(&g_jit_rt.tans_arena);

    if (g_jit_rt.fn_o0 && g_jit_rt.fn_o1) {
        g_jit_rt.available = true;
    }
}

paca_col16_inv_fn_t paca_jit_get_col16_inv(const uint8_t filters[16]) {
    ensure_jit_rt();
    if (!g_jit_rt.available) return NULL;
    if (g_jit_rt.col16_valid && memcmp(g_jit_rt.col16_filters, filters, 16) == 0) {
        return g_jit_rt.col16_fn;
    }
    paca_arena_reset(&g_jit_rt.col16_arena);
    paca_col_inv_fn_t fn = paca_jit_compile_col16_inv(&g_jit_rt.col16_arena, filters, NULL);
    if (fn) {
        memcpy(g_jit_rt.col16_filters, filters, 16);
        g_jit_rt.col16_fn = fn;
        g_jit_rt.col16_valid = true;
    }
    return fn;
}

#else

paca_col16_inv_fn_t paca_jit_get_col16_inv(const uint8_t filters[16]) {
    (void)filters;
    return NULL;
}

#endif

/* ============================================================================
 * L1D Conflict-Free 8-Stripe Length Helper (Avoids Apple M4 16 KiB/Way Aliasing)
 * ============================================================================ */

static inline size_t tans_o1_stripe_len(size_t len) {
    size_t sl = len >> 3;
    if (sl >= 4096u) {
        size_t rem8k = sl & 8191u;
        if (rem8k < 128u || rem8k > 8064u) {
            sl -= 160u;
        }
    }
    return sl;
}

/* ============================================================================
 * Frequency Normalization & Exact Quantized Bit Estimator
 * ============================================================================ */

static uint32_t tans_normalize_counts(const uint32_t *counts, uint32_t max_sym,
                                      int table_log, uint16_t *freqs, uint8_t *single_sym) {
    const uint32_t M = 1u << table_log;
    uint64_t total_cnt = 0;
    uint32_t active = 0;
    uint8_t last_s = 0;

    for (uint32_t s = 0; s < max_sym; s++) {
        freqs[s] = 0;
        if (counts[s] > 0) {
            total_cnt += counts[s];
            active++;
            last_s = (uint8_t)s;
        }
    }
    if (active == 0) {
        if (single_sym) *single_sym = 0;
        return 0;
    }
    if (active == 1) {
        if (single_sym) *single_sym = last_s;
        freqs[last_s] = (uint16_t)M;
        return 1;
    }

    uint32_t sum = 0;
    for (uint32_t s = 0; s < max_sym; s++) {
        if (counts[s] > 0) {
            uint32_t f = (uint32_t)(((uint64_t)counts[s] * M + (total_cnt >> 1)) / total_cnt);
            if (f == 0) f = 1;
            if (f >= M) f = M - 1;
            freqs[s] = (uint16_t)f;
            sum += f;
        }
    }

    while (sum > M) {
        int best = -1;
        uint32_t best_f = 1;
        for (uint32_t s = 0; s < max_sym; s++) {
            if (freqs[s] > best_f) {
                best_f = freqs[s];
                best = (int)s;
            }
        }
        if (best < 0) break;
        freqs[best]--;
        sum--;
    }
    while (sum < M) {
        int best = -1;
        uint32_t best_c = 0;
        for (uint32_t s = 0; s < max_sym; s++) {
            if (counts[s] > best_c && freqs[s] < M - 1) {
                best_c = counts[s];
                best = (int)s;
            }
        }
        if (best < 0) {
            for (uint32_t s = 0; s < max_sym; s++) {
                if (freqs[s] > 0 && freqs[s] < M - 1) {
                    best = (int)s;
                    break;
                }
            }
        }
        if (best < 0) break;
        freqs[best]++;
        sum++;
    }
    return active;
}

double paca_tans_estimate_bits(const uint32_t *counts, uint32_t max_sym,
                               int table_log, float *out_costs) {
    uint16_t freqs[256];
    uint8_t ssym = 0;
    uint32_t active = tans_normalize_counts(counts, max_sym, table_log, freqs, &ssym);
    const double M = (double)(1u << table_log);

    if (active == 0) {
        if (out_costs) {
            for (uint32_t s = 0; s < max_sym; s++) out_costs[s] = 12.0f;
        }
        return 8.0;
    }
    if (active == 1) {
        if (out_costs) {
            for (uint32_t s = 0; s < max_sym; s++) out_costs[s] = (s == ssym) ? 0.01f : 14.0f;
        }
        return 16.0;
    }

    double bits = 240.0 + (double)active * 5.8;
    for (uint32_t s = 0; s < max_sym; s++) {
        if (freqs[s] > 0) {
            double c = -log2((double)freqs[s] / M);
            bits += (double)counts[s] * c;
            if (out_costs) out_costs[s] = (float)c;
        } else if (out_costs) {
            out_costs[s] = (float)table_log + 3.0f;
        }
    }
    return bits;
}

/* ============================================================================
 * Compact Bit-Packed Frequency Table Serialization + Direct Shift-16 LUT Build
 * ============================================================================ */

static void write_freq_table_bits(paca_bitwriter_t *bw, const uint16_t *freqs,
                                  uint32_t max_sym, int table_log) {
    uint32_t groups = (max_sym + 31u) >> 5;
    uint32_t gmask = 0;
    uint32_t smask[8] = {0};
    uint16_t active_freqs[256];
    uint32_t nz = 0;

    for (uint32_t s = 0; s < max_sym; s++) {
        if (freqs[s] > 0) {
            uint32_t g = s >> 5;
            gmask |= (1u << g);
            smask[g] |= (1u << (s & 31u));
            active_freqs[nz++] = freqs[s];
        }
    }

    paca_bw_put(bw, gmask, (int)groups);
    for (uint32_t g = 0; g < groups; g++) {
        if (gmask & (1u << g)) {
            uint32_t rem = max_sym - (g << 5);
            int width = (rem >= 32u) ? 32 : (int)rem;
            if (width <= 16) {
                paca_bw_put(bw, smask[g], width);
            } else {
                paca_bw_put(bw, smask[g] & 0xFFFFu, 16);
                paca_bw_put(bw, smask[g] >> 16, width - 16);
            }
        }
    }

    for (uint32_t i = 0; i + 1 < nz; i++) {
        uint32_t v = (uint32_t)active_freqs[i] - 1u;
        if (v < 4u) {
            paca_bw_put(bw, 0u, 2);
            paca_bw_put(bw, v, 2);
        } else if (v < 20u) {
            paca_bw_put(bw, 1u, 2);
            paca_bw_put(bw, v - 4u, 4);
        } else if (v < 84u) {
            paca_bw_put(bw, 2u, 2);
            paca_bw_put(bw, v - 20u, 6);
        } else {
            paca_bw_put(bw, 3u, 2);
            paca_bw_put(bw, v, table_log);
        }
    }
}

/* Fused frequency table reader + branchless __builtin_clz Shift-16 LUT builder */
static bool read_and_build_dec_lut(paca_bitreader_t *br, uint32_t max_sym,
                                   int table_log, const uint8_t *cmap,
                                   uint32_t *dec_lut) {
    const uint32_t M = 1u << table_log;
    const uint32_t mask = M - 1u;
    const uint32_t step = (M >> 1) + (M >> 3) + 3u;
    const int clz_bias = 31 - table_log;

    uint32_t groups = (max_sym + 31u) >> 5;
    uint32_t gmask = paca_br_get(br, (int)groups);
    if (br->overread) return false;

    uint8_t active_syms[256];
    uint32_t nz = 0;

    for (uint32_t g = 0; g < groups; g++) {
        if (!(gmask & (1u << g))) continue;
        uint32_t rem = max_sym - (g << 5);
        int width = (rem >= 32u) ? 32 : (int)rem;
        uint32_t m = 0;
        if (width <= 16) {
            m = paca_br_get(br, width);
        } else {
            uint32_t lo = paca_br_get(br, 16);
            uint32_t hi = paca_br_get(br, width - 16);
            m = lo | (hi << 16);
        }
        if (br->overread) return false;
        while (m) {
            int bit = __builtin_ctz(m);
            m &= m - 1u;
            uint32_t sym = (g << 5) + (uint32_t)bit;
            if (sym < max_sym && nz < 256) active_syms[nz++] = (uint8_t)sym;
        }
    }

    if (nz < 2 || nz > max_sym) return false;

    uint8_t  slot_sym[1024];
    uint16_t occ[256];
    uint32_t pos = 0;
    uint32_t sum = 0;

    for (uint32_t i = 0; i < nz; i++) {
        uint32_t f;
        if (i + 1 < nz) {
            uint32_t tag = paca_br_get(br, 2);
            uint32_t v;
            if (tag == 0u)      v = paca_br_get(br, 2);
            else if (tag == 1u) v = 4u + paca_br_get(br, 4);
            else if (tag == 2u) v = 20u + paca_br_get(br, 6);
            else                v = paca_br_get(br, table_log);
            if (br->overread) return false;
            f = v + 1u;
            if (f >= M || sum + f >= M) return false;
            sum += f;
        } else {
            f = M - sum;
            if (f == 0 || f >= M) return false;
        }
        uint8_t sym = active_syms[i];
        occ[sym] = (uint16_t)f;
        uint32_t k = 0;
        for (; k + 4 <= f; k += 4) {
            slot_sym[pos] = sym; pos = (pos + step) & mask;
            slot_sym[pos] = sym; pos = (pos + step) & mask;
            slot_sym[pos] = sym; pos = (pos + step) & mask;
            slot_sym[pos] = sym; pos = (pos + step) & mask;
        }
        for (; k < f; k++) {
            slot_sym[pos] = sym; pos = (pos + step) & mask;
        }
    }

    if (!cmap) {
        for (uint32_t x = 0; x < M; x++) {
            uint8_t s = slot_sym[x];
            uint32_t v = occ[s]++;
            uint32_t nb = (uint32_t)(__builtin_clz(v) - clz_bias);
            uint32_t base = (v << nb) - M;
            dec_lut[x] = (base << 16) | (nb << 8) | (uint32_t)s;
        }
    } else {
        for (uint32_t x = 0; x < M; x++) {
            uint8_t s = slot_sym[x];
            uint32_t v = occ[s]++;
            uint32_t nb = (uint32_t)(__builtin_clz(v) - clz_bias);
            uint32_t base = (v << nb) - M;
            uint32_t ncl = (uint32_t)cmap[s];
            dec_lut[x] = (((ncl << table_log) | base) << 16) | (nb << 8) | (uint32_t)s;
        }
    }
    return true;
}

/* ============================================================================
 * Fast O(M) Static tANS Encoder Table Builder
 * ============================================================================ */

typedef paca_tans_enc_tbl_t tans_enc_tbl_t;

static _Thread_local tans_enc_tbl_t g_enc_tbls[PACA_TANS_MAX_CLUSTERS];
static _Thread_local tans_enc_tbl_t g_enc_tbl_o0;

static float g_log2_tbl[1025];
static bool  g_log2_ready = false;

static inline void ensure_log2_tbl(void) {
    if (__builtin_expect(g_log2_ready, 1)) return;
    g_log2_tbl[0] = 0.0f;
    for (int i = 1; i <= 1024; i++) g_log2_tbl[i] = (float)log2((double)i);
    g_log2_ready = true;
}

static void tans_build_enc_table(const uint16_t *freqs, uint32_t max_sym,
                                 int table_log, tans_enc_tbl_t *et) {
    const uint32_t M = 1u << table_log;
    const uint32_t mask = M - 1u;
    const uint32_t step = (M >> 1) + (M >> 3) + 3u;
    const int clz_bias = 31 - table_log;

    uint8_t slot_sym[1024];
    uint16_t occ[256];
    uint32_t pos = 0;
    uint16_t off = 0;

    for (uint32_t s = 0; s < max_sym; s++) {
        uint32_t f = freqs[s];
        et->freq[s] = (uint16_t)f;
        et->sym_off[s] = off;
        et->sym_base[s] = (int16_t)((int32_t)off - (int32_t)f);
        occ[s] = (uint16_t)f;
        if (f > 0) {
            uint8_t mnb = (uint8_t)(__builtin_clz(f) - clz_bias);
            et->max_nb[s] = mnb;
            et->split_st[s] = (uint16_t)((f << mnb) - M);
            for (uint32_t k = 0; k < f; k++) {
                slot_sym[pos] = (uint8_t)s;
                pos = (pos + step) & mask;
            }
            off = (uint16_t)(off + f);
        } else {
            et->max_nb[s] = 0;
            et->split_st[s] = 0;
        }
    }

    for (uint32_t x = 0; x < M; x++) {
        uint8_t s = slot_sym[x];
        uint32_t v = occ[s]++;
        et->sym_x[(int32_t)et->sym_base[s] + (int32_t)v] = (uint16_t)x;
    }
}

static inline uint16_t tans_enc_step(const tans_enc_tbl_t *et, int table_log,
                                     uint16_t st, uint8_t sym,
                                     uint16_t *out_bv, uint8_t *out_nb) {
    const uint32_t M = 1u << table_log;
    uint32_t nb = (uint32_t)et->max_nb[sym] - (uint32_t)(st < et->split_st[sym]);
    uint32_t v = (M + (uint32_t)st) >> nb;
    *out_bv = (uint16_t)(st & ((1u << nb) - 1u));
    *out_nb = (uint8_t)nb;
    return et->sym_x[(int32_t)et->sym_base[sym] + (int32_t)v];
}

static inline uint16_t tans_enc_step_pk(const tans_enc_tbl_t *et, uint32_t M,
                                        uint16_t st, uint8_t sym, uint16_t *out_pk) {
    uint32_t nb = (uint32_t)et->max_nb[sym] - (uint32_t)(st < et->split_st[sym]);
    uint32_t v = (M + (uint32_t)st) >> nb;
    *out_pk = (uint16_t)((nb << 12) | ((uint32_t)st & ((1u << nb) - 1u)));
    return et->sym_x[(int32_t)et->sym_base[sym] + (int32_t)v];
}

/* Safe C fallback for 8-way static tANS (Shift-16 layout) */
static void tans8_c_decode(const uint32_t *lut, bool striped,
                           uint32_t states[8], uint64_t bp[8],
                           const uint8_t *bitbuf, uint8_t *out,
                           size_t count, size_t stride) {
    if (count == 0) return;
    if (!striped) {
        uint8_t *op = out;
        for (size_t g = 0; g < count; g++) {
            for (int m = 0; m < 8; m++) {
                uint32_t e = lut[states[m]];
                op[m] = (uint8_t)e;
                uint32_t raw;
                memcpy(&raw, bitbuf + (bp[m] >> 3), 4);
                raw >>= (bp[m] & 7u);
                uint32_t nb = (e >> 8) & 15u;
                bp[m] += nb;
                states[m] = (raw & ((1u << nb) - 1u)) + (e >> 16);
            }
            op += 8;
        }
    } else {
        for (size_t g = 0; g < count; g++) {
            for (int m = 0; m < 8; m++) {
                uint32_t e = lut[states[m]];
                out[(size_t)m * stride + g] = (uint8_t)e;
                uint32_t raw;
                memcpy(&raw, bitbuf + (bp[m] >> 3), 4);
                raw >>= (bp[m] & 7u);
                uint32_t nb = (e >> 8) & 15u;
                bp[m] += nb;
                states[m] = (raw & ((1u << nb) - 1u)) + (e >> 16);
            }
        }
    }
}

static inline bool tans_dec_step_safe(const uint32_t *lut, uint32_t *state,
                                      uint64_t *bp, uint64_t end_bit,
                                      const uint8_t *bitbuf, size_t bitbuf_len,
                                      uint8_t *out_sym) {
    uint32_t e = lut[*state];
    uint32_t nb = (e >> 8) & 15u;
    uint64_t cur = *bp;
    if (cur + nb > end_bit) return false;
    uint32_t bits = 0;
    if (nb > 0) {
        size_t byte_off = (size_t)(cur >> 3);
        uint32_t raw = 0;
        if (byte_off + 4 <= bitbuf_len) {
            memcpy(&raw, bitbuf + byte_off, 4);
        } else {
            for (size_t k = 0; k < 4 && byte_off + k < bitbuf_len; k++) {
                raw |= ((uint32_t)bitbuf[byte_off + k]) << (k * 8);
            }
        }
        bits = (raw >> (cur & 7u)) & ((1u << nb) - 1u);
    }
    *bp = cur + nb;
    *state = bits + (e >> 16);
    *out_sym = (uint8_t)e;
    return true;
}

static inline bool check_lane_zero_pad(const uint8_t *bitbuf, uint64_t end_bit) {
    uint32_t rem = (uint32_t)(end_bit & 7u);
    if (rem == 0) return true;
    return (bitbuf[end_bit >> 3] >> rem) == 0;
}

static size_t pack_lane_bits(const uint16_t *bvals, const uint8_t *blens, size_t count,
                             uint8_t *dst, size_t cap, uint64_t *out_bits) {
    uint64_t acc = 0;
    int cnt = 0;
    size_t pos = 0;

    if (__builtin_expect(cap >= ((count * 10u + 7u) >> 3) + 8u, 1)) {
        for (size_t i = 0; i < count; i++) {
            uint32_t nb = blens[i];
            acc |= ((uint64_t)bvals[i]) << cnt;
            cnt += (int)nb;
            if (cnt >= 32) {
                paca_write_le32(dst + pos, (uint32_t)acc);
                pos += 4;
                acc >>= 32;
                cnt -= 32;
            }
        }
        *out_bits = (uint64_t)pos * 8u + (uint64_t)cnt;
        while (cnt >= 8) { dst[pos++] = (uint8_t)(acc & 0xFFu); acc >>= 8; cnt -= 8; }
        if (cnt > 0) dst[pos++] = (uint8_t)(acc & 0xFFu);
        return pos;
    }

    uint64_t total_bits = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t nb = blens[i];
        acc |= ((uint64_t)bvals[i]) << cnt;
        cnt += (int)nb;
        total_bits += nb;
        while (cnt >= 8) {
            if (pos >= cap) return PACA_ERROR;
            dst[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            cnt -= 8;
        }
    }
    if (cnt > 0) {
        if (pos >= cap) return PACA_ERROR;
        dst[pos++] = (uint8_t)(acc & 0xFFu);
    }
    *out_bits = total_bits;
    return pos;
}

static size_t pack_lane_bits_pk(const uint16_t * restrict pk, size_t count,
                                uint8_t * restrict dst, size_t cap, uint64_t *out_bits) {
    uint64_t acc = 0;
    int cnt = 0;
    size_t pos = 0;

    if (__builtin_expect(cap >= ((count * 10u + 7u) >> 3) + 8u, 1)) {
        size_t i = 0;
        for (; i + 4u <= count; i += 4u) {
            uint32_t p0 = pk[i + 0];
            acc |= (uint64_t)(p0 & 0x0FFFu) << cnt; cnt += (int)(p0 >> 12);
            uint32_t p1 = pk[i + 1];
            acc |= (uint64_t)(p1 & 0x0FFFu) << cnt; cnt += (int)(p1 >> 12);
            if (cnt >= 32) {
                paca_write_le32(dst + pos, (uint32_t)acc);
                pos += 4; acc >>= 32; cnt -= 32;
            }
            uint32_t p2 = pk[i + 2];
            acc |= (uint64_t)(p2 & 0x0FFFu) << cnt; cnt += (int)(p2 >> 12);
            uint32_t p3 = pk[i + 3];
            acc |= (uint64_t)(p3 & 0x0FFFu) << cnt; cnt += (int)(p3 >> 12);
            if (cnt >= 32) {
                paca_write_le32(dst + pos, (uint32_t)acc);
                pos += 4; acc >>= 32; cnt -= 32;
            }
        }
        for (; i < count; i++) {
            uint32_t p = pk[i];
            acc |= (uint64_t)(p & 0x0FFFu) << cnt; cnt += (int)(p >> 12);
            if (cnt >= 32) {
                paca_write_le32(dst + pos, (uint32_t)acc);
                pos += 4; acc >>= 32; cnt -= 32;
            }
        }
        *out_bits = (uint64_t)pos * 8u + (uint64_t)cnt;
        while (cnt >= 8) { dst[pos++] = (uint8_t)(acc & 0xFFu); acc >>= 8; cnt -= 8; }
        if (cnt > 0) dst[pos++] = (uint8_t)(acc & 0xFFu);
        return pos;
    }

    uint64_t total_bits = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t p = pk[i];
        uint32_t nb = p >> 12;
        acc |= (uint64_t)(p & 0x0FFFu) << cnt;
        cnt += (int)nb;
        total_bits += nb;
        while (cnt >= 8) {
            if (pos >= cap) return PACA_ERROR;
            dst[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            cnt -= 8;
        }
    }
    if (cnt > 0) {
        if (pos >= cap) return PACA_ERROR;
        dst[pos++] = (uint8_t)(acc & 0xFFu);
    }
    *out_bits = total_bits;
    return pos;
}

/* ============================================================================
 * Order-0 8-Way Static tANS Codec (Cross-Block Table Reuse + Zero-Copy JIT!)
 * ============================================================================ */

size_t paca_tans_encode_o0_cached(const uint8_t *in, size_t len, uint32_t max_sym,
                                  int table_log, paca_tans_o0_cache_t *cache,
                                  uint8_t *dst, size_t dst_cap) {
    if (len == 0) {
        if (dst_cap < 1) return PACA_ERROR;
        dst[0] = 0;
        return 1;
    }

    uint32_t counts[256] = {0};
    if (len >= 256u) {
        uint32_t c0[256] = {0}, c1[256] = {0}, c2[256] = {0}, c3[256] = {0};
        size_t i = 0;
        for (; i + 4u <= len; i += 4u) {
            c0[in[i + 0]]++;
            c1[in[i + 1]]++;
            c2[in[i + 2]]++;
            c3[in[i + 3]]++;
        }
        for (; i < len; i++) c0[in[i]]++;
        for (uint32_t s = 0; s < max_sym; s++) counts[s] = c0[s] + c1[s] + c2[s] + c3[s];
    } else {
        for (size_t i = 0; i < len; i++) counts[in[i]]++;
    }

    if (table_log != 9 && table_log != 10) table_log = 10;
    uint16_t freqs[256];
    uint8_t single_sym = 0;
    uint32_t active = tans_normalize_counts(counts, max_sym, table_log, freqs, &single_sym);
    if (active == 1) {
        if (dst_cap < 2) return PACA_ERROR;
        dst[0] = 0;
        dst[1] = single_sym;
        return 2;
    }

    if (len < 48) {
        if (dst_cap < 1 + len) return PACA_ERROR;
        dst[0] = 1;
        memcpy(dst + 1, in, len);
        return 1 + len;
    }

    /* Check cross-block table reuse (mode 4: zero table bytes, zero LUT rebuild!) */
    bool reuse = false;
    if (cache && cache->valid && cache->max_sym == max_sym) {
        bool covered = true;
        for (uint32_t s = 0; s < max_sym; s++) {
            if (counts[s] > 0 && cache->freqs[s] == 0) { covered = false; break; }
        }
        if (covered) {
            ensure_log2_tbl();
            float tnew = (float)table_log;
            float told = (float)cache->table_log;
            float bits_new = 16.0f + (float)active * 5.5f;
            float bits_old = 0.0f;
            for (uint32_t s = 0; s < max_sym; s++) {
                uint32_t cnt = counts[s];
                if (cnt > 0) {
                    float fc = (float)cnt;
                    bits_new += fc * (tnew - g_log2_tbl[freqs[s]]);
                    bits_old += fc * (told - g_log2_tbl[cache->freqs[s]]);
                }
            }
            if (bits_old <= bits_new + 16.0f) {
                reuse = true;
            }
        }
    }

    int use_tlog = reuse ? cache->table_log : table_log;
    const uint16_t *use_freqs = reuse ? cache->freqs : freqs;

    tans_enc_tbl_t *et = &g_enc_tbl_o0;
    tans_build_enc_table(use_freqs, max_sym, use_tlog, et);

    uint8_t tbl_buf[512];
    size_t tbl_bytes = 0;
    if (!reuse) {
        paca_bitwriter_t bw;
        paca_bw_init(&bw, tbl_buf, sizeof(tbl_buf));
        write_freq_table_bits(&bw, freqs, max_sym, table_log);
        tbl_bytes = paca_bw_finish(&bw);
        if (bw.overflow) return PACA_ERROR;
    }

    size_t groups = len >> 3;
    size_t rem = len & 7u;
    size_t lstride = groups + 1u;
    size_t payload_cap = (len * (size_t)use_tlog) / 8 + 128;
    if (!ensure_enc_scratch(8u * lstride, payload_cap)) return PACA_ERROR;

    uint16_t *pk_all  = g_enc_scr.bvals;
    uint8_t  *payload = g_enc_scr.payload;

    uint16_t st0 = 0, st1 = 0, st2 = 0, st3 = 0, st4 = 0, st5 = 0, st6 = 0, st7 = 0;
    const uint32_t M_enc = 1u << use_tlog;

    uint16_t *p0 = pk_all + 0u * lstride;
    uint16_t *p1 = pk_all + 1u * lstride;
    uint16_t *p2 = pk_all + 2u * lstride;
    uint16_t *p3 = pk_all + 3u * lstride;
    uint16_t *p4 = pk_all + 4u * lstride;
    uint16_t *p5 = pk_all + 5u * lstride;
    uint16_t *p6 = pk_all + 6u * lstride;
    uint16_t *p7 = pk_all + 7u * lstride;

    if (rem > 0u) {
        const uint8_t *tail = in + groups * 8u;
        if (rem > 0u) st0 = tans_enc_step_pk(et, M_enc, st0, tail[0], &p0[groups]);
        if (rem > 1u) st1 = tans_enc_step_pk(et, M_enc, st1, tail[1], &p1[groups]);
        if (rem > 2u) st2 = tans_enc_step_pk(et, M_enc, st2, tail[2], &p2[groups]);
        if (rem > 3u) st3 = tans_enc_step_pk(et, M_enc, st3, tail[3], &p3[groups]);
        if (rem > 4u) st4 = tans_enc_step_pk(et, M_enc, st4, tail[4], &p4[groups]);
        if (rem > 5u) st5 = tans_enc_step_pk(et, M_enc, st5, tail[5], &p5[groups]);
        if (rem > 6u) st6 = tans_enc_step_pk(et, M_enc, st6, tail[6], &p6[groups]);
    }

    /* 8-Way Simultaneous ILP Backward Encode (breaks serial tANS latency chain on M4!) */
    for (size_t g = groups; g-- > 0;) {
        const uint8_t *ig = in + g * 8u;
        st0 = tans_enc_step_pk(et, M_enc, st0, ig[0], &p0[g]);
        st1 = tans_enc_step_pk(et, M_enc, st1, ig[1], &p1[g]);
        st2 = tans_enc_step_pk(et, M_enc, st2, ig[2], &p2[g]);
        st3 = tans_enc_step_pk(et, M_enc, st3, ig[3], &p3[g]);
        st4 = tans_enc_step_pk(et, M_enc, st4, ig[4], &p4[g]);
        st5 = tans_enc_step_pk(et, M_enc, st5, ig[5], &p5[g]);
        st6 = tans_enc_step_pk(et, M_enc, st6, ig[6], &p6[g]);
        st7 = tans_enc_step_pk(et, M_enc, st7, ig[7], &p7[g]);
    }

    uint16_t init_states[8] = {st0, st1, st2, st3, st4, st5, st6, st7};
    uint64_t lane_bits[8];
    size_t pay_pos = 0;

    for (int m = 0; m < 8; m++) {
        size_t lcnt = groups + ((size_t)m < rem ? 1u : 0u);
        size_t nb_bytes = pack_lane_bits_pk(pk_all + (size_t)m * lstride, lcnt,
                                            payload + pay_pos, payload_cap - pay_pos, &lane_bits[m]);
        if (nb_bytes == PACA_ERROR) return PACA_ERROR;
        pay_pos += nb_bytes;
    }

    uint8_t lbits_buf[80];
    size_t lbits_len = 0;
    for (int m = 0; m < 8; m++) {
        size_t w = paca_uvarint_write(lbits_buf + lbits_len, sizeof(lbits_buf) - lbits_len, lane_bits[m]);
        if (w == 0) return PACA_ERROR;
        lbits_len += w;
    }

    size_t hdr_tbl = reuse ? 0u : (2u + tbl_bytes);
    size_t tans_total = 1u + hdr_tbl + 16u + lbits_len + pay_pos;
    if (tans_total >= 1u + len) {
        if (dst_cap < 1u + len) return PACA_ERROR;
        dst[0] = 1;
        memcpy(dst + 1, in, len);
        return 1u + len;
    }
    if (dst_cap < tans_total) return PACA_ERROR;

    size_t pos = 0;
    if (reuse) {
        dst[pos++] = 4u;
    } else {
        dst[pos++] = (table_log == 10) ? 2u : 3u;
        paca_write_le16(dst + pos, (uint16_t)tbl_bytes); pos += 2;
        memcpy(dst + pos, tbl_buf, tbl_bytes); pos += tbl_bytes;
        if (cache) {
            cache->valid     = true;
            cache->table_log = table_log;
            cache->max_sym   = max_sym;
            memcpy(cache->freqs, freqs, max_sym * sizeof(uint16_t));
        }
    }
    for (int m = 0; m < 8; m++) {
        paca_write_le16(dst + pos, init_states[m]); pos += 2;
    }
    memcpy(dst + pos, lbits_buf, lbits_len); pos += lbits_len;
    memcpy(dst + pos, payload, pay_pos); pos += pay_pos;
    return pos;
}

size_t paca_tans_encode_o0(const uint8_t *in, size_t len, uint32_t max_sym,
                           int table_log, uint8_t *dst, size_t dst_cap) {
    return paca_tans_encode_o0_cached(in, len, max_sym, table_log, NULL, dst, dst_cap);
}

size_t paca_tans_decode_o0_cached(const uint8_t *src, size_t src_len, uint32_t max_sym,
                                  paca_tans_o0_cache_t *cache,
                                  uint8_t *out, size_t out_len) {
    if (src_len < 1) return PACA_ERROR;
    uint8_t mode = src[0];

    if (out_len == 0) {
        return (mode == 0) ? 1 : PACA_ERROR;
    }
    if (mode == 0) {
        if (src_len < 2) return PACA_ERROR;
        uint8_t sym = src[1];
        if (sym >= max_sym) return PACA_ERROR;
        memset(out, sym, out_len);
        return 2;
    }
    if (mode == 1) {
        if (src_len < 1 + out_len) return PACA_ERROR;
        if (max_sym < 256) {
            for (size_t i = 0; i < out_len; i++) {
                if (src[1 + i] >= max_sym) return PACA_ERROR;
            }
        }
        memcpy(out, src + 1, out_len);
        return 1 + out_len;
    }
    if (mode != 2 && mode != 3 && mode != 4) return PACA_ERROR;

    size_t pos = 1;
    int table_log;
    uint32_t *lut = cache ? cache->dec_lut : g_tans_lut_o0;

    if (mode == 4) {
        if (!cache || !cache->valid || cache->max_sym != max_sym) return PACA_ERROR;
        table_log = cache->table_log;
        if (pos + 16 > src_len) return PACA_ERROR;
    } else {
        table_log = (mode == 2) ? 10 : 9;
        if (src_len < 3) return PACA_ERROR;
        uint16_t tbl_bytes = paca_read_le16(src + pos); pos += 2;
        if (pos + tbl_bytes + 16 > src_len) return PACA_ERROR;

        paca_bitreader_t br;
        paca_br_init(&br, src + pos, tbl_bytes);
        if (!read_and_build_dec_lut(&br, max_sym, table_log, NULL, lut)) return PACA_ERROR;
        if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;
        pos += tbl_bytes;
        if (cache) {
            cache->valid     = true;
            cache->table_log = table_log;
            cache->max_sym   = max_sym;
        }
    }

    uint32_t M = 1u << table_log;
    uint32_t st[8];
    for (int m = 0; m < 8; m++) {
        st[m] = paca_read_le16(src + pos); pos += 2;
        if (st[m] >= M) return PACA_ERROR;
    }

    uint64_t lane_bits[8];
    uint64_t bp[8], end_bp[8];
    size_t total_payload = 0;
    for (int m = 0; m < 8; m++) {
        size_t r = paca_uvarint_read(src + pos, src_len - pos, &lane_bits[m]);
        if (r == 0) return PACA_ERROR;
        pos += r;
        if (lane_bits[m] > (uint64_t)(out_len + 8) * (uint64_t)table_log) return PACA_ERROR;
        size_t lbytes = (size_t)((lane_bits[m] + 7u) >> 3);
        bp[m] = (uint64_t)total_payload << 3;
        end_bp[m] = bp[m] + lane_bits[m];
        total_payload += lbytes;
        if (pos + total_payload > src_len) return PACA_ERROR;
    }

    const uint8_t *pay_ptr = src + pos;
    pos += total_payload;

    const size_t avail_src_bytes = (size_t)((src + src_len) - pay_ptr);
    const uint64_t safe_bit_limit = (avail_src_bytes >= 4u) ? ((uint64_t)(avail_src_bytes - 4u) << 3) : 0ULL;

    size_t groups = out_len >> 3;
    size_t rem = out_len & 7u;
    size_t done = 0;

#if PACA_HAVE_JIT
    ensure_jit_rt();
    paca_tans8_o0_dyn_fn_t jit_fn = g_jit_rt.available ? g_jit_rt.fn_o0 : NULL;
#endif

    while (done < groups) {
        uint64_t max_bp = bp[0];
        for (int m = 1; m < 8; m++) {
            if (bp[m] > max_bp) max_bp = bp[m];
        }
        if (max_bp >= safe_bit_limit) break;
        size_t k = (size_t)((safe_bit_limit - max_bp) / (uint64_t)table_log);
        if (k == 0) break;
        if (k > groups - done) k = groups - done;

#if PACA_HAVE_JIT
        if (__builtin_expect(jit_fn != NULL, 1)) {
            jit_fn(st, bp, pay_ptr, out + done * 8u, k, lut);
        } else {
            tans8_c_decode(lut, false, st, bp, pay_ptr, out + done * 8u, k, 0);
        }
#else
        tans8_c_decode(lut, false, st, bp, pay_ptr, out + done * 8u, k, 0);
#endif
        done += k;
    }

    for (; done < groups; done++) {
        uint8_t *op = out + done * 8u;
        for (int m = 0; m < 8; m++) {
            if (!tans_dec_step_safe(lut, &st[m], &bp[m], end_bp[m],
                                    pay_ptr, total_payload, &op[m])) {
                return PACA_ERROR;
            }
        }
    }

    for (size_t t = 0; t < rem; t++) {
        if (!tans_dec_step_safe(lut, &st[t], &bp[t], end_bp[t],
                                pay_ptr, total_payload, &out[groups * 8u + t])) {
            return PACA_ERROR;
        }
    }

    for (int m = 0; m < 8; m++) {
        if (bp[m] != end_bp[m] || st[m] != 0) return PACA_ERROR;
        if (lane_bits[m] > 0 && !check_lane_zero_pad(pay_ptr, end_bp[m])) return PACA_ERROR;
    }
    return pos;
}

size_t paca_tans_decode_o0(const uint8_t *src, size_t src_len, uint32_t max_sym,
                           uint8_t *out, size_t out_len) {
    return paca_tans_decode_o0_cached(src, src_len, max_sym, NULL, out, out_len);
}

/* ============================================================================
 * K-Cluster Order-1 8-Way Striped Static tANS (<= 64 Clusters = 128 KiB L1D)
 * ============================================================================ */

size_t paca_tans_encode_o1_cached(const uint8_t *in, size_t len,
                                  uint32_t num_clusters, int table_log,
                                  const uint8_t ctx_lut[256],
                                  paca_tans_o1_cache_t *cache, bool allow_reuse,
                                  uint8_t *dst, size_t dst_cap) {
    if (len < 64) return PACA_ERROR;

    const size_t sl = tans_o1_stripe_len(len);
    const size_t rem = len - 8u * sl;

    bool reuse = false;
    if (allow_reuse && cache && cache->valid) {
        /* Check if cached O1 table covers all observed (prev, sym) pairs */
        bool ok_cov = true;
        bool need_bits = (ctx_lut != NULL && num_clusters != 0);
        uint32_t K_old = cache->num_clusters;
        float tl_old_f = (float)cache->table_log;
        double bits_old = 0.0;
        if (need_bits) ensure_log2_tbl();

        for (int m = 0; m < 8 && ok_cov; m++) {
            uint8_t prev = 0;
            const uint8_t *sp = in + (size_t)m * sl;
            for (size_t i = 0; i < sl; i++) {
                uint8_t cl = cache->ctx_lut[prev];
                if (cl >= K_old) cl = 0;
                uint8_t ch = sp[i];
                uint16_t fq = cache->freqs[cl][ch];
                if (fq == 0) { ok_cov = false; break; }
                if (need_bits) bits_old += (double)(tl_old_f - g_log2_tbl[fq]);
                prev = ch;
            }
        }
        if (ok_cov && rem > 0) {
            uint8_t prev = (sl > 0) ? in[sl - 1] : 0;
            for (size_t t = 0; t < rem; t++) {
                uint8_t cl = cache->ctx_lut[prev];
                if (cl >= K_old) cl = 0;
                uint8_t ch = in[8u * sl + t];
                uint16_t fq = cache->freqs[cl][ch];
                if (fq == 0) { ok_cov = false; break; }
                if (need_bits) bits_old += (double)(tl_old_f - g_log2_tbl[fq]);
                prev = ch;
            }
        }
        if (ok_cov) {
            /* Only reuse if caller explicitly asked OR if we estimate it beats fresh */
            if (!ctx_lut || num_clusters == 0) {
                reuse = true;
            } else {
                uint32_t cl_cnt_tmp[PACA_TANS_MAX_CLUSTERS][256];
                memset(cl_cnt_tmp, 0, num_clusters * sizeof(uint32_t[256]));
                for (int m = 0; m < 8; m++) {
                    uint8_t prev = 0;
                    const uint8_t *sp = in + (size_t)m * sl;
                    for (size_t i = 0; i < sl; i++) {
                        uint8_t cl = ctx_lut[prev];
                        if (cl >= num_clusters) cl = 0;
                        cl_cnt_tmp[cl][sp[i]]++;
                        prev = sp[i];
                    }
                }
                double bits_new = 1024.0;
                for (uint32_t k = 0; k < num_clusters; k++) {
                    bits_new += paca_tans_estimate_bits(cl_cnt_tmp[k], 256, table_log, NULL);
                }
                if (bits_old <= bits_new + 64.0) reuse = true;
            }
        }
    }

    if (reuse) {
        num_clusters = cache->num_clusters;
        table_log    = cache->table_log;
        ctx_lut      = cache->ctx_lut;
    } else {
        if (!ctx_lut || num_clusters < 2 || num_clusters > PACA_TANS_MAX_CLUSTERS) return PACA_ERROR;
        if (table_log != 9 && table_log != 10) table_log = (num_clusters > 16) ? 9 : 10;
        if (table_log == 10 && num_clusters > 16) return PACA_ERROR;
    }

    const uint32_t M = 1u << table_log;
    uint16_t freqs[PACA_TANS_MAX_CLUSTERS][256];

    if (reuse) {
        memcpy(freqs, cache->freqs, num_clusters * sizeof(uint16_t[256]));
    } else {
        uint32_t cl_counts[PACA_TANS_MAX_CLUSTERS][256];
        memset(cl_counts, 0, num_clusters * sizeof(uint32_t[256]));

        for (int m = 0; m < 8; m++) {
            uint8_t prev = 0;
            const uint8_t *sp = in + (size_t)m * sl;
            for (size_t i = 0; i < sl; i++) {
                uint8_t cl = ctx_lut[prev];
                if (cl >= num_clusters) cl = 0;
                uint8_t ch = sp[i];
                cl_counts[cl][ch]++;
                prev = ch;
            }
        }
        if (rem > 0) {
            uint8_t prev = (sl > 0) ? in[sl - 1] : 0;
            for (size_t t = 0; t < rem; t++) {
                uint8_t cl = ctx_lut[prev];
                if (cl >= num_clusters) cl = 0;
                uint8_t ch = in[8u * sl + t];
                cl_counts[cl][ch]++;
                prev = ch;
            }
        }

        for (uint32_t k = 0; k < num_clusters; k++) {
            uint8_t ssym = 0;
            uint32_t act = tans_normalize_counts(cl_counts[k], 256, table_log, freqs[k], &ssym);
            if (act == 0) {
                freqs[k][0] = (uint16_t)(M >> 1);
                freqs[k][1] = (uint16_t)(M >> 1);
            } else if (act == 1) {
                freqs[k][ssym] = (uint16_t)(M - 1u);
                freqs[k][(ssym + 1u) & 255u] = 1u;
            }
        }
    }

    tans_enc_tbl_t *et = g_enc_tbls;
    for (uint32_t k = 0; k < num_clusters; k++) {
        tans_build_enc_table(freqs[k], 256, table_log, &et[k]);
    }

    uint8_t tbl_buf[32768];
    size_t tbl_bytes = 0;
    uint8_t lut_buf[512];
    size_t lut_bytes = 0;
    bool lut_use_tans = false;

    if (!reuse) {
        paca_bitwriter_t bw;
        paca_bw_init(&bw, tbl_buf, sizeof(tbl_buf));
        for (uint32_t k = 0; k < num_clusters; k++) {
            write_freq_table_bits(&bw, freqs[k], 256, table_log);
        }
        tbl_bytes = paca_bw_finish(&bw);
        if (bw.overflow || tbl_bytes > 65535) return PACA_ERROR;

        size_t flat_bytes = (num_clusters <= 16) ? 128u : ((num_clusters <= 32) ? 160u : 192u);
        size_t t_sz = paca_tans_encode_o0(ctx_lut, 256, num_clusters, 9, lut_buf, sizeof(lut_buf));
        if (t_sz != PACA_ERROR && t_sz < flat_bytes) {
            lut_use_tans = true;
            lut_bytes = t_sz;
        } else {
            lut_use_tans = false;
            lut_bytes = flat_bytes;
        }
    }

    size_t max_lane_syms = sl + rem + 1;
    size_t payload_cap = (len * (size_t)table_log) / 8 + 256;
    if (!ensure_enc_scratch(max_lane_syms, payload_cap)) return PACA_ERROR;

    uint16_t *bvals   = g_enc_scr.bvals;
    uint8_t  *blens   = g_enc_scr.blens;
    uint8_t  *payload = g_enc_scr.payload;

    uint16_t init_states[8];
    uint64_t lane_bits[8];
    size_t pay_pos = 0;
    uint32_t cl0 = ctx_lut[0];
    if (cl0 >= num_clusters) cl0 = 0;

    for (int m = 0; m < 8; m++) {
        uint16_t st = 0;
        size_t lcnt = sl + ((m == 0) ? rem : 0u);

        if (m == 0 && rem > 0) {
            for (size_t t = rem; t-- > 0;) {
                uint8_t prev = (t > 0) ? in[8u * sl + t - 1] : ((sl > 0) ? in[sl - 1] : 0);
                uint8_t cl = ctx_lut[prev];
                if (cl >= num_clusters) cl = 0;
                uint16_t bv = 0; uint8_t nb = 0;
                st = tans_enc_step(&et[cl], table_log, st, in[8u * sl + t], &bv, &nb);
                bvals[sl + t] = bv;
                blens[sl + t] = nb;
            }
        }
        const uint8_t *sp = in + (size_t)m * sl;
        for (size_t i = sl; i-- > 0;) {
            uint8_t prev = (i > 0) ? sp[i - 1] : 0;
            uint8_t cl = ctx_lut[prev];
            if (cl >= num_clusters) cl = 0;
            uint16_t bv = 0; uint8_t nb = 0;
            st = tans_enc_step(&et[cl], table_log, st, sp[i], &bv, &nb);
            bvals[i] = bv;
            blens[i] = nb;
        }

        init_states[m] = (uint16_t)((cl0 << table_log) | st);
        size_t nb_bytes = pack_lane_bits(bvals, blens, lcnt, payload + pay_pos, payload_cap - pay_pos, &lane_bits[m]);
        if (nb_bytes == PACA_ERROR) return PACA_ERROR;
        pay_pos += nb_bytes;
    }

    uint8_t lbits_buf[80];
    size_t lbits_len = 0;
    for (int m = 0; m < 8; m++) {
        size_t w = paca_uvarint_write(lbits_buf + lbits_len, sizeof(lbits_buf) - lbits_len, lane_bits[m]);
        if (w == 0) return PACA_ERROR;
        lbits_len += w;
    }

    size_t needed = 1u + (reuse ? 0u : (lut_bytes + 2u + tbl_bytes)) + 16u + lbits_len + pay_pos;
    if (dst_cap < needed) return PACA_ERROR;

    size_t pos = 0;
    if (reuse) {
        dst[pos++] = 0x7Fu;
    } else {
        dst[pos++] = (uint8_t)((num_clusters - 1u) |
                               (lut_use_tans ? 0x40u : 0u) |
                               ((table_log == 9 ? 1u : 0u) << 7));
        if (lut_use_tans) {
            memcpy(dst + pos, lut_buf, lut_bytes);
            pos += lut_bytes;
        } else if (num_clusters <= 16) {
            for (int i = 0; i < 128; i++) {
                dst[pos++] = (uint8_t)((ctx_lut[2 * i] & 0x0Fu) | ((ctx_lut[2 * i + 1] & 0x0Fu) << 4));
            }
        } else {
            int bits = (num_clusters <= 32) ? 5 : 6;
            uint32_t msk = (1u << bits) - 1u;
            paca_bitwriter_t lbw;
            paca_bw_init(&lbw, dst + pos, lut_bytes);
            for (int i = 0; i < 256; i++) paca_bw_put(&lbw, ctx_lut[i] & msk, bits);
            paca_bw_finish(&lbw);
            pos += lut_bytes;
        }
        paca_write_le16(dst + pos, (uint16_t)tbl_bytes); pos += 2;
        memcpy(dst + pos, tbl_buf, tbl_bytes); pos += tbl_bytes;

        if (cache) {
            cache->valid        = true;
            cache->table_log    = table_log;
            cache->num_clusters = num_clusters;
            memcpy(cache->ctx_lut, ctx_lut, 256);
            memcpy(cache->freqs, freqs, num_clusters * sizeof(uint16_t[256]));
        }
    }

    for (int m = 0; m < 8; m++) {
        paca_write_le16(dst + pos, init_states[m]); pos += 2;
    }
    memcpy(dst + pos, lbits_buf, lbits_len); pos += lbits_len;
    memcpy(dst + pos, payload, pay_pos); pos += pay_pos;
    return pos;
}

size_t paca_tans_encode_o1_clust(const uint8_t *in, size_t len,
                                 uint32_t num_clusters, int table_log,
                                 const uint8_t ctx_lut[256],
                                 uint8_t *dst, size_t dst_cap) {
    return paca_tans_encode_o1_cached(in, len, num_clusters, table_log, ctx_lut, NULL, false, dst, dst_cap);
}

size_t paca_tans_decode_o1_cached(const uint8_t *src, size_t src_len,
                                  paca_tans_o1_cache_t *cache,
                                  uint8_t *out, size_t out_len) {
    if (out_len < 64 || src_len < 1 + 16) return PACA_ERROR;
    size_t pos = 0;
    uint8_t hdr = src[pos++];

    uint32_t num_clusters;
    int table_log;
    uint32_t *lut = cache ? cache->dec_lut : g_tans_lut_o1;
    uint8_t ctx_lut_local[256] __attribute__((aligned(64)));
    uint8_t *ctx_lut = cache ? cache->ctx_lut : ctx_lut_local;

    if (hdr == 0x7Fu) {
        if (!cache || !cache->valid) return PACA_ERROR;
        num_clusters = cache->num_clusters;
        table_log    = cache->table_log;
    } else {
        num_clusters = (hdr & 0x3Fu) + 1u;
        bool lut_use_tans = (hdr & 0x40u) != 0;
        table_log = (hdr & 0x80u) ? 9 : 10;
        if (num_clusters < 2 || num_clusters > PACA_TANS_MAX_CLUSTERS) return PACA_ERROR;
        if (table_log == 10 && num_clusters > 16) return PACA_ERROR;

        if (lut_use_tans) {
            size_t c = paca_tans_decode_o0(src + pos, src_len - pos, num_clusters, ctx_lut, 256);
            if (c == PACA_ERROR) return PACA_ERROR;
            pos += c;
        } else if (num_clusters <= 16) {
            if (pos + 128 + 2 + 16 > src_len) return PACA_ERROR;
            for (int i = 0; i < 128; i++) {
                uint8_t b = src[pos++];
                uint8_t lo = b & 0x0Fu, hi = b >> 4;
                if (lo >= num_clusters || hi >= num_clusters) return PACA_ERROR;
                ctx_lut[2 * i] = lo;
                ctx_lut[2 * i + 1] = hi;
            }
        } else {
            int bits = (num_clusters <= 32) ? 5 : 6;
            size_t lut_bytes = (num_clusters <= 32) ? 160u : 192u;
            if (pos + lut_bytes + 2 + 16 > src_len) return PACA_ERROR;
            paca_bitreader_t lbr;
            paca_br_init(&lbr, src + pos, lut_bytes);
            for (int i = 0; i < 256; i++) {
                uint32_t c = paca_br_get(&lbr, bits);
                if (c >= num_clusters) return PACA_ERROR;
                ctx_lut[i] = (uint8_t)c;
            }
            if (!paca_br_check_clean_eof(&lbr)) return PACA_ERROR;
            pos += lut_bytes;
        }

        if (pos + 2 + 16 > src_len) return PACA_ERROR;
        uint16_t tbl_bytes = paca_read_le16(src + pos); pos += 2;
        if (pos + tbl_bytes + 16 > src_len) return PACA_ERROR;

        const uint32_t M = 1u << table_log;
        paca_bitreader_t br;
        paca_br_init(&br, src + pos, tbl_bytes);
        for (uint32_t k = 0; k < num_clusters; k++) {
            if (!read_and_build_dec_lut(&br, 256, table_log, ctx_lut, lut + (size_t)k * M)) {
                return PACA_ERROR;
            }
        }
        if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;
        pos += tbl_bytes;

        if (cache) {
            cache->valid        = true;
            cache->table_log    = table_log;
            cache->num_clusters = num_clusters;
        }
    }

    const uint32_t M = 1u << table_log;
    const uint32_t max_state = num_clusters * M;
    if (pos + 16 > src_len) return PACA_ERROR;

    uint32_t st[8];
    uint32_t expected_cl0 = ctx_lut[0];
    for (int m = 0; m < 8; m++) {
        st[m] = paca_read_le16(src + pos); pos += 2;
        if (st[m] >= max_state || (st[m] >> table_log) != expected_cl0) return PACA_ERROR;
    }

    uint64_t lane_bits[8];
    uint64_t bp[8], end_bp[8];
    size_t total_payload = 0;
    for (int m = 0; m < 8; m++) {
        size_t r = paca_uvarint_read(src + pos, src_len - pos, &lane_bits[m]);
        if (r == 0) return PACA_ERROR;
        pos += r;
        if (lane_bits[m] > (uint64_t)(out_len + 8) * (uint64_t)table_log) return PACA_ERROR;
        size_t lbytes = (size_t)((lane_bits[m] + 7u) >> 3);
        bp[m] = (uint64_t)total_payload << 3;
        end_bp[m] = bp[m] + lane_bits[m];
        total_payload += lbytes;
        if (pos + total_payload > src_len) return PACA_ERROR;
    }

    const uint8_t *pay_ptr = src + pos;
    pos += total_payload;

    const size_t avail_src_bytes = (size_t)((src + src_len) - pay_ptr);
    const uint64_t safe_bit_limit = (avail_src_bytes >= 4u) ? ((uint64_t)(avail_src_bytes - 4u) << 3) : 0ULL;

    const size_t sl = tans_o1_stripe_len(out_len);
    const size_t rem = out_len - 8u * sl;
    size_t done = 0;

#if PACA_HAVE_JIT
    ensure_jit_rt();
    paca_tans8_o1_dyn_fn_t jit_fn = g_jit_rt.available ? g_jit_rt.fn_o1 : NULL;
#endif

    while (done < sl) {
        uint64_t max_bp = bp[0];
        for (int m = 1; m < 8; m++) {
            if (bp[m] > max_bp) max_bp = bp[m];
        }
        if (max_bp >= safe_bit_limit) break;
        size_t k = (size_t)((safe_bit_limit - max_bp) / (uint64_t)table_log);
        if (k == 0) break;
        if (k > sl - done) k = sl - done;

#if PACA_HAVE_JIT
        if (__builtin_expect(jit_fn != NULL, 1)) {
            jit_fn(st, bp, pay_ptr, out + done, k, sl, lut);
        } else {
            tans8_c_decode(lut, true, st, bp, pay_ptr, out + done, k, sl);
        }
#else
        tans8_c_decode(lut, true, st, bp, pay_ptr, out + done, k, sl);
#endif
        done += k;
    }

    for (; done < sl; done++) {
        for (int m = 0; m < 8; m++) {
            if (!tans_dec_step_safe(lut, &st[m], &bp[m], end_bp[m],
                                    pay_ptr, total_payload, &out[(size_t)m * sl + done])) {
                return PACA_ERROR;
            }
        }
    }

    for (size_t t = 0; t < rem; t++) {
        if (!tans_dec_step_safe(lut, &st[0], &bp[0], end_bp[0],
                                pay_ptr, total_payload, &out[8u * sl + t])) {
            return PACA_ERROR;
        }
    }

    const uint32_t st_mask = M - 1u;
    for (int m = 0; m < 8; m++) {
        if (bp[m] != end_bp[m] || (st[m] & st_mask) != 0) return PACA_ERROR;
        if (lane_bits[m] > 0 && !check_lane_zero_pad(pay_ptr, end_bp[m])) return PACA_ERROR;
    }
    return pos;
}

size_t paca_tans_decode_o1_clust(const uint8_t *src, size_t src_len,
                                 uint8_t *out, size_t out_len) {
    return paca_tans_decode_o1_cached(src, src_len, NULL, out, out_len);
}

/* ============================================================================
 * Order-1.5 64-Cluster 9-Bit 8-Way Striped Static tANS (128 KiB L1D + Reuse!)
 * Context = (p2_cls[prev2] << 8) | prev1  (4 x 256 = 1024 -> K <= 64 clusters)
 * ============================================================================ */

size_t paca_tans_encode_o15_cached(const uint8_t *in, size_t len,
                                   uint32_t num_clusters, int table_log,
                                   const uint8_t p2_cls[256],
                                   const uint8_t ctx_lut[1024],
                                   paca_tans_o15_cache_t *cache, bool allow_reuse,
                                   uint8_t *dst, size_t dst_cap) {
    if (len < 128) return PACA_ERROR;

    const size_t sl = tans_o1_stripe_len(len);
    const size_t rem = len - 8u * sl;

    bool reuse = false;
    if (allow_reuse && cache && cache->valid) {
        bool ok_cov = true;
        bool need_bits = (ctx_lut != NULL && p2_cls != NULL && num_clusters != 0);
        uint32_t K_old = cache->num_clusters;
        float tl_old_f = (float)cache->table_log;
        double bits_old = 0.0;
        if (need_bits) ensure_log2_tbl();

        for (int m = 0; m < 8 && ok_cov; m++) {
            uint8_t pv1 = 0, pv2 = 0;
            const uint8_t *sp = in + (size_t)m * sl;
            for (size_t i = 0; i < sl; i++) {
                uint32_t ck = ((uint32_t)cache->p2_cls[pv2] << 8) | pv1;
                uint8_t cl = cache->ctx_lut[ck];
                if (cl >= K_old) cl = 0;
                uint8_t ch = sp[i];
                uint16_t fq = cache->freqs[cl][ch];
                if (fq == 0) { ok_cov = false; break; }
                if (need_bits) bits_old += (double)(tl_old_f - g_log2_tbl[fq]);
                pv2 = pv1; pv1 = ch;
            }
        }
        if (ok_cov && rem > 0) {
            uint8_t pv1 = (sl >= 1) ? in[sl - 1] : 0;
            uint8_t pv2 = (sl >= 2) ? in[sl - 2] : 0;
            for (size_t t = 0; t < rem; t++) {
                uint32_t ck = ((uint32_t)cache->p2_cls[pv2] << 8) | pv1;
                uint8_t cl = cache->ctx_lut[ck];
                if (cl >= K_old) cl = 0;
                uint8_t ch = in[8u * sl + t];
                uint16_t fq = cache->freqs[cl][ch];
                if (fq == 0) { ok_cov = false; break; }
                if (need_bits) bits_old += (double)(tl_old_f - g_log2_tbl[fq]);
                pv2 = pv1; pv1 = ch;
            }
        }
        if (ok_cov) {
            if (!ctx_lut || !p2_cls || num_clusters == 0) {
                reuse = true;
            } else {
                uint32_t cl_cnt_tmp[PACA_TANS_MAX_CLUSTERS][256];
                memset(cl_cnt_tmp, 0, num_clusters * sizeof(uint32_t[256]));
                for (int m = 0; m < 8; m++) {
                    uint8_t pv1 = 0, pv2 = 0;
                    const uint8_t *sp = in + (size_t)m * sl;
                    for (size_t i = 0; i < sl; i++) {
                        uint32_t ck = ((uint32_t)p2_cls[pv2] << 8) | pv1;
                        uint8_t cl = ctx_lut[ck];
                        if (cl >= num_clusters) cl = 0;
                        cl_cnt_tmp[cl][sp[i]]++;
                        pv2 = pv1; pv1 = sp[i];
                    }
                }
                double bits_new = 3200.0; /* p2_cls + ctx_lut[1024] header */
                for (uint32_t k = 0; k < num_clusters; k++) {
                    bits_new += paca_tans_estimate_bits(cl_cnt_tmp[k], 256, table_log, NULL);
                }
                if (bits_old <= bits_new + 96.0) reuse = true;
            }
        }
    }

    if (reuse) {
        num_clusters = cache->num_clusters;
        table_log    = cache->table_log;
        p2_cls       = cache->p2_cls;
        ctx_lut      = cache->ctx_lut;
    } else {
        if (!p2_cls || !ctx_lut || num_clusters < 2 || num_clusters > PACA_TANS_MAX_CLUSTERS) {
            return PACA_ERROR;
        }
        table_log = 9;
    }

    const uint32_t M = 1u << table_log;
    uint16_t freqs[PACA_TANS_MAX_CLUSTERS][256];

    if (reuse) {
        memcpy(freqs, cache->freqs, num_clusters * sizeof(uint16_t[256]));
    } else {
        uint32_t cl_counts[PACA_TANS_MAX_CLUSTERS][256];
        memset(cl_counts, 0, num_clusters * sizeof(uint32_t[256]));

        for (int m = 0; m < 8; m++) {
            uint8_t pv1 = 0, pv2 = 0;
            const uint8_t *sp = in + (size_t)m * sl;
            for (size_t i = 0; i < sl; i++) {
                uint32_t ck = ((uint32_t)(p2_cls[pv2] & 3u) << 8) | pv1;
                uint8_t cl = ctx_lut[ck];
                if (cl >= num_clusters) cl = 0;
                uint8_t ch = sp[i];
                cl_counts[cl][ch]++;
                pv2 = pv1; pv1 = ch;
            }
        }
        if (rem > 0) {
            uint8_t pv1 = (sl >= 1) ? in[sl - 1] : 0;
            uint8_t pv2 = (sl >= 2) ? in[sl - 2] : 0;
            for (size_t t = 0; t < rem; t++) {
                uint32_t ck = ((uint32_t)(p2_cls[pv2] & 3u) << 8) | pv1;
                uint8_t cl = ctx_lut[ck];
                if (cl >= num_clusters) cl = 0;
                uint8_t ch = in[8u * sl + t];
                cl_counts[cl][ch]++;
                pv2 = pv1; pv1 = ch;
            }
        }

        for (uint32_t k = 0; k < num_clusters; k++) {
            uint8_t ssym = 0;
            uint32_t act = tans_normalize_counts(cl_counts[k], 256, table_log, freqs[k], &ssym);
            if (act == 0) {
                freqs[k][0] = (uint16_t)(M >> 1);
                freqs[k][1] = (uint16_t)(M >> 1);
            } else if (act == 1) {
                freqs[k][ssym] = (uint16_t)(M - 1u);
                freqs[k][(ssym + 1u) & 255u] = 1u;
            }
        }
    }

    tans_enc_tbl_t *et = g_enc_tbls;
    for (uint32_t k = 0; k < num_clusters; k++) {
        tans_build_enc_table(freqs[k], 256, table_log, &et[k]);
    }

    uint8_t tbl_buf[32768];
    size_t tbl_bytes = 0;
    uint8_t lut_buf[1280];
    size_t lut_bytes = 0;

    if (!reuse) {
        paca_bitwriter_t bw;
        paca_bw_init(&bw, tbl_buf, sizeof(tbl_buf));
        for (uint32_t k = 0; k < num_clusters; k++) {
            write_freq_table_bits(&bw, freqs[k], 256, table_log);
        }
        tbl_bytes = paca_bw_finish(&bw);
        if (bw.overflow || tbl_bytes > 65535) return PACA_ERROR;

        lut_bytes = paca_tans_encode_o0(ctx_lut, 1024, num_clusters, 9, lut_buf, sizeof(lut_buf));
        if (lut_bytes == PACA_ERROR) return PACA_ERROR;
    }

    size_t max_lane_syms = sl + rem + 1;
    size_t payload_cap = (len * (size_t)table_log) / 8 + 256;
    if (!ensure_enc_scratch(max_lane_syms, payload_cap)) return PACA_ERROR;

    uint16_t *bvals   = g_enc_scr.bvals;
    uint8_t  *blens   = g_enc_scr.blens;
    uint8_t  *payload = g_enc_scr.payload;

    uint16_t init_states[8];
    uint64_t lane_bits[8];
    size_t pay_pos = 0;

    for (int m = 0; m < 8; m++) {
        uint16_t st = 0;
        size_t lcnt = sl + ((m == 0) ? rem : 0u);

        if (m == 0 && rem > 0) {
            for (size_t t = rem; t-- > 0;) {
                uint8_t pv1 = (t >= 1) ? in[8u * sl + t - 1] : ((sl >= 1) ? in[sl - 1] : 0);
                uint8_t pv2 = (t >= 2) ? in[8u * sl + t - 2] :
                              ((t == 1) ? ((sl >= 1) ? in[sl - 1] : 0) : ((sl >= 2) ? in[sl - 2] : 0));
                uint32_t ck = ((uint32_t)(p2_cls[pv2] & 3u) << 8) | pv1;
                uint8_t cl = ctx_lut[ck];
                if (cl >= num_clusters) cl = 0;
                uint16_t bv = 0; uint8_t nb = 0;
                st = tans_enc_step(&et[cl], table_log, st, in[8u * sl + t], &bv, &nb);
                bvals[sl + t] = bv;
                blens[sl + t] = nb;
            }
        }
        const uint8_t *sp = in + (size_t)m * sl;
        for (size_t i = sl; i-- > 0;) {
            uint8_t pv1 = (i >= 1) ? sp[i - 1] : 0;
            uint8_t pv2 = (i >= 2) ? sp[i - 2] : 0;
            uint32_t ck = ((uint32_t)(p2_cls[pv2] & 3u) << 8) | pv1;
            uint8_t cl = ctx_lut[ck];
            if (cl >= num_clusters) cl = 0;
            uint16_t bv = 0; uint8_t nb = 0;
            st = tans_enc_step(&et[cl], table_log, st, sp[i], &bv, &nb);
            bvals[i] = bv;
            blens[i] = nb;
        }

        init_states[m] = st;
        size_t nb_bytes = pack_lane_bits(bvals, blens, lcnt, payload + pay_pos, payload_cap - pay_pos, &lane_bits[m]);
        if (nb_bytes == PACA_ERROR) return PACA_ERROR;
        pay_pos += nb_bytes;
    }

    uint8_t lbits_buf[80];
    size_t lbits_len = 0;
    for (int m = 0; m < 8; m++) {
        size_t w = paca_uvarint_write(lbits_buf + lbits_len, sizeof(lbits_buf) - lbits_len, lane_bits[m]);
        if (w == 0) return PACA_ERROR;
        lbits_len += w;
    }

    size_t needed = 1u + (reuse ? 0u : (64u + lut_bytes + 2u + tbl_bytes)) + 16u + lbits_len + pay_pos;
    if (dst_cap < needed) return PACA_ERROR;

    size_t pos = 0;
    if (reuse) {
        dst[pos++] = 0xFFu;
    } else {
        dst[pos++] = (uint8_t)((num_clusters - 1u) | 0x80u); /* 9-bit */
        for (int i = 0; i < 64; i++) {
            dst[pos++] = (uint8_t)((p2_cls[4 * i + 0] & 3u) |
                                   ((p2_cls[4 * i + 1] & 3u) << 2) |
                                   ((p2_cls[4 * i + 2] & 3u) << 4) |
                                   ((p2_cls[4 * i + 3] & 3u) << 6));
        }
        memcpy(dst + pos, lut_buf, lut_bytes); pos += lut_bytes;
        paca_write_le16(dst + pos, (uint16_t)tbl_bytes); pos += 2;
        memcpy(dst + pos, tbl_buf, tbl_bytes); pos += tbl_bytes;

        if (cache) {
            cache->valid        = true;
            cache->table_log    = table_log;
            cache->num_clusters = num_clusters;
            for (int i = 0; i < 256; i++) cache->p2_cls[i] = p2_cls[i] & 3u;
            memcpy(cache->ctx_lut, ctx_lut, 1024);
            memcpy(cache->freqs, freqs, num_clusters * sizeof(uint16_t[256]));
        }
    }

    for (int m = 0; m < 8; m++) {
        paca_write_le16(dst + pos, init_states[m]); pos += 2;
    }
    memcpy(dst + pos, lbits_buf, lbits_len); pos += lbits_len;
    memcpy(dst + pos, payload, pay_pos); pos += pay_pos;
    return pos;
}

__attribute__((noinline))
static void tans8_o15_fast_loop(const uint32_t * restrict lut,
                                const uint8_t * restrict p2_cls,
                                const uint8_t * restrict ctx_lut,
                                uint32_t st[8], uint64_t bp[8],
                                uint8_t pv1[8], uint8_t pv2[8],
                                const uint8_t * restrict bitbuf,
                                uint8_t * restrict out,
                                size_t count, size_t stride) {
    uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    uint32_t s4 = st[4], s5 = st[5], s6 = st[6], s7 = st[7];
    uint64_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
    uint64_t b4 = bp[4], b5 = bp[5], b6 = bp[6], b7 = bp[7];
    uint8_t p1_0 = pv1[0], p1_1 = pv1[1], p1_2 = pv1[2], p1_3 = pv1[3];
    uint8_t p1_4 = pv1[4], p1_5 = pv1[5], p1_6 = pv1[6], p1_7 = pv1[7];
    uint8_t p2_0 = pv2[0], p2_1 = pv2[1], p2_2 = pv2[2], p2_3 = pv2[3];
    uint8_t p2_4 = pv2[4], p2_5 = pv2[5], p2_6 = pv2[6], p2_7 = pv2[7];

    uint8_t *o0 = out;
    uint8_t *o1 = out + stride;
    uint8_t *o2 = out + 2 * stride;
    uint8_t *o3 = out + 3 * stride;
    uint8_t *o4 = out + 4 * stride;
    uint8_t *o5 = out + 5 * stride;
    uint8_t *o6 = out + 6 * stride;
    uint8_t *o7 = out + 7 * stride;

#define O15_STEP(S, B, P1, P2, OP) do { \
    uint32_t cl = ctx_lut[((uint32_t)p2_cls[P2] << 8) | P1]; \
    uint32_t e  = lut[(cl << 9) | S]; \
    uint8_t sym = (uint8_t)e; \
    OP[g] = sym; \
    P2 = P1; P1 = sym; \
    uint32_t raw; \
    memcpy(&raw, bitbuf + (B >> 3), 4); \
    raw >>= (B & 7u); \
    uint32_t nb = (e >> 8) & 15u; \
    B += nb; \
    S = (raw & ((1u << nb) - 1u)) + (e >> 16); \
} while (0)

    for (size_t g = 0; g < count; g++) {
        O15_STEP(s0, b0, p1_0, p2_0, o0);
        O15_STEP(s4, b4, p1_4, p2_4, o4);
        O15_STEP(s1, b1, p1_1, p2_1, o1);
        O15_STEP(s5, b5, p1_5, p2_5, o5);
        O15_STEP(s2, b2, p1_2, p2_2, o2);
        O15_STEP(s6, b6, p1_6, p2_6, o6);
        O15_STEP(s3, b3, p1_3, p2_3, o3);
        O15_STEP(s7, b7, p1_7, p2_7, o7);
    }
#undef O15_STEP

    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
    st[4] = s4; st[5] = s5; st[6] = s6; st[7] = s7;
    bp[0] = b0; bp[1] = b1; bp[2] = b2; bp[3] = b3;
    bp[4] = b4; bp[5] = b5; bp[6] = b6; bp[7] = b7;
    pv1[0] = p1_0; pv1[1] = p1_1; pv1[2] = p1_2; pv1[3] = p1_3;
    pv1[4] = p1_4; pv1[5] = p1_5; pv1[6] = p1_6; pv1[7] = p1_7;
    pv2[0] = p2_0; pv2[1] = p2_1; pv2[2] = p2_2; pv2[3] = p2_3;
    pv2[4] = p2_4; pv2[5] = p2_5; pv2[6] = p2_6; pv2[7] = p2_7;
}

size_t paca_tans_decode_o15_cached(const uint8_t *src, size_t src_len,
                                   paca_tans_o15_cache_t *cache,
                                   uint8_t *out, size_t out_len) {
    if (out_len < 128 || src_len < 1 + 16) return PACA_ERROR;
    size_t pos = 0;
    uint8_t hdr = src[pos++];

    uint32_t num_clusters;
    uint32_t *lut = cache ? cache->dec_lut : g_tans_lut_o1;
    uint8_t p2_local[256] __attribute__((aligned(64)));
    uint8_t cl_local[1024] __attribute__((aligned(64)));
    uint8_t *p2_cls  = cache ? cache->p2_cls  : p2_local;
    uint8_t *ctx_lut = cache ? cache->ctx_lut : cl_local;

    if (hdr == 0xFFu) {
        if (!cache || !cache->valid) return PACA_ERROR;
        num_clusters = cache->num_clusters;
    } else {
        if ((hdr & 0xC0u) != 0x80u) return PACA_ERROR; /* must be 9-bit */
        num_clusters = (hdr & 0x3Fu) + 1u;
        if (num_clusters < 2 || num_clusters > PACA_TANS_MAX_CLUSTERS) return PACA_ERROR;

        if (pos + 64 + 1 > src_len) return PACA_ERROR;
        for (int i = 0; i < 64; i++) {
            uint8_t b = src[pos++];
            p2_cls[4 * i + 0] = (uint8_t)(b & 3u);
            p2_cls[4 * i + 1] = (uint8_t)((b >> 2) & 3u);
            p2_cls[4 * i + 2] = (uint8_t)((b >> 4) & 3u);
            p2_cls[4 * i + 3] = (uint8_t)((b >> 6) & 3u);
        }
        size_t lc = paca_tans_decode_o0(src + pos, src_len - pos, num_clusters, ctx_lut, 1024);
        if (lc == PACA_ERROR) return PACA_ERROR;
        pos += lc;

        if (pos + 2 + 16 > src_len) return PACA_ERROR;
        uint16_t tbl_bytes = paca_read_le16(src + pos); pos += 2;
        if (pos + tbl_bytes + 16 > src_len) return PACA_ERROR;

        paca_bitreader_t br;
        paca_br_init(&br, src + pos, tbl_bytes);
        for (uint32_t k = 0; k < num_clusters; k++) {
            if (!read_and_build_dec_lut(&br, 256, 9, NULL, lut + (size_t)k * 512u)) {
                return PACA_ERROR;
            }
        }
        if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;
        pos += tbl_bytes;

        if (cache) {
            cache->valid        = true;
            cache->table_log    = 9;
            cache->num_clusters = num_clusters;
        }
    }

    if (pos + 16 > src_len) return PACA_ERROR;
    uint32_t st[8];
    for (int m = 0; m < 8; m++) {
        st[m] = paca_read_le16(src + pos); pos += 2;
        if (st[m] >= 512u) return PACA_ERROR;
    }

    uint64_t lane_bits[8];
    uint64_t bp[8], end_bp[8];
    size_t total_payload = 0;
    for (int m = 0; m < 8; m++) {
        size_t r = paca_uvarint_read(src + pos, src_len - pos, &lane_bits[m]);
        if (r == 0) return PACA_ERROR;
        pos += r;
        if (lane_bits[m] > (uint64_t)(out_len + 8) * 9ULL) return PACA_ERROR;
        size_t lbytes = (size_t)((lane_bits[m] + 7u) >> 3);
        bp[m] = (uint64_t)total_payload << 3;
        end_bp[m] = bp[m] + lane_bits[m];
        total_payload += lbytes;
        if (pos + total_payload > src_len) return PACA_ERROR;
    }

    const uint8_t *pay_ptr = src + pos;
    pos += total_payload;

    const size_t avail_src_bytes = (size_t)((src + src_len) - pay_ptr);
    const uint64_t safe_bit_limit = (avail_src_bytes >= 4u) ? ((uint64_t)(avail_src_bytes - 4u) << 3) : 0ULL;

    const size_t sl = tans_o1_stripe_len(out_len);
    const size_t rem = out_len - 8u * sl;
    uint8_t pv1[8] = {0}, pv2[8] = {0};
    size_t done = 0;

    while (done < sl) {
        uint64_t max_bp = bp[0];
        for (int m = 1; m < 8; m++) {
            if (bp[m] > max_bp) max_bp = bp[m];
        }
        if (max_bp >= safe_bit_limit) break;
        size_t k = (size_t)((safe_bit_limit - max_bp) / 9ULL);
        if (k == 0) break;
        if (k > sl - done) k = sl - done;
        tans8_o15_fast_loop(lut, p2_cls, ctx_lut, st, bp, pv1, pv2, pay_ptr, out + done, k, sl);
        done += k;
    }

    for (; done < sl; done++) {
        for (int m = 0; m < 8; m++) {
            uint32_t cl = ctx_lut[((uint32_t)p2_cls[pv2[m]] << 8) | pv1[m]];
            uint32_t idx = (cl << 9) | st[m];
            uint8_t sym = 0;
            if (!tans_dec_step_safe(lut, &idx, &bp[m], end_bp[m], pay_ptr, total_payload, &sym)) {
                return PACA_ERROR;
            }
            st[m] = idx;
            out[(size_t)m * sl + done] = sym;
            pv2[m] = pv1[m];
            pv1[m] = sym;
        }
    }

    for (size_t t = 0; t < rem; t++) {
        uint32_t cl = ctx_lut[((uint32_t)p2_cls[pv2[0]] << 8) | pv1[0]];
        uint32_t idx = (cl << 9) | st[0];
        uint8_t sym = 0;
        if (!tans_dec_step_safe(lut, &idx, &bp[0], end_bp[0], pay_ptr, total_payload, &sym)) {
            return PACA_ERROR;
        }
        st[0] = idx;
        out[8u * sl + t] = sym;
        pv2[0] = pv1[0];
        pv1[0] = sym;
    }

    for (int m = 0; m < 8; m++) {
        if (bp[m] != end_bp[m] || st[m] != 0) return PACA_ERROR;
        if (lane_bits[m] > 0 && !check_lane_zero_pad(pay_ptr, end_bp[m])) return PACA_ERROR;
    }
    return pos;
}

/* ============================================================================
 * Generalized KL-Divergence K-Means Context Clustering (n_ctx <= 1024 -> K <= 64)
 * ============================================================================ */

double paca_cluster_contexts_n(const uint32_t (*ctx_cnt)[256], uint32_t n_ctx,
                               uint32_t num_clusters, int table_log,
                               uint8_t *out_lut,
                               uint32_t out_cl_cnt[PACA_TANS_MAX_CLUSTERS][256]) {
    if (num_clusters < 1) num_clusters = 1;
    if (num_clusters > PACA_TANS_MAX_CLUSTERS) num_clusters = PACA_TANS_MAX_CLUSTERS;
    if (n_ctx > 1024) n_ctx = 1024;

    uint32_t ctx_tot[1024];
    uint16_t active_ctxs[1024];
    uint32_t n_active_ctx = 0;

    for (uint32_t p = 0; p < n_ctx; p++) {
        uint32_t t = 0;
        for (int s = 0; s < 256; s++) t += ctx_cnt[p][s];
        ctx_tot[p] = t;
        out_lut[p] = 0;
        if (t > 0) active_ctxs[n_active_ctx++] = (uint16_t)p;
    }

    memset(out_cl_cnt, 0, sizeof(uint32_t) * PACA_TANS_MAX_CLUSTERS * 256);
    if (n_active_ctx == 0) return 0.0;

    uint8_t used[1024] = {0};
    float (*c_logp)[256] = (float (*)[256])malloc(num_clusters * sizeof(float[256]));
    uint8_t (*nz_sym)[256] = (uint8_t (*)[256])malloc(n_active_ctx * sizeof(uint8_t[256]));
    uint16_t nz_len[1024];
    if (!c_logp || !nz_sym) {
        free(c_logp); free(nz_sym);
        return 1e30;
    }

    for (uint32_t k = 0; k < num_clusters; k++) {
        uint32_t best_p = active_ctxs[0];
        uint32_t best_t = 0;
        for (uint32_t ai = 0; ai < n_active_ctx; ai++) {
            uint32_t p = active_ctxs[ai];
            if (!used[p] && ctx_tot[p] > best_t) {
                best_t = ctx_tot[p];
                best_p = p;
            }
        }
        used[best_p] = 1;
        double tot = (double)ctx_tot[best_p] + 25.6;
        for (int s = 0; s < 256; s++) {
            c_logp[k][s] = (float)(-log2(((double)ctx_cnt[best_p][s] + 0.1) / tot));
        }
    }

    for (uint32_t ai = 0; ai < n_active_ctx; ai++) {
        uint32_t p = active_ctxs[ai];
        uint16_t nl = 0;
        for (int s = 0; s < 256; s++) {
            if (ctx_cnt[p][s]) nz_sym[ai][nl++] = (uint8_t)s;
        }
        nz_len[ai] = nl;
    }

    int iters = (n_ctx > 256) ? 4 : 5;
    for (int it = 0; it < iters; it++) {
        for (uint32_t ai = 0; ai < n_active_ctx; ai++) {
            uint32_t p = active_ctxs[ai];
            float best_cost = 1e30f;
            uint32_t best_k = 0;
            uint16_t nl = nz_len[ai];
            const uint8_t *ns = nz_sym[ai];
            const uint32_t *row = ctx_cnt[p];

            for (uint32_t k = 0; k < num_clusters; k++) {
                float cost = 0.0f;
                const float *lp = c_logp[k];
                for (uint16_t j = 0; j < nl; j++) {
                    uint8_t s = ns[j];
                    cost += (float)row[s] * lp[s];
                }
                if (cost < best_cost) {
                    best_cost = cost;
                    best_k = k;
                }
            }
            out_lut[p] = (uint8_t)best_k;
        }

        memset(out_cl_cnt, 0, sizeof(uint32_t) * num_clusters * 256);
        for (uint32_t ai = 0; ai < n_active_ctx; ai++) {
            uint32_t p = active_ctxs[ai];
            uint8_t k = out_lut[p];
            uint16_t nl = nz_len[ai];
            const uint8_t *ns = nz_sym[ai];
            const uint32_t *row = ctx_cnt[p];
            uint32_t *dst_c = out_cl_cnt[k];
            for (uint16_t j = 0; j < nl; j++) {
                uint8_t s = ns[j];
                dst_c[s] += row[s];
            }
        }

        for (uint32_t k = 0; k < num_clusters; k++) {
            double tot = 25.6;
            for (int s = 0; s < 256; s++) tot += (double)out_cl_cnt[k][s];
            for (int s = 0; s < 256; s++) {
                c_logp[k][s] = (float)(-log2(((double)out_cl_cnt[k][s] + 0.1) / tot));
            }
        }
    }

    free(c_logp);
    free(nz_sym);

    uint32_t bpl = (num_clusters <= 16) ? 4u : ((num_clusters <= 32) ? 5u : 6u);
    double est_bits = (double)n_ctx * (double)bpl * 0.75; /* tANS-coded LUT estimate */
    for (uint32_t k = 0; k < num_clusters; k++) {
        est_bits += paca_tans_estimate_bits(out_cl_cnt[k], 256, table_log, NULL);
    }
    return est_bits;
}

double paca_cluster_contexts(const uint32_t ctx_cnt[256][256], uint32_t num_clusters,
                             int table_log, uint8_t out_lut[256],
                             uint32_t out_cl_cnt[PACA_TANS_MAX_CLUSTERS][256]) {
    return paca_cluster_contexts_n(ctx_cnt, 256, num_clusters, table_log, out_lut, out_cl_cnt);
}

void paca_learn_p2_classes(const uint32_t p2_cnt[256][256], uint32_t num_classes,
                           uint8_t out_p2_cls[256]) {
    uint32_t dummy[PACA_TANS_MAX_CLUSTERS][256];
    if (num_classes < 2) num_classes = 2;
    if (num_classes > 4) num_classes = 4;
    paca_cluster_contexts_n(p2_cnt, 256, num_classes, 9, out_p2_cls, dummy);
}

/* ============================================================================
 * Public Low-Level Canonical tANS Table Helpers (Shared with paca_img2d.c)
 * ============================================================================ */

uint32_t paca_tans_norm_counts(const uint32_t *counts, uint32_t max_sym,
                               int table_log, uint16_t *freqs, uint8_t *single_sym) {
    return tans_normalize_counts(counts, max_sym, table_log, freqs, single_sym);
}

void paca_tans_build_enc_tbl(const uint16_t *freqs, uint32_t max_sym,
                             int table_log, paca_tans_enc_tbl_t *et) {
    tans_build_enc_table(freqs, max_sym, table_log, et);
}

void paca_tans_write_freq_bits(paca_bitwriter_t *bw, const uint16_t *freqs,
                               uint32_t max_sym, int table_log) {
    write_freq_table_bits(bw, freqs, max_sym, table_log);
}

bool paca_tans_read_dec_lut(paca_bitreader_t *br, uint32_t max_sym,
                            int table_log, const uint8_t *ctx_lut, uint32_t *dec_lut) {
    return read_and_build_dec_lut(br, max_sym, table_log, ctx_lut, dec_lut);
}

uint16_t paca_tans_enc_step_pub(const paca_tans_enc_tbl_t *et, int table_log,
                                uint16_t state, uint8_t sym, uint16_t *out_bits, uint8_t *out_nb) {
    return tans_enc_step(et, table_log, state, sym, out_bits, out_nb);
}

bool paca_tans_dec_step_safe_pub(const uint32_t *lut, uint32_t *st,
                                 uint64_t *bp, uint64_t end_bp,
                                 const uint8_t *buf, size_t buf_len, uint8_t *out_sym) {
    return tans_dec_step_safe(lut, st, bp, end_bp, buf, buf_len, out_sym);
}

bool paca_tans_check_zero_pad_pub(const uint8_t *buf, uint64_t end_bp) {
    return check_lane_zero_pad(buf, end_bp);
}

/* ============================================================================
 * External-Context 8-Way Static 9-Bit tANS (Zero Serial Dep, <=32cl = 64 KiB)
 * Used for MSB->LSB Inter-Plane Conditioning in paca_struct.c!
 * ============================================================================ */

size_t paca_tans_encode_ext_ctx(const uint8_t *in, const uint8_t *ctx_arr, size_t len,
                                uint32_t num_clusters, const uint8_t ctx_lut[256],
                                uint8_t *dst, size_t dst_cap) {
    if (!in || !ctx_arr || !ctx_lut || len < 64u || num_clusters < 2u || num_clusters > 32u) {
        return PACA_ERROR;
    }

    const int table_log = 9;
    const uint32_t M = 512u;

    uint32_t cl_counts[32][256];
    memset(cl_counts, 0, num_clusters * sizeof(uint32_t[256]));
    for (size_t i = 0; i < len; i++) {
        uint8_t cl = ctx_lut[ctx_arr[i]];
        if (cl >= num_clusters) cl = 0;
        cl_counts[cl][in[i]]++;
    }

    uint16_t freqs[32][256];
    for (uint32_t k = 0; k < num_clusters; k++) {
        uint8_t ssym = 0;
        uint32_t act = tans_normalize_counts(cl_counts[k], 256, table_log, freqs[k], &ssym);
        if (act == 0) {
            freqs[k][0] = (uint16_t)(M >> 1);
            freqs[k][1] = (uint16_t)(M >> 1);
        } else if (act == 1) {
            freqs[k][ssym] = (uint16_t)(M - 1u);
            freqs[k][(ssym + 1u) & 255u] = 1u;
        }
    }

    tans_enc_tbl_t *et = g_enc_tbls;
    for (uint32_t k = 0; k < num_clusters; k++) {
        tans_build_enc_table(freqs[k], 256, table_log, &et[k]);
    }

    uint8_t tbl_buf[16384];
    paca_bitwriter_t bw;
    paca_bw_init(&bw, tbl_buf, sizeof(tbl_buf));
    for (uint32_t k = 0; k < num_clusters; k++) {
        write_freq_table_bits(&bw, freqs[k], 256, table_log);
    }
    size_t tbl_bytes = paca_bw_finish(&bw);
    if (bw.overflow || tbl_bytes > 65535u) return PACA_ERROR;

    uint8_t lut_buf[512];
    size_t flat_bytes = (num_clusters <= 16u) ? 128u : 160u;
    size_t t_sz = paca_tans_encode_o0(ctx_lut, 256, num_clusters, 9, lut_buf, sizeof(lut_buf));
    bool lut_use_tans = (t_sz != PACA_ERROR && t_sz < flat_bytes);
    size_t lut_bytes = lut_use_tans ? t_sz : flat_bytes;

    size_t groups = len >> 3;
    size_t rem = len & 7u;
    size_t lstride = groups + 1u;
    size_t payload_cap = (len * 9u) / 8u + 256u;
    if (!ensure_enc_scratch(8u * lstride, payload_cap)) return PACA_ERROR;

    uint16_t *pk_all  = g_enc_scr.bvals;
    uint8_t  *payload = g_enc_scr.payload;

    uint16_t init_states[8];
    uint64_t lane_bits[8];
    size_t pay_pos = 0;

    for (int m = 0; m < 8; m++) {
        uint16_t st = 0;
        uint16_t *pm = pk_all + (size_t)m * lstride;
        size_t lcnt = groups + ((size_t)m < rem ? 1u : 0u);
        if ((size_t)m < rem) {
            size_t idx = groups * 8u + (size_t)m;
            uint8_t cl = ctx_lut[ctx_arr[idx]];
            if (cl >= num_clusters) cl = 0;
            st = tans_enc_step_pk(&et[cl], M, st, in[idx], &pm[groups]);
        }
        for (size_t g = groups; g-- > 0;) {
            size_t idx = g * 8u + (size_t)m;
            uint8_t cl = ctx_lut[ctx_arr[idx]];
            if (cl >= num_clusters) cl = 0;
            st = tans_enc_step_pk(&et[cl], M, st, in[idx], &pm[g]);
        }
        init_states[m] = st;
        size_t nb_bytes = pack_lane_bits_pk(pm, lcnt, payload + pay_pos, payload_cap - pay_pos, &lane_bits[m]);
        if (nb_bytes == PACA_ERROR) return PACA_ERROR;
        pay_pos += nb_bytes;
    }

    uint8_t lbits_buf[80];
    size_t lbits_len = 0;
    for (int m = 0; m < 8; m++) {
        size_t w = paca_uvarint_write(lbits_buf + lbits_len, sizeof(lbits_buf) - lbits_len, lane_bits[m]);
        if (!w) return PACA_ERROR;
        lbits_len += w;
    }

    size_t needed = 1u + lut_bytes + 2u + tbl_bytes + 16u + lbits_len + pay_pos;
    if (dst_cap < needed) return PACA_ERROR;

    size_t pos = 0;
    dst[pos++] = (uint8_t)((num_clusters - 1u) | (lut_use_tans ? 0x40u : 0u));
    if (lut_use_tans) {
        memcpy(dst + pos, lut_buf, lut_bytes);
        pos += lut_bytes;
    } else if (num_clusters <= 16u) {
        for (int i = 0; i < 128; i++) {
            dst[pos++] = (uint8_t)((ctx_lut[2 * i] & 0x0Fu) | ((ctx_lut[2 * i + 1] & 0x0Fu) << 4));
        }
    } else {
        paca_bitwriter_t lbw;
        paca_bw_init(&lbw, dst + pos, lut_bytes);
        for (int i = 0; i < 256; i++) paca_bw_put(&lbw, ctx_lut[i] & 31u, 5);
        paca_bw_finish(&lbw);
        pos += lut_bytes;
    }
    paca_write_le16(dst + pos, (uint16_t)tbl_bytes); pos += 2;
    memcpy(dst + pos, tbl_buf, tbl_bytes); pos += tbl_bytes;
    for (int m = 0; m < 8; m++) { paca_write_le16(dst + pos, init_states[m]); pos += 2; }
    memcpy(dst + pos, lbits_buf, lbits_len); pos += lbits_len;
    memcpy(dst + pos, payload, pay_pos); pos += pay_pos;
    return pos;
}

__attribute__((noinline))
static void tans8_ext_ctx_fast_loop(const uint32_t * restrict lut,
                                    const uint8_t * restrict ctx_lut,
                                    const uint8_t * restrict ctx_arr,
                                    uint32_t st[8], uint64_t bp[8],
                                    const uint8_t * restrict bitbuf,
                                    uint8_t * restrict out,
                                    size_t count) {
    uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    uint32_t s4 = st[4], s5 = st[5], s6 = st[6], s7 = st[7];
    uint64_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
    uint64_t b4 = bp[4], b5 = bp[5], b6 = bp[6], b7 = bp[7];

#define EXT_STEP(S, B, M) do { \
    uint32_t cl = ctx_lut[cp[M]]; \
    uint32_t e  = lut[(cl << 9) | S]; \
    op[M] = (uint8_t)e; \
    uint32_t raw; \
    memcpy(&raw, bitbuf + (B >> 3), 4); \
    raw >>= (B & 7u); \
    uint32_t nb = (e >> 8) & 15u; \
    B += nb; \
    S = (raw & ((1u << nb) - 1u)) + (e >> 16); \
} while (0)

    const uint8_t *cp = ctx_arr;
    uint8_t *op = out;
    for (size_t g = 0; g < count; g++) {
        EXT_STEP(s0, b0, 0);
        EXT_STEP(s1, b1, 1);
        EXT_STEP(s2, b2, 2);
        EXT_STEP(s3, b3, 3);
        EXT_STEP(s4, b4, 4);
        EXT_STEP(s5, b5, 5);
        EXT_STEP(s6, b6, 6);
        EXT_STEP(s7, b7, 7);
        cp += 8;
        op += 8;
    }
#undef EXT_STEP

    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
    st[4] = s4; st[5] = s5; st[6] = s6; st[7] = s7;
    bp[0] = b0; bp[1] = b1; bp[2] = b2; bp[3] = b3;
    bp[4] = b4; bp[5] = b5; bp[6] = b6; bp[7] = b7;
}

size_t paca_tans_decode_ext_ctx(const uint8_t *src, size_t src_len,
                                const uint8_t *ctx_arr,
                                uint8_t *out, size_t out_len) {
    if (!src || !ctx_arr || !out || out_len < 64u || src_len < 1u + 16u) return PACA_ERROR;
    size_t pos = 0;
    uint8_t hdr = src[pos++];
    if ((hdr & 0x80u) != 0u) return PACA_ERROR;
    uint32_t num_clusters = (hdr & 0x3Fu) + 1u;
    bool lut_use_tans = (hdr & 0x40u) != 0u;
    if (num_clusters < 2u || num_clusters > 32u) return PACA_ERROR;

    uint8_t ctx_lut[256] __attribute__((aligned(64)));
    if (lut_use_tans) {
        size_t c = paca_tans_decode_o0(src + pos, src_len - pos, num_clusters, ctx_lut, 256);
        if (c == PACA_ERROR) return PACA_ERROR;
        pos += c;
    } else if (num_clusters <= 16u) {
        if (pos + 128u + 2u + 16u > src_len) return PACA_ERROR;
        for (int i = 0; i < 128; i++) {
            uint8_t b = src[pos++];
            uint8_t lo = b & 0x0Fu, hi = b >> 4;
            if (lo >= num_clusters || hi >= num_clusters) return PACA_ERROR;
            ctx_lut[2 * i] = lo;
            ctx_lut[2 * i + 1] = hi;
        }
    } else {
        if (pos + 160u + 2u + 16u > src_len) return PACA_ERROR;
        paca_bitreader_t lbr;
        paca_br_init(&lbr, src + pos, 160u);
        for (int i = 0; i < 256; i++) {
            uint32_t c = paca_br_get(&lbr, 5);
            if (c >= num_clusters) return PACA_ERROR;
            ctx_lut[i] = (uint8_t)c;
        }
        if (!paca_br_check_clean_eof(&lbr)) return PACA_ERROR;
        pos += 160u;
    }

    if (pos + 2u + 16u > src_len) return PACA_ERROR;
    uint16_t tbl_bytes = paca_read_le16(src + pos); pos += 2;
    if (pos + tbl_bytes + 16u > src_len) return PACA_ERROR;

    uint32_t *lut = g_tans_lut_o1;
    paca_bitreader_t br;
    paca_br_init(&br, src + pos, tbl_bytes);
    for (uint32_t k = 0; k < num_clusters; k++) {
        if (!read_and_build_dec_lut(&br, 256, 9, NULL, lut + (size_t)k * 512u)) return PACA_ERROR;
    }
    if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;
    pos += tbl_bytes;

    uint32_t st[8];
    for (int m = 0; m < 8; m++) {
        st[m] = paca_read_le16(src + pos); pos += 2;
        if (st[m] >= 512u) return PACA_ERROR;
    }

    uint64_t lane_bits[8], bp[8], end_bp[8];
    size_t total_payload = 0;
    for (int m = 0; m < 8; m++) {
        size_t r = paca_uvarint_read(src + pos, src_len - pos, &lane_bits[m]);
        if (!r) return PACA_ERROR;
        pos += r;
        if (lane_bits[m] > (uint64_t)(out_len + 8u) * 9ULL) return PACA_ERROR;
        size_t lbytes = (size_t)((lane_bits[m] + 7u) >> 3);
        bp[m] = (uint64_t)total_payload << 3;
        end_bp[m] = bp[m] + lane_bits[m];
        total_payload += lbytes;
        if (pos + total_payload > src_len) return PACA_ERROR;
    }
    const uint8_t *pay_ptr = src + pos;
    pos += total_payload;

    const size_t avail_src_bytes = (size_t)((src + src_len) - pay_ptr);
    const uint64_t safe_bit_limit = (avail_src_bytes >= 4u) ? ((uint64_t)(avail_src_bytes - 4u) << 3) : 0ULL;

    size_t groups = out_len >> 3;
    size_t rem = out_len & 7u;
    size_t done = 0;

    while (done < groups) {
        uint64_t max_bp = bp[0];
        for (int m = 1; m < 8; m++) if (bp[m] > max_bp) max_bp = bp[m];
        if (max_bp >= safe_bit_limit) break;
        size_t k = (size_t)((safe_bit_limit - max_bp) / 9ULL);
        if (k == 0) break;
        if (k > groups - done) k = groups - done;
        tans8_ext_ctx_fast_loop(lut, ctx_lut, ctx_arr + done * 8u, st, bp, pay_ptr, out + done * 8u, k);
        done += k;
    }

    for (; done < groups; done++) {
        for (int m = 0; m < 8; m++) {
            size_t idx = done * 8u + (size_t)m;
            uint32_t cl = ctx_lut[ctx_arr[idx]];
            uint32_t s_idx = (cl << 9) | st[m];
            uint8_t sym = 0;
            if (!tans_dec_step_safe(lut, &s_idx, &bp[m], end_bp[m], pay_ptr, total_payload, &sym)) {
                return PACA_ERROR;
            }
            st[m] = s_idx;
            out[idx] = sym;
        }
    }
    for (size_t t = 0; t < rem; t++) {
        size_t idx = groups * 8u + t;
        uint32_t cl = ctx_lut[ctx_arr[idx]];
        uint32_t s_idx = (cl << 9) | st[t];
        uint8_t sym = 0;
        if (!tans_dec_step_safe(lut, &s_idx, &bp[t], end_bp[t], pay_ptr, total_payload, &sym)) {
            return PACA_ERROR;
        }
        st[t] = s_idx;
        out[idx] = sym;
    }

    for (int m = 0; m < 8; m++) {
        if (bp[m] != end_bp[m] || st[m] != 0u) return PACA_ERROR;
        if (lane_bits[m] > 0 && !check_lane_zero_pad(pay_ptr, end_bp[m])) return PACA_ERROR;
    }
    return pos;
}

/* ============================================================================
 * Joint Prev-Token 8-Way Striped Static 9-Bit tANS for Gram512/1024/2048!
 *
 * Single 9-bit state per lane across:
 *   1) lut_bk (KB <= 16 clusters x 512 = <= 32 KiB L1D) conditioned on blut[prev_tok]
 *   2) lut_lo (KP <= 48 clusters x 512 = <= 96 KiB L1D) conditioned on plut[(bk<<ash)|prev_tok]
 * Total L1D working set <= 128 KiB, zero separate buffers, zero pre-merge, cross-block reuse!
 * ============================================================================ */

static void gram_kmeans_cluster(const uint32_t *cnt_flat, uint32_t n_ctx, uint32_t n_sym,
                                uint32_t K, uint8_t *out_lut, uint32_t *out_cl_flat) {
    memset(out_lut, 0, n_ctx);
    memset(out_cl_flat, 0, (size_t)K * n_sym * sizeof(uint32_t));
    if (K <= 1u) {
        for (uint32_t p = 0; p < n_ctx; p++) {
            const uint32_t *row = cnt_flat + (size_t)p * n_sym;
            for (uint32_t s = 0; s < n_sym; s++) out_cl_flat[s] += row[s];
        }
        return;
    }

    uint32_t *ct = (uint32_t *)calloc(n_ctx, sizeof(uint32_t));
    uint16_t *act = (uint16_t *)malloc(n_ctx * sizeof(uint16_t));
    uint8_t  *used = (uint8_t *)calloc(n_ctx, 1);
    float    *clp = (float *)malloc((size_t)K * n_sym * sizeof(float));
    if (!ct || !act || !used || !clp) {
        free(ct); free(act); free(used); free(clp);
        return;
    }

    uint32_t n_act = 0;
    for (uint32_t p = 0; p < n_ctx; p++) {
        const uint32_t *row = cnt_flat + (size_t)p * n_sym;
        uint32_t t = 0;
        for (uint32_t s = 0; s < n_sym; s++) t += row[s];
        ct[p] = t;
        if (t > 0) act[n_act++] = (uint16_t)p;
    }
    if (n_act == 0) {
        free(ct); free(act); free(used); free(clp);
        return;
    }

    for (uint32_t k = 0; k < K; k++) {
        uint32_t bp = act[0], bt = 0;
        for (uint32_t ai = 0; ai < n_act; ai++) {
            uint32_t p = act[ai];
            if (!used[p] && ct[p] > bt) { bt = ct[p]; bp = p; }
        }
        used[bp] = 1;
        double tot = (double)ct[bp] + 0.1 * (double)n_sym;
        const uint32_t *row = cnt_flat + (size_t)bp * n_sym;
        float *dst_lp = clp + (size_t)k * n_sym;
        for (uint32_t s = 0; s < n_sym; s++) {
            dst_lp[s] = (float)(-log2(((double)row[s] + 0.1) / tot));
        }
    }

    /* Sparse non-zero symbol list per active context for blazing-fast K-means! */
    uint32_t tot_nz = 0;
    for (uint32_t ai = 0; ai < n_act; ai++) {
        const uint32_t *row = cnt_flat + (size_t)act[ai] * n_sym;
        for (uint32_t s = 0; s < n_sym; s++) if (row[s]) tot_nz++;
    }
    uint32_t *nz_off = (uint32_t *)malloc((n_act + 1u) * sizeof(uint32_t));
    uint8_t  *nz_sym = (uint8_t *)malloc((tot_nz + 1u) * sizeof(uint8_t));
    if (nz_off && nz_sym) {
        uint32_t o = 0;
        for (uint32_t ai = 0; ai < n_act; ai++) {
            nz_off[ai] = o;
            const uint32_t *row = cnt_flat + (size_t)act[ai] * n_sym;
            for (uint32_t s = 0; s < n_sym; s++) if (row[s]) nz_sym[o++] = (uint8_t)s;
        }
        nz_off[n_act] = o;

        for (int it = 0; it < 4; it++) {
            for (uint32_t ai = 0; ai < n_act; ai++) {
                uint32_t p = act[ai];
                const uint32_t *row = cnt_flat + (size_t)p * n_sym;
                uint32_t beg = nz_off[ai], end = nz_off[ai + 1u];
                float bc = 1e30f; uint32_t bk = 0;
                for (uint32_t k = 0; k < K; k++) {
                    const float *lp = clp + (size_t)k * n_sym;
                    float c = 0.0f;
                    for (uint32_t j = beg; j < end; j++) {
                        uint8_t s = nz_sym[j];
                        c += (float)row[s] * lp[s];
                    }
                    if (c < bc) { bc = c; bk = k; }
                }
                out_lut[p] = (uint8_t)bk;
            }
            memset(out_cl_flat, 0, (size_t)K * n_sym * sizeof(uint32_t));
            for (uint32_t ai = 0; ai < n_act; ai++) {
                uint32_t p = act[ai];
                uint32_t k = out_lut[p];
                const uint32_t *row = cnt_flat + (size_t)p * n_sym;
                uint32_t *dst_c = out_cl_flat + (size_t)k * n_sym;
                uint32_t beg = nz_off[ai], end = nz_off[ai + 1u];
                for (uint32_t j = beg; j < end; j++) {
                    uint8_t s = nz_sym[j];
                    dst_c[s] += row[s];
                }
            }
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t *ck = out_cl_flat + (size_t)k * n_sym;
                float *dst_lp = clp + (size_t)k * n_sym;
                double tot = 0.1 * (double)n_sym;
                for (uint32_t s = 0; s < n_sym; s++) tot += (double)ck[s];
                for (uint32_t s = 0; s < n_sym; s++) {
                    dst_lp[s] = (float)(-log2(((double)ck[s] + 0.1) / tot));
                }
            }
        }
    }

    free(nz_off); free(nz_sym);
    free(ct); free(act); free(used); free(clp);
}

size_t paca_tans_encode_gram_psym(const uint16_t *in, const uint8_t *ctx_lb,
                                  size_t len, uint32_t n_alpha,
                                  paca_tans_gram_cache_t *cache, bool try_reuse_only,
                                  uint8_t *dst, size_t dst_cap) {
    if (!in || !ctx_lb || len < 128u || n_alpha <= 256u || n_alpha > PACA_GRAM_MAX_TOK) return PACA_ERROR;
    const uint32_t n_banks = (n_alpha + 255u) >> 8;

    bool reuse = false;
    if (cache && cache->valid && cache->n_alpha == n_alpha && cache->n_banks == n_banks) {
        bool ok_cov = true;
        for (size_t i = 0; i < len; i++) {
            uint16_t tk = in[i];
            uint32_t bk = tk >> 8, lo = tk & 255u;
            uint8_t lb = ctx_lb[i];
            uint8_t cl_b = cache->blut[lb];
            uint8_t cl_p = cache->plut[(bk << 8) | lb];
            if (cache->freqs_bk[cl_b][bk] == 0 || cache->freqs_lo[cl_p][lo] == 0) {
                ok_cov = false;
                break;
            }
        }
        if (ok_cov) reuse = true;
    }

    if (try_reuse_only && !reuse) return PACA_ERROR;

    uint32_t kb = 0, kp = 0;
    uint32_t k_per_bk[8] = {0};
    static _Thread_local uint8_t  loc_blut[256];
    static _Thread_local uint8_t  loc_plut[8u * 256u];
    static _Thread_local uint8_t  loc_prel[8u * 256u];
    static _Thread_local uint16_t loc_fbk[16][8];
    static _Thread_local uint16_t loc_flo[48][256];

    const uint8_t *use_blut = reuse ? cache->blut : loc_blut;
    const uint8_t *use_plut = reuse ? cache->plut : loc_plut;

    if (reuse) {
        kb = cache->kb;
        kp = cache->kp;
        memcpy(loc_fbk, cache->freqs_bk, kb * sizeof(uint16_t[8]));
        memcpy(loc_flo, cache->freqs_lo, kp * sizeof(uint16_t[256]));
    } else {
        kb = (len >= 65536u) ? 8u : 8u;
        uint32_t kp_budget = (len >= 65536u) ? 28u : ((len >= 24576u) ? 24u : 16u);
        if (kp_budget < n_banks) kp_budget = n_banks;
        if (kp_budget > 48u) kp_budget = 48u;

        /* 1. Count bank & payload transitions conditioned on last_byte(prev_SYM) (256 zero-sparsity ctx!) */
        uint32_t bcnt[256][8];
        memset(bcnt, 0, sizeof(bcnt));
        uint32_t bk_tot[8] = {0};
        uint32_t (*pcnt)[256][256] = (uint32_t (*)[256][256])calloc(n_banks, sizeof(uint32_t[256][256]));
        if (!pcnt) return PACA_ERROR;

        for (size_t i = 0; i < len; i++) {
            uint16_t tk = in[i];
            uint32_t bk = tk >> 8, lo = tk & 255u;
            uint8_t lb = ctx_lb[i];
            bcnt[lb][bk]++;
            bk_tot[bk]++;
            pcnt[bk][lb][lo]++;
        }

        uint32_t bcl_cnt[16][8];
        gram_kmeans_cluster((const uint32_t *)bcnt, 256u, n_banks, kb, loc_blut, (uint32_t *)bcl_cnt);
        for (uint32_t k = 0; k < kb; k++) {
            uint32_t tmp_c[8];
            for (uint32_t b = 0; b < n_banks; b++) tmp_c[b] = bcl_cnt[k][b] + 1u;
            uint8_t ssym = 0;
            tans_normalize_counts(tmp_c, n_banks, 9, loc_fbk[k], &ssym);
        }

        /* 2. Proportionally allocate kp_budget clusters across n_banks banks */
        uint32_t alloc_sum = 0;
        uint64_t tot_all = 0;
        for (uint32_t b = 0; b < n_banks; b++) {
            k_per_bk[b] = 1u;
            alloc_sum++;
            tot_all += bk_tot[b];
        }
        while (alloc_sum < kp_budget && tot_all > 0) {
            uint32_t best_b = 0;
            double best_score = -1.0;
            for (uint32_t b = 0; b < n_banks; b++) {
                if (bk_tot[b] == 0) continue;
                double w = (b == 0u) ? 1.25 : 1.0;
                double sc = w * (double)bk_tot[b] / (double)k_per_bk[b];
                if (sc > best_score) { best_score = sc; best_b = b; }
            }
            if (best_score <= 0.0) break;
            k_per_bk[best_b]++;
            alloc_sum++;
        }
        kp = alloc_sum;

        /* 3. Cluster payload8 per bank over the 256 last_byte contexts */
        memset(loc_plut, 0, sizeof(loc_plut));
        memset(loc_prel, 0, sizeof(loc_prel));
        uint32_t pcl_cnt[48][256];
        uint8_t  tmp_lut[256];
        uint32_t base_k = 0;

        for (uint32_t bk = 0; bk < n_banks; bk++) {
            uint32_t kb_i = k_per_bk[bk];
            gram_kmeans_cluster((const uint32_t *)pcnt[bk], 256u, 256u, kb_i, tmp_lut, (uint32_t *)pcl_cnt);
            for (uint32_t c = 0; c < 256u; c++) {
                loc_prel[(bk << 8) | c] = tmp_lut[c];
                loc_plut[(bk << 8) | c] = (uint8_t)(base_k + tmp_lut[c]);
            }
            for (uint32_t k = 0; k < kb_i; k++) {
                uint8_t ssym = 0;
                uint32_t act = tans_normalize_counts(pcl_cnt[k], 256u, 9, loc_flo[base_k + k], &ssym);
                if (act == 0) {
                    loc_flo[base_k + k][0] = 256u;
                    loc_flo[base_k + k][1] = 256u;
                } else if (act == 1) {
                    loc_flo[base_k + k][ssym] = 511u;
                    loc_flo[base_k + k][(ssym + 1u) & 255u] = 1u;
                }
            }
            base_k += kb_i;
        }
        free(pcnt);
    }

    static _Thread_local tans_enc_tbl_t et_bk[16];
    static _Thread_local tans_enc_tbl_t et_lo[48];
    for (uint32_t k = 0; k < kb; k++) tans_build_enc_table(loc_fbk[k], n_banks, 9, &et_bk[k]);
    for (uint32_t k = 0; k < kp; k++) tans_build_enc_table(loc_flo[k], 256u, 9, &et_lo[k]);

    uint8_t blut_buf[512];
    uint8_t plut_buf[2560];
    uint8_t *tbl_buf = NULL;
    size_t blut_sz = 0, plut_sz = 0, tbl_bytes = 0;

    if (!reuse) {
        blut_sz = paca_tans_encode_o0(loc_blut, 256u, kb, 9, blut_buf, sizeof(blut_buf));
        if (blut_sz == PACA_ERROR) return PACA_ERROR;

        uint32_t max_kpb = 1u;
        for (uint32_t b = 0; b < n_banks; b++) if (k_per_bk[b] > max_kpb) max_kpb = k_per_bk[b];
        plut_sz = paca_tans_encode_o0(loc_prel, (size_t)n_banks * 256u, max_kpb, 9, plut_buf, sizeof(plut_buf));
        if (plut_sz == PACA_ERROR) return PACA_ERROR;

        tbl_buf = (uint8_t *)malloc(32768u);
        if (!tbl_buf) return PACA_ERROR;
        paca_bitwriter_t bw;
        paca_bw_init(&bw, tbl_buf, 32768u);
        for (uint32_t k = 0; k < kb; k++) write_freq_table_bits(&bw, loc_fbk[k], n_banks, 9);
        for (uint32_t k = 0; k < kp; k++) write_freq_table_bits(&bw, loc_flo[k], 256u, 9);
        tbl_bytes = paca_bw_finish(&bw);
        if (bw.overflow || tbl_bytes > 65535u) { free(tbl_buf); return PACA_ERROR; }
    }

    size_t total_steps = len * 2u;
    size_t payload_cap = (len * 18u) / 8u + 512u;
    if (!ensure_enc_scratch(total_steps + 2u, payload_cap)) {
        free(tbl_buf);
        return PACA_ERROR;
    }

    uint16_t *pk_lane = g_enc_scr.bvals;
    uint8_t  *payload = g_enc_scr.payload;

    /* Single-lane reverse encoding (decode runs inline inside Gram LZ loop -> 0 lit_u16 buffer!) */
    uint16_t st = 0;
    for (size_t i = len; i-- > 0;) {
        uint16_t tk = in[i];
        uint32_t bk = tk >> 8, lo = tk & 255u;
        uint8_t lb = ctx_lb[i];
        uint8_t cl_b = use_blut[lb];
        uint8_t cl_p = use_plut[(bk << 8) | lb];
        st = tans_enc_step_pk(&et_lo[cl_p], 512u, st, (uint8_t)lo, &pk_lane[i * 2u + 1u]);
        st = tans_enc_step_pk(&et_bk[cl_b], 512u, st, (uint8_t)bk, &pk_lane[i * 2u + 0u]);
    }
    uint64_t total_bits = 0;
    size_t pay_bytes = pack_lane_bits_pk(pk_lane, total_steps, payload, payload_cap, &total_bits);
    if (pay_bytes == PACA_ERROR) { free(tbl_buf); return PACA_ERROR; }

    uint8_t tbits_buf[16];
    size_t tbits_len = paca_uvarint_write(tbits_buf, sizeof(tbits_buf), total_bits);
    if (!tbits_len) { free(tbl_buf); return PACA_ERROR; }

    size_t hdr_extra = reuse ? 1u : (3u + n_banks + blut_sz + plut_sz + 2u + tbl_bytes);
    size_t needed = hdr_extra + 2u + tbits_len + pay_bytes;
    if (dst_cap < needed) { free(tbl_buf); return PACA_ERROR; }

    size_t pos = 0;
    if (reuse) {
        dst[pos++] = 0xFEu;
    } else {
        dst[pos++] = 0xFDu;
        dst[pos++] = (uint8_t)kb;
        dst[pos++] = (uint8_t)kp;
        for (uint32_t b = 0; b < n_banks; b++) dst[pos++] = (uint8_t)k_per_bk[b];
        memcpy(dst + pos, blut_buf, blut_sz); pos += blut_sz;
        memcpy(dst + pos, plut_buf, plut_sz); pos += plut_sz;
        paca_write_le16(dst + pos, (uint16_t)tbl_bytes); pos += 2;
        memcpy(dst + pos, tbl_buf, tbl_bytes); pos += tbl_bytes;
        if (cache) {
            cache->valid   = true;
            cache->n_alpha = (uint16_t)n_alpha;
            cache->n_banks = (uint8_t)n_banks;
            cache->kb      = (uint8_t)kb;
            cache->kp      = (uint8_t)kp;
            memcpy(cache->blut, loc_blut, 256u);
            memcpy(cache->plut, loc_plut, (size_t)n_banks * 256u);
            memcpy(cache->freqs_bk, loc_fbk, kb * sizeof(uint16_t[8]));
            memcpy(cache->freqs_lo, loc_flo, kp * sizeof(uint16_t[256]));
        }
    }
    free(tbl_buf);

    paca_write_le16(dst + pos, st); pos += 2;
    memcpy(dst + pos, tbits_buf, tbits_len); pos += tbits_len;
    memcpy(dst + pos, payload, pay_bytes); pos += pay_bytes;
    return pos;
}

size_t paca_tans_gram_psym_init(const uint8_t *src, size_t src_len,
                                uint32_t n_alpha, size_t n_lits,
                                paca_tans_gram_cache_t *cache,
                                uint32_t *out_init_st, uint64_t *out_total_bits,
                                const uint8_t **out_pay_ptr, size_t *out_pay_bytes) {
    if (!src || !cache || n_lits < 128u || n_alpha <= 256u || n_alpha > PACA_GRAM_MAX_TOK || src_len < 4u) {
        return PACA_ERROR;
    }
    const uint32_t n_banks = (n_alpha + 255u) >> 8;

    size_t pos = 0;
    uint8_t hdr = src[pos++];
    if (hdr == 0xFEu) {
        if (!cache->valid || cache->n_alpha != n_alpha || cache->n_banks != n_banks) return PACA_ERROR;
    } else if (hdr == 0xFDu) {
        if (pos + 2u + n_banks > src_len) return PACA_ERROR;
        uint32_t kb = src[pos++];
        uint32_t kp = src[pos++];
        if (kb < 1u || kb > 16u || kp < n_banks || kp > 48u) return PACA_ERROR;

        uint32_t k_per_bk[8] = {0}, ksum = 0, max_kpb = 1u;
        for (uint32_t b = 0; b < n_banks; b++) {
            k_per_bk[b] = src[pos++];
            if (k_per_bk[b] < 1u || k_per_bk[b] > kp) return PACA_ERROR;
            if (k_per_bk[b] > max_kpb) max_kpb = k_per_bk[b];
            ksum += k_per_bk[b];
        }
        if (ksum != kp) return PACA_ERROR;

        size_t consumed = paca_tans_decode_o0(src + pos, src_len - pos, kb, cache->blut, 256u);
        if (consumed == PACA_ERROR) return PACA_ERROR;
        pos += consumed;

        uint8_t prel[8u * 256u];
        consumed = paca_tans_decode_o0(src + pos, src_len - pos, max_kpb, prel, (size_t)n_banks * 256u);
        if (consumed == PACA_ERROR) return PACA_ERROR;
        pos += consumed;

        uint32_t base_k = 0;
        for (uint32_t c = 0; c < 256u; c++) cache->blut_sh[c] = (uint16_t)((uint32_t)cache->blut[c] << 9);
        memset(cache->plut_lb, 0, sizeof(cache->plut_lb));
        for (uint32_t b = 0; b < n_banks; b++) {
            uint32_t kb_i = k_per_bk[b];
            for (uint32_t c = 0; c < 256u; c++) {
                uint8_t rel = prel[(b << 8) | c];
                if (rel >= kb_i) return PACA_ERROR;
                uint8_t cl = (uint8_t)(base_k + rel);
                cache->plut[(b << 8) | c] = cl;
                cache->plut_lb[(c << 3) | b] = (uint16_t)((uint32_t)cl << 9);
            }
            base_k += kb_i;
        }

        if (pos + 2u + 2u > src_len) return PACA_ERROR;
        uint16_t tbl_bytes = paca_read_le16(src + pos); pos += 2;
        if (pos + tbl_bytes + 2u > src_len) return PACA_ERROR;

        paca_bitreader_t br;
        paca_br_init(&br, src + pos, tbl_bytes);
        for (uint32_t k = 0; k < kb; k++) {
            if (!read_and_build_dec_lut(&br, n_banks, 9, NULL, cache->dec_lut_bk + (size_t)k * 512u)) {
                return PACA_ERROR;
            }
        }
        for (uint32_t k = 0; k < kp; k++) {
            if (!read_and_build_dec_lut(&br, 256u, 9, NULL, cache->dec_lut_lo + (size_t)k * 512u)) {
                return PACA_ERROR;
            }
        }
        if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;
        pos += tbl_bytes;

        cache->valid   = true;
        cache->n_alpha = (uint16_t)n_alpha;
        cache->n_banks = (uint8_t)n_banks;
        cache->kb      = (uint8_t)kb;
        cache->kp      = (uint8_t)kp;
    } else {
        return PACA_ERROR;
    }

    if (pos + 2u > src_len) return PACA_ERROR;
    uint32_t init_st = paca_read_le16(src + pos); pos += 2;
    if (init_st >= 512u) return PACA_ERROR;

    uint64_t total_bits = 0;
    size_t r = paca_uvarint_read(src + pos, src_len - pos, &total_bits);
    if (!r || total_bits > (uint64_t)n_lits * 18ULL) return PACA_ERROR;
    pos += r;

    size_t pay_bytes = (size_t)((total_bits + 7u) >> 3);
    if (pos + pay_bytes > src_len) return PACA_ERROR;

    *out_init_st    = init_st;
    *out_total_bits = total_bits;
    *out_pay_ptr    = src + pos;
    *out_pay_bytes  = pay_bytes;
    return pos + pay_bytes;
}
