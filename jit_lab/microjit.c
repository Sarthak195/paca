#include "microjit.h"

#include <errno.h>
#include <libkern/OSCacheControl.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* ============================================================================
 * High-Resolution Timing & Apple Silicon Cycle Calibration
 * ============================================================================ */

static mach_timebase_info_data_t g_tb = {0, 0};

uint64_t jit_now_ns(void) {
    if (__builtin_expect(g_tb.denom == 0, 0)) {
        mach_timebase_info(&g_tb);
    }
    uint64_t t = mach_absolute_time();
    if (g_tb.numer == g_tb.denom) {
        return t;
    }
    __uint128_t ns = ((__uint128_t)t * g_tb.numer) / g_tb.denom;
    return (uint64_t)ns;
}

void jit_request_pcore(void) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

double jit_calibrate_ghz(void) {
    /* On Apple M4 P-cores, a dependent chain of `add x0, x0, #1` has exact
     * 1-cycle latency. Executing 8 * 4,000,000 = 32,000,000 dependent ADDs
     * after frequency ramp measures active core clock frequency accurately. */
    jit_request_pcore();
    const uint64_t iters = 4000000ULL;
    const uint64_t ops   = iters * 8ULL;

    double best_ghz = 0.0;
    uint64_t sink = 0;
    for (int round = 0; round < 6; round++) {
        uint64_t acc = 1;
        uint64_t n = iters;
        uint64_t t0 = jit_now_ns();
        __asm__ volatile(
            "1:\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "add %0, %0, #1\n\t"
            "subs %1, %1, #1\n\t"
            "b.ne 1b\n\t"
            : "+r"(acc), "+r"(n)
            :
            : "cc"
        );
        uint64_t t1 = jit_now_ns();
        sink += acc;
        double dt_ns = (double)(t1 - t0);
        if (dt_ns > 0.0) {
            double ghz = (double)ops / dt_ns;
            if (ghz > best_ghz) best_ghz = ghz;
        }
    }
    (void)sink;
    return best_ghz > 0.0 ? best_ghz : 4.0;
}

/* ============================================================================
 * macOS ARM64 MAP_JIT Executable Memory Arena
 * ============================================================================ */

int jit_arena_init(jit_arena_t *arena, size_t min_bytes) {
    memset(arena, 0, sizeof(*arena));
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 16384;
    size_t cap = ((min_bytes + (size_t)page_size - 1) / (size_t)page_size) * (size_t)page_size;
    if (cap == 0) cap = (size_t)page_size;

    void *mem = mmap(NULL, cap,
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_JIT,
                     -1, 0);
    if (mem == MAP_FAILED) {
        return -errno;
    }

    arena->base = (uint8_t *)mem;
    arena->capacity = cap;
    arena->used = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    arena->wx_protect_supported = (pthread_jit_write_protect_supported_np() != 0);
#else
    arena->wx_protect_supported = false;
#endif
    return 0;
}

void jit_arena_reset(jit_arena_t *arena) {
    if (arena) arena->used = 0;
}

void jit_arena_destroy(jit_arena_t *arena) {
    if (arena && arena->base) {
        munmap(arena->base, arena->capacity);
        memset(arena, 0, sizeof(*arena));
    }
}

void jit_begin_write(jit_arena_t *arena) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (arena && arena->wx_protect_supported) {
        pthread_jit_write_protect_np(0);
    }
#else
    (void)arena;
#endif
}

void jit_end_write_and_flush(jit_arena_t *arena, void *code_ptr, size_t byte_len) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (arena && arena->wx_protect_supported) {
        pthread_jit_write_protect_np(1);
    }
    if (code_ptr && byte_len > 0) {
        sys_icache_invalidate(code_ptr, byte_len);
    }
#else
    (void)arena;
    if (code_ptr && byte_len > 0) {
        __builtin___clear_cache((char *)code_ptr, (char *)code_ptr + byte_len);
    }
#endif
}

/* ============================================================================
 * ARM64 Instruction Emitter
 * ============================================================================ */

int jit_buf_init(jit_buf_t *b, jit_arena_t *arena, size_t max_insns) {
    /* Align start to 16 bytes for optimal Apple Silicon fetch alignment */
    size_t aligned = (arena->used + 15u) & ~15u;
    size_t need = max_insns * sizeof(uint32_t);
    if (aligned + need > arena->capacity) {
        return -ENOMEM;
    }
    b->code = (uint32_t *)(arena->base + aligned);
    b->count = 0;
    b->cap_insns = max_insns;
    b->overflow = false;
    arena->used = aligned; /* Finalized on jit_buf_finalize */
    return 0;
}

void *jit_buf_finalize(jit_buf_t *b, jit_arena_t *arena, size_t *out_bytes) {
    if (b->overflow) return NULL;
    size_t bytes = b->count * sizeof(uint32_t);
    size_t start_off = (size_t)((uint8_t *)b->code - arena->base);
    arena->used = start_off + bytes;
    if (out_bytes) *out_bytes = bytes;
    return (void *)b->code;
}

void jit_movz_x(jit_buf_t *b, int rd, uint16_t imm16, int hw) {
    jit_emit32(b, 0xD2800000u | (((uint32_t)hw & 3u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void jit_movk_x(jit_buf_t *b, int rd, uint16_t imm16, int hw) {
    jit_emit32(b, 0xF2800000u | (((uint32_t)hw & 3u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void jit_movz_w(jit_buf_t *b, int rd, uint16_t imm16, int hw) {
    jit_emit32(b, 0x52800000u | (((uint32_t)hw & 1u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void jit_movk_w(jit_buf_t *b, int rd, uint16_t imm16, int hw) {
    jit_emit32(b, 0x72800000u | (((uint32_t)hw & 1u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void jit_mov_imm64(jit_buf_t *b, int rd, uint64_t val) {
    jit_movz_x(b, rd, (uint16_t)(val & 0xFFFFu), 0);
    if ((val >> 16) & 0xFFFFu) jit_movk_x(b, rd, (uint16_t)((val >> 16) & 0xFFFFu), 1);
    if ((val >> 32) & 0xFFFFu) jit_movk_x(b, rd, (uint16_t)((val >> 32) & 0xFFFFu), 2);
    if ((val >> 48) & 0xFFFFu) jit_movk_x(b, rd, (uint16_t)((val >> 48) & 0xFFFFu), 3);
}

void jit_mov_x(jit_buf_t *b, int rd, int rm) {
    /* ORR Xd, XZR, Xm */
    jit_emit32(b, 0xAA0003E0u | (((uint32_t)rm & 31u) << 16) | ((uint32_t)rd & 31u));
}

void jit_mov_w(jit_buf_t *b, int rd, int rm) {
    /* ORR Wd, WZR, Wm */
    jit_emit32(b, 0x2A0003E0u | (((uint32_t)rm & 31u) << 16) | ((uint32_t)rd & 31u));
}

void jit_add_x_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12) {
    jit_emit32(b, 0x91000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_sub_x_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12) {
    jit_emit32(b, 0xD1000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_subs_x_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12) {
    jit_emit32(b, 0xF1000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_add_w_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12) {
    jit_emit32(b, 0x11000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_sub_w_imm(jit_buf_t *b, int rd, int rn, uint16_t imm12) {
    jit_emit32(b, 0x51000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_add_x_reg(jit_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    jit_emit32(b, 0x8B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 63u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_add_w_reg(jit_buf_t *b, int rd, int rn, int rm) {
    jit_emit32(b, 0x0B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_sub_w_reg(jit_buf_t *b, int rd, int rn, int rm) {
    jit_emit32(b, 0x4B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_eor_w_reg(jit_buf_t *b, int rd, int rn, int rm) {
    jit_emit32(b, 0x4A000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_orr_w_lsl(jit_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    jit_emit32(b, 0x2A000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_cmp_w_imm(jit_buf_t *b, int rn, uint16_t imm12, bool shift12) {
    uint32_t sh = shift12 ? (1u << 22) : 0u;
    jit_emit32(b, 0x7100001Fu | sh | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5));
}

void jit_cmp_x_reg(jit_buf_t *b, int rn, int rm) {
    jit_emit32(b, 0xEB00001Fu | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5));
}

void jit_cmp_w_reg(jit_buf_t *b, int rn, int rm) {
    jit_emit32(b, 0x6B00001Fu | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5));
}

void jit_csel_w(jit_buf_t *b, int rd, int rn, int rm, int cond) {
    jit_emit32(b, 0x1A800000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)cond & 15u) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_csel_x(jit_buf_t *b, int rd, int rn, int rm, int cond) {
    jit_emit32(b, 0x9A800000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)cond & 15u) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_ubfm_w(jit_buf_t *b, int rd, int rn, int immr, int imms) {
    jit_emit32(b, 0x53000000u | (((uint32_t)immr & 31u) << 16) |
                  (((uint32_t)imms & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_ubfx_w(jit_buf_t *b, int rd, int rn, int lsb, int width) {
    jit_ubfm_w(b, rd, rn, lsb, lsb + width - 1);
}

void jit_lsr_w_imm(jit_buf_t *b, int rd, int rn, int shift) {
    jit_ubfm_w(b, rd, rn, shift, 31);
}

void jit_madd_w(jit_buf_t *b, int rd, int rn, int rm, int ra) {
    jit_emit32(b, 0x1B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)ra & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void jit_ldr_w_reg_lsl2(jit_buf_t *b, int rt, int rn, int rm) {
    jit_emit32(b, 0xB8607800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_ldrh_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off) {
    jit_emit32(b, 0x79400000u | ((((uint32_t)byte_off >> 1) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_ldr_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off) {
    jit_emit32(b, 0xB9400000u | ((((uint32_t)byte_off >> 2) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_str_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off) {
    jit_emit32(b, 0xB9000000u | ((((uint32_t)byte_off >> 2) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_ldr_x_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off) {
    jit_emit32(b, 0xF9400000u | ((((uint32_t)byte_off >> 3) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_str_x_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off) {
    jit_emit32(b, 0xF9000000u | ((((uint32_t)byte_off >> 3) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_strb_w_imm(jit_buf_t *b, int rt, int rn, uint16_t byte_off) {
    jit_emit32(b, 0x39000000u | (((uint32_t)byte_off & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_strb_w_post(jit_buf_t *b, int rt, int rn, int simm9) {
    jit_emit32(b, 0x38000400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void jit_stp_x_pre(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    jit_emit32(b, 0xA9800000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void jit_ldp_x_post(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    jit_emit32(b, 0xA8C00000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void jit_stp_x_off(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    jit_emit32(b, 0xA9000000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void jit_ldp_x_off(jit_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    jit_emit32(b, 0xA9400000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void jit_nop(jit_buf_t *b) { jit_emit32(b, 0xD503201Fu); }
void jit_ret(jit_buf_t *b) { jit_emit32(b, 0xD65F03C0u); }

size_t jit_b_placeholder(jit_buf_t *b) {
    size_t idx = b->count;
    jit_emit32(b, 0x14000000u);
    return idx;
}

size_t jit_b_cond_placeholder(jit_buf_t *b, int cond) {
    size_t idx = b->count;
    jit_emit32(b, 0x54000000u | ((uint32_t)cond & 15u));
    return idx;
}

size_t jit_cbz_x_placeholder(jit_buf_t *b, int rt) {
    size_t idx = b->count;
    jit_emit32(b, 0xB4000000u | ((uint32_t)rt & 31u));
    return idx;
}

size_t jit_cbnz_x_placeholder(jit_buf_t *b, int rt) {
    size_t idx = b->count;
    jit_emit32(b, 0xB5000000u | ((uint32_t)rt & 31u));
    return idx;
}

void jit_patch_b(jit_buf_t *b, size_t insn_idx, size_t target_idx) {
    int32_t delta = (int32_t)((intptr_t)target_idx - (intptr_t)insn_idx);
    b->code[insn_idx] = (b->code[insn_idx] & 0xFC000000u) | ((uint32_t)delta & 0x03FFFFFFu);
}

void jit_patch_b_cond(jit_buf_t *b, size_t insn_idx, size_t target_idx) {
    int32_t delta = (int32_t)((intptr_t)target_idx - (intptr_t)insn_idx);
    b->code[insn_idx] = (b->code[insn_idx] & 0xFF00001Fu) | (((uint32_t)delta & 0x7FFFFu) << 5);
}

void jit_patch_cbz(jit_buf_t *b, size_t insn_idx, size_t target_idx) {
    int32_t delta = (int32_t)((intptr_t)target_idx - (intptr_t)insn_idx);
    b->code[insn_idx] = (b->code[insn_idx] & 0xFF00001Fu) | (((uint32_t)delta & 0x7FFFFu) << 5);
}

/* ============================================================================
 * Copy-and-Patch Stencil Engine (Pre-assembled ARM64 Stencils)
 * ============================================================================ */

size_t jit_copy_stencil(jit_buf_t *b, const jit_stencil_t *stencil) {
    size_t base_idx = b->count;
    if (b->count + stencil->num_insns > b->cap_insns) {
        b->overflow = true;
        return base_idx;
    }
    memcpy(&b->code[base_idx], stencil->insns, stencil->num_insns * sizeof(uint32_t));
    b->count += stencil->num_insns;
    return base_idx;
}

void jit_patch_stencil_u64(jit_buf_t *b, size_t base_idx, const jit_stencil_t *stencil,
                           uint16_t hole_id, uint64_t value) {
    for (size_t i = 0; i < stencil->num_patches; i++) {
        if (stencil->patches[i].hole_id != hole_id) continue;
        size_t pos = base_idx + stencil->patches[i].insn_offset;
        if (stencil->patches[i].kind == JIT_PATCH_MOV64_4INSN) {
            for (int hw = 0; hw < 4; hw++) {
                uint16_t imm = (uint16_t)((value >> (hw * 16)) & 0xFFFFu);
                b->code[pos + hw] = (b->code[pos + hw] & ~(0xFFFFu << 5)) | ((uint32_t)imm << 5);
            }
        } else if (stencil->patches[i].kind == JIT_PATCH_MOV16_IMM) {
            uint16_t imm = (uint16_t)(value & 0xFFFFu);
            b->code[pos] = (b->code[pos] & ~(0xFFFFu << 5)) | ((uint32_t)imm << 5);
        }
    }
}

void jit_patch_stencil_branch(jit_buf_t *b, size_t base_idx, const jit_stencil_t *stencil,
                              uint16_t hole_id, size_t target_idx) {
    for (size_t i = 0; i < stencil->num_patches; i++) {
        if (stencil->patches[i].hole_id != hole_id) continue;
        size_t pos = base_idx + stencil->patches[i].insn_offset;
        if (stencil->patches[i].kind == JIT_PATCH_B_REL26) {
            jit_patch_b(b, pos, target_idx);
        } else if (stencil->patches[i].kind == JIT_PATCH_BCOND_REL19) {
            jit_patch_b_cond(b, pos, target_idx);
        }
    }
}

/* Pre-assembled ARM64 stencils for Copy-and-Patch Transform Pipeline */
__asm__(
    ".text\n"
    ".p2align 2\n"

    "_st_tf_prologue_start:\n"
    "mov x3, #0\n"
    "mov w4, #0\n"
    "1: cbz x2, 1b\n"          /* insn 2: BCOND_REL19 hole 1 (exit) */
    "_st_tf_prologue_end:\n"

    "_st_tf_load_start:\n"
    "ldrb w5, [x0], #1\n"
    "_st_tf_load_end:\n"

    "_st_tf_xor_start:\n"
    "movz w6, #0\n"            /* insn 0: MOV16 hole 1 (xor_key) */
    "eor w5, w5, w6\n"
    "_st_tf_xor_end:\n"

    "_st_tf_add_start:\n"
    "movz w6, #0\n"            /* insn 0: MOV16 hole 1 (add_bias) */
    "add w5, w5, w6\n"
    "and w5, w5, #0xff\n"
    "_st_tf_add_end:\n"

    "_st_tf_delta_start:\n"
    "add w4, w4, w5\n"
    "and w4, w4, #0xff\n"
    "mov w5, w4\n"
    "_st_tf_delta_end:\n"

    "_st_tf_latch_start:\n"
    "strb w5, [x1], #1\n"
    "add x3, x3, x5\n"
    "subs x2, x2, #1\n"
    "2: b.ne 2b\n"             /* insn 3: BCOND_REL19 hole 1 (loop) */
    "_st_tf_latch_end:\n"

    "_st_tf_epilogue_start:\n"
    "mov x0, x3\n"
    "ret\n"
    "_st_tf_epilogue_end:\n"
);

extern const uint32_t st_tf_prologue_start[], st_tf_prologue_end[];
extern const uint32_t st_tf_load_start[],     st_tf_load_end[];
extern const uint32_t st_tf_xor_start[],      st_tf_xor_end[];
extern const uint32_t st_tf_add_start[],      st_tf_add_end[];
extern const uint32_t st_tf_delta_start[],    st_tf_delta_end[];
extern const uint32_t st_tf_latch_start[],    st_tf_latch_end[];
extern const uint32_t st_tf_epilogue_start[], st_tf_epilogue_end[];

cp_transform_fn_t jit_compile_cp_pipeline(jit_arena_t *arena,
                                          uint8_t xor_key,
                                          uint8_t add_bias,
                                          bool enable_delta,
                                          size_t *out_code_bytes) {
    static const jit_patch_site_t p_pro[] = {{2, JIT_PATCH_BCOND_REL19, 1}};
    static const jit_patch_site_t p_imm[] = {{0, JIT_PATCH_MOV16_IMM,   1}};
    static const jit_patch_site_t p_lat[] = {{3, JIT_PATCH_BCOND_REL19, 1}};

    jit_stencil_t st_pro = {"tf_pro", st_tf_prologue_start, (size_t)(st_tf_prologue_end - st_tf_prologue_start), p_pro, 1};
    jit_stencil_t st_ld  = {"tf_ld",  st_tf_load_start,     (size_t)(st_tf_load_end - st_tf_load_start),         NULL,  0};
    jit_stencil_t st_xor = {"tf_xor", st_tf_xor_start,      (size_t)(st_tf_xor_end - st_tf_xor_start),           p_imm, 1};
    jit_stencil_t st_add = {"tf_add", st_tf_add_start,      (size_t)(st_tf_add_end - st_tf_add_start),           p_imm, 1};
    jit_stencil_t st_del = {"tf_del", st_tf_delta_start,    (size_t)(st_tf_delta_end - st_tf_delta_start),       NULL,  0};
    jit_stencil_t st_lat = {"tf_lat", st_tf_latch_start,    (size_t)(st_tf_latch_end - st_tf_latch_start),       p_lat, 1};
    jit_stencil_t st_epi = {"tf_epi", st_tf_epilogue_start, (size_t)(st_tf_epilogue_end - st_tf_epilogue_start), NULL,  0};

    jit_buf_t b;
    if (jit_buf_init(&b, arena, 64) != 0) return NULL;

    jit_begin_write(arena);

    size_t pro_base = jit_copy_stencil(&b, &st_pro);
    size_t loop_top = jit_copy_stencil(&b, &st_ld);
    if (xor_key != 0) {
        size_t x_base = jit_copy_stencil(&b, &st_xor);
        jit_patch_stencil_u64(&b, x_base, &st_xor, 1, xor_key);
    }
    if (add_bias != 0) {
        size_t a_base = jit_copy_stencil(&b, &st_add);
        jit_patch_stencil_u64(&b, a_base, &st_add, 1, add_bias);
    }
    if (enable_delta) {
        jit_copy_stencil(&b, &st_del);
    }
    size_t lat_base = jit_copy_stencil(&b, &st_lat);
    size_t epi_base = jit_copy_stencil(&b, &st_epi);

    jit_patch_stencil_branch(&b, pro_base, &st_pro, 1, epi_base);
    jit_patch_stencil_branch(&b, lat_base, &st_lat, 1, loop_top);

    size_t bytes = 0;
    void *fn = jit_buf_finalize(&b, arena, &bytes);
    jit_end_write_and_flush(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (cp_transform_fn_t)fn;
}

/* ============================================================================
 * Copy-and-Patch Stitched 4-Way rANS Decoder (PROB_BITS=12, RANS_L=65536)
 * ============================================================================ */

__asm__(
    ".text\n"
    ".p2align 2\n"

    "_st_r4_prologue_start:\n"
    "stp x19, x20, [sp, #-16]!\n"
    "3: cbz x3, 3b\n"               /* insn 1: BCOND_REL19 hole 1 (exit) */
    "movz x4, #0, lsl #0\n"         /* insn 2..5: MOV64 hole 2 (lut ptr) */
    "movk x4, #0, lsl #16\n"
    "movk x4, #0, lsl #32\n"
    "movk x4, #0, lsl #48\n"
    "movz w19, #0, lsl #0\n"        /* insn 6..7: MOV16 hole 3/4 (tf_key lo/hi) */
    "movk w19, #0, lsl #16\n"
    "ldr w5, [x0, #0]\n"
    "ldr w6, [x0, #4]\n"
    "ldr w7, [x0, #8]\n"
    "ldr w8, [x0, #12]\n"
    "ldr x9,  [x1, #0]\n"
    "ldr x10, [x1, #8]\n"
    "ldr x11, [x1, #16]\n"
    "ldr x12, [x1, #24]\n"
    "_st_r4_prologue_end:\n"

    /* Decodes 4 rANS lanes (PROB_BITS=12, RANS_L=65536), packs 4 output bytes into w20 */
    "_st_r4_body_start:\n"
    /* --- Lane 0 --- */
    "ubfx w13, w5, #0, #12\n"
    "ldr  w13, [x4, x13, lsl #2]\n"
    "ldrh w16, [x9]\n"
    "and  w20, w13, #0xff\n"
    "ubfx w14, w13, #8, #12\n"
    "lsr  w15, w13, #20\n"
    "lsr  w5,  w5,  #12\n"
    "madd w5,  w15, w5, w14\n"
    "orr  w16, w16, w5, lsl #16\n"
    "add  x17, x9,  #2\n"
    "cmp  w5,  #16, lsl #12\n"
    "csel w5,  w16, w5, lo\n"
    "csel x9,  x17, x9, lo\n"

    /* --- Lane 1 --- */
    "ubfx w13, w6, #0, #12\n"
    "ldr  w13, [x4, x13, lsl #2]\n"
    "ldrh w16, [x10]\n"
    "bfi  w20, w13, #8, #8\n"
    "ubfx w14, w13, #8, #12\n"
    "lsr  w15, w13, #20\n"
    "lsr  w6,  w6,  #12\n"
    "madd w6,  w15, w6, w14\n"
    "orr  w16, w16, w6, lsl #16\n"
    "add  x17, x10, #2\n"
    "cmp  w6,  #16, lsl #12\n"
    "csel w6,  w16, w6, lo\n"
    "csel x10, x17, x10, lo\n"

    /* --- Lane 2 --- */
    "ubfx w13, w7, #0, #12\n"
    "ldr  w13, [x4, x13, lsl #2]\n"
    "ldrh w16, [x11]\n"
    "bfi  w20, w13, #16, #8\n"
    "ubfx w14, w13, #8, #12\n"
    "lsr  w15, w13, #20\n"
    "lsr  w7,  w7,  #12\n"
    "madd w7,  w15, w7, w14\n"
    "orr  w16, w16, w7, lsl #16\n"
    "add  x17, x11, #2\n"
    "cmp  w7,  #16, lsl #12\n"
    "csel w7,  w16, w7, lo\n"
    "csel x11, x17, x11, lo\n"

    /* --- Lane 3 --- */
    "ubfx w13, w8, #0, #12\n"
    "ldr  w13, [x4, x13, lsl #2]\n"
    "ldrh w16, [x12]\n"
    "bfi  w20, w13, #24, #8\n"
    "ubfx w14, w13, #8, #12\n"
    "lsr  w15, w13, #20\n"
    "lsr  w8,  w8,  #12\n"
    "madd w8,  w15, w8, w14\n"
    "orr  w16, w16, w8, lsl #16\n"
    "add  x17, x12, #2\n"
    "cmp  w8,  #16, lsl #12\n"
    "csel w8,  w16, w8, lo\n"
    "csel x12, x17, x12, lo\n"
    "_st_r4_body_end:\n"

    /* Fused 4-byte XOR post-transform: 1 instruction! */
    "_st_r4_tf_xor_start:\n"
    "eor  w20, w20, w19\n"
    "_st_r4_tf_xor_end:\n"

    /* Fused 4-byte Delta prefix-sum post-transform using w19 carry byte */
    "_st_r4_tf_delta_start:\n"
    "and  w13, w20, #0xff\n"
    "add  w19, w19, w13\n"
    "and  w19, w19, #0xff\n"
    "bfi  w20, w19, #0, #8\n"
    "ubfx w13, w20, #8, #8\n"
    "add  w19, w19, w13\n"
    "and  w19, w19, #0xff\n"
    "bfi  w20, w19, #8, #8\n"
    "ubfx w13, w20, #16, #8\n"
    "add  w19, w19, w13\n"
    "and  w19, w19, #0xff\n"
    "bfi  w20, w19, #16, #8\n"
    "ubfx w13, w20, #24, #8\n"
    "add  w19, w19, w13\n"
    "and  w19, w19, #0xff\n"
    "bfi  w20, w19, #24, #8\n"
    "_st_r4_tf_delta_end:\n"

    "_st_r4_latch_start:\n"
    "str  w20, [x2], #4\n"
    "subs x3, x3, #1\n"
    "4: b.ne 4b\n"                  /* insn 2: BCOND_REL19 hole 1 (loop) */
    "_st_r4_latch_end:\n"

    "_st_r4_epilogue_start:\n"
    "str w5, [x0, #0]\n"
    "str w6, [x0, #4]\n"
    "str w7, [x0, #8]\n"
    "str w8, [x0, #12]\n"
    "str x9,  [x1, #0]\n"
    "str x10, [x1, #8]\n"
    "str x11, [x1, #16]\n"
    "str x12, [x1, #24]\n"
    "ldp x19, x20, [sp], #16\n"
    "ret\n"
    "_st_r4_epilogue_end:\n"

    "_st_r4_early_exit_start:\n"
    "ldp x19, x20, [sp], #16\n"
    "ret\n"
    "_st_r4_early_exit_end:\n"
);

extern const uint32_t st_r4_prologue_start[],   st_r4_prologue_end[];
extern const uint32_t st_r4_body_start[],       st_r4_body_end[];
extern const uint32_t st_r4_tf_xor_start[],     st_r4_tf_xor_end[];
extern const uint32_t st_r4_tf_delta_start[],   st_r4_tf_delta_end[];
extern const uint32_t st_r4_latch_start[],      st_r4_latch_end[];
extern const uint32_t st_r4_epilogue_start[],   st_r4_epilogue_end[];
extern const uint32_t st_r4_early_exit_start[], st_r4_early_exit_end[];

jit_rans_decode_fn_t jit_compile_cp_rans4_decoder(jit_arena_t *arena,
                                                  const uint32_t *lut,
                                                  int post_transform,
                                                  uint8_t transform_key,
                                                  size_t *out_code_bytes) {
    static const jit_patch_site_t p_pro[] = {
        {1, JIT_PATCH_BCOND_REL19, 1}, /* early exit */
        {2, JIT_PATCH_MOV64_4INSN, 2}, /* lut ptr */
        {6, JIT_PATCH_MOV16_IMM,   3}, /* key lo16 */
        {7, JIT_PATCH_MOV16_IMM,   4}, /* key hi16 */
    };
    static const jit_patch_site_t p_lat[] = {
        {2, JIT_PATCH_BCOND_REL19, 1}, /* loop back */
    };

    jit_stencil_t st_pro = {"r4_pro",  st_r4_prologue_start,   (size_t)(st_r4_prologue_end - st_r4_prologue_start),     p_pro, 4};
    jit_stencil_t st_bod = {"r4_bod",  st_r4_body_start,       (size_t)(st_r4_body_end - st_r4_body_start),             NULL,  0};
    jit_stencil_t st_xor = {"r4_xor",  st_r4_tf_xor_start,     (size_t)(st_r4_tf_xor_end - st_r4_tf_xor_start),         NULL,  0};
    jit_stencil_t st_del = {"r4_del",  st_r4_tf_delta_start,   (size_t)(st_r4_tf_delta_end - st_r4_tf_delta_start),     NULL,  0};
    jit_stencil_t st_lat = {"r4_lat",  st_r4_latch_start,      (size_t)(st_r4_latch_end - st_r4_latch_start),           p_lat, 1};
    jit_stencil_t st_epi = {"r4_epi",  st_r4_epilogue_start,   (size_t)(st_r4_epilogue_end - st_r4_epilogue_start),     NULL,  0};
    jit_stencil_t st_ext = {"r4_exit", st_r4_early_exit_start, (size_t)(st_r4_early_exit_end - st_r4_early_exit_start), NULL,  0};

    jit_buf_t b;
    if (jit_buf_init(&b, arena, 160) != 0) return NULL;

    jit_begin_write(arena);

    size_t pro_base = jit_copy_stencil(&b, &st_pro);
    jit_patch_stencil_u64(&b, pro_base, &st_pro, 2, (uint64_t)(uintptr_t)lut);
    if (post_transform == CP_TRANSFORM_XOR) {
        uint16_t k2 = (uint16_t)((uint16_t)transform_key | ((uint16_t)transform_key << 8));
        jit_patch_stencil_u64(&b, pro_base, &st_pro, 3, k2);
        jit_patch_stencil_u64(&b, pro_base, &st_pro, 4, k2);
    } else {
        jit_patch_stencil_u64(&b, pro_base, &st_pro, 3, 0);
        jit_patch_stencil_u64(&b, pro_base, &st_pro, 4, 0);
    }

    size_t loop_top = jit_copy_stencil(&b, &st_bod);
    if (post_transform == CP_TRANSFORM_XOR) {
        jit_copy_stencil(&b, &st_xor);
    } else if (post_transform == CP_TRANSFORM_DELTA) {
        jit_copy_stencil(&b, &st_del);
    }
    size_t lat_base = jit_copy_stencil(&b, &st_lat);
    jit_copy_stencil(&b, &st_epi);
    size_t ext_base = jit_copy_stencil(&b, &st_ext);

    jit_patch_stencil_branch(&b, pro_base, &st_pro, 1, ext_base);
    jit_patch_stencil_branch(&b, lat_base, &st_lat, 1, loop_top);

    size_t bytes = 0;
    void *fn = jit_buf_finalize(&b, arena, &bytes);
    jit_end_write_and_flush(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (jit_rans_decode_fn_t)fn;
}

/* ============================================================================
 * Direct Micro-JIT Emitter for Specialized 4-way & 8-way rANS Decoders
 *
 * Emits pipeline-interleaved ARM64 instructions with constant-folded LUT
 * address, PROB_BITS, and RANS_L=65536 (#16, LSL #12).
 * ============================================================================ */

static void emit_rans_lane(jit_buf_t *b,
                           int reg_s, int reg_p, int reg_lut,
                           int reg_out, int out_off,
                           int prob_bits,
                           int post_transform, int reg_tf) {
    /* Scratch regs: w13, w14, w15, w16, x17 */
    jit_ubfx_w(b, 13, reg_s, 0, prob_bits);         /* w13 = state & mask */
    jit_ldr_w_reg_lsl2(b, 13, reg_lut, 13);         /* w13 = lut[slot] */
    jit_ldrh_w_imm(b, 16, reg_p, 0);                /* w16 = *(u16*)ptr (speculative) */
    if (post_transform == CP_TRANSFORM_XOR) {
        jit_eor_w_reg(b, 14, 13, reg_tf);
        jit_strb_w_imm(b, 14, reg_out, (uint16_t)out_off);
    } else if (post_transform == CP_TRANSFORM_DELTA) {
        jit_add_w_reg(b, reg_tf, reg_tf, 13);
        jit_strb_w_imm(b, reg_tf, reg_out, (uint16_t)out_off);
    } else {
        jit_strb_w_imm(b, 13, reg_out, (uint16_t)out_off);
    }
    jit_ubfx_w(b, 14, 13, 8, 12);                   /* w14 = bias */
    jit_lsr_w_imm(b, 15, 13, 20);                   /* w15 = freq */
    jit_lsr_w_imm(b, reg_s, reg_s, prob_bits);      /* w_s = state >> prob_bits */
    jit_madd_w(b, reg_s, 15, reg_s, 14);            /* w_s = freq * q + bias */
    jit_orr_w_lsl(b, 16, 16, reg_s, 16);            /* w16 = (state << 16) | word */
    jit_add_x_imm(b, 17, reg_p, 2);                 /* x17 = ptr + 2 */
    jit_cmp_w_imm(b, reg_s, 16, true);              /* cmp state, #65536 */
    jit_csel_w(b, reg_s, 16, reg_s, ARM64_COND_LO); /* branchless refill state */
    jit_csel_x(b, reg_p, 17, reg_p, ARM64_COND_LO); /* branchless advance ptr */
}

/* Pipeline-scheduled 4-lane batch (hides L1D 4-cycle load latency across 4 lanes) */
static void emit_rans_quad_scheduled(jit_buf_t *b,
                                     const int s_regs[4],
                                     const int p_regs[4],
                                     int reg_lut, int reg_out, int out_base,
                                     int prob_bits) {
    /* Issue all 4 LUT loads up front into w13, w14, w15, w16?
     * We have w13, w14, w15, w16, w17 available as 5 scratch regs.
     * Keep entries in w13, w14, w15, w16; use x17 for temp! Wait: we need 2 temps
     * for bias/freq, so do pairs or store output immediately then reuse!
     * Actually, issue 2 pairs of LUT loads + speculative u16 loads! */
    for (int pair = 0; pair < 2; pair++) {
        int i0 = pair * 2;
        int i1 = pair * 2 + 1;
        int s0 = s_regs[i0], s1 = s_regs[i1];
        int p0 = p_regs[i0], p1 = p_regs[i1];

        /* Issue both slot extracts & LUT loads + both speculative u16 loads */
        jit_ubfx_w(b, 13, s0, 0, prob_bits);
        jit_ubfx_w(b, 14, s1, 0, prob_bits);
        jit_ldr_w_reg_lsl2(b, 13, reg_lut, 13);     /* w13 = e0 */
        jit_ldr_w_reg_lsl2(b, 14, reg_lut, 14);     /* w14 = e1 */
        jit_ldrh_w_imm(b, 15, p0, 0);               /* w15 = word0 */
        jit_ldrh_w_imm(b, 16, p1, 0);               /* w16 = word1 */

        /* Store decoded symbols */
        jit_strb_w_imm(b, 13, reg_out, (uint16_t)(out_base + i0));
        jit_strb_w_imm(b, 14, reg_out, (uint16_t)(out_base + i1));

        /* Update lane i0 */
        jit_ubfx_w(b, 17, 13, 8, 12);               /* w17 = bias0 */
        jit_lsr_w_imm(b, 13, 13, 20);               /* w13 = freq0 */
        jit_lsr_w_imm(b, s0, s0, prob_bits);
        jit_madd_w(b, s0, 13, s0, 17);
        jit_orr_w_lsl(b, 15, 15, s0, 16);
        jit_add_x_imm(b, 17, p0, 2);
        jit_cmp_w_imm(b, s0, 16, true);
        jit_csel_w(b, s0, 15, s0, ARM64_COND_LO);
        jit_csel_x(b, p0, 17, p0, ARM64_COND_LO);

        /* Update lane i1 */
        jit_ubfx_w(b, 17, 14, 8, 12);               /* w17 = bias1 */
        jit_lsr_w_imm(b, 14, 14, 20);               /* w14 = freq1 */
        jit_lsr_w_imm(b, s1, s1, prob_bits);
        jit_madd_w(b, s1, 14, s1, 17);
        jit_orr_w_lsl(b, 16, 16, s1, 16);
        jit_add_x_imm(b, 17, p1, 2);
        jit_cmp_w_imm(b, s1, 16, true);
        jit_csel_w(b, s1, 16, s1, ARM64_COND_LO);
        jit_csel_x(b, p1, 17, p1, ARM64_COND_LO);
    }
}

jit_rans_decode_fn_t jit_compile_rans_decoder(jit_arena_t *arena,
                                              int ways,
                                              const uint32_t *lut,
                                              int prob_bits,
                                              int post_transform,
                                              uint8_t transform_key,
                                              size_t *out_code_bytes) {
    if (ways != 4 && ways != 8) return NULL;
    if (prob_bits < 8 || prob_bits > 12) return NULL;

    jit_buf_t b;
    if (jit_buf_init(&b, arena, 512) != 0) return NULL;

    jit_begin_write(arena);

    const bool need_save_wide = (ways == 8);
    const bool need_tf_reg    = (post_transform != CP_TRANSFORM_NONE);

    /* Prologue */
    if (need_save_wide) {
        /* Save x19..x28 (10 regs = 80 bytes, 16-byte aligned) */
        jit_stp_x_pre(&b, 19, 20, ARM64_SP, -80);
        jit_stp_x_off(&b, 21, 22, ARM64_SP, 16);
        jit_stp_x_off(&b, 23, 24, ARM64_SP, 32);
        jit_stp_x_off(&b, 25, 26, ARM64_SP, 48);
        jit_stp_x_off(&b, 27, 28, ARM64_SP, 64);
    } else if (need_tf_reg) {
        jit_stp_x_pre(&b, 19, 20, ARM64_SP, -16);
    }

    size_t early_exit_br = jit_cbz_x_placeholder(&b, 3); /* cbz num_groups, exit */

    /* Materialize hardcoded LUT pointer into x4 */
    jit_mov_imm64(&b, 4, (uint64_t)(uintptr_t)lut);

    /* Optional transform register: x27 for 8-way, x19 for 4-way */
    int reg_tf = need_save_wide ? 27 : 19;
    if (post_transform == CP_TRANSFORM_XOR) {
        jit_movz_w(&b, reg_tf, transform_key, 0);
    } else if (post_transform == CP_TRANSFORM_DELTA) {
        jit_movz_w(&b, reg_tf, 0, 0);
    }

    /* Register assignments (NEVER x18!) */
    const int s_regs[8] = {5, 6, 7, 8, 19, 20, 21, 22};
    const int p_regs[8] = {9, 10, 11, 12, 23, 24, 25, 26};

    for (int i = 0; i < ways; i++) {
        jit_ldr_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    }
    for (int i = 0; i < ways; i++) {
        jit_ldr_x_imm(&b, p_regs[i], 1, (uint16_t)(i * 8));
    }

    /* Main decode loop */
    size_t loop_top = jit_pos(&b);

    if (post_transform == CP_TRANSFORM_NONE) {
        emit_rans_quad_scheduled(&b, &s_regs[0], &p_regs[0], 4, 2, 0, prob_bits);
        if (ways == 8) {
            emit_rans_quad_scheduled(&b, &s_regs[4], &p_regs[4], 4, 2, 4, prob_bits);
        }
    } else {
        for (int i = 0; i < ways; i++) {
            emit_rans_lane(&b, s_regs[i], p_regs[i], 4, 2, i, prob_bits, post_transform, reg_tf);
        }
    }

    jit_add_x_imm(&b, 2, 2, (uint16_t)ways); /* out += ways */
    jit_subs_x_imm(&b, 3, 3, 1);             /* num_groups-- */
    size_t back_br = jit_b_cond_placeholder(&b, ARM64_COND_NE);
    jit_patch_b_cond(&b, back_br, loop_top);

    /* Store states & pointers back */
    for (int i = 0; i < ways; i++) {
        jit_str_w_imm(&b, s_regs[i], 0, (uint16_t)(i * 4));
    }
    for (int i = 0; i < ways; i++) {
        jit_str_x_imm(&b, p_regs[i], 1, (uint16_t)(i * 8));
    }

    size_t exit_lbl = jit_pos(&b);
    jit_patch_cbz(&b, early_exit_br, exit_lbl);

    /* Epilogue */
    if (need_save_wide) {
        jit_ldp_x_off(&b, 27, 28, ARM64_SP, 64);
        jit_ldp_x_off(&b, 25, 26, ARM64_SP, 48);
        jit_ldp_x_off(&b, 23, 24, ARM64_SP, 32);
        jit_ldp_x_off(&b, 21, 22, ARM64_SP, 16);
        jit_ldp_x_post(&b, 19, 20, ARM64_SP, 80);
    } else if (need_tf_reg) {
        jit_ldp_x_post(&b, 19, 20, ARM64_SP, 16);
    }
    jit_ret(&b);

    size_t bytes = 0;
    void *fn = jit_buf_finalize(&b, arena, &bytes);
    jit_end_write_and_flush(arena, fn, bytes);
    if (out_code_bytes) *out_code_bytes = bytes;
    return (jit_rans_decode_fn_t)fn;
}
