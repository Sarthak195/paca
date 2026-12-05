#if !defined(__APPLE__) && !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "arm64_emit.h"

#include <errno.h>
#include <string.h>

#if PACA_USE_ARM64_JIT
#  if defined(__APPLE__)
#    include <libkern/OSCacheControl.h>
#    include <mach/mach_time.h>
#    include <pthread.h>
#    include <pthread/qos.h>
#    include <sys/mman.h>
#    include <unistd.h>
#  else
#    include <sys/mman.h>
#    include <time.h>
#    include <unistd.h>
#  endif
#elif defined(_WIN32)
#  include <time.h>
#else
#  include <time.h>
#endif

/* ============================================================================
 * Timing & Clock Calibration
 * ============================================================================ */

#if PACA_USE_ARM64_JIT && defined(__APPLE__)

static mach_timebase_info_data_t g_tb = {0, 0};

uint64_t paca_now_ns(void) {
    if (__builtin_expect(g_tb.denom == 0, 0)) {
        mach_timebase_info(&g_tb);
    }
    uint64_t t = mach_absolute_time();
    if (g_tb.numer == g_tb.denom) return t;
    return (uint64_t)(((__uint128_t)t * g_tb.numer) / g_tb.denom);
}

void paca_request_pcore(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

#elif !defined(_WIN32)

uint64_t paca_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void paca_request_pcore(void) {
}

#else

uint64_t paca_now_ns(void) {
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) == 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void paca_request_pcore(void) {
}

#endif

double paca_calibrate_ghz(void) {
#if PACA_USE_ARM64_JIT
    paca_request_pcore();
    const uint64_t iters = 4000000ULL;
    const uint64_t ops   = iters * 8ULL;
    double best_ghz = 0.0;
    volatile uint64_t sink = 0;

    for (int round = 0; round < 6; round++) {
        uint64_t acc = 1;
        uint64_t n = iters;
        uint64_t t0 = paca_now_ns();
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
        uint64_t t1 = paca_now_ns();
        sink += acc;
        double dt_ns = (double)(t1 - t0);
        if (dt_ns > 0.0) {
            double ghz = (double)ops / dt_ns;
            if (ghz > best_ghz) best_ghz = ghz;
        }
    }
    (void)sink;
    return best_ghz > 0.0 ? best_ghz : 4.0;
#else
    return 0.0;
#endif
}

/* ============================================================================
 * Executable Memory Arena (macOS MAP_JIT / Linux mmap+mprotect / Portable Stub)
 * ============================================================================ */

int paca_arena_init(paca_jit_arena_t *arena, size_t min_bytes) {
    if (!arena) return -1;
    memset(arena, 0, sizeof(*arena));
#if PACA_USE_ARM64_JIT
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 16384;
    size_t cap = ((min_bytes + (size_t)ps - 1) / (size_t)ps) * (size_t)ps;
    if (cap == 0) cap = (size_t)ps;

#  if defined(__APPLE__)
    void *mem = mmap(NULL, cap,
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_JIT,
                     -1, 0);
    if (mem == MAP_FAILED) return -errno;

    arena->base = (uint8_t *)mem;
    arena->capacity = cap;
    arena->used = 0;
    arena->wx_protect_supported = (pthread_jit_write_protect_supported_np() != 0);
    return 0;
#  else
#    ifndef MAP_ANONYMOUS
#      define MAP_ANONYMOUS MAP_ANON
#    endif
    void *mem = mmap(NULL, cap,
                     PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS,
                     -1, 0);
    if (mem == MAP_FAILED) return -errno;

    arena->base = (uint8_t *)mem;
    arena->capacity = cap;
    arena->used = 0;
    arena->wx_protect_supported = true;
    return 0;
#  endif
#else
    (void)min_bytes;
    return -1;
#endif
}

void paca_arena_reset(paca_jit_arena_t *arena) {
    if (arena) arena->used = 0;
}

void paca_arena_destroy(paca_jit_arena_t *arena) {
#if PACA_USE_ARM64_JIT
    if (arena && arena->base) {
        munmap(arena->base, arena->capacity);
        memset(arena, 0, sizeof(*arena));
    }
#else
    if (arena) memset(arena, 0, sizeof(*arena));
#endif
}

void paca_arena_begin_write(paca_jit_arena_t *arena) {
#if PACA_USE_ARM64_JIT
#  if defined(__APPLE__)
    if (arena && arena->wx_protect_supported) {
        pthread_jit_write_protect_np(0);
    }
#  else
    if (arena && arena->base && arena->capacity > 0) {
        (void)mprotect(arena->base, arena->capacity, PROT_READ | PROT_WRITE);
    }
#  endif
#else
    (void)arena;
#endif
}

void paca_arena_end_write(paca_jit_arena_t *arena, void *code_ptr, size_t byte_len) {
#if PACA_USE_ARM64_JIT
#  if defined(__APPLE__)
    if (arena && arena->wx_protect_supported) {
        pthread_jit_write_protect_np(1);
    }
    if (code_ptr && byte_len > 0) {
        sys_icache_invalidate(code_ptr, byte_len);
    }
#  else
    if (arena && arena->base && arena->capacity > 0) {
        (void)mprotect(arena->base, arena->capacity, PROT_READ | PROT_EXEC);
    }
    if (code_ptr && byte_len > 0) {
        __builtin___clear_cache((char *)code_ptr, (char *)code_ptr + byte_len);
    }
#  endif
#else
    (void)arena;
    (void)code_ptr;
    (void)byte_len;
#endif
}

/* ============================================================================
 * Instruction Buffer Management
 * ============================================================================ */

int a64_buf_init(a64_buf_t *b, paca_jit_arena_t *arena, size_t max_insns) {
    if (!b || !arena || !arena->base) return -EINVAL;
    size_t aligned = (arena->used + 15u) & ~15u;
    size_t need = max_insns * sizeof(uint32_t);
    if (aligned + need > arena->capacity) return -ENOMEM;
    b->code = (uint32_t *)(arena->base + aligned);
    b->count = 0;
    b->cap_insns = max_insns;
    b->overflow = false;
    arena->used = aligned;
    return 0;
}

void *a64_buf_finalize(a64_buf_t *b, paca_jit_arena_t *arena, size_t *out_bytes) {
    if (b->overflow) return NULL;
    size_t bytes = b->count * sizeof(uint32_t);
    size_t start_off = (size_t)((uint8_t *)b->code - arena->base);
    arena->used = start_off + bytes;
    if (out_bytes) *out_bytes = bytes;
    return (void *)b->code;
}

/* ============================================================================
 * Integer Data Movement & Arithmetic
 * ============================================================================ */

void a64_movz_x(a64_buf_t *b, int rd, uint16_t imm16, int hw) {
    a64_emit32(b, 0xD2800000u | (((uint32_t)hw & 3u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void a64_movk_x(a64_buf_t *b, int rd, uint16_t imm16, int hw) {
    a64_emit32(b, 0xF2800000u | (((uint32_t)hw & 3u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void a64_movn_x(a64_buf_t *b, int rd, uint16_t imm16, int hw) {
    a64_emit32(b, 0x92800000u | (((uint32_t)hw & 3u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void a64_movz_w(a64_buf_t *b, int rd, uint16_t imm16, int hw) {
    a64_emit32(b, 0x52800000u | (((uint32_t)hw & 1u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void a64_movk_w(a64_buf_t *b, int rd, uint16_t imm16, int hw) {
    a64_emit32(b, 0x72800000u | (((uint32_t)hw & 1u) << 21) |
                  ((uint32_t)imm16 << 5) | ((uint32_t)rd & 31u));
}

void a64_mov_imm64(a64_buf_t *b, int rd, uint64_t val) {
    a64_movz_x(b, rd, (uint16_t)(val & 0xFFFFu), 0);
    if ((val >> 16) & 0xFFFFu) a64_movk_x(b, rd, (uint16_t)((val >> 16) & 0xFFFFu), 1);
    if ((val >> 32) & 0xFFFFu) a64_movk_x(b, rd, (uint16_t)((val >> 32) & 0xFFFFu), 2);
    if ((val >> 48) & 0xFFFFu) a64_movk_x(b, rd, (uint16_t)((val >> 48) & 0xFFFFu), 3);
}

void a64_mov_imm32(a64_buf_t *b, int rd, uint32_t val) {
    a64_movz_w(b, rd, (uint16_t)(val & 0xFFFFu), 0);
    if ((val >> 16) & 0xFFFFu) a64_movk_w(b, rd, (uint16_t)((val >> 16) & 0xFFFFu), 1);
}

void a64_mov_x(a64_buf_t *b, int rd, int rm) {
    a64_emit32(b, 0xAA0003E0u | (((uint32_t)rm & 31u) << 16) | ((uint32_t)rd & 31u));
}

void a64_mov_w(a64_buf_t *b, int rd, int rm) {
    a64_emit32(b, 0x2A0003E0u | (((uint32_t)rm & 31u) << 16) | ((uint32_t)rd & 31u));
}

void a64_add_x_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12) {
    a64_emit32(b, 0x91000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_sub_x_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12) {
    a64_emit32(b, 0xD1000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_subs_x_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12) {
    a64_emit32(b, 0xF1000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_add_w_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12) {
    a64_emit32(b, 0x11000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_sub_w_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12) {
    a64_emit32(b, 0x51000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_subs_w_imm(a64_buf_t *b, int rd, int rn, uint16_t imm12) {
    a64_emit32(b, 0x71000000u | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_add_x_reg(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    a64_emit32(b, 0x8B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 63u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_add_x_uxtw(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    a64_emit32(b, 0x8B204000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 7u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_sub_x_reg(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    a64_emit32(b, 0xCB000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 63u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_sub_x_uxtw(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    a64_emit32(b, 0xCB204000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 7u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_add_w_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x0B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_add_w_lsr(a64_buf_t *b, int rd, int rn, int rm, int lsr_shift) {
    a64_emit32(b, 0x0B400000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsr_shift & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_sub_w_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x4B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_subs_w_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x6B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_and_w_maskbits(a64_buf_t *b, int rd, int rn, int width) {
    a64_emit32(b, 0x12000000u | (((uint32_t)(width - 1) & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_bic_w_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x0A200000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_bic_x_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x8A200000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_eor_w_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x4A000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_eor_x_reg(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0xCA000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_orr_w_lsl(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    a64_emit32(b, 0x2A000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_orr_x_lsl(a64_buf_t *b, int rd, int rn, int rm, int lsl_shift) {
    a64_emit32(b, 0xAA000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)lsl_shift & 63u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_lslv_w(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x1AC02000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_lslv_x(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x9AC02000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_lsrv_w(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x1AC02400u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_lsrv_x(a64_buf_t *b, int rd, int rn, int rm) {
    a64_emit32(b, 0x9AC02400u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_ubfm_w(a64_buf_t *b, int rd, int rn, int immr, int imms) {
    a64_emit32(b, 0x53000000u | (((uint32_t)immr & 31u) << 16) |
                  (((uint32_t)imms & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_ubfx_w(a64_buf_t *b, int rd, int rn, int lsb, int width) {
    a64_ubfm_w(b, rd, rn, lsb, lsb + width - 1);
}

void a64_lsr_w_imm(a64_buf_t *b, int rd, int rn, int shift) {
    a64_ubfm_w(b, rd, rn, shift, 31);
}

void a64_lsl_w_imm(a64_buf_t *b, int rd, int rn, int shift) {
    a64_ubfm_w(b, rd, rn, (32 - shift) & 31, 31 - shift);
}

void a64_lsr_x_imm(a64_buf_t *b, int rd, int rn, int shift) {
    a64_emit32(b, 0xD340FC00u | (((uint32_t)shift & 63u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_lsl_x_imm(a64_buf_t *b, int rd, int rn, int shift) {
    a64_emit32(b, 0xD3400000u | (((uint32_t)((64 - shift) & 63) & 63u) << 16) |
                  (((uint32_t)(63 - shift) & 63u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_bfi_w(a64_buf_t *b, int rd, int rn, int lsb, int width) {
    a64_emit32(b, 0x33000000u | (((uint32_t)((-lsb) & 31)) << 16) |
                  (((uint32_t)(width - 1) & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_bfi_x(a64_buf_t *b, int rd, int rn, int lsb, int width) {
    a64_emit32(b, 0xB3400000u | (((uint32_t)((-lsb) & 63)) << 16) |
                  (((uint32_t)(width - 1) & 63u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_madd_w(a64_buf_t *b, int rd, int rn, int rm, int ra) {
    a64_emit32(b, 0x1B000000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)ra & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_cmp_w_imm(a64_buf_t *b, int rn, uint16_t imm12, bool shift12) {
    uint32_t sh = shift12 ? (1u << 22) : 0u;
    a64_emit32(b, 0x7100001Fu | sh | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5));
}

void a64_cmp_x_imm(a64_buf_t *b, int rn, uint16_t imm12, bool shift12) {
    uint32_t sh = shift12 ? (1u << 22) : 0u;
    a64_emit32(b, 0xF100001Fu | sh | (((uint32_t)imm12 & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5));
}

void a64_cmp_w_reg(a64_buf_t *b, int rn, int rm) {
    a64_emit32(b, 0x6B00001Fu | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5));
}

void a64_cmp_x_reg(a64_buf_t *b, int rn, int rm) {
    a64_emit32(b, 0xEB00001Fu | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5));
}

void a64_csel_w(a64_buf_t *b, int rd, int rn, int rm, int cond) {
    a64_emit32(b, 0x1A800000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)cond & 15u) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_csel_x(a64_buf_t *b, int rd, int rn, int rm, int cond) {
    a64_emit32(b, 0x9A800000u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)cond & 15u) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_csinc_w(a64_buf_t *b, int rd, int rn, int rm, int cond) {
    a64_emit32(b, 0x1A800400u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)cond & 15u) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

void a64_csinc_x(a64_buf_t *b, int rd, int rn, int rm, int cond) {
    a64_emit32(b, 0x9A800400u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)cond & 15u) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rd & 31u));
}

/* ============================================================================
 * Scalar Loads & Stores
 * ============================================================================ */

void a64_ldrb_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0x39400000u | (((uint32_t)byte_off & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldrb_w_reg(a64_buf_t *b, int rt, int rn, int rm) {
    a64_emit32(b, 0x38606800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldrb_w_post(a64_buf_t *b, int rt, int rn, int simm9) {
    a64_emit32(b, 0x38400400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_strb_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0x39000000u | (((uint32_t)byte_off & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_strb_w_reg(a64_buf_t *b, int rt, int rn, int rm) {
    a64_emit32(b, 0x38206800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_strb_w_post(a64_buf_t *b, int rt, int rn, int simm9) {
    a64_emit32(b, 0x38000400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldrh_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0x79400000u | ((((uint32_t)byte_off >> 1) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldrh_w_reg_lsl1(a64_buf_t *b, int rt, int rn, int rm) {
    a64_emit32(b, 0x78607800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldr_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0xB9400000u | ((((uint32_t)byte_off >> 2) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldr_w_post(a64_buf_t *b, int rt, int rn, int simm9) {
    a64_emit32(b, 0xB8400400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldr_w_reg(a64_buf_t *b, int rt, int rn, int rm) {
    a64_emit32(b, 0xB8606800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldr_w_reg_lsl2(a64_buf_t *b, int rt, int rn, int rm) {
    a64_emit32(b, 0xB8607800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_str_w_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0xB9000000u | ((((uint32_t)byte_off >> 2) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_str_w_post(a64_buf_t *b, int rt, int rn, int simm9) {
    a64_emit32(b, 0xB8000400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_ldr_x_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0xF9400000u | ((((uint32_t)byte_off >> 3) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_str_x_imm(a64_buf_t *b, int rt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0xF9000000u | ((((uint32_t)byte_off >> 3) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_str_x_post(a64_buf_t *b, int rt, int rn, int simm9) {
    a64_emit32(b, 0xF8000400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt & 31u));
}

void a64_stp_x_pre(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0xA9800000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void a64_ldp_x_post(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0xA8C00000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void a64_stp_x_off(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0xA9000000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

void a64_ldp_x_off(a64_buf_t *b, int rt1, int rt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0xA9400000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)rt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)rt1 & 31u));
}

/* ============================================================================
 * NEON / SIMD 64-bit & 128-bit
 * ============================================================================ */

void a64_ldr_q_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0x3DC00000u | ((((uint32_t)byte_off >> 4) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_str_q_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0x3D800000u | ((((uint32_t)byte_off >> 4) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_ldr_q_post(a64_buf_t *b, int vt, int rn, int simm9) {
    a64_emit32(b, 0x3CC00400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_str_q_post(a64_buf_t *b, int vt, int rn, int simm9) {
    a64_emit32(b, 0x3C800400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_ldr_q_reg_lsl4(a64_buf_t *b, int vt, int rn, int rm) {
    a64_emit32(b, 0x3CE07800u | (((uint32_t)rm & 31u) << 16) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_ldr_d_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0xFD400000u | ((((uint32_t)byte_off >> 3) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_str_d_imm(a64_buf_t *b, int vt, int rn, uint16_t byte_off) {
    a64_emit32(b, 0xFD000000u | ((((uint32_t)byte_off >> 3) & 0xFFFu) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_ldr_d_post(a64_buf_t *b, int vt, int rn, int simm9) {
    a64_emit32(b, 0xFC400400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_str_d_post(a64_buf_t *b, int vt, int rn, int simm9) {
    a64_emit32(b, 0xFC000400u | (((uint32_t)simm9 & 0x1FFu) << 12) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt & 31u));
}

void a64_ldp_q_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 16;
    a64_emit32(b, 0xAD400000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_stp_q_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 16;
    a64_emit32(b, 0xAD000000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_ldp_q_post(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 16;
    a64_emit32(b, 0xACC00000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_stp_q_post(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 16;
    a64_emit32(b, 0xAC800000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_stp_d_pre(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0x6D800000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_stp_d_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0x6D000000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_ldp_d_off(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0x6D400000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_ldp_d_post(a64_buf_t *b, int vt1, int vt2, int rn, int byte_off) {
    int imm7 = byte_off / 8;
    a64_emit32(b, 0x6CC00000u | (((uint32_t)imm7 & 0x7Fu) << 15) |
                  (((uint32_t)vt2 & 31u) << 10) |
                  (((uint32_t)rn & 31u) << 5) | ((uint32_t)vt1 & 31u));
}

void a64_fmov_d_x(a64_buf_t *b, int vd, int xn) {
    a64_emit32(b, 0x9E670000u | (((uint32_t)xn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_fmov_x_d(a64_buf_t *b, int xd, int vn) {
    a64_emit32(b, 0x9E660000u | (((uint32_t)vn & 31u) << 5) | ((uint32_t)xd & 31u));
}

void a64_tbl1_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E000000u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_add_8b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x0E208400u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_add_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E208400u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_add_4s(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4EA08400u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_sub_4s(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x6EA08400u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_and_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E201C00u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_orr_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4EA01C00u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_eor_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x6E201C00u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_bsl_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x6E601C00u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_cmeq_4s(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x6EA08C00u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_dup_4s(a64_buf_t *b, int vd, int wn) {
    a64_emit32(b, 0x4E040C00u | (((uint32_t)wn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_movi_16b_zero(a64_buf_t *b, int vd) {
    a64_emit32(b, 0x4F00E400u | ((uint32_t)vd & 31u));
}

void a64_trn1_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E002800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn2_16b(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E006800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn1_8h(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E402800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn2_8h(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E406800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn1_4s(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E802800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn2_4s(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4E806800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn1_2d(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4EC02800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

void a64_trn2_2d(a64_buf_t *b, int vd, int vn, int vm) {
    a64_emit32(b, 0x4EC06800u | (((uint32_t)vm & 31u) << 16) |
                  (((uint32_t)vn & 31u) << 5) | ((uint32_t)vd & 31u));
}

/* ============================================================================
 * Branches & Patching
 * ============================================================================ */

void a64_nop(a64_buf_t *b) { a64_emit32(b, 0xD503201Fu); }
void a64_ret(a64_buf_t *b) { a64_emit32(b, 0xD65F03C0u); }

size_t a64_b_placeholder(a64_buf_t *b) {
    size_t idx = b->count;
    a64_emit32(b, 0x14000000u);
    return idx;
}

size_t a64_b_cond_placeholder(a64_buf_t *b, int cond) {
    size_t idx = b->count;
    a64_emit32(b, 0x54000000u | ((uint32_t)cond & 15u));
    return idx;
}

size_t a64_cbz_x_placeholder(a64_buf_t *b, int rt) {
    size_t idx = b->count;
    a64_emit32(b, 0xB4000000u | ((uint32_t)rt & 31u));
    return idx;
}

size_t a64_cbnz_x_placeholder(a64_buf_t *b, int rt) {
    size_t idx = b->count;
    a64_emit32(b, 0xB5000000u | ((uint32_t)rt & 31u));
    return idx;
}

size_t a64_cbz_w_placeholder(a64_buf_t *b, int rt) {
    size_t idx = b->count;
    a64_emit32(b, 0x34000000u | ((uint32_t)rt & 31u));
    return idx;
}

size_t a64_cbnz_w_placeholder(a64_buf_t *b, int rt) {
    size_t idx = b->count;
    a64_emit32(b, 0x35000000u | ((uint32_t)rt & 31u));
    return idx;
}

void a64_patch_b(a64_buf_t *b, size_t insn_idx, size_t target_idx) {
    int32_t delta = (int32_t)((intptr_t)target_idx - (intptr_t)insn_idx);
    b->code[insn_idx] = (b->code[insn_idx] & 0xFC000000u) | ((uint32_t)delta & 0x03FFFFFFu);
}

void a64_patch_b_cond(a64_buf_t *b, size_t insn_idx, size_t target_idx) {
    int32_t delta = (int32_t)((intptr_t)target_idx - (intptr_t)insn_idx);
    b->code[insn_idx] = (b->code[insn_idx] & 0xFF00001Fu) | (((uint32_t)delta & 0x7FFFFu) << 5);
}

void a64_patch_cbz(a64_buf_t *b, size_t insn_idx, size_t target_idx) {
    int32_t delta = (int32_t)((intptr_t)target_idx - (intptr_t)insn_idx);
    b->code[insn_idx] = (b->code[insn_idx] & 0xFF00001Fu) | (((uint32_t)delta & 0x7FFFFu) << 5);
}

/* ============================================================================
 * Copy-and-Patch Stencil Stitcher
 * ============================================================================ */

size_t a64_copy_stencil(a64_buf_t *b, const a64_stencil_t *stencil) {
    size_t base_idx = b->count;
    if (b->count + stencil->num_insns > b->cap_insns) {
        b->overflow = true;
        return base_idx;
    }
    memcpy(&b->code[base_idx], stencil->insns, stencil->num_insns * sizeof(uint32_t));
    b->count += stencil->num_insns;
    return base_idx;
}

void a64_patch_stencil_u64(a64_buf_t *b, size_t base_idx, const a64_stencil_t *stencil,
                           uint16_t hole_id, uint64_t value) {
    for (size_t i = 0; i < stencil->num_patches; i++) {
        if (stencil->patches[i].hole_id != hole_id) continue;
        size_t pos = base_idx + stencil->patches[i].insn_offset;
        if (stencil->patches[i].kind == A64_PATCH_MOV64_4INSN) {
            for (int hw = 0; hw < 4; hw++) {
                uint16_t imm = (uint16_t)((value >> (hw * 16)) & 0xFFFFu);
                b->code[pos + hw] = (b->code[pos + hw] & ~(0xFFFFu << 5)) | ((uint32_t)imm << 5);
            }
        } else if (stencil->patches[i].kind == A64_PATCH_MOV16_IMM) {
            uint16_t imm = (uint16_t)(value & 0xFFFFu);
            b->code[pos] = (b->code[pos] & ~(0xFFFFu << 5)) | ((uint32_t)imm << 5);
        }
    }
}

void a64_patch_stencil_branch(a64_buf_t *b, size_t base_idx, const a64_stencil_t *stencil,
                              uint16_t hole_id, size_t target_idx) {
    for (size_t i = 0; i < stencil->num_patches; i++) {
        if (stencil->patches[i].hole_id != hole_id) continue;
        size_t pos = base_idx + stencil->patches[i].insn_offset;
        if (stencil->patches[i].kind == A64_PATCH_B_REL26) {
            a64_patch_b(b, pos, target_idx);
        } else if (stencil->patches[i].kind == A64_PATCH_BCOND_REL19) {
            a64_patch_b_cond(b, pos, target_idx);
        }
    }
}
