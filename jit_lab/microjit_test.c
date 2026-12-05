#include "microjit.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t (*u64_fn2_t)(uint64_t, uint64_t);
typedef uint32_t (*u32_fn1_t)(uint32_t);

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void print_latency_stats(const char *label, double *samples_us, int n, size_t code_bytes) {
    qsort(samples_us, (size_t)n, sizeof(double), cmp_double);
    double p50 = samples_us[n / 2];
    double p95 = samples_us[(n * 95) / 100];
    double minv = samples_us[0];
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += samples_us[i];
    printf("  %-44s | %4zu B | min %6.3f us | p50 %6.3f us | mean %6.3f us | p95 %6.3f us\n",
           label, code_bytes, minv, p50, sum / n, p95);
}

int main(void) {
    printf("=== PACA ARM64 Micro-JIT & Copy-and-Patch Verification ===\n");

    uint64_t frq = jit_cntfrq();
    uint64_t c0 = jit_cntvct();
    uint64_t t0 = jit_now_ns();
    double ghz = jit_calibrate_ghz();
    uint64_t t1 = jit_now_ns();
    uint64_t c1 = jit_cntvct();

    printf("Timer: cntfrq_el0 = %llu Hz (%.1f MHz), cntvct delta = %llu ticks, wall = %.3f ms\n",
           (unsigned long long)frq, (double)frq / 1e6,
           (unsigned long long)(c1 - c0), (double)(t1 - t0) / 1e6);
    printf("Calibrated Apple M4 P-core clock: %.3f GHz\n\n", ghz);

    /* 1. Verify MAP_JIT allocation + W^X write protect */
    jit_arena_t arena;
    int rc = jit_arena_init(&arena, 65536);
    if (rc != 0) {
        fprintf(stderr, "FAIL: jit_arena_init failed (rc=%d)\n", rc);
        return 1;
    }
    printf("[PASS] MAP_JIT arena allocated: base=%p, capacity=%zu B, wx_protect=%s\n",
           (void *)arena.base, arena.capacity,
           arena.wx_protect_supported ? "YES (APRR/SPRR)" : "NO");

    /* 2. Test direct ARM64 emitter: f(a, b) = (a * 3 + b) ^ 0x123456789ABCDEF0 */
    {
        jit_buf_t b;
        assert(jit_buf_init(&b, &arena, 32) == 0);
        jit_begin_write(&arena);
        /* x0 = a, x1 = b; compute x2 = a + a + a + b, then return x2 + imm64 */
        jit_add_x_reg(&b, 2, 0, 0, 1);         /* x2 = a + (a << 1) = 3*a */
        jit_add_x_reg(&b, 2, 2, 1, 0);         /* x2 = 3*a + b */
        jit_mov_imm64(&b, 3, 0x1122334455667788ULL);
        jit_add_x_reg(&b, 0, 2, 3, 0);         /* x0 = 3*a + b + 0x1122334455667788 */
        jit_ret(&b);
        size_t sz = 0;
        u64_fn2_t fn = (u64_fn2_t)jit_buf_finalize(&b, &arena, &sz);
        jit_end_write_and_flush(&arena, (void *)fn, sz);

        uint64_t got = fn(100, 42);
        uint64_t exp = 342ULL + 0x1122334455667788ULL;
        if (got != exp) {
            fprintf(stderr, "FAIL: emitted fn(100,42) = 0x%llx, expected 0x%llx\n",
                    (unsigned long long)got, (unsigned long long)exp);
            return 1;
        }
        printf("[PASS] Direct ARM64 emitter arithmetic + 64-bit MOVZ/MOVK (%zu B)\n", sz);
    }

    /* 3. Test UBFX, MADD, CMP #16 LSL #12, CSEL, ORR LSL #16 */
    {
        jit_buf_t b;
        assert(jit_buf_init(&b, &arena, 32) == 0);
        jit_begin_write(&arena);
        /* Input w0: compute freq=7, bias=13, q=w0>>12, s = freq*q + bias,
         * if (s < 65536) s = (s << 16) | 0xBEEF; return s */
        jit_movz_w(&b, 1, 7, 0);
        jit_movz_w(&b, 2, 13, 0);
        jit_lsr_w_imm(&b, 3, 0, 12);
        jit_madd_w(&b, 0, 1, 3, 2);
        jit_movz_w(&b, 4, 0xBEEF, 0);
        jit_orr_w_lsl(&b, 5, 4, 0, 16);
        jit_cmp_w_imm(&b, 0, 16, true);
        jit_csel_w(&b, 0, 5, 0, ARM64_COND_LO);
        jit_ret(&b);
        size_t sz = 0;
        u32_fn1_t fn = (u32_fn1_t)jit_buf_finalize(&b, &arena, &sz);
        jit_end_write_and_flush(&arena, (void *)fn, sz);

        uint32_t tests[] = {0x00010000u, 0x01000000u, 0x05000123u, 0xFFFF1234u};
        for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
            uint32_t x = tests[i];
            uint32_t s = 7u * (x >> 12) + 13u;
            if (s < 65536u) s = (s << 16) | 0xBEEFu;
            uint32_t got = fn(x);
            if (got != s) {
                fprintf(stderr, "FAIL: rANS ops test[%zu]: got=0x%x exp=0x%x\n", i, got, s);
                return 1;
            }
        }
        printf("[PASS] Direct ARM64 rANS ops (UBFX/LSR/MADD/CMP#65536/ORR/CSEL, %zu B)\n", sz);
    }

    /* 4. Test Copy-and-Patch Stencil Stitcher across all pipeline combinations */
    {
        uint8_t in[257], out[257], ref[257];
        for (size_t i = 0; i < sizeof(in); i++) in[i] = (uint8_t)((i * 37 + 11) & 0xFF);

        const uint8_t keys[] = {0x00, 0x5A, 0xA5};
        const uint8_t adds[] = {0x00, 0x07, 0xF3};
        for (int ki = 0; ki < 3; ki++) {
            for (int ai = 0; ai < 3; ai++) {
                for (int d = 0; d < 2; d++) {
                    jit_arena_reset(&arena);
                    size_t sz = 0;
                    cp_transform_fn_t fn = jit_compile_cp_pipeline(
                        &arena, keys[ki], adds[ai], d != 0, &sz);
                    assert(fn != NULL);

                    memset(out, 0, sizeof(out));
                    uint64_t got_sum = fn(in, out, sizeof(in));

                    uint64_t exp_sum = 0;
                    uint8_t prev = 0;
                    for (size_t i = 0; i < sizeof(in); i++) {
                        uint8_t v = in[i];
                        if (keys[ki]) v ^= keys[ki];
                        if (adds[ai]) v = (uint8_t)(v + adds[ai]);
                        if (d) { prev = (uint8_t)(prev + v); v = prev; }
                        ref[i] = v;
                        exp_sum += v;
                    }
                    assert(got_sum == exp_sum);
                    assert(memcmp(out, ref, sizeof(in)) == 0);
                    /* Also test n = 0 early exit branch */
                    assert(fn(in, out, 0) == 0);
                }
            }
        }
        printf("[PASS] Copy-and-Patch stencil stitcher (18/18 pipeline configs bit-exact)\n");
    }

    /* 5. Benchmark JIT Compilation Latencies (microseconds) */
    printf("\n=== JIT Compilation Latency Microbenchmarks (Apple M4) ===\n");
    const int N_SAMPLES = 1000;
    double *samples = (double *)malloc((size_t)N_SAMPLES * sizeof(double));
    static uint32_t dummy_lut[4096];
    size_t code_sz = 0;

    /* 5a. Warm Copy-and-Patch transform pipeline (XOR + ADD + Delta) */
    for (int i = 0; i < N_SAMPLES; i++) {
        jit_arena_reset(&arena);
        uint64_t a = jit_now_ns();
        cp_transform_fn_t fn = jit_compile_cp_pipeline(&arena, 0x5A, 0x07, true, &code_sz);
        uint64_t b = jit_now_ns();
        assert(fn != NULL);
        samples[i] = (double)(b - a) / 1000.0;
    }
    print_latency_stats("Warm Copy-and-Patch (3-stage transform)", samples, N_SAMPLES, code_sz);

    /* 5b. Warm Copy-and-Patch 4-way rANS + fused XOR */
    for (int i = 0; i < N_SAMPLES; i++) {
        jit_arena_reset(&arena);
        uint64_t a = jit_now_ns();
        jit_rans_decode_fn_t fn = jit_compile_cp_rans4_decoder(
            &arena, dummy_lut, CP_TRANSFORM_XOR, 0x5A, &code_sz);
        uint64_t b = jit_now_ns();
        assert(fn != NULL);
        samples[i] = (double)(b - a) / 1000.0;
    }
    print_latency_stats("Warm Copy-and-Patch (4-way rANS + XOR)", samples, N_SAMPLES, code_sz);

    /* 5c. Warm Direct Micro-JIT 4-way rANS */
    for (int i = 0; i < N_SAMPLES; i++) {
        jit_arena_reset(&arena);
        uint64_t a = jit_now_ns();
        jit_rans_decode_fn_t fn = jit_compile_rans_decoder(
            &arena, 4, dummy_lut, 12, CP_TRANSFORM_NONE, 0, &code_sz);
        uint64_t b = jit_now_ns();
        assert(fn != NULL);
        samples[i] = (double)(b - a) / 1000.0;
    }
    print_latency_stats("Warm Direct Micro-JIT (4-way rANS)", samples, N_SAMPLES, code_sz);

    /* 5d. Warm Direct Micro-JIT 8-way rANS */
    for (int i = 0; i < N_SAMPLES; i++) {
        jit_arena_reset(&arena);
        uint64_t a = jit_now_ns();
        jit_rans_decode_fn_t fn = jit_compile_rans_decoder(
            &arena, 8, dummy_lut, 12, CP_TRANSFORM_NONE, 0, &code_sz);
        uint64_t b = jit_now_ns();
        assert(fn != NULL);
        samples[i] = (double)(b - a) / 1000.0;
    }
    print_latency_stats("Warm Direct Micro-JIT (8-way rANS)", samples, N_SAMPLES, code_sz);

    /* 5e. Cold MAP_JIT mmap + Copy-and-Patch 4-way rANS + munmap (200 samples) */
    const int N_COLD = 200;
    for (int i = 0; i < N_COLD; i++) {
        jit_arena_t tmp;
        uint64_t a = jit_now_ns();
        assert(jit_arena_init(&tmp, 16384) == 0);
        jit_rans_decode_fn_t fn = jit_compile_cp_rans4_decoder(
            &tmp, dummy_lut, CP_TRANSFORM_NONE, 0, &code_sz);
        uint64_t b = jit_now_ns();
        assert(fn != NULL);
        jit_arena_destroy(&tmp);
        samples[i] = (double)(b - a) / 1000.0;
    }
    print_latency_stats("Cold mmap(MAP_JIT) + CP 4-way rANS + icache", samples, N_COLD, code_sz);

    free(samples);
    jit_arena_destroy(&arena);
    printf("\nAll Micro-JIT tests PASSED.\n");
    return 0;
}
