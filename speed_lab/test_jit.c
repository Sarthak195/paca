#include "paca_fast.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

int main(void) {
    uint64_t lut_ll[512], lut_ml[512], lut_of[1024];
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;

    for (int i = 0; i < 512; i++) {
        uint32_t nb = (uint32_t)(xorshift64(&rng) % 9);
        uint32_t max_b = 512u - (1u << nb);
        uint32_t next_b = (uint32_t)(xorshift64(&rng) % (max_b + 1u));
        uint32_t ex = (uint32_t)(xorshift64(&rng) % 13);
        uint32_t base = (uint32_t)(xorshift64(&rng) % 50000);
        lut_ll[i] = (uint64_t)nb | ((uint64_t)ex << 4) | ((uint64_t)next_b << 9) | ((uint64_t)base << 32);

        nb = (uint32_t)(xorshift64(&rng) % 9);
        max_b = 512u - (1u << nb);
        next_b = (uint32_t)(xorshift64(&rng) % (max_b + 1u));
        ex = (uint32_t)(xorshift64(&rng) % 10);
        base = 2u + (uint32_t)(xorshift64(&rng) % 4096);
        lut_ml[i] = (uint64_t)nb | ((uint64_t)ex << 4) | ((uint64_t)next_b << 9) | ((uint64_t)base << 32);
    }
    for (int i = 0; i < 1024; i++) {
        uint32_t nb = (uint32_t)(xorshift64(&rng) % 10);
        uint32_t max_b = 1024u - (1u << nb);
        uint32_t next_b = (uint32_t)(xorshift64(&rng) % (max_b + 1u));
        uint32_t rc = (uint32_t)(xorshift64(&rng) % 5);
        uint32_t ex = (rc < 4) ? 0u : (uint32_t)(xorshift64(&rng) % 21);
        uint32_t base = (rc < 4) ? 0u : (1u + (uint32_t)(xorshift64(&rng) % 1000000));
        lut_of[i] = (uint64_t)nb | ((uint64_t)ex << 4) | ((uint64_t)next_b << 9) |
                    ((uint64_t)rc << 19) | ((uint64_t)base << 32);
    }

    size_t pay_sz = 1u << 20;
    uint8_t *pay = (uint8_t *)malloc(pay_sz);
    for (size_t i = 0; i < pay_sz; i++) pay[i] = (uint8_t)xorshift64(&rng);

    const size_t N_GROUPS = 64; /* 256 seqs */
    pf_tile_seq_t out_c[256], out_j[256];

    pf_seq4_ctx_t c_ctx, j_ctx;
    for (int m = 0; m < 4; m++) {
        c_ctx.s_ll[m] = (uint32_t)(xorshift64(&rng) & 511u);
        c_ctx.s_ml[m] = (uint32_t)(xorshift64(&rng) & 511u);
        c_ctx.s_of[m] = (uint32_t)(xorshift64(&rng) & 1023u);
        c_ctx.bp[m]   = (uint64_t)(m * 65536u + 3u);
    }
    c_ctx.lut_ll = lut_ll; c_ctx.lut_ml = lut_ml; c_ctx.lut_of = lut_of; c_ctx.pay = pay;
    j_ctx = c_ctx;

    pf_jit_seq4_fn_t jit_fn = pf_jit_get_seq4();
    printf("JIT fn ptr = %p (C ref = %p)\n", (void *)jit_fn, (void *)pf_seq4_c_decode);

    pf_seq4_c_decode(&c_ctx, out_c, N_GROUPS);
    jit_fn(&j_ctx, out_j, N_GROUPS);

    if (memcmp(out_c, out_j, sizeof(out_c)) != 0 ||
        memcmp(c_ctx.s_ll, j_ctx.s_ll, sizeof(c_ctx.s_ll)) != 0 ||
        memcmp(c_ctx.s_ml, j_ctx.s_ml, sizeof(c_ctx.s_ml)) != 0 ||
        memcmp(c_ctx.s_of, j_ctx.s_of, sizeof(c_ctx.s_of)) != 0 ||
        memcmp(c_ctx.bp,   j_ctx.bp,   sizeof(c_ctx.bp)) != 0) {
        printf("MISMATCH!\n");
        for (int i = 0; i < 8; i++) {
            printf("  [%d] C=(%u,%u,%u,%u) J=(%u,%u,%u,%u)\n", i,
                   out_c[i].ll, out_c[i].ml, out_c[i].dist, out_c[i].rc,
                   out_j[i].ll, out_j[i].ml, out_j[i].dist, out_j[i].rc);
        }
        return 1;
    }
    printf("BIT-EXACT PASS (256 seqs + all 12 states + all 4 bit positions)!\n");

    /* Microbenchmark throughput (M seqs/sec) */
    const int ITERS = 20000;
    double t0 = now_sec();
    for (int it = 0; it < ITERS; it++) {
        pf_seq4_ctx_t tmp = c_ctx;
        for (int m = 0; m < 4; m++) tmp.bp[m] = (uint64_t)(m * 65536u);
        pf_seq4_c_decode(&tmp, out_c, N_GROUPS);
    }
    double tc = now_sec() - t0;

    t0 = now_sec();
    for (int it = 0; it < ITERS; it++) {
        pf_seq4_ctx_t tmp = c_ctx;
        for (int m = 0; m < 4; m++) tmp.bp[m] = (uint64_t)(m * 65536u);
        jit_fn(&tmp, out_j, N_GROUPS);
    }
    double tj = now_sec() - t0;

    double total_seqs = (double)ITERS * 256.0;
    printf("C ref : %6.1f Mseq/s | %.2f ns/seq\n", total_seqs / tc / 1e6, tc / total_seqs * 1e9);
    printf("JIT   : %6.1f Mseq/s | %.2f ns/seq (%.2fx speedup!)\n", total_seqs / tj / 1e6, tj / total_seqs * 1e9, tc / tj);
    free(pay);
    return 0;
}
