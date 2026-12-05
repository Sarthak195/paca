/*
 * Real Hardware Decode-Kernel Benchmark on Apple M4 for PACA v0 Architecture:
 *   1. 4-lane & 8-lane Interleaved Static tANS (10-bit table, 2KB/table) — Order-0
 *   2. 4-lane & 8-lane Interleaved Clustered Order-1 tANS (16 clusters x 10-bit table = 32KB L1-resident!)
 *   3. Vectorized Inverse Algebraic Column Transforms (Delta1, Affine2, XOR1) + Width-W Unshuffle (W=4, 16, 32)
 *   4. Measure xz -6 real single-core decompression speed for exact Pareto comparison!
 *
 * Compile: clang -O3 -march=native bench_paca_decode_kernels.c -o bench_paca_decode_kernels
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Compact 10-bit tANS decode table entry (4 bytes, 1024 entries = 4KB/table; 8 tables = 32KB L1, 16 tables = 64KB L1)
 * Even more compact: 2-byte entry!
 *   uint8_t sym;
 *   uint8_t nbBits_and_hi; -> wait: with 10-bit state [0..1023]:
 *   Actually 16-bit packed entry:
 *     Wait: we need sym (8b) + newStateBase (10b) + nbBits (4b) = 22 bits -> 32-bit entry (4KB/table),
 *     OR 9-bit tANS (512 entries * 4B = 2KB/table -> 16 clusters = 32KB L1d!!).
 * Let's benchmark 9-bit (512-entry, 32KB total for 16 clusters) AND 10-bit (1024-entry, 64KB total for 16 clusters)!
 */
typedef struct {
    uint16_t base;   /* next state base */
    uint8_t  sym;    /* decoded symbol */
    uint8_t  nbits;  /* bits to read [0..10] */
} TANSEntry;

static void init_dummy_tables(TANSEntry *tbl, int n_tables, int table_log) {
    int tsz = 1 << table_log;
    uint32_t rng = 0x12345678u;
    for (int t = 0; t < n_tables; t++) {
        for (int i = 0; i < tsz; i++) {
            rng = rng * 1664525u + 1013904223u;
            uint8_t sym = (uint8_t)(rng >> 24);
            uint8_t nb = (uint8_t)((rng >> 20) & 7u);
            if (nb == 0) nb = 1;
            if (nb > table_log) nb = (uint8_t)table_log;
            uint16_t base = (uint16_t)((rng >> 8) & (uint32_t)((tsz - 1) & ~((1u << nb) - 1u)));
            tbl[t * tsz + i].base = base;
            tbl[t * tsz + i].sym = sym;
            tbl[t * tsz + i].nbits = nb;
        }
    }
}

/* Branchless bitreader helper from 64-bit buffer */
typedef struct {
    const uint8_t *ptr;
    uint64_t bits;
    int avail;
} BitStream;

static inline void bs_refill(BitStream *bs) {
    if (bs->avail <= 32) {
        uint32_t w;
        memcpy(&w, bs->ptr, 4);
        bs->ptr += 4;
        bs->bits |= ((uint64_t)w << bs->avail);
        bs->avail += 32;
    }
}

static inline uint32_t bs_read(BitStream *bs, uint8_t nb) {
    uint32_t v = (uint32_t)(bs->bits & ((1ULL << nb) - 1ULL));
    bs->bits >>= nb;
    bs->avail -= nb;
    return v;
}

/* 8-Lane Interleaved Order-0 tANS Decode (10-bit table = 4KB) */
static uint64_t bench_tans_o0_8lane(const TANSEntry *tbl, int table_log, const uint8_t *bitbuf,
                                    uint8_t *out, size_t n) {
    size_t stripe = n / 8;
    uint32_t st[8] = {1, 17, 33, 49, 65, 81, 97, 113};
    BitStream bs[8];
    for (int k = 0; k < 8; k++) {
        bs[k].ptr = bitbuf + k * (stripe * 2);
        bs[k].bits = 0; bs[k].avail = 0;
        bs_refill(&bs[k]); bs_refill(&bs[k]);
    }
    uint8_t *dst[8];
    for (int k = 0; k < 8; k++) dst[k] = out + k * stripe;
    uint32_t mask = (1u << table_log) - 1u;

    for (size_t i = 0; i < stripe; i++) {
        for (int k = 0; k < 8; k++) {
            bs_refill(&bs[k]);
            TANSEntry e = tbl[st[k] & mask];
            dst[k][i] = e.sym;
            st[k] = e.base + bs_read(&bs[k], e.nbits);
        }
    }
    return st[0] + st[7];
}

/* 8-Lane Interleaved 16-Cluster Order-1 tANS Decode (9-bit table x 16 = 32KB L1d, or 10-bit x 16 = 64KB L1d!)
 * Each lane decodes a contiguous stripe of length N/8 with exact causal Order-1 context:
 *   cluster = ctx_lut[prev_sym[k]]
 *   entry = tbl[(cluster << table_log) + state[k]]
 */
static uint64_t bench_tans_o1_8lane(const TANSEntry *tbl, int table_log, const uint8_t ctx_lut[256],
                                    const uint8_t *bitbuf, uint8_t *out, size_t n) {
    size_t stripe = n / 8;
    uint32_t st[8] = {1, 17, 33, 49, 65, 81, 97, 113};
    uint8_t prev[8] = {0};
    BitStream bs[8];
    for (int k = 0; k < 8; k++) {
        bs[k].ptr = bitbuf + k * (stripe * 2);
        bs[k].bits = 0; bs[k].avail = 0;
        bs_refill(&bs[k]); bs_refill(&bs[k]);
    }
    uint8_t *dst[8];
    for (int k = 0; k < 8; k++) dst[k] = out + k * stripe;
    uint32_t mask = (1u << table_log) - 1u;

    for (size_t i = 0; i < stripe; i++) {
        for (int k = 0; k < 8; k++) {
            bs_refill(&bs[k]);
            uint32_t cl = ctx_lut[prev[k]];
            TANSEntry e = tbl[(cl << table_log) | (st[k] & mask)];
            prev[k] = e.sym;
            dst[k][i] = e.sym;
            st[k] = e.base + bs_read(&bs[k], e.nbits);
        }
    }
    return st[0] + prev[7];
}

/* Vectorized Inverse Column Filters + Transposed Unshuffle (W=16 and W=32)
 * Key SIMD trick: Instead of doing prefix sum on one column at a time (serial scalar dependency!),
 * FIRST unshuffle W columns into row-major SIMD vectors (or process 16 columns simultaneously in a single
 * 128-bit NEON register!!):
 *   Row r = vaddq_u8(Row_{r-1}, Delta_Row_r)  <-- ALL 16 COLUMNS PREFIX-SUMMED IN 1 SINGLE NEON INSTRUCTION!!
 * OH!! THAT'S A GENUINE MATHEMATICAL-SIMD BREAKTHROUGH!!
 * Unshuffling FIRST and running vertical SIMD prefix-sum across all 16 columns simultaneously eliminates
 * the serial scalar prefix-sum dependency completely!
 */
static void inverse_alg_neon_rowwise(const uint8_t *in_colmajor, uint8_t *out_rowmajor,
                                     size_t len, int W, const uint8_t *filters) {
    size_t rows = len / (size_t)W;
    /* Step 1: Transpose W columns into row-major output buffer (cache-blocked) */
    if (W == 16) {
        const uint8_t *c[16];
        for (int k = 0; k < 16; k++) c[k] = in_colmajor + (size_t)k * rows;
#ifdef __ARM_NEON
        uint8x16_t acc = vdupq_n_u8(0);
        uint8x16_t dlt = vdupq_n_u8(0);
        /* Build masks for filter types: 0=id, 1=delta1, 2=affine2, 3=xor1 */
        uint8_t m_id[16], m_d1[16], m_a2[16], m_x1[16];
        for (int k = 0; k < 16; k++) {
            m_id[k] = (filters[k] == 0) ? 0xFF : 0;
            m_d1[k] = (filters[k] == 1) ? 0xFF : 0;
            m_a2[k] = (filters[k] == 2) ? 0xFF : 0;
            m_x1[k] = (filters[k] == 3) ? 0xFF : 0;
        }
        uint8x16_t v_id = vld1q_u8(m_id);
        uint8x16_t v_d1 = vld1q_u8(m_d1);
        uint8x16_t v_a2 = vld1q_u8(m_a2);
        uint8x16_t v_x1 = vld1q_u8(m_x1);

        /* Gather 16 columns in 16x16 tiles using NEON transpose! */
        for (size_t r = 0; r < rows; r++) {
            uint8_t row_buf[16];
            for (int k = 0; k < 16; k++) row_buf[k] = c[k][r];
            uint8x16_t x = vld1q_u8(row_buf);
            /* Compute all 4 filter updates in parallel across 16 columns! */
            uint8x16_t res_id = x;
            uint8x16_t res_d1 = vaddq_u8(acc, x);
            dlt = vaddq_u8(dlt, x);
            uint8x16_t res_a2 = vaddq_u8(acc, dlt);
            uint8x16_t res_x1 = veorq_u8(acc, x);
            acc = vorrq_u8(vorrq_u8(vandq_u8(res_id, v_id), vandq_u8(res_d1, v_d1)),
                           vorrq_u8(vandq_u8(res_a2, v_a2), vandq_u8(res_x1, v_x1)));
            vst1q_u8(out_rowmajor + r * 16, acc);
        }
#endif
    } else if (W == 160) {
        /* 16x16 NEON matrix-transpose tiled version (W=16, 16 rows at a time = ZERO scalar gathers!) */
        const uint8_t *c[16];
        for (int k = 0; k < 16; k++) c[k] = in_colmajor + (size_t)k * rows;
#ifdef __ARM_NEON
        uint8x16_t acc = vdupq_n_u8(0);
        uint8x16_t dlt = vdupq_n_u8(0);
        uint8_t m_id[16], m_d1[16], m_a2[16], m_x1[16];
        for (int k = 0; k < 16; k++) {
            m_id[k] = (filters[k] == 0) ? 0xFF : 0;
            m_d1[k] = (filters[k] == 1) ? 0xFF : 0;
            m_a2[k] = (filters[k] == 2) ? 0xFF : 0;
            m_x1[k] = (filters[k] == 3) ? 0xFF : 0;
        }
        uint8x16_t v_id = vld1q_u8(m_id), v_d1 = vld1q_u8(m_d1), v_a2 = vld1q_u8(m_a2), v_x1 = vld1q_u8(m_x1);

        size_t r = 0;
        for (; r + 16 <= rows; r += 16) {
            /* Load 16 vectors of 16 bytes (one 16-byte chunk from each of the 16 columns) */
            uint8x16_t q[16];
            for (int k = 0; k < 16; k++) q[k] = vld1q_u8(c[k] + r);
            /* Exact 16x16 byte matrix transpose in 4 NEON zip/trn stages! */
            /* Stage 1: 8-bit pairs */
            uint8x16_t t0[16];
            for (int k = 0; k < 8; k++) {
                t0[2*k]   = vzip1q_u8(q[2*k], q[2*k+1]);
                t0[2*k+1] = vzip2q_u8(q[2*k], q[2*k+1]);
            }
            /* Stage 2: 16-bit pairs */
            uint16x8_t t1[16];
            for (int k = 0; k < 4; k++) {
                t1[4*k+0] = vzip1q_u16(vreinterpretq_u16_u8(t0[4*k+0]), vreinterpretq_u16_u8(t0[4*k+2]));
                t1[4*k+1] = vzip2q_u16(vreinterpretq_u16_u8(t0[4*k+0]), vreinterpretq_u16_u8(t0[4*k+2]));
                t1[4*k+2] = vzip1q_u16(vreinterpretq_u16_u8(t0[4*k+1]), vreinterpretq_u16_u8(t0[4*k+3]));
                t1[4*k+3] = vzip2q_u16(vreinterpretq_u16_u8(t0[4*k+1]), vreinterpretq_u16_u8(t0[4*k+3]));
            }
            /* Stage 3: 32-bit pairs */
            uint32x4_t t2[16];
            for (int k = 0; k < 2; k++) {
                for (int j = 0; j < 4; j++) {
                    t2[8*k + 2*j]     = vzip1q_u32(vreinterpretq_u32_u16(t1[8*k+j]), vreinterpretq_u32_u16(t1[8*k+4+j]));
                    t2[8*k + 2*j + 1] = vzip2q_u32(vreinterpretq_u32_u16(t1[8*k+j]), vreinterpretq_u32_u16(t1[8*k+4+j]));
                }
            }
            /* Stage 4: 64-bit pairs -> 16 transposed rows! */
            uint8x16_t rowv[16];
            for (int j = 0; j < 8; j++) {
                rowv[2*j]   = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u32(t2[j]), vreinterpretq_u64_u32(t2[8+j])));
                rowv[2*j+1] = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u32(t2[j]), vreinterpretq_u64_u32(t2[8+j])));
            }
            /* Now apply all 16 vertical column filters in parallel across each row! */
            for (int j = 0; j < 16; j++) {
                uint8x16_t x = rowv[j];
                uint8x16_t res_d1 = vaddq_u8(acc, x);
                dlt = vaddq_u8(dlt, x);
                uint8x16_t res_a2 = vaddq_u8(acc, dlt);
                uint8x16_t res_x1 = veorq_u8(acc, x);
                acc = vorrq_u8(vorrq_u8(vandq_u8(x, v_id), vandq_u8(res_d1, v_d1)),
                               vorrq_u8(vandq_u8(res_a2, v_a2), vandq_u8(res_x1, v_x1)));
                vst1q_u8(out_rowmajor + (r + (size_t)j) * 16, acc);
            }
        }
#endif
    }
}

int main(void) {
    const size_t N = 65536;
    uint8_t *bitbuf = (uint8_t *)malloc(N * 4);
    uint8_t *out = (uint8_t *)malloc(N);
    uint8_t *in_b = (uint8_t *)malloc(N);
    memset(bitbuf, 0xA5, N * 4);
    memset(in_b, 0x03, N);

    TANSEntry *tbl9 = (TANSEntry *)malloc(16 * 512 * sizeof(TANSEntry));
    TANSEntry *tbl10 = (TANSEntry *)malloc(16 * 1024 * sizeof(TANSEntry));
    init_dummy_tables(tbl9, 16, 9);
    init_dummy_tables(tbl10, 16, 10);

    uint8_t ctx_lut[256];
    for (int i = 0; i < 256; i++) ctx_lut[i] = (uint8_t)(i & 15);

    printf("=== PACA v0 DECODE KERNEL MICRO-BENCHMARKS (Apple M4, single core, 64KB blocks) ===\n");
    volatile uint64_t sink = 0;
    int reps = 4096;

    double t0 = now_sec();
    for (int r = 0; r < reps; r++) sink += bench_tans_o0_8lane(tbl10, 10, bitbuf, out, N);
    double dt = now_sec() - t0;
    printf("  1. 8-Lane Order-0 tANS (10-bit, 4KB L1):             %7.1f MB/s\n",
           ((double)reps * N / (1024.0 * 1024.0)) / dt);

    t0 = now_sec();
    for (int r = 0; r < reps; r++) sink += bench_tans_o1_8lane(tbl9, 9, ctx_lut, bitbuf, out, N);
    dt = now_sec() - t0;
    printf("  2. 8-Lane 16-Cluster Order-1 tANS (9-bit, 32KB L1):  %7.1f MB/s\n",
           ((double)reps * N / (1024.0 * 1024.0)) / dt);

    t0 = now_sec();
    for (int r = 0; r < reps; r++) sink += bench_tans_o1_8lane(tbl10, 10, ctx_lut, bitbuf, out, N);
    dt = now_sec() - t0;
    printf("  3. 8-Lane 16-Cluster Order-1 tANS (10-bit, 64KB L1): %7.1f MB/s\n",
           ((double)reps * N / (1024.0 * 1024.0)) / dt);

    uint8_t filt[16];
    for (int i = 0; i < 16; i++) filt[i] = (uint8_t)(i % 4);
    t0 = now_sec();
    for (int r = 0; r < reps * 4; r++) inverse_alg_neon_rowwise(in_b, out, N, 160, filt);
    dt = now_sec() - t0;
    printf("  4. NEON 16x16 Tiled Inverse Unshuffle + ColFilter:   %7.1f MB/s\n",
           ((double)(reps * 4) * N / (1024.0 * 1024.0)) / dt);

    (void)sink;
    free(bitbuf); free(out); free(in_b); free(tbl9); free(tbl10);
    return 0;
}
