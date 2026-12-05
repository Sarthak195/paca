#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <arm_neon.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void forward_alg16(const uint8_t *in, uint8_t *out, size_t len, const uint8_t f[16]) {
    size_t rows = len / 16;
    for (int c = 0; c < 16; c++) {
        uint8_t *dst = out + (size_t)c * rows;
        for (size_t r = 0; r < rows; r++) {
            uint8_t x = in[r * 16 + c];
            uint8_t p1 = r >= 1 ? in[(r - 1) * 16 + c] : 0;
            uint8_t p2 = r >= 2 ? in[(r - 2) * 16 + c] : 0;
            if (f[c] == 0) dst[r] = x;
            else if (f[c] == 1) dst[r] = (uint8_t)(x - p1);
            else if (f[c] == 2) dst[r] = (uint8_t)((int)x - (2 * (int)p1 - (int)p2));
            else dst[r] = (uint8_t)(x ^ p1);
        }
    }
}

__attribute__((noinline))
static void inverse_alg16_neon(const uint8_t *in_colmajor, uint8_t *out_rowmajor,
                               size_t len, const uint8_t filters[16]) {
    size_t rows = len / 16;
    const uint8_t *c[16];
    for (int k = 0; k < 16; k++) c[k] = in_colmajor + (size_t)k * rows;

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

    for (size_t r = 0; r + 16 <= rows; r += 16) {
        uint8x16_t q[16];
        for (int k = 0; k < 16; k++) q[k] = vld1q_u8(c[k] + r);
        /* Correct 16x16 transpose: 4 stages of vtrn/vzip */
        uint8x16_t a[16];
        for (int k = 0; k < 8; k++) {
            a[2*k]   = vtrn1q_u8(q[2*k], q[2*k+1]);
            a[2*k+1] = vtrn2q_u8(q[2*k], q[2*k+1]);
        }
        uint16x8_t b[16];
        for (int k = 0; k < 4; k++) {
            for (int j = 0; j < 2; j++) {
                b[4*k + j]     = vtrn1q_u16(vreinterpretq_u16_u8(a[4*k+j]), vreinterpretq_u16_u8(a[4*k+2+j]));
                b[4*k + 2 + j] = vtrn2q_u16(vreinterpretq_u16_u8(a[4*k+j]), vreinterpretq_u16_u8(a[4*k+2+j]));
            }
        }
        uint32x4_t d[16];
        for (int k = 0; k < 2; k++) {
            for (int j = 0; j < 4; j++) {
                d[8*k + j]     = vtrn1q_u32(vreinterpretq_u32_u16(b[8*k+j]), vreinterpretq_u32_u16(b[8*k+4+j]));
                d[8*k + 4 + j] = vtrn2q_u32(vreinterpretq_u32_u16(b[8*k+j]), vreinterpretq_u32_u16(b[8*k+4+j]));
            }
        }
        uint8x16_t rowv[16];
        for (int j = 0; j < 8; j++) {
            rowv[j]     = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(d[j]), vreinterpretq_u64_u32(d[8+j])));
            rowv[8 + j] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(d[j]), vreinterpretq_u64_u32(d[8+j])));
        }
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
}

int main(void) {
    const size_t N = 65536;
    uint8_t *raw = (uint8_t *)malloc(N);
    uint8_t *enc = (uint8_t *)malloc(N);
    uint8_t *dec = (uint8_t *)malloc(N);
    uint32_t rng = 42;
    for (size_t i = 0; i < N; i++) { rng = rng * 1664525u + 1013904223u; raw[i] = (uint8_t)(rng >> 24); }
    uint8_t filt[16] = {0,1,2,3, 1,2,0,3, 2,1,3,0, 3,2,1,0};

    forward_alg16(raw, enc, N, filt);
    memset(dec, 0, N);
    inverse_alg16_neon(enc, dec, N, filt);
    if (memcmp(raw, dec, N) != 0) {
        fprintf(stderr, "ROUNDTRIP MISMATCH!\n");
        for (int i = 0; i < 32; i++) if (raw[i] != dec[i]) { fprintf(stderr, "first diff at %d: %u vs %u\n", i, raw[i], dec[i]); break; }
        return 1;
    }
    printf("EXACT BIT-FOR-BIT NEON ROUNDTRIP VERIFIED (Id + Delta1 + Affine2 + XOR1 simultaneously!)\n");

    volatile uint64_t sink = 0;
    int reps = 16384;
    double t0 = now_sec();
    for (int r = 0; r < reps; r++) {
        inverse_alg16_neon(enc, dec, N, filt);
        sink += dec[(r * 131) & (N - 1)];
    }
    double dt = now_sec() - t0;
    printf("Verified NEON 16x16 Tiled Inverse Unshuffle + ColFilter (64KB): %.1f MB/s (%.2f GB/s)\n",
           ((double)reps * N / (1024.0 * 1024.0)) / dt,
           ((double)reps * N / (1024.0 * 1024.0 * 1024.0)) / dt);
    (void)sink;
    return 0;
}
