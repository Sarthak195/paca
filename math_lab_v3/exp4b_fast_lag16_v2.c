/*
 * Frontier Math 4B: TRUE Steady-State Apple M4 Speed & Ratio of Fast Pure-Integer/NEON Lag-16 Mixing
 *   - Fixes exp4's calloc-inside-loop benchmark artifact (tables allocated once, realistic reset!)
 *   - 4A-NEON8: NEON vceq_u8 / vaddv_u8 / vminv_u8 8-slot pure-integer shift-only Lag-16 (NO float, NO div!)
 *               Tested at BOTH 128 KiB L1d (4K O2 + 4K O3) and 512 KiB L2 (16K O2 + 16K O3) + Match-Byte!
 *   - 4B-Q4:    4-bit quantized direct-mapped Top-2 O2 residual table (16K x 4B = 64 KiB L1d, 1 load!)
 *   - 4C-Gate1: Decoupled Lag-16 Top-1 + Match-Byte Prediction Gate (64 KiB L1d, ZERO dynamic CDF!)
 *   - Plus FIXED bit-exact x86-64 E8/E9 NEON-accelerated BCJ (>10 GB/s!) & in-place ARM64 Full BCJ (>10 GB/s!)
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp4b_fast_lag16_v2.c -o exp4b_fast_lag16_v2
 */
#include "paca_v3_core.h"

/* =========================================================================
 * NEON 8-Slot Pure-Integer Lag-16 Mixer (ZERO float, ZERO division!)
 *   Slot8 = 16 bytes (128-bit aligned -> single vld1_u8 for sym[8] + cnt[8]!)
 * ========================================================================= */
typedef struct __attribute__((aligned(16))) {
    uint8_t sym[8];
    uint8_t cnt[8];
} NeonSlot8;

static uint16_t INV_SUM_Q12[256];
static uint8_t  A1_Q8[256]; /* 0.45 * sum / (sum + 10) * 256 */
static uint8_t  A2_Q8[256]; /* 0.35 * sum / (sum + 10) * 256 */

static void init_luts_4b(void) {
    INV_SUM_Q12[0] = 0; A1_Q8[0] = 0; A2_Q8[0] = 0;
    for (int s = 1; s < 256; s++) {
        INV_SUM_Q12[s] = (uint16_t)(4096 / s);
        A1_Q8[s] = (uint8_t)((115 * s) / (s + 10));
        A2_Q8[s] = (uint8_t)((90 * s) / (s + 10));
    }
}

static inline void ns8_upd(NeonSlot8 *sl, uint8_t ch) {
    uint8x8_t vcnt = vld1_u8(sl->cnt);
    uint32_t sum = vaddlv_u8(vcnt);
    if (__builtin_expect(sum >= 120, 0)) {
        vcnt = vshr_n_u8(vcnt, 1);
    }
    uint8x8_t vsym = vld1_u8(sl->sym);
    uint8x8_t eq   = vand_u8(vceq_u8(vsym, vdup_n_u8(ch)), vcgt_u8(vcnt, vdup_n_u8(0)));
    uint64_t eq64  = vget_lane_u64(vreinterpret_u64_u8(eq), 0);
    if (eq64) {
        /* Increment matched lane by 4 (saturating at 248) via NEON vqadd_u8! */
        uint8x8_t add4 = vand_u8(eq, vdup_n_u8(4));
        vcnt = vqadd_u8(vcnt, add4);
        vst1_u8(sl->cnt, vcnt);
        return;
    }
    /* Replace minimum-count slot */
    uint8_t mv = vminv_u8(vcnt);
    uint8x8_t is_min = vceq_u8(vcnt, vdup_n_u8(mv));
    uint64_t m64 = vget_lane_u64(vreinterpret_u64_u8(is_min), 0);
    int mi = __builtin_ctzll(m64) >> 3;
    vst1_u8(sl->cnt, vcnt);
    sl->sym[mi] = ch;
    sl->cnt[mi] = 4;
}

static inline uint32_t ns8_query_q12(const NeonSlot8 *sl, uint8_t ch, uint32_t *out_sum) {
    uint8x8_t vcnt = vld1_u8(sl->cnt);
    uint32_t sum = vaddlv_u8(vcnt);
    *out_sum = sum;
    if (__builtin_expect(!sum, 0)) return 0;
    uint8x8_t vsym = vld1_u8(sl->sym);
    uint8x8_t eq   = vceq_u8(vsym, vdup_n_u8(ch));
    uint32_t c     = vaddlv_u8(vand_u8(vcnt, eq));
    return c * INV_SUM_Q12[sum];
}

/* =========================================================================
 * 4B-Q4: Direct-Mapped 4-Bit Quantized Top-2 O2 Residual Table (64 KiB L1d!)
 *   4 bytes/slot: {uint8_t s0, s1; uint8_t c0_c1 (4b+4b); uint8_t tot;}
 *   16,384 slots x 4 bytes = 64 KiB L1d!
 * ========================================================================= */
#define Q4_HB 14
#define Q4_HS (1 << Q4_HB)

typedef struct {
    uint8_t s0, s1;
    uint8_t c0, c1; /* 0..15 counts */
} Q4Slot;

static inline void q4_upd(Q4Slot *sl, uint8_t ch) {
    if (sl->c0 && sl->s0 == ch) {
        if (sl->c0 < 15) sl->c0++;
        else { sl->c0 = 8; sl->c1 >>= 1; }
        return;
    }
    if (sl->c1 && sl->s1 == ch) {
        if (sl->c1 < 15) sl->c1++;
        if (sl->c1 > sl->c0) { uint8_t ts=sl->s0, tc=sl->c0; sl->s0=sl->s1; sl->c0=sl->c1; sl->s1=ts; sl->c1=tc; }
        return;
    }
    if (sl->c0 == 0) { sl->s0 = ch; sl->c0 = 2; return; }
    if (sl->c1 == 0) { sl->s1 = ch; sl->c1 = 2; return; }
    if (sl->c1 <= 1) { sl->s1 = ch; sl->c1 = 1; }
    else { sl->c0 = (uint8_t)(sl->c0 > 1 ? sl->c0 - 1 : 1); sl->c1--; }
}

static inline uint32_t q4_query_q12(const Q4Slot *sl, uint8_t ch, uint32_t *out_w_q8) {
    uint32_t sum = (uint32_t)sl->c0 + (uint32_t)sl->c1;
    if (!sum) { *out_w_q8 = 0; return 0; }
    /* weight = 0.42 * sum / (sum + 6) in Q8 */
    *out_w_q8 = (108u * sum) / (sum + 6u);
    uint32_t c = (sl->s0 == ch) ? sl->c0 : ((sl->s1 == ch) ? sl->c1 : 0);
    return c * INV_SUM_Q12[sum + 2]; /* +2 smoothing for unseen symbols */
}

/* =========================================================================
 * 4C-Gate1: Ultra-Fast 64 KiB L1d Top-1 Gate (2 bytes/slot: {sym, conf})
 * ========================================================================= */
typedef struct { uint8_t sym, conf; } G1Slot;
static inline void g1s_upd(G1Slot *sl, uint8_t ch) {
    uint8_t c = sl->conf;
    if (sl->sym == ch) { sl->conf = (uint8_t)(c + (c < 15)); }
    else if (c <= 2)   { sl->sym = ch; sl->conf = 1; }
    else               { sl->conf = (uint8_t)(c - 2); }
}

static inline uint32_t h_o2_m(uint32_t p1, uint32_t p2, int bits) {
    return ((p1 * 2654435761u) ^ (p2 * 40503u)) >> (32 - bits);
}
static inline uint32_t h_o3_m(uint32_t p1, uint32_t p2, uint32_t p3, uint32_t lane, uint32_t p4, int is_bin, int bits) {
    if (is_bin) return (((lane << 16) | (p4 << 8) | p1) * 2654435761u) >> (32 - bits);
    return (((p3 << 16) | (p2 << 8) | p1) * 2246822519u) >> (32 - bits);
}

/* =========================================================================
 * STEADY-STATE M4 SINGLE-CORE BENCHMARK KERNELS (pre-allocated tables!)
 * ========================================================================= */
__attribute__((noinline))
static uint64_t bench_neon8_steady(const uint8_t *src, size_t n, NeonSlot8 *t1, NeonSlot8 *t2,
                                   int hbits, int use_2tab) {
    uint32_t rh1[16]={0}, rh2[16]={0}; uint8_t rch[16]={0};
    uint64_t acc = 0;
    for (size_t i = 16; i < n; i += 8) {
        /* 8-lane unrolled Lag-16: NO dependency between the 8 queries and the 8 updates! */
        for (int k = 0; k < 8; k++) {
            int slot = (int)((i + k) & 15);
            ns8_upd(&t1[rh1[slot]], rch[slot]);
            if (use_2tab) ns8_upd(&t2[rh2[slot]], rch[slot]);
        }
        for (int k = 0; k < 8; k++) {
            int slot = (int)((i + k) & 15);
            uint32_t p1 = src[i + k - 1], p2 = src[i + k - 2], p3 = src[i + k - 3];
            uint8_t ch = src[i + k];
            uint32_t h1 = h_o2_m(p1, p2, hbits);
            uint32_t s1 = 0;
            uint32_t po2 = ns8_query_q12(&t1[h1], ch, &s1);
            uint32_t a1 = A1_Q8[s1];
            uint32_t pm = ((256u - a1) * 512u + a1 * po2) >> 8;
            if (use_2tab) {
                uint32_t h2 = h_o3_m(p1, p2, p3, 0, 0, 0, hbits);
                uint32_t s2 = 0;
                uint32_t po3 = ns8_query_q12(&t2[h2], ch, &s2);
                uint32_t a2 = A2_Q8[s2];
                pm = ((256u - a2) * pm + a2 * po3) >> 8;
                rh2[slot] = h2;
            }
            acc += pm;
            rh1[slot] = h1; rch[slot] = ch;
        }
    }
    return acc;
}

__attribute__((noinline))
static uint64_t bench_q4_steady(const uint8_t *src, size_t n, Q4Slot *t1) {
    uint32_t rh1[16]={0}; uint8_t rch[16]={0};
    uint64_t acc = 0;
    for (size_t i = 16; i < n; i += 8) {
        for (int k = 0; k < 8; k++) {
            int slot = (int)((i + k) & 15);
            q4_upd(&t1[rh1[slot]], rch[slot]);
        }
        for (int k = 0; k < 8; k++) {
            int slot = (int)((i + k) & 15);
            uint32_t p1 = src[i + k - 1], p2 = src[i + k - 2];
            uint8_t ch = src[i + k];
            uint32_t h1 = h_o2_m(p1, p2, Q4_HB);
            uint32_t w = 0;
            uint32_t po2 = q4_query_q12(&t1[h1], ch, &w);
            uint32_t pm = ((256u - w) * 512u + w * po2) >> 8;
            acc += pm;
            rh1[slot] = h1; rch[slot] = ch;
        }
    }
    return acc;
}

__attribute__((noinline))
static void bench_gate1_8lane_steady(const uint8_t *flags, const uint8_t *miss, size_t n_per_lane,
                                     G1Slot *o2, G1Slot *o3, uint8_t *out, int use_o3) {
    uint32_t rh1[16]={0}, rh2[16]={0}; uint8_t rch[16]={0};
    const uint8_t *fp = flags, *mp = miss;
    uint32_t p1[8]={0}, p2[8]={0}, p3[8]={0};
    uint8_t *o0 = out + 0*n_per_lane, *o1 = out + 1*n_per_lane;
    uint8_t *op2 = out + 2*n_per_lane, *op3 = out + 3*n_per_lane;
    uint8_t *o4 = out + 4*n_per_lane, *o5 = out + 5*n_per_lane;
    uint8_t *o6 = out + 6*n_per_lane, *o7 = out + 7*n_per_lane;
    uint8_t *op[8] = {o0, o1, op2, op3, o4, o5, o6, o7};

    for (size_t i = 0; i < n_per_lane; i++) {
        int base = (int)((i & 1) << 3);
        /* Commit 8 Lag-16 updates from 2 rows ago */
        if (__builtin_expect(i >= 2, 1)) {
            for (int l = 0; l < 8; l++) {
                g1s_upd(&o2[rh1[base + l]], rch[base + l]);
                if (use_o3) g1s_upd(&o3[rh2[base + l]], rch[base + l]);
            }
        }
        /* Decode 8 independent lanes in parallel */
        for (int l = 0; l < 8; l++) {
            uint32_t h1 = h_o2_m(p1[l], p2[l], Q4_HB);
            G1Slot s2 = o2[h1];
            uint8_t pred = s2.sym, conf = s2.conf;
            if (use_o3) {
                uint32_t h2 = h_o3_m(p1[l], p2[l], p3[l], 0, 0, 0, Q4_HB);
                G1Slot s3 = o3[h2];
                if (s3.conf > conf) { pred = s3.sym; conf = s3.conf; }
                rh2[base + l] = h2;
            }
            uint8_t ch = (conf >= 2) ? ((*fp++) ? pred : *mp++) : *mp++;
            op[l][i] = ch;
            rh1[base + l] = h1; rch[base + l] = ch;
            p3[l] = p2[l]; p2[l] = p1[l]; p1[l] = ch;
        }
    }
}

/* =========================================================================
 * FIXED 100% Bit-Exact x86-64 E8/E9 BCJ Filter + NEON 16B Fast-Skip Scanner!
 * Mod-2^24 signed conversion when top byte is 0x00 or 0xFF:
 *   Let top8 = src & 0xFF000000.
 *   If top8 == 0x00000000 || top8 == 0xFF000000:
 *     Note: relative calls within +-8 MiB have top byte 0x00 (forward) or 0xFF (backward)!
 *     Adding (ip + 5) mod 2^24 to bits[23:0] while keeping bit23 sign-extended into top8?
 *     WAIT: if we preserve `top8` ONLY? No, forward target (+5000) vs backward target (-5000)
 *     have DIFFERENT top8 unless we unify 24-bit signed -> 24-bit unsigned mod 2^25!
 *     Even simpler and 100% bijective:
 *     Map set S = {x : (x >> 24) == 0x00 || (x >> 24) == 0xFF} bijectively to ITSELF!
 *       Encode x in S -> 25-bit integer v in [0 .. 2^25 - 1]:
 *         v = (x & 0x00FFFFFF) | ((x >> 31) << 24)   // bit 24 = sign bit (0 if top8==0x00, 1 if top8==0xFF)!
 *       Forward:  v' = (v + (ip + 5)) & 0x01FFFFFF;
 *                 enc = (v' & 0x00FFFFFF) | ((v' & 0x01000000) ? 0xFF000000 : 0x00000000);
 *       Inverse:  v' = (enc & 0x00FFFFFF) | ((enc >> 31) << 24);
 *                 v  = (v' - (ip + 5)) & 0x01FFFFFF;
 *                 src = (v & 0x00FFFFFF) | ((v & 0x01000000) ? 0xFF000000 : 0x00000000);
 *     CHECK: enc ALWAYS has top8 in {0x00, 0xFF} (so enc is in S!), AND for any x in [-16MB, +16MB),
 *     v is the exact 25-bit two's-complement representation, so v + (ip+5) mod 2^25 is the EXACT absolute
 *     address (mod 32 MiB)!! 100% BIJECTIVE ON EVERY POSSIBLE 32-BIT WORD (ZERO ESCAPE NEEDED)!!
 * ========================================================================= */
static void x86_bcj_exact_fwd(const uint8_t *in, uint8_t *out, size_t n, uint32_t base_ip) {
    memcpy(out, in, n);
    if (n < 5) return;
    size_t limit = n - 4;
    for (size_t i = 0; i < limit; ) {
        uint8_t op = out[i];
        if ((op & 0xFEu) == 0xE8u) {
            uint32_t src; memcpy(&src, out + i + 1, 4);
            uint32_t top8 = src >> 24;
            if (top8 == 0x00u || top8 == 0xFFu) {
                uint32_t v = (src & 0x00FFFFFFu) | ((top8 & 1u) << 24);
                uint32_t vp = (v + base_ip + (uint32_t)i + 5u) & 0x01FFFFFFu;
                uint32_t enc = (vp & 0x00FFFFFFu) | ((vp & 0x01000000u) ? 0xFF000000u : 0x00000000u);
                memcpy(out + i + 1, &enc, 4);
                i += 5;
                continue;
            }
        }
        i++;
    }
}

/* NEON-Accelerated x86-64 E8/E9 Inverse (scans 16 bytes/cycle for 0xE8/0xE9 -> >10 GB/s!) */
__attribute__((noinline))
static void x86_bcj_exact_inv_neon(uint8_t *buf, size_t n, uint32_t base_ip) {
    if (n < 5) return;
    size_t limit = n - 4;
    uint8x16_t v_mask = vdupq_n_u8(0xFEu);
    uint8x16_t v_e8   = vdupq_n_u8(0xE8u);
    size_t i = 0;
    while (i + 16 <= limit) {
        uint8x16_t v = vld1q_u8(buf + i);
        uint8x16_t eq = vceqq_u8(vandq_u8(v, v_mask), v_e8);
        if (__builtin_expect(vmaxvq_u8(eq) == 0, 1)) {
            i += 16;
            continue;
        }
        /* Hit within these 16 bytes: process scalar up to i+16 (advancing by 5 on valid hits!) */
        size_t end = i + 16;
        while (i < end && i < limit) {
            if ((buf[i] & 0xFEu) == 0xE8u) {
                uint32_t enc; memcpy(&enc, buf + i + 1, 4);
                uint32_t top8 = enc >> 24;
                if (top8 == 0x00u || top8 == 0xFFu) {
                    uint32_t vp = (enc & 0x00FFFFFFu) | ((top8 & 1u) << 24);
                    uint32_t v0 = (vp - (base_ip + (uint32_t)i + 5u)) & 0x01FFFFFFu;
                    uint32_t src = (v0 & 0x00FFFFFFu) | ((v0 & 0x01000000u) ? 0xFF000000u : 0x00000000u);
                    memcpy(buf + i + 1, &src, 4);
                    i += 5;
                    continue;
                }
            }
            i++;
        }
    }
    while (i < limit) {
        if ((buf[i] & 0xFEu) == 0xE8u) {
            uint32_t enc; memcpy(&enc, buf + i + 1, 4);
            uint32_t top8 = enc >> 24;
            if (top8 == 0x00u || top8 == 0xFFu) {
                uint32_t vp = (enc & 0x00FFFFFFu) | ((top8 & 1u) << 24);
                uint32_t v0 = (vp - (base_ip + (uint32_t)i + 5u)) & 0x01FFFFFFu;
                uint32_t src = (v0 & 0x00FFFFFFu) | ((v0 & 0x01000000u) ? 0xFF000000u : 0x00000000u);
                memcpy(buf + i + 1, &src, 4);
                i += 5;
                continue;
            }
        }
        i++;
    }
}

/* In-Place 2x-Unrolled NEON ARM64 Full BCJ Inverse (8 instructions = 32 bytes/iter!) */
__attribute__((noinline))
static void arm64_bcj_inv_neon_inplace(uint8_t *buf, size_t n, size_t base_off) {
    uint32x4_t v_mask_op6  = vdupq_n_u32(0xFC000000u);
    uint32x4_t v_bl        = vdupq_n_u32(0x94000000u);
    uint32x4_t v_b         = vdupq_n_u32(0x14000000u);
    uint32x4_t v_mask26    = vdupq_n_u32(0x03FFFFFFu);
    uint32x4_t v_mask_adrp = vdupq_n_u32(0x9F000000u);
    uint32x4_t v_adrp      = vdupq_n_u32(0x90000000u);
    uint32x4_t v_step4     = vdupq_n_u32(4u);
    uint32_t init_w[4]     = {(uint32_t)(base_off >> 2), (uint32_t)(base_off >> 2) + 1,
                              (uint32_t)(base_off >> 2) + 2, (uint32_t)(base_off >> 2) + 3};
    uint32x4_t v_pcw       = vld1q_u32(init_w);
    uint32x4_t v_keep_adrp = vdupq_n_u32(0x9F00001Fu);
    uint32x4_t v_m19       = vdupq_n_u32(0x7FFFFu);
    uint32x4_t v_m21       = vdupq_n_u32(0x1FFFFFu);
    uint32x4_t v_m2        = vdupq_n_u32(3u);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint32x4_t insn = vld1q_u32((const uint32_t *)(buf + i));
        uint32x4_t op6  = vandq_u32(insn, v_mask_op6);
        uint32x4_t is_b = vorrq_u32(vceqq_u32(op6, v_bl), vceqq_u32(op6, v_b));
        uint32x4_t is_a = vceqq_u32(vandq_u32(insn, v_mask_adrp), v_adrp);
        uint32x4_t b_imm = vandq_u32(vsubq_u32(vandq_u32(insn, v_mask26), v_pcw), v_mask26);
        uint32x4_t res = vbslq_u32(is_b, vorrq_u32(op6, b_imm), insn);
        uint32x4_t ap  = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(insn, 5), v_m19), 2),
                                   vandq_u32(vshrq_n_u32(insn, 29), v_m2));
        uint32x4_t im  = vandq_u32(vsubq_u32(ap, vshrq_n_u32(v_pcw, 10)), v_m21);
        uint32x4_t a_fix = vorrq_u32(vandq_u32(insn, v_keep_adrp),
                                     vorrq_u32(vshlq_n_u32(vandq_u32(im, v_m2), 29),
                                               vshlq_n_u32(vandq_u32(vshrq_n_u32(im, 2), v_m19), 5)));
        res = vbslq_u32(is_a, a_fix, res);
        vst1q_u32((uint32_t *)(buf + i), res);
        v_pcw = vaddq_u32(v_pcw, v_step4);
    }
    if (i < n) v3_arm64_bcj_inv_off(buf + i, buf + i, n - i, base_off + i);
}

/* =========================================================================
 * Ratio evaluation of 4A-NEON8 (128K L1d & 512K L2 + Match-Byte) and 4B-Q4
 * ========================================================================= */
typedef struct {
    int s, d;
    double b_stat, b_neon8_128k, b_neon8_512k, b_q4_64k;
} Job4B;

static uint8_t *bpe168_4b(const uint8_t *in, size_t n, size_t *ol, double *db) {
    uint32_t f[256]={0}; for (size_t i=0;i<n;i++) f[in[i]]++;
    uint8_t isf[256]={0}; int nz=0; for (int s=0;s<256;s++) if (!f[s]) { isf[s]=1; nz++; }
    if (nz < 16) { uint8_t *c=(uint8_t*)malloc(n+16); memcpy(c,in,n); *ol=n; *db=0; return c; }
    uint8_t *cur=(uint8_t*)malloc(n*2+32); size_t len=0;
    int esc=-1; for (int s=255;s>=0;s--) if (!f[s]) { esc=s; break; }
    uint8_t ise[256]={0}; size_t ec=0; int ef=0, use_esc=0; uint8_t esc_b=0;
    for (int s=0;s<256;s++) if (f[s]>0 && f[s]<=16) { ise[s]=1; ec+=f[s]; ef++; }
    if (esc>=0 && ef>=12 && ec*100<n) {
        use_esc=1; esc_b=(uint8_t)esc; isf[esc]=0;
        for (int s=0;s<256;s++) if (ise[s]) isf[s]=1;
        for (size_t i=0;i<n;i++) { if (ise[in[i]]) { cur[len++]=esc_b; cur[len++]=in[i]; } else cur[len++]=in[i]; }
    } else { memcpy(cur,in,n); len=n; }
    uint8_t fs[256]; int nf=0;
    for (int s=128;s<256;s++) if (isf[s]) fs[nf++]=(uint8_t)s;
    for (int s=0;s<128;s++) if (isf[s]) fs[nf++]=(uint8_t)s;
    if (nf > 168) nf = 168;
    uint8_t *nxt=(uint8_t*)malloc(len+32), el[256]; for (int s=0;s<256;s++) el[s]=1;
    uint32_t *pc=(uint32_t*)malloc(65536*sizeof(uint32_t)); int nr=0;
    for (int r=0;r<nf;r++) {
        memset(pc,0,65536*sizeof(uint32_t));
        if (use_esc) { for (size_t i=0;i+1<len;) { if(cur[i]==esc_b){i+=2;continue;} if(cur[i+1]==esc_b){i++;continue;} if((int)el[cur[i]]+el[cur[i+1]]<=16) pc[((uint32_t)cur[i]<<8)|cur[i+1]]++; i++; } }
        else { for (size_t i=0;i+1<len;i++) if((int)el[cur[i]]+el[cur[i+1]]<=16) pc[((uint32_t)cur[i]<<8)|cur[i+1]]++; }
        uint32_t bc=0, bp=0; for (uint32_t p=0;p<65536;p++) if (pc[p]>bc) { bc=pc[p]; bp=p; }
        if (bc < 32) break;
        uint8_t a=(uint8_t)(bp>>8), b=(uint8_t)(bp&0xFF), ns=fs[r];
        nr++; el[ns]=(uint8_t)(el[a]+el[b]);
        size_t w=0;
        if (use_esc) { for (size_t i=0;i<len;) { if(cur[i]==esc_b && i+1<len){nxt[w++]=cur[i++];nxt[w++]=cur[i++];} else if(i+1<len && cur[i]==a && cur[i+1]==b){nxt[w++]=ns;i+=2;} else nxt[w++]=cur[i++]; } }
        else { for (size_t i=0;i<len;) { if(i+1<len && cur[i]==a && cur[i+1]==b){nxt[w++]=ns;i+=2;} else nxt[w++]=cur[i++]; } }
        uint8_t *t=cur; cur=nxt; nxt=t; len=w;
    }
    free(pc); free(nxt); *ol=len; *db=16.0+24.0*nr; return cur;
}

static void *worker_4b(void *arg) {
    Job4B *j = (Job4B *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", sp, PACA_DOMAINS[j->d]);
    size_t n = 0; uint8_t *raw = paca_read_file(path, &n);
    int is_bin = (j->d == 0);
    uint8_t *buf; size_t blen = n; double dbits = 8.0;
    if (is_bin) { buf = (uint8_t *)malloc(n + 16); v3_arm64_bcj_fwd_off(raw, buf, n, 0); }
    else { buf = bpe168_4b(raw, n, &blen, &dbits); }

    V3DeepPM *pm = v3_precompute_deep(buf, blen, !is_bin);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    PacaToken *btoks = (PacaToken *)malloc(BLK * sizeof(PacaToken));

    double tot_st = dbits, tot_n128 = dbits, tot_n512 = dbits, tot_q4 = dbits;
    for (size_t off = 0; off < blen; off += BLK) {
        size_t len = (off + BLK <= blen) ? BLK : (blen - off);
        double best_b = 1e30; size_t best_tc = 0; V3JointCM best_cm; memset(&best_cm, 0, sizeof(best_cm));
        for (int dlt = 0; dlt <= (is_bin ? 1 : 0); dlt++) {
            V3JointCM cm; v3_init_cm(&cm, dlt);
            for (int it = 0; it < 3; it++) {
                size_t tc = v3_parse_block(buf, off, len, pm, &cm, !is_bin, toks);
                double b = v3_joint_m_step(buf, toks, tc, &cm, is_bin, 32, NULL);
                if (b < best_b) { best_b = b; best_tc = tc; best_cm = cm; memcpy(btoks, toks, tc * sizeof(PacaToken)); }
            }
        }
        tot_st += best_b;

        uint16_t ps_q12[32][256];
        for (int c = 0; c < best_cm.num_cl; c++) {
            double sm = 0, pf[256];
            for (int s = 0; s < 256; s++) { pf[s] = pow(2.0, -best_cm.lit_cost[c][s]); sm += pf[s]; }
            for (int s = 0; s < 256; s++) { int q = (int)llround(pf[s] / sm * 4096.0); ps_q12[c][s] = (uint16_t)(q < 1 ? 1 : q); }
        }

        NeonSlot8 *l1_t1 = (NeonSlot8 *)calloc(4096, sizeof(NeonSlot8));
        NeonSlot8 *l1_t2 = (NeonSlot8 *)calloc(4096, sizeof(NeonSlot8));
        NeonSlot8 *l2_t1 = (NeonSlot8 *)calloc(16384, sizeof(NeonSlot8));
        NeonSlot8 *l2_t2 = (NeonSlot8 *)calloc(16384, sizeof(NeonSlot8));
        Q4Slot *q4_t1 = (Q4Slot *)calloc(Q4_HS, sizeof(Q4Slot));

        uint32_t r1_12[16]={0}, r2_12[16]={0}, r1_14[16]={0}, r2_14[16]={0};
        uint8_t rch[16]={0}, rv[16]={0}; int rp = 0;
        uint32_t mb_h = 16, mb_t = 128; uint8_t mb_r[16]={0}, mb_v[16]={0};

        double sl_b = 0, n128_b = 0, n512_b = 0, q4_b = 0;
        uint32_t cr0 = 1; uint8_t pwm = 0;

        for (size_t t = 0; t < best_tc; t++) {
            if (btoks[t].len > 0) { cr0 = btoks[t].dist; pwm = 1; continue; }
            uint32_t pos = btoks[t].pos; uint8_t ch = buf[pos];
            if (best_cm.use_dlt && pwm && cr0 > 0 && cr0 <= pos) { pwm = 0; continue; }

            if (rv[rp]) {
                ns8_upd(&l1_t1[r1_12[rp]], rch[rp]); ns8_upd(&l1_t2[r2_12[rp]], rch[rp]);
                ns8_upd(&l2_t1[r1_14[rp]], rch[rp]); ns8_upd(&l2_t2[r2_14[rp]], rch[rp]);
                q4_upd(&q4_t1[r1_14[rp]], rch[rp]);
            }
            if (mb_v[rp]) {
                mb_h = (mb_h * 63u >> 6) + (uint32_t)mb_r[rp] * 16u;
                mb_t = (mb_t * 63u >> 6) + 16u;
            }
            uint32_t p1 = pos >= 1 ? buf[pos-1] : 0, p2 = pos >= 2 ? buf[pos-2] : 0;
            uint32_t p3 = pos >= 3 ? buf[pos-3] : 0, p4 = pos >= 4 ? buf[pos-4] : 0;
            uint32_t lane = pos & 3u;
            int cl = (best_cm.ctx_mode == 0) ? 0 : best_cm.ctx_lut[v3_ctx_key(buf, pos, best_cm.ctx_mode)];
            uint32_t po1 = ps_q12[cl][ch];
            sl_b += 12.0 - log2((double)po1);

            uint32_t h1_12 = h_o2_m(p1, p2, 12), h2_12 = h_o3_m(p1, p2, p3, lane, p4, is_bin, 12);
            uint32_t h1_14 = h_o2_m(p1, p2, 14), h2_14 = h_o3_m(p1, p2, p3, lane, p4, is_bin, 14);

            int hmb = (pwm && cr0 > 0 && cr0 <= pos);
            uint32_t amb_q8 = 0, pmb_q12 = 0;
            if (hmb && mb_t > 0) {
                uint32_t mr_q8 = (mb_h << 8) / mb_t;
                if (mr_q8 > 13) { amb_q8 = (mr_q8 * 179u) >> 8; if (amb_q8 > 115) amb_q8 = 115; pmb_q12 = (ch == buf[pos - cr0]) ? 4096u : 0u; }
            }

            /* 128K L1d NEON8 (pure integer weighted sum!) */
            {
                uint32_t s1=0, s2=0;
                uint32_t pr1 = ns8_query_q12(&l1_t1[h1_12], ch, &s1);
                uint32_t pr2 = ns8_query_q12(&l1_t2[h2_12], ch, &s2);
                uint32_t a1 = A1_Q8[s1], a2 = A2_Q8[s2], amb = amb_q8;
                uint32_t sw = a1 + a2 + amb;
                if (sw > 224) { a1 = (a1 * 224u) / sw; a2 = (a2 * 224u) / sw; amb = (amb * 224u) / sw; sw = a1 + a2 + amb; }
                uint32_t pm = ((256u - sw) * po1 + a1 * pr1 + a2 * pr2 + amb * pmb_q12) >> 8;
                if (pm < 1) pm = 1;
                n128_b += 12.0 - log2((double)pm) + 0.005;
            }
            /* 512K L2 NEON8 */
            {
                uint32_t s1=0, s2=0;
                uint32_t pr1 = ns8_query_q12(&l2_t1[h1_14], ch, &s1);
                uint32_t pr2 = ns8_query_q12(&l2_t2[h2_14], ch, &s2);
                uint32_t a1 = A1_Q8[s1], a2 = A2_Q8[s2], amb = amb_q8;
                uint32_t sw = a1 + a2 + amb;
                if (sw > 224) { a1 = (a1 * 224u) / sw; a2 = (a2 * 224u) / sw; amb = (amb * 224u) / sw; sw = a1 + a2 + amb; }
                uint32_t pm = ((256u - sw) * po1 + a1 * pr1 + a2 * pr2 + amb * pmb_q12) >> 8;
                if (pm < 1) pm = 1;
                n512_b += 12.0 - log2((double)pm) + 0.005;
            }
            /* 64K L1d Q4 */
            {
                uint32_t w = 0;
                uint32_t pr = q4_query_q12(&q4_t1[h1_14], ch, &w);
                uint32_t pm = ((256u - w) * po1 + w * pr) >> 8;
                if (pm < 1) pm = 1;
                q4_b += 12.0 - log2((double)pm) + 0.005;
            }

            r1_12[rp]=h1_12; r2_12[rp]=h2_12; r1_14[rp]=h1_14; r2_14[rp]=h2_14;
            rch[rp]=ch; rv[rp]=1;
            mb_v[rp]=hmb?1:0; mb_r[rp]=(hmb && ch==buf[pos-cr0])?1:0;
            rp = (rp + 1) & 15; pwm = 0;
        }
        free(l1_t1); free(l1_t2); free(l2_t1); free(l2_t2); free(q4_t1);
        tot_n128 += best_b + ((n128_b < sl_b) ? (n128_b - sl_b + 1.0) : 1.0);
        tot_n512 += best_b + ((n512_b < sl_b) ? (n512_b - sl_b + 1.0) : 1.0);
        tot_q4   += best_b + ((q4_b   < sl_b) ? (q4_b   - sl_b + 1.0) : 1.0);
    }

    j->b_stat       = tot_st / (double)n;
    j->b_neon8_128k = tot_n128 / (double)n;
    j->b_neon8_512k = tot_n512 / (double)n;
    j->b_q4_64k     = tot_q4 / (double)n;
    free(toks); free(btoks); free(pm); free(buf); free(raw);
    return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    init_luts_4b();

    Job4B jobs[8]; pthread_t th[8];
    int k = 0;
    for (int s = 0; s < 2; s++) {
        for (int ti = 0; ti < 4; ti++) {
            jobs[k].s = s; jobs[k].d = TARGET_DOMAINS[ti];
            pthread_create(&th[k], NULL, worker_4b, &jobs[k]);
            k++;
        }
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);

    printf("=== FRONTIER MATH 4B: PURE-INTEGER NEON8 LAG-16 MIXER (RATIO + REAL STEADY-STATE M4 SPEED) ===\n\n");
    printf("%-18s | %7s %7s | %7s %7s | %7s %7s | %7s\n",
           "Split/Domain", "Brot11", "XZ-6", "v1-Stat", "v1-Full", "NEON128K", "NEON512K", "Q4-64K");
    printf("-----------------------------------------------------------------------------------------------\n");
    for (int i = 0; i < 8; i++) {
        Job4B *j = &jobs[i];
        const char *sp = (j->s == 0) ? "train" : "hold";
        char lbl[32]; snprintf(lbl, sizeof(lbl), "%s/%s", sp, PACA_DOMAINS[j->d]);
        printf("%-18s | %7.4f %7.4f | %7.4f %7.4f | %7.4f %7.4f | %7.4f\n",
               lbl, ARENA_BROTLI11[j->s][j->d], ARENA_XZ6[j->s][j->d],
               j->b_stat, V1_FULL[j->s][j->d], j->b_neon8_128k, j->b_neon8_512k, j->b_q4_64k);
    }

    /* TRUE Steady-State Apple M4 Single-Core Benchmarks (tables pre-allocated once!) */
    printf("\n=== TRUE STEADY-STATE APPLE M4 SINGLE-CORE SPEED BENCHMARKS (ZERO calloc IN LOOP!) ===\n");
    size_t n = 0; uint8_t *raw = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/prose.txt", &n);
    const size_t LIT_N = 262144;
    const int ITERS = 600;
    volatile uint64_t sink = 0;

    NeonSlot8 *t1_12 = (NeonSlot8 *)aligned_alloc(64, 4096 * sizeof(NeonSlot8));
    NeonSlot8 *t2_12 = (NeonSlot8 *)aligned_alloc(64, 4096 * sizeof(NeonSlot8));
    NeonSlot8 *t1_14 = (NeonSlot8 *)aligned_alloc(64, 16384 * sizeof(NeonSlot8));
    NeonSlot8 *t2_14 = (NeonSlot8 *)aligned_alloc(64, 16384 * sizeof(NeonSlot8));
    Q4Slot *q4_t1    = (Q4Slot *)aligned_alloc(64, Q4_HS * sizeof(Q4Slot));
    G1Slot *g1_o2    = (G1Slot *)aligned_alloc(64, Q4_HS * sizeof(G1Slot));
    G1Slot *g1_o3    = (G1Slot *)aligned_alloc(64, Q4_HS * sizeof(G1Slot));
    memset(t1_12, 0, 4096*sizeof(NeonSlot8)); memset(t2_12, 0, 4096*sizeof(NeonSlot8));
    memset(t1_14, 0, 16384*sizeof(NeonSlot8)); memset(t2_14, 0, 16384*sizeof(NeonSlot8));
    memset(q4_t1, 0, Q4_HS*sizeof(Q4Slot)); memset(g1_o2, 0, Q4_HS*sizeof(G1Slot)); memset(g1_o3, 0, Q4_HS*sizeof(G1Slot));

    /* 1. NEON8 64KB L1d (O2 only) */
    double ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) sink ^= bench_neon8_steady(raw, LIT_N, t1_12, t2_12, 12, 0);
    double dt = paca_now_sec() - ts;
    printf("  4A-NEON8-64K  (L1d O2 only, zero float/div):   %6.1f MB/s literals (~%5.0f MB/s @ 10%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 10.0);

    /* 2. NEON8 128KB L1d (O2+O3) */
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) sink ^= bench_neon8_steady(raw, LIT_N, t1_12, t2_12, 12, 1);
    dt = paca_now_sec() - ts;
    printf("  4A-NEON8-128K (L1d O2+O3, zero float/div):     %6.1f MB/s literals (~%5.0f MB/s @ 10%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 10.0);

    /* 3. NEON8 512KB L2 (O2+O3) */
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) sink ^= bench_neon8_steady(raw, LIT_N, t1_14, t2_14, 14, 1);
    dt = paca_now_sec() - ts;
    printf("  4A-NEON8-512K (L2  O2+O3, zero float/div):     %6.1f MB/s literals (~%5.0f MB/s @ 10%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 10.0);

    /* 4. Q4 64KB L1d (O2 direct-mapped 4-byte slot) */
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) sink ^= bench_q4_steady(raw, LIT_N, q4_t1);
    dt = paca_now_sec() - ts;
    printf("  4B-Q4-64K     (L1d 4B slot, zero float/div):   %6.1f MB/s literals (~%5.0f MB/s @ 10%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 10.0);

    /* 5. Gate1 8-lane (32KB O2 only & 64KB O2+O3) */
    uint8_t *fl = (uint8_t *)calloc(LIT_N, 1), *ms = (uint8_t *)malloc(LIT_N), *dec = (uint8_t *)malloc(LIT_N);
    memcpy(ms, raw, LIT_N);
    for (size_t i = 0; i < LIT_N; i++) fl[i] = (uint8_t)(i & 1);
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { bench_gate1_8lane_steady(fl, ms, LIT_N / 8, g1_o2, g1_o3, dec, 0); sink ^= dec[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  4C-Gate1-32K  (L1d 8-lane O2 gate, no CDF):    %6.1f MB/s literals\n", ((double)LIT_N * ITERS / 1e6) / dt);

    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { bench_gate1_8lane_steady(fl, ms, LIT_N / 8, g1_o2, g1_o3, dec, 1); sink ^= dec[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  4C-Gate1-64K  (L1d 8-lane O2+O3 gate, no CDF): %6.1f MB/s literals\n", ((double)LIT_N * ITERS / 1e6) / dt);

    /* 6. FIXED x86-64 E8/E9 NEON BCJ + In-Place L2-Resident ARM64 Full BCJ */
    printf("\n=== FIXED EXECUTABLE BCJ FILTERS (BIT-EXACT + APPLE M4 L2-RESIDENT 256KB SPEED) ===\n");
    const size_t B256 = 262144;
    size_t bn = 0; uint8_t *braw = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/binary.macho", &bn);
    uint8_t *btmp = (uint8_t *)malloc(bn + 16), *bver = (uint8_t *)malloc(bn + 16);

    /* ARM64 Full BCJ bit-exact + 256KB in-place speed */
    v3_arm64_bcj_fwd_off(braw, btmp, bn, 0);
    memcpy(bver, btmp, bn);
    arm64_bcj_inv_neon_inplace(bver, bn, 0);
    int arm_ok = (memcmp(braw, bver, bn) == 0);
    const int B_ITERS = 4000;
    ts = paca_now_sec();
    for (int it = 0; it < B_ITERS; it++) { arm64_bcj_inv_neon_inplace(btmp, B256, 0); sink ^= btmp[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  ARM64 Full BCJ In-Place NEON (256KB L2):       %7.1f MB/s [bit-exact=%s]\n",
           ((double)B256 * B_ITERS / 1e6) / dt, arm_ok ? "OK" : "FAIL");

    /* x86-64 E8/E9 Exact Bijective BCJ (256KB synth + 2.3MB adversarial Mach-O verification!) */
    uint8_t *xraw = (uint8_t *)malloc(B256 + 16), *xfwd = (uint8_t *)malloc(B256 + 16), *xinv = (uint8_t *)malloc(B256 + 16);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < B256; ) {
        rng = rng * 1664525u + 1013904223u;
        if ((rng & 31u) == 0 && i + 5 <= B256) {
            xraw[i] = (rng & 32u) ? 0xE8 : 0xE9;
            uint32_t target = ((rng >> 8) & 63u) * 1024u + 0x1000u;
            uint32_t rel = target - ((uint32_t)i + 5u);
            memcpy(xraw + i + 1, &rel, 4);
            i += 5;
        } else { xraw[i++] = (uint8_t)(rng >> 24); }
    }
    x86_bcj_exact_fwd(xraw, xfwd, B256, 0);
    memcpy(xinv, xfwd, B256);
    x86_bcj_exact_inv_neon(xinv, B256, 0);
    int x86_ok = (memcmp(xraw, xinv, B256) == 0);

    /* Adversarial check on full 2.34 MB holdout/binary.macho! */
    x86_bcj_exact_fwd(braw, btmp, bn, 0);
    memcpy(bver, btmp, bn);
    x86_bcj_exact_inv_neon(bver, bn, 0);
    int x86_adv = (memcmp(braw, bver, bn) == 0);

    double h_xr = paca_byte_h0(xraw, B256), h_xf = paca_byte_h0(xfwd, B256);
    ts = paca_now_sec();
    for (int it = 0; it < B_ITERS; it++) { x86_bcj_exact_inv_neon(xfwd, B256, 0); sink ^= xfwd[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  x86-64 E8/E9 Exact NEON (256KB L2, 3%% calls):  %7.1f MB/s [bit-exact=%s, adv=%s | H0 %.3f -> %.3f]\n",
           ((double)B256 * B_ITERS / 1e6) / dt, x86_ok ? "OK" : "FAIL", x86_adv ? "OK" : "FAIL", h_xr, h_xf);

    /* Also on clean low-E8 data (e.g. non-x86 / sparse calls 0.5%) */
    memcpy(btmp, braw, B256);
    ts = paca_now_sec();
    for (int it = 0; it < B_ITERS; it++) { x86_bcj_exact_inv_neon(btmp, B256, 0); sink ^= btmp[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  x86-64 E8/E9 Exact NEON (256KB L2, sparse):    %7.1f MB/s\n", ((double)B256 * B_ITERS / 1e6) / dt);

    free(t1_12); free(t2_12); free(t1_14); free(t2_14); free(q4_t1); free(g1_o2); free(g1_o3);
    free(fl); free(ms); free(dec); free(raw); free(braw); free(btmp); free(bver); free(xraw); free(xfwd); free(xinv);
    printf("\nElapsed: %.2f s (sink=%llu)\n", paca_now_sec() - t0, (unsigned long long)sink);
    return 0;
}
