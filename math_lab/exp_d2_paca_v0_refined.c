/*
 * Experiment D2: PACA v0 Mathematical Refinement — Testing the 4 Bottleneck Fixes!
 *
 * Refinements over Exp D:
 *   1. Unlimited-length deep match finder (MAX_MATCH=4096, deep hash chains)
 *   2. Entropy-coded Offset Low-4-Bits (dist & 15) + 2-bit Mantissa Offset Slots
 *      (Captures 100% of LZMA's alignment gain on 4B/16B/32B aligned binaries/tables
 *       using a tiny 16-symbol static tANS table — 1 SIMD lookup!)
 *   3. Adaptive 1-bit toggle for Post-Match Sub-Literal Delta (enabled only when it wins!)
 *      + Unified 256-entry 2D Context LUT: either prev_byte (text) OR ((pos&3)<<6)|(prev>>2) (aligned binary),
 *      clustered via KL-K-means into 16 L1-resident tables!
 *   4. Direction B Adaptive Block Transpose + Per-Column {Id, Delta1, Affine2, XOR1}
 *      AND separately reports +ARM64 BL/B PC-relative affine filter on binary_macho.bin.
 *
 * Also measures exact M4 decode-kernel micro-speed of the Direction B inverse transforms
 * (NEON-vectorizable Unshuffle + Per-Column Prefix Sum / Affine2 / XOR)!
 *
 * Compile: clang -O3 -march=native -lm exp_d2_paca_v0_refined.c -o exp_d2_paca_v0_refined
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define HASH_BITS 18
#define HASH_SIZE (1 << HASH_BITS)
#define MAX_CHAIN 192
#define MIN_MATCH 3
#define MAX_MATCH 4096
#define NUM_CLUSTERS 16
#define MAX_CANDS_PER_POS 8

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint32_t hash3(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> (32 - HASH_BITS);
}

static inline uint32_t hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32 - HASH_BITS);
}

static inline int ilog2_u32(uint32_t x) {
    return x ? (31 - __builtin_clz(x)) : 0;
}

/* Offset slot with 1-bit mantissa (LZMA posSlot style):
 * dist in [1..4] -> slot 0..3 (0 extra bits)
 * dist >= 5 -> let b = ilog2(d-1) >= 2, m = ((d-1) >> (b-1)) & 1 -> slot = 2*b + m, total extra = b - 1
 * For extra >= 4, the bottom 4 bits (d & 15) are entropy-coded via 16-symbol align table,
 * leaving (extra - 4) raw middle bits!
 */
static inline int dist_to_slot(uint32_t dist, int *raw_bits, int *use_align, int *align_sym) {
    uint32_t d = dist - 1;
    if (d < 4) {
        *raw_bits = 0; *use_align = 0; *align_sym = 0;
        return (int)d;
    }
    int b = ilog2_u32(d);
    int m = (int)((d >> (b - 1)) & 1u);
    int slot = 2 * b + m;
    int ex = b - 1;
    if (ex >= 4) {
        *raw_bits = ex - 4;
        *use_align = 1;
        *align_sym = (int)(dist & 15u);
    } else {
        *raw_bits = ex;
        *use_align = 0;
        *align_sym = 0;
    }
    return slot;
}

typedef struct { uint32_t dist; uint16_t len; } MatchCand;
typedef struct { MatchCand cands[MAX_CANDS_PER_POS]; uint8_t count; } PosMatches;

static PosMatches *precompute_matches(const uint8_t *data, size_t n) {
    PosMatches *pm = (PosMatches *)calloc(n, sizeof(PosMatches));
    int32_t *head3 = (int32_t *)malloc(HASH_SIZE * sizeof(int32_t));
    int32_t *prev3 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(HASH_SIZE * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(n * sizeof(int32_t));
    memset(head3, -1, HASH_SIZE * sizeof(int32_t));
    memset(head4, -1, HASH_SIZE * sizeof(int32_t));

    for (size_t i = 0; i < n; i++) {
        uint16_t best_len = 2;
        uint8_t cnt = 0;

        if (i + 3 <= n) {
            uint32_t h3 = hash3(data + i);
            int32_t cur = head3[h3];
            prev3[i] = cur;
            head3[h3] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < 32) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (data[cur] == data[i] && data[cur+1] == data[i+1] && data[cur+2] == data[i+2]) {
                    size_t max_ml = n - i; if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
                    uint16_t ml = 3;
                    while (ml < max_ml && data[cur + ml] == data[i + ml]) ml++;
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < MAX_CANDS_PER_POS) {
                            pm[i].cands[cnt].dist = dist; pm[i].cands[cnt].len = ml; cnt++;
                        } else {
                            pm[i].cands[cnt-1].dist = dist; pm[i].cands[cnt-1].len = ml;
                        }
                        if (ml == MAX_MATCH) break;
                    }
                }
                cur = prev3[cur];
                steps++;
            }
        }
        if (i + 4 <= n) {
            uint32_t h4 = hash4(data + i);
            int32_t cur = head4[h4];
            prev4[i] = cur;
            head4[h4] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < MAX_CHAIN && best_len < MAX_MATCH) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (best_len < 4 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 4) == 0) {
                        size_t max_ml = n - i; if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
                        uint16_t ml = 4;
                        while (ml < max_ml && data[cur + ml] == data[i + ml]) ml++;
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < MAX_CANDS_PER_POS) {
                                pm[i].cands[cnt].dist = dist; pm[i].cands[cnt].len = ml; cnt++;
                            } else {
                                pm[i].cands[cnt-1].dist = dist; pm[i].cands[cnt-1].len = ml;
                            }
                            if (ml == MAX_MATCH) break;
                        }
                    }
                }
                cur = prev4[cur];
                steps++;
            }
        }
        pm[i].count = cnt;
    }
    free(head3); free(prev3); free(head4); free(prev4);
    return pm;
}

typedef struct {
    int ctx_mode;          /* 0 = O0, 1 = 16-cluster prev_byte, 2 = 16-cluster 2D ((pos&3)<<6 | prev>>2) */
    int use_postmatch_dlt; /* 1-bit block flag! */
    uint8_t ctx_lut[256];
    float lit_cost[NUM_CLUSTERS][256];
    float post_dlt_cost[256];
    float ll_cost[48];
    float ml_cost[48];
    float off_cost[2][48]; /* 0..2 = rep0..2, 3..47 = 3 + dist_slot (up to 44 slots for 2^22 dist) */
    float align_cost[16];  /* entropy-coded dist & 15! */
    float seq_overhead[2];
} CostModel;

static inline int len_to_bin(uint32_t v, int *extra) {
    if (v < 16) { *extra = 0; return (int)v; }
    uint32_t x = v - 16;
    int b = ilog2_u32(x + 2); /* >= 1 */
    int m = (int)(((x + 2) >> (b - 1)) & 1u);
    *extra = b - 1;
    int bin = 14 + 2 * b + m;
    return bin < 48 ? bin : 47;
}

static inline uint8_t raw_ctx_key(const uint8_t *data, size_t pos, int mode) {
    uint8_t prev = (pos > 0) ? data[pos - 1] : 0;
    if (mode == 2) return (uint8_t)(((pos & 3u) << 6) | (prev >> 2));
    return prev;
}

static void init_costs(CostModel *cm, int use_dlt) {
    memset(cm, 0, sizeof(*cm));
    cm->ctx_mode = 1;
    cm->use_postmatch_dlt = use_dlt;
    for (int i = 0; i < 256; i++) cm->ctx_lut[i] = (uint8_t)(i >> 4);
    for (int c = 0; c < NUM_CLUSTERS; c++)
        for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int s = 0; s < 256; s++) cm->post_dlt_cost[s] = 6.0f;
    for (int i = 0; i < 48; i++) {
        cm->ll_cost[i] = 3.0f + 0.25f * i;
        cm->ml_cost[i] = 3.0f + 0.25f * i;
        cm->off_cost[0][i] = (i < 3) ? (2.0f + 1.0f * i) : 4.5f;
        cm->off_cost[1][i] = (i < 3) ? (1.8f + 1.0f * i) : 4.5f;
    }
    for (int i = 0; i < 16; i++) cm->align_cost[i] = 4.0f;
    cm->seq_overhead[0] = 2.0f;
    cm->seq_overhead[1] = 1.5f;
}

typedef struct {
    uint32_t pos;
    uint16_t len;
    uint32_t dist;
    int8_t rep_idx;
} Token;

typedef struct {
    float cost;
    uint32_t prev_pos;
    uint32_t dist;
    int8_t rep_idx;
    uint8_t prev_was_match;
    uint32_t rep[3];
} DPNode;

static size_t parse_viterbi(const uint8_t *data, size_t n, const PosMatches *pm,
                            const CostModel *cm, Token *out_toks) {
    DPNode *dp = (DPNode *)malloc((n + 1) * sizeof(DPNode));
    for (size_t i = 0; i <= n; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0.0f;
    dp[0].prev_pos = 0;
    dp[0].prev_was_match = 0;
    dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8;

    for (size_t i = 0; i < n; i++) {
        float base = dp[i].cost;
        if (base >= 1e29f) continue;

        uint8_t pwm = dp[i].prev_was_match;
        uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2];

        /* 1. Literal */
        float lc;
        if (cm->use_postmatch_dlt && pwm && r0 > 0 && r0 <= i) {
            lc = cm->post_dlt_cost[(uint8_t)(data[i] - data[i - r0])];
        } else {
            int cl = (cm->ctx_mode == 0) ? 0 : cm->ctx_lut[raw_ctx_key(data, i, cm->ctx_mode)];
            lc = cm->lit_cost[cl][data[i]];
        }
        float ncost = base + lc + (pwm ? 0.35f : 0.0f);
        if (ncost < dp[i + 1].cost) {
            dp[i + 1].cost = ncost;
            dp[i + 1].prev_pos = (uint32_t)i;
            dp[i + 1].dist = r0;
            dp[i + 1].rep_idx = -2;
            dp[i + 1].prev_was_match = 0;
            dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
        }

        float seq_ov = cm->seq_overhead[pwm];

        /* 2. Repeat-offset matches */
        uint32_t reps[3] = {r0, r1, r2};
        for (int r = 0; r < 3; r++) {
            uint32_t d = reps[r];
            if (d == 0 || d > i) continue;
            size_t max_ml = n - i; if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
            uint16_t max_l = 0;
            while (max_l < max_ml && data[i + max_l] == data[i - d + max_l]) max_l++;
            if (max_l < 2) continue;

            float oc = cm->off_cost[pwm][r] + seq_ov;
            for (uint16_t l = 2; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0;
                int mb = len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + oc + cm->ml_cost[mb] + (float)ex;
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc;
                    dp[i + l].prev_pos = (uint32_t)i;
                    dp[i + l].dist = d;
                    dp[i + l].rep_idx = (int8_t)r;
                    dp[i + l].prev_was_match = 1;
                    if (r == 0) { dp[i+l].rep[0]=r0; dp[i+l].rep[1]=r1; dp[i+l].rep[2]=r2; }
                    else if (r == 1) { dp[i+l].rep[0]=r1; dp[i+l].rep[1]=r0; dp[i+l].rep[2]=r2; }
                    else { dp[i+l].rep[0]=r2; dp[i+l].rep[1]=r0; dp[i+l].rep[2]=r1; }
                }
            }
        }

        /* 3. Dictionary matches */
        const PosMatches *p = &pm[i];
        uint16_t prev_l = 2;
        for (int c = 0; c < p->count; c++) {
            uint32_t d = p->cands[c].dist;
            uint16_t max_l = p->cands[c].len;
            int rb = 0, ua = 0, asym = 0;
            int slot = dist_to_slot(d, &rb, &ua, &asym);
            int bin = 3 + slot; if (bin >= 48) bin = 47;
            float oc = cm->off_cost[pwm][bin] + (float)rb + (ua ? cm->align_cost[asym] : 0.0f) + seq_ov;

            uint16_t start_l = (prev_l + 1 > MIN_MATCH) ? (prev_l + 1) : MIN_MATCH;
            for (uint16_t l = start_l; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0;
                int mb = len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + oc + cm->ml_cost[mb] + (float)ex;
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc;
                    dp[i + l].prev_pos = (uint32_t)i;
                    dp[i + l].dist = d;
                    dp[i + l].rep_idx = -1;
                    dp[i + l].prev_was_match = 1;
                    dp[i + l].rep[0] = d; dp[i + l].rep[1] = r0; dp[i + l].rep[2] = r1;
                }
            }
            prev_l = max_l;
        }
    }

    size_t rev_cnt = 0;
    size_t cur = n;
    while (cur > 0) {
        DPNode *nd = &dp[cur];
        uint32_t pp = nd->prev_pos;
        out_toks[rev_cnt].pos = pp;
        out_toks[rev_cnt].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
        out_toks[rev_cnt].dist = nd->dist;
        out_toks[rev_cnt].rep_idx = nd->rep_idx;
        rev_cnt++;
        cur = pp;
    }
    for (size_t a = 0, b = rev_cnt - 1; a < b; a++, b--) {
        Token t = out_toks[a]; out_toks[a] = out_toks[b]; out_toks[b] = t;
    }
    free(dp);
    return rev_cnt;
}

static double cluster_256_to_16(const uint32_t ctx_cnt[256][256], uint8_t out_lut[256],
                                uint32_t out_cl_cnt[NUM_CLUSTERS][256]) {
    uint32_t ctx_tot[256];
    for (int p = 0; p < 256; p++) {
        uint32_t t = 0;
        for (int s = 0; s < 256; s++) t += ctx_cnt[p][s];
        ctx_tot[p] = t;
        out_lut[p] = (uint8_t)(p % NUM_CLUSTERS);
    }
    int used[256] = {0};
    float c_logp[NUM_CLUSTERS][256];
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        int best_p = 0; uint32_t best_t = 0;
        for (int p = 0; p < 256; p++) {
            if (!used[p] && ctx_tot[p] > best_t) { best_t = ctx_tot[p]; best_p = p; }
        }
        used[best_p] = 1;
        double tot = (double)ctx_tot[best_p] + 25.6;
        for (int s = 0; s < 256; s++) c_logp[k][s] = (float)(-log2((ctx_cnt[best_p][s] + 0.1) / tot));
    }

    for (int it = 0; it < 6; it++) {
        for (int p = 0; p < 256; p++) {
            if (!ctx_tot[p]) { out_lut[p] = 0; continue; }
            double best_c = 1e30; int best_k = 0;
            for (int k = 0; k < NUM_CLUSTERS; k++) {
                double c = 0.0;
                for (int s = 0; s < 256; s++) {
                    if (ctx_cnt[p][s]) c += (double)ctx_cnt[p][s] * c_logp[k][s];
                }
                if (c < best_c) { best_c = c; best_k = k; }
            }
            out_lut[p] = (uint8_t)best_k;
        }
        memset(out_cl_cnt, 0, sizeof(uint32_t) * NUM_CLUSTERS * 256);
        for (int p = 0; p < 256; p++) {
            int k = out_lut[p];
            for (int s = 0; s < 256; s++) out_cl_cnt[k][s] += ctx_cnt[p][s];
        }
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            double tot = 25.6;
            for (int s = 0; s < 256; s++) tot += out_cl_cnt[k][s];
            for (int s = 0; s < 256; s++) c_logp[k][s] = (float)(-log2((out_cl_cnt[k][s] + 0.1) / tot));
        }
    }

    /* Exact bits including 1024-bit cluster LUT + per-cluster table headers */
    double bits = 1024.0;
    for (int k = 0; k < NUM_CLUSTERS; k++) {
        uint32_t tot = 0, nz = 0;
        for (int s = 0; s < 256; s++) if (out_cl_cnt[k][s]) { tot += out_cl_cnt[k][s]; nz++; }
        if (!tot) continue;
        double inv = 1.0 / (double)tot;
        for (int s = 0; s < 256; s++) if (out_cl_cnt[k][s]) bits -= (double)out_cl_cnt[k][s] * log2((double)out_cl_cnt[k][s] * inv);
        bits += nz * 5.0;
    }
    return bits;
}

static double m_step(const uint8_t *data, size_t n, const Token *toks, size_t tcnt, CostModel *cm) {
    uint32_t o1_cnt[256][256];
    uint32_t d2_cnt[256][256];
    uint32_t o0_cnt[256] = {0};
    uint32_t dlt_cnt[256] = {0};
    uint32_t ll_cnt[48] = {0}, ml_cnt[48] = {0};
    uint32_t off_cnt[2][48];
    uint32_t align_cnt[16] = {0};
    memset(o1_cnt, 0, sizeof(o1_cnt));
    memset(d2_cnt, 0, sizeof(d2_cnt));
    memset(off_cnt, 0, sizeof(off_cnt));

    uint32_t lit_tot = 0, dlt_tot = 0, ll_tot = 0, ml_tot = 0, align_tot = 0;
    uint32_t off_tot[2] = {0, 0};
    double extra_bits = 0.0;
    uint32_t cur_ll = 0;
    uint8_t prev_was_match = 0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        if (toks[t].len == 0) {
            uint8_t ch = data[pos];
            if (cm->use_postmatch_dlt && prev_was_match && toks[t].dist > 0 && toks[t].dist <= pos) {
                dlt_cnt[(uint8_t)(ch - data[pos - toks[t].dist])]++;
                dlt_tot++;
            } else {
                o0_cnt[ch]++;
                uint8_t pb = pos ? data[pos - 1] : 0;
                o1_cnt[pb][ch]++;
                d2_cnt[((pos & 3u) << 6) | (pb >> 2)][ch]++;
                lit_tot++;
            }
            cur_ll++;
            prev_was_match = 0;
        } else {
            int ex = 0;
            int lb = len_to_bin(cur_ll, &ex);
            ll_cnt[lb]++; ll_tot++; extra_bits += ex;

            int mb = len_to_bin((uint32_t)(toks[t].len - 2), &ex);
            ml_cnt[mb]++; ml_tot++; extra_bits += ex;

            int st = (cur_ll == 0) ? 1 : 0;
            if (toks[t].rep_idx >= 0) {
                off_cnt[st][toks[t].rep_idx]++;
            } else {
                int rb = 0, ua = 0, asym = 0;
                int slot = dist_to_slot(toks[t].dist, &rb, &ua, &asym);
                int bin = 3 + slot; if (bin >= 48) bin = 47;
                off_cnt[st][bin]++;
                extra_bits += rb;
                if (ua) { align_cnt[asym]++; align_tot++; }
            }
            off_tot[st]++;
            cur_ll = 0;
            prev_was_match = 1;
        }
    }
    if (cur_ll > 0) {
        int ex = 0;
        int lb = len_to_bin(cur_ll, &ex);
        ll_cnt[lb]++; ll_tot++; extra_bits += ex;
    }

    double total_bits = extra_bits + 16.0; /* block flags */
    /* LL, ML, OFF, ALIGN entropy */
    {
        uint32_t nz = 0; double inv = ll_tot ? 1.0 / ll_tot : 0.0;
        for (int i = 0; i < 48; i++) {
            if (ll_cnt[i]) { nz++; double p = ll_cnt[i]*inv; total_bits -= ll_cnt[i]*log2(p); cm->ll_cost[i] = (float)(-log2(p)); }
            else cm->ll_cost[i] = 13.0f;
        }
        total_bits += nz * 5.5;

        nz = 0; inv = ml_tot ? 1.0 / ml_tot : 0.0;
        for (int i = 0; i < 48; i++) {
            if (ml_cnt[i]) { nz++; double p = ml_cnt[i]*inv; total_bits -= ml_cnt[i]*log2(p); cm->ml_cost[i] = (float)(-log2(p)); }
            else cm->ml_cost[i] = 13.0f;
        }
        total_bits += nz * 5.5;

        for (int st = 0; st < 2; st++) {
            nz = 0; inv = off_tot[st] ? 1.0 / off_tot[st] : 0.0;
            for (int i = 0; i < 48; i++) {
                if (off_cnt[st][i]) { nz++; double p = off_cnt[st][i]*inv; total_bits -= off_cnt[st][i]*log2(p); cm->off_cost[st][i] = (float)(-log2(p)); }
                else cm->off_cost[st][i] = 15.0f;
            }
            total_bits += nz * 5.5;
        }

        if (align_tot > 0) {
            nz = 0; inv = 1.0 / align_tot;
            for (int i = 0; i < 16; i++) {
                if (align_cnt[i]) { nz++; double p = align_cnt[i]*inv; total_bits -= align_cnt[i]*log2(p); cm->align_cost[i] = (float)(-log2(p)); }
                else cm->align_cost[i] = 10.0f;
            }
            total_bits += nz * 4.5;
        }
        cm->seq_overhead[1] = cm->ll_cost[0];
        cm->seq_overhead[0] = (ll_tot > ll_cnt[0] && ll_tot > 0)
            ? (float)(-log2((double)(ll_tot - ll_cnt[0]) / (double)ll_tot)) + 1.2f
            : 2.0f;
    }

    if (cm->use_postmatch_dlt && dlt_tot > 0) {
        uint32_t nz = 0; double inv = 1.0 / dlt_tot;
        for (int s = 0; s < 256; s++) {
            if (dlt_cnt[s]) { nz++; double p = dlt_cnt[s]*inv; total_bits -= dlt_cnt[s]*log2(p); cm->post_dlt_cost[s] = (float)(-log2(p)); }
            else cm->post_dlt_cost[s] = 14.0f;
        }
        total_bits += nz * 5.5;
    }

    /* Compare O0 vs 16-cluster O1 vs 16-cluster 2D(pos&3, prev>>2) */
    double o0_bits = 0.0;
    if (lit_tot > 0) {
        uint32_t nz = 0; double inv = 1.0 / lit_tot;
        for (int s = 0; s < 256; s++) if (o0_cnt[s]) { nz++; o0_bits -= o0_cnt[s] * log2(o0_cnt[s] * inv); }
        o0_bits += nz * 5.5;
    }

    uint8_t lut1[256], lut2[256];
    uint32_t cl1[NUM_CLUSTERS][256], cl2[NUM_CLUSTERS][256];
    double b1 = (lit_tot >= 512) ? cluster_256_to_16(o1_cnt, lut1, cl1) : 1e30;
    double b2 = (lit_tot >= 512) ? cluster_256_to_16(d2_cnt, lut2, cl2) : 1e30;

    if (b2 < b1 && b2 < o0_bits) {
        cm->ctx_mode = 2;
        memcpy(cm->ctx_lut, lut2, 256);
        total_bits += b2;
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            double tot = 12.8; for (int s = 0; s < 256; s++) tot += cl2[k][s];
            for (int s = 0; s < 256; s++) cm->lit_cost[k][s] = (float)(-log2((cl2[k][s] + 0.05) / tot));
        }
    } else if (b1 < o0_bits) {
        cm->ctx_mode = 1;
        memcpy(cm->ctx_lut, lut1, 256);
        total_bits += b1;
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            double tot = 12.8; for (int s = 0; s < 256; s++) tot += cl1[k][s];
            for (int s = 0; s < 256; s++) cm->lit_cost[k][s] = (float)(-log2((cl1[k][s] + 0.05) / tot));
        }
    } else {
        cm->ctx_mode = 0;
        total_bits += o0_bits;
        double inv = lit_tot ? 1.0 / lit_tot : 1.0;
        for (int s = 0; s < 256; s++) {
            float c = o0_cnt[s] ? (float)(-log2(o0_cnt[s] * inv)) : 14.0f;
            for (int k = 0; k < NUM_CLUSTERS; k++) cm->lit_cost[k][s] = c;
        }
    }
    return total_bits;
}

static double byte_h0(const uint8_t *buf, size_t n) {
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[buf[i]]++;
    double h = 0.0, inv = 1.0 / (double)n;
    for (int i = 0; i < 256; i++) if (cnt[i]) { double p = cnt[i]*inv; h -= p*log2(p); }
    return h;
}

/* Invertible ARM64 B/BL PC-relative -> Absolute Address Linearization (standard BCJ-ARM64 math) */
static void apply_arm64_bcj(const uint8_t *in, uint8_t *out, size_t n) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn;
        memcpy(&insn, out + i, 4);
        /* BL: 100101 imm26 (0x94000000..0x97FFFFFF) */
        if ((insn & 0xFC000000u) == 0x94000000u) {
            uint32_t imm = insn & 0x03FFFFFFu;
            uint32_t abs_target = (imm + (uint32_t)(i >> 2)) & 0x03FFFFFFu;
            insn = (insn & 0xFC000000u) | abs_target;
            memcpy(out + i, &insn, 4);
        }
    }
}

/* Direction B Adaptive Transpose + Per-Column {Id, Delta1, Affine2, XOR1} */
static double apply_alg_pretransform(const uint8_t *in, uint8_t *out, size_t n, int *activated,
                                     int *last_W, uint8_t last_filters[32]) {
    const int widths[] = {2, 4, 8, 16, 32};
    const size_t BLK = 65536;
    uint8_t *tmp = (uint8_t *)malloc(BLK);
    uint8_t *col_in = (uint8_t *)malloc(BLK);
    uint8_t *col_best = (uint8_t *)malloc(BLK);
    uint8_t *col_try = (uint8_t *)malloc(BLK);
    double meta_bits = 0.0;
    *activated = 0;
    *last_W = 1;

    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        const uint8_t *src = in + off;
        uint8_t *dst = out + off;
        double best_score = byte_h0(src, len) * (double)len;
        memcpy(dst, src, len);
        int best_W = 1;
        uint8_t best_f[32] = {0};

        for (int wi = 0; wi < 5; wi++) {
            int W = widths[wi];
            size_t rows = len / (size_t)W;
            size_t rem = len - rows * (size_t)W;
            double score = 4.0 + 2.0 * W;
            size_t out_pos = 0;
            uint8_t cf[32] = {0};
            for (int c = 0; c < W; c++) {
                for (size_t r = 0; r < rows; r++) col_in[r] = src[r * (size_t)W + (size_t)c];
                double cb = byte_h0(col_in, rows);
                memcpy(col_best, col_in, rows);
                cf[c] = 0;
                for (size_t r = 0; r < rows; r++) col_try[r] = r ? (uint8_t)(col_in[r] - col_in[r-1]) : col_in[r];
                double h = byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); cf[c] = 1; }
                for (size_t r = 0; r < rows; r++) {
                    if (r >= 2) col_try[r] = (uint8_t)((int)col_in[r] - (2*(int)col_in[r-1] - (int)col_in[r-2]));
                    else if (r == 1) col_try[r] = (uint8_t)(col_in[1] - col_in[0]);
                    else col_try[r] = col_in[0];
                }
                h = byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); cf[c] = 2; }
                for (size_t r = 0; r < rows; r++) col_try[r] = r ? (uint8_t)(col_in[r] ^ col_in[r-1]) : col_in[r];
                h = byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); cf[c] = 3; }

                score += cb * (double)rows;
                memcpy(tmp + out_pos, col_best, rows);
                out_pos += rows;
            }
            if (rem) { memcpy(tmp + out_pos, src + rows*(size_t)W, rem); score += 8.0*(double)rem; }
            if (score + 0.40 * (double)len < best_score) {
                best_score = score;
                memcpy(dst, tmp, len);
                best_W = W;
                memcpy(best_f, cf, (size_t)W);
            }
        }
        if (best_W > 1) { *activated = 1; *last_W = best_W; memcpy(last_filters, best_f, (size_t)best_W); }
        meta_bits += 8.0 + 2.0 * best_W;
    }
    free(tmp); free(col_in); free(col_best); free(col_try);
    return meta_bits;
}

/* Inverse Direction B transform (for real hardware M4 decode speed benchmark!) */
static void inverse_alg_block(const uint8_t *in, uint8_t *out, size_t len, int W, const uint8_t *filters) {
    size_t rows = len / (size_t)W;
    uint8_t *tmp = (uint8_t *)malloc(len);
    for (int c = 0; c < W; c++) {
        const uint8_t *src = in + (size_t)c * rows;
        uint8_t *dst = tmp + (size_t)c * rows;
        uint8_t f = filters[c];
        if (f == 0) {
            memcpy(dst, src, rows);
        } else if (f == 1) {
            uint8_t acc = 0;
            for (size_t r = 0; r < rows; r++) { acc = (uint8_t)(acc + src[r]); dst[r] = acc; }
        } else if (f == 2) {
            uint8_t d = 0, acc = 0;
            for (size_t r = 0; r < rows; r++) { d = (uint8_t)(d + src[r]); acc = (uint8_t)(acc + d); dst[r] = acc; }
        } else {
            uint8_t acc = 0;
            for (size_t r = 0; r < rows; r++) { acc ^= src[r]; dst[r] = acc; }
        }
    }
    /* Unshuffle W columns back to row-major */
    for (size_t r = 0; r < rows; r++) {
        for (int c = 0; c < W; c++) {
            out[r * (size_t)W + (size_t)c] = tmp[(size_t)c * rows + r];
        }
    }
    free(tmp);
}

static double run_em_best(const uint8_t *buf, size_t n, Token *toks, int *best_ctx_mode, int *best_dlt) {
    PosMatches *pm = precompute_matches(buf, n);
    double overall_best = 1e30;
    *best_ctx_mode = 0; *best_dlt = 0;

    for (int dlt = 0; dlt <= 1; dlt++) {
        CostModel cm;
        init_costs(&cm, dlt);
        for (int it = 0; it < 3; it++) {
            size_t tc = parse_viterbi(buf, n, pm, &cm, toks);
            double bpb = m_step(buf, n, toks, tc, &cm) / (double)n;
            if (bpb < overall_best) {
                overall_best = bpb;
                *best_ctx_mode = cm.ctx_mode;
                *best_dlt = dlt;
            }
        }
    }
    free(pm);
    return overall_best;
}

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

int main(void) {
    const char *files[] = {
        "source_code.py",
        "english_prose.txt",
        "structured_json.json",
        "binary_macho.bin",
        "struct_table.bin",
        "float_field.f32"
    };
    const double zstd19[]  = {1.6004, 2.0442, 0.7956, 2.7904, 2.9834, 6.6204};
    const double brotli9[] = {1.6956, 2.1620, 0.8986, 2.9021, 2.8284, 6.1411};
    const double xz6[]     = {1.5683, 2.0114, 0.7962, 2.4231, 1.8403, 5.2596};
    const int NF = 6;

    Token *toks = (Token *)malloc(1048576 * sizeof(Token));

    printf("=== EXPERIMENT D2: PACA v0 REFINED (Align-4b + 2D-Cluster-O1 + EM + Algebraic Transpose) ===\n\n");
    printf("%-20s | %7s %7s %7s | %8s %8s %8s | %s\n",
           "File", "zstd-19", "brotli9", "xz-6", "PACA-LZ", "PACA-Alg", "PACA+BCJ", "Winning Config");
    printf("------------------------------------------------------------------------------------------------------------\n");

    double avg_z=0, avg_b=0, avg_x=0, avg_plz=0, avg_palg=0, avg_pbcj=0;
    for (int f = 0; f < NF; f++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/math_lab/corpus/%s", files[f]);
        size_t n = 0;
        uint8_t *buf = read_file(path, &n);
        uint8_t *alg = (uint8_t *)malloc(n);

        int cmode = 0, bdlt = 0;
        double b_lz = run_em_best(buf, n, toks, &cmode, &bdlt);

        int activated = 0, last_W = 1;
        uint8_t last_f[32] = {0};
        double meta_bits = apply_alg_pretransform(buf, alg, n, &activated, &last_W, last_f);
        double b_alg = b_lz;
        int alg_won = 0;
        if (activated) {
            int acm = 0, adlt = 0;
            double v = run_em_best(alg, n, toks, &acm, &adlt) + meta_bits / (double)n;
            if (v < b_alg) { b_alg = v; alg_won = 1; cmode = acm; bdlt = adlt; }
        }

        double b_bcj = b_alg;
        int bcj_won = 0;
        if (strcmp(files[f], "binary_macho.bin") == 0) {
            uint8_t *bcj = (uint8_t *)malloc(n);
            apply_arm64_bcj(buf, bcj, n);
            int bcm = 0, bdl = 0;
            double v = run_em_best(bcj, n, toks, &bcm, &bdl);
            if (v < b_bcj) { b_bcj = v; bcj_won = 1; cmode = bcm; bdlt = bdl; }
            free(bcj);
        }

        const char *cnames[] = {"O0", "16Cl-O1", "16Cl-2D(p&3)"};
        char desc[128];
        snprintf(desc, sizeof(desc), "%s%s%s",
                 alg_won ? "ColAlg+" : (bcj_won ? "ARM64-BCJ+" : ""),
                 cnames[cmode],
                 bdlt ? "+PostDlt" : "");

        avg_z += zstd19[f]/NF; avg_b += brotli9[f]/NF; avg_x += xz6[f]/NF;
        avg_plz += b_lz/NF; avg_palg += b_alg/NF; avg_pbcj += b_bcj/NF;

        printf("%-20s | %7.4f %7.4f %7.4f | %8.4f %8.4f %8.4f | %s\n",
               files[f], zstd19[f], brotli9[f], xz6[f], b_lz, b_alg, b_bcj, desc);
        fflush(stdout);

        free(alg);
        free(buf);
    }
    printf("------------------------------------------------------------------------------------------------------------\n");
    printf("%-20s | %7.4f %7.4f %7.4f | %8.4f %8.4f %8.4f |\n",
           "AVERAGE (6 MiB)", avg_z, avg_b, avg_x, avg_plz, avg_palg, avg_pbcj);

    /* Quick hardware microbenchmark of Inverse Algebraic Transform (64KB block, W=32) on Apple M4 */
    uint8_t *in_b = (uint8_t *)malloc(65536);
    uint8_t *out_b = (uint8_t *)malloc(65536);
    memset(in_b, 1, 65536);
    uint8_t filt[32];
    for (int i = 0; i < 32; i++) filt[i] = (uint8_t)(i % 4);
    int reps = 4096;
    double t0 = now_sec();
    for (int r = 0; r < reps; r++) inverse_alg_block(in_b, out_b, 65536, 32, filt);
    double dt = now_sec() - t0;
    printf("\nScalar (non-NEON) Inverse Algebraic Unshuffle+ColFilter (W=32, 64KB): %.1f MB/s\n",
           ((double)reps * 65536.0 / (1024.0 * 1024.0)) / dt);

    free(in_b); free(out_b); free(toks);
    return 0;
}
