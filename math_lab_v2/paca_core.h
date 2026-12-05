#ifndef PACA_CORE_H
#define PACA_CORE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PACA_HASH_BITS 19
#define PACA_HASH_SIZE (1 << PACA_HASH_BITS)
#define PACA_MAX_CHAIN 192
#define PACA_MIN_MATCH 3
#define PACA_MAX_MATCH 4096
#define PACA_NUM_CLUSTERS 16
#define PACA_MAX_CANDS 8

static inline double paca_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint32_t paca_hash3(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> (32 - PACA_HASH_BITS);
}

static inline uint32_t paca_hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32 - PACA_HASH_BITS);
}

static inline int paca_ilog2(uint32_t x) {
    return x ? (31 - __builtin_clz(x)) : 0;
}

static inline uint8_t *paca_read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 16);
    if (!buf) { fprintf(stderr, "OOM reading %s\n", path); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static inline double paca_byte_h0(const uint8_t *buf, size_t n) {
    if (!n) return 0.0;
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[buf[i]]++;
    double h = 0.0, inv = 1.0 / (double)n;
    for (int i = 0; i < 256; i++) if (cnt[i]) { double p = cnt[i] * inv; h -= p * log2(p); }
    return h;
}

/* Realistic tANS quantized entropy (10-bit table L=1024) + table header bits.
 * Guarantees every active symbol gets weight >= 1 in L, capturing real tANS quantization loss!
 */
static inline double paca_tans_stream_bits(const uint32_t *cnt, int nsym, int table_log,
                                           double hdr_per_nz, float *out_costs) {
    uint32_t tot = 0, nz = 0;
    for (int s = 0; s < nsym; s++) {
        if (cnt[s]) { tot += cnt[s]; nz++; }
    }
    if (tot == 0) {
        if (out_costs) for (int s = 0; s < nsym; s++) out_costs[s] = 14.0f;
        return 0.0;
    }
    if (nz == 1) {
        if (out_costs) {
            for (int s = 0; s < nsym; s++) out_costs[s] = cnt[s] ? 0.01f : 14.0f;
        }
        return 12.0; /* single-symbol RLE header */
    }
    int L = 1 << table_log;
    int norm[512];
    int sum = 0;
    int max_s = 0;
    uint32_t max_c = 0;
    double scale = (double)L / (double)tot;
    for (int s = 0; s < nsym; s++) {
        if (!cnt[s]) { norm[s] = 0; continue; }
        if (cnt[s] > max_c) { max_c = cnt[s]; max_s = s; }
        int q = (int)llround((double)cnt[s] * scale);
        if (q < 1) q = 1;
        norm[s] = q;
        sum += q;
    }
    /* Fix rounding residual on largest symbols */
    while (sum > L) {
        int best = -1; double best_loss = 1e30;
        for (int s = 0; s < nsym; s++) {
            if (norm[s] > 1) {
                double loss = (double)cnt[s] * log2((double)norm[s] / (double)(norm[s] - 1));
                if (loss < best_loss) { best_loss = loss; best = s; }
            }
        }
        if (best < 0) break;
        norm[best]--; sum--;
    }
    while (sum < L) {
        int best = max_s; double best_gain = -1.0;
        for (int s = 0; s < nsym; s++) {
            if (norm[s] > 0) {
                double gain = (double)cnt[s] * log2((double)(norm[s] + 1) / (double)norm[s]);
                if (gain > best_gain) { best_gain = gain; best = s; }
            }
        }
        norm[best]++; sum++;
    }

    double bits = hdr_per_nz * (double)nz + 16.0; /* header + stream end state */
    double logL = (double)table_log;
    for (int s = 0; s < nsym; s++) {
        if (cnt[s]) {
            double c = logL - log2((double)norm[s]);
            bits += (double)cnt[s] * c;
            if (out_costs) out_costs[s] = (float)c;
        } else {
            if (out_costs) out_costs[s] = (float)(logL + 3.0);
        }
    }
    return bits;
}

/* Offset slot with 1-bit mantissa + 4-bit alignment stream */
static inline int paca_dist_to_slot(uint32_t dist, int *raw_bits, int *use_align, int *align_sym) {
    uint32_t d = dist - 1;
    if (d < 4) {
        *raw_bits = 0; *use_align = 0; *align_sym = 0;
        return (int)d;
    }
    int b = paca_ilog2(d);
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

static inline int paca_len_to_bin(uint32_t v, int *extra) {
    if (v < 16) { *extra = 0; return (int)v; }
    uint32_t x = v - 16;
    int b = paca_ilog2(x + 2);
    int m = (int)(((x + 2) >> (b - 1)) & 1u);
    *extra = b - 1;
    int bin = 14 + 2 * b + m;
    return bin < 48 ? bin : 47;
}

typedef struct { uint32_t dist; uint16_t len; } PacaMatchCand;
typedef struct { PacaMatchCand cands[PACA_MAX_CANDS]; uint8_t count; } PacaPosMatches;

static inline uint16_t paca_match_len(const uint8_t *a, const uint8_t *b, size_t max_ml) {
    size_t ml = 0;
    while (ml + 8 <= max_ml) {
        uint64_t va, vb;
        memcpy(&va, a + ml, 8);
        memcpy(&vb, b + ml, 8);
        uint64_t x = va ^ vb;
        if (x) return (uint16_t)(ml + (size_t)(__builtin_ctzll(x) >> 3));
        ml += 8;
    }
    while (ml < max_ml && a[ml] == b[ml]) ml++;
    return (uint16_t)ml;
}

static PacaPosMatches *paca_precompute_matches(const uint8_t *data, size_t n) {
    PacaPosMatches *pm = (PacaPosMatches *)calloc(n, sizeof(PacaPosMatches));
    int32_t *head3 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev3 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(n * sizeof(int32_t));
    memset(head3, -1, PACA_HASH_SIZE * sizeof(int32_t));
    memset(head4, -1, PACA_HASH_SIZE * sizeof(int32_t));

    for (size_t i = 0; i < n; i++) {
        uint16_t best_len = 2;
        uint8_t cnt = 0;
        size_t max_ml = n - i;
        if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;

        if (i + 3 <= n) {
            uint32_t h3 = paca_hash3(data + i);
            int32_t cur = head3[h3];
            prev3[i] = cur;
            head3[h3] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < 32 && best_len < max_ml) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (data[cur] == data[i] && data[cur+1] == data[i+1] && data[cur+2] == data[i+2]) {
                    uint16_t ml = (uint16_t)(3 + paca_match_len(data + cur + 3, data + i + 3, max_ml - 3));
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < PACA_MAX_CANDS) {
                            pm[i].cands[cnt].dist = dist; pm[i].cands[cnt].len = ml; cnt++;
                        } else {
                            pm[i].cands[cnt-1].dist = dist; pm[i].cands[cnt-1].len = ml;
                        }
                        if (ml >= max_ml) break;
                    }
                }
                cur = prev3[cur];
                steps++;
            }
        }
        if (i + 4 <= n) {
            uint32_t h4 = paca_hash4(data + i);
            int32_t cur = head4[h4];
            prev4[i] = cur;
            head4[h4] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < PACA_MAX_CHAIN && best_len < max_ml) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (best_len < 4 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 4) == 0) {
                        uint16_t ml = (uint16_t)(4 + paca_match_len(data + cur + 4, data + i + 4, max_ml - 4));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < PACA_MAX_CANDS) {
                                pm[i].cands[cnt].dist = dist; pm[i].cands[cnt].len = ml; cnt++;
                            } else {
                                pm[i].cands[cnt-1].dist = dist; pm[i].cands[cnt-1].len = ml;
                            }
                            if (ml >= max_ml) break;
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
    int ctx_mode;          /* 0 = O0, 1 = 16Cl prev_byte, 2 = 16Cl 2D(pos&3, prev>>2) */
    int use_postmatch_dlt;
    uint8_t ctx_lut[256];
    float lit_cost[PACA_NUM_CLUSTERS][256];
    float post_dlt_cost[256];
    float ll_cost[48];
    float ml_cost[48];
    float off_cost[2][52]; /* 0..2 rep, 3..51 dist_slot (supports up to 2^24 dist) */
    float align_cost[16];
    float seq_overhead[2];
} PacaCostModel;

static inline uint8_t paca_raw_ctx_key(const uint8_t *data, size_t pos, int mode) {
    uint8_t prev = (pos > 0) ? data[pos - 1] : 0;
    if (mode == 2) return (uint8_t)(((pos & 3u) << 6) | (prev >> 2));
    return prev;
}

static void paca_init_costs(PacaCostModel *cm, int use_dlt) {
    memset(cm, 0, sizeof(*cm));
    cm->ctx_mode = 1;
    cm->use_postmatch_dlt = use_dlt;
    for (int i = 0; i < 256; i++) cm->ctx_lut[i] = (uint8_t)(i >> 4);
    for (int c = 0; c < PACA_NUM_CLUSTERS; c++)
        for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int s = 0; s < 256; s++) cm->post_dlt_cost[s] = 6.0f;
    for (int i = 0; i < 48; i++) {
        cm->ll_cost[i] = 3.0f + 0.25f * i;
        cm->ml_cost[i] = 3.0f + 0.25f * i;
    }
    for (int i = 0; i < 52; i++) {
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
} PacaToken;

typedef struct {
    float cost;
    uint32_t prev_pos;
    uint32_t dist;
    int8_t rep_idx;
    uint8_t prev_was_match;
    uint32_t rep[3];
} PacaDPNode;

static size_t paca_parse_viterbi(const uint8_t *data, size_t n, const PacaPosMatches *pm,
                                 const PacaCostModel *cm, PacaToken *out_toks) {
    PacaDPNode *dp = (PacaDPNode *)malloc((n + 1) * sizeof(PacaDPNode));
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
            int cl = (cm->ctx_mode == 0) ? 0 : cm->ctx_lut[paca_raw_ctx_key(data, i, cm->ctx_mode)];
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
            size_t max_ml = n - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
            uint16_t max_l = 0;
            while (max_l < max_ml && data[i + max_l] == data[i - d + max_l]) max_l++;
            if (max_l < 2) continue;

            float oc = cm->off_cost[pwm][r] + seq_ov;
            for (uint16_t l = 2; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0;
                int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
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
        const PacaPosMatches *p = &pm[i];
        uint16_t prev_l = 2;
        for (int c = 0; c < p->count; c++) {
            uint32_t d = p->cands[c].dist;
            uint16_t max_l = p->cands[c].len;
            int rb = 0, ua = 0, asym = 0;
            int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
            int bin = 3 + slot; if (bin >= 52) bin = 51;
            float oc = cm->off_cost[pwm][bin] + (float)rb + (ua ? cm->align_cost[asym] : 0.0f) + seq_ov;
            uint16_t start_l = (prev_l + 1 > PACA_MIN_MATCH) ? (prev_l + 1) : PACA_MIN_MATCH;
            for (uint16_t l = start_l; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0;
                int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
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
        PacaDPNode *nd = &dp[cur];
        uint32_t pp = nd->prev_pos;
        out_toks[rev_cnt].pos = pp;
        out_toks[rev_cnt].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
        out_toks[rev_cnt].dist = nd->dist;
        out_toks[rev_cnt].rep_idx = nd->rep_idx;
        rev_cnt++;
        cur = pp;
    }
    for (size_t a = 0, b = rev_cnt - 1; a < b; a++, b--) {
        PacaToken t = out_toks[a]; out_toks[a] = out_toks[b]; out_toks[b] = t;
    }
    free(dp);
    return rev_cnt;
}

static double paca_cluster_256_to_16(const uint32_t ctx_cnt[256][256], uint8_t out_lut[256],
                                     uint32_t out_cl_cnt[PACA_NUM_CLUSTERS][256]) {
    uint32_t ctx_tot[256];
    for (int p = 0; p < 256; p++) {
        uint32_t t = 0;
        for (int s = 0; s < 256; s++) t += ctx_cnt[p][s];
        ctx_tot[p] = t;
        out_lut[p] = (uint8_t)(p % PACA_NUM_CLUSTERS);
    }
    int used[256] = {0};
    float c_logp[PACA_NUM_CLUSTERS][256];
    for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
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
            for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
                double c = 0.0;
                for (int s = 0; s < 256; s++) {
                    if (ctx_cnt[p][s]) c += (double)ctx_cnt[p][s] * c_logp[k][s];
                }
                if (c < best_c) { best_c = c; best_k = k; }
            }
            out_lut[p] = (uint8_t)best_k;
        }
        memset(out_cl_cnt, 0, sizeof(uint32_t) * PACA_NUM_CLUSTERS * 256);
        for (int p = 0; p < 256; p++) {
            int k = out_lut[p];
            for (int s = 0; s < 256; s++) out_cl_cnt[k][s] += ctx_cnt[p][s];
        }
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
            double tot = 25.6;
            for (int s = 0; s < 256; s++) tot += out_cl_cnt[k][s];
            for (int s = 0; s < 256; s++) c_logp[k][s] = (float)(-log2((out_cl_cnt[k][s] + 0.1) / tot));
        }
    }

    /* Exact quantized 10-bit tANS bits + 1024-bit LUT + per-cluster table headers */
    double bits = 1024.0;
    for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
        bits += paca_tans_stream_bits(out_cl_cnt[k], 256, 10, 5.5, NULL);
    }
    return bits;
}

static double paca_m_step(const uint8_t *data, size_t n, const PacaToken *toks, size_t tcnt,
                          PacaCostModel *cm) {
    (void)n;
    uint32_t (*o1_cnt)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*d2_cnt)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t o0_cnt[256] = {0};
    uint32_t dlt_cnt[256] = {0};
    uint32_t ll_cnt[48] = {0}, ml_cnt[48] = {0};
    uint32_t off_cnt[2][52];
    uint32_t align_cnt[16] = {0};
    memset(off_cnt, 0, sizeof(off_cnt));

    uint32_t lit_tot = 0, dlt_tot = 0, ll_tot = 0;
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
            int lb = paca_len_to_bin(cur_ll, &ex);
            ll_cnt[lb]++; ll_tot++; extra_bits += ex;

            int mb = paca_len_to_bin((uint32_t)(toks[t].len - 2), &ex);
            ml_cnt[mb]++; extra_bits += ex;

            int st = (cur_ll == 0) ? 1 : 0;
            if (toks[t].rep_idx >= 0) {
                off_cnt[st][toks[t].rep_idx]++;
            } else {
                int rb = 0, ua = 0, asym = 0;
                int slot = paca_dist_to_slot(toks[t].dist, &rb, &ua, &asym);
                int bin = 3 + slot; if (bin >= 52) bin = 51;
                off_cnt[st][bin]++;
                extra_bits += rb;
                if (ua) align_cnt[asym]++;
            }
            cur_ll = 0;
            prev_was_match = 1;
        }
    }
    if (cur_ll > 0) {
        int ex = 0;
        int lb = paca_len_to_bin(cur_ll, &ex);
        ll_cnt[lb]++; ll_tot++; extra_bits += ex;
    }

    double total_bits = extra_bits + 128.0; /* block header + stream sizes */
    total_bits += paca_tans_stream_bits(ll_cnt, 48, 10, 5.5, cm->ll_cost);
    total_bits += paca_tans_stream_bits(ml_cnt, 48, 10, 5.5, cm->ml_cost);
    total_bits += paca_tans_stream_bits(off_cnt[0], 52, 10, 5.5, cm->off_cost[0]);
    total_bits += paca_tans_stream_bits(off_cnt[1], 52, 10, 5.5, cm->off_cost[1]);
    total_bits += paca_tans_stream_bits(align_cnt, 16, 8, 4.5, cm->align_cost);

    cm->seq_overhead[1] = cm->ll_cost[0];
    cm->seq_overhead[0] = (ll_tot > ll_cnt[0] && ll_tot > 0)
        ? (float)(-log2((double)(ll_tot - ll_cnt[0]) / (double)ll_tot)) + 1.2f
        : 2.0f;

    if (cm->use_postmatch_dlt && dlt_tot > 0) {
        total_bits += paca_tans_stream_bits(dlt_cnt, 256, 10, 5.5, cm->post_dlt_cost);
    }

    double o0_bits = paca_tans_stream_bits(o0_cnt, 256, 10, 5.5, NULL);
    uint8_t lut1[256], lut2[256];
    uint32_t cl1[PACA_NUM_CLUSTERS][256], cl2[PACA_NUM_CLUSTERS][256];
    double b1 = (lit_tot >= 512) ? paca_cluster_256_to_16(o1_cnt, lut1, cl1) : 1e30;
    double b2 = (lit_tot >= 512) ? paca_cluster_256_to_16(d2_cnt, lut2, cl2) : 1e30;

    if (b2 < b1 && b2 < o0_bits) {
        cm->ctx_mode = 2;
        memcpy(cm->ctx_lut, lut2, 256);
        total_bits += b2;
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
            paca_tans_stream_bits(cl2[k], 256, 10, 5.5, cm->lit_cost[k]);
        }
    } else if (b1 < o0_bits) {
        cm->ctx_mode = 1;
        memcpy(cm->ctx_lut, lut1, 256);
        total_bits += b1;
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
            paca_tans_stream_bits(cl1[k], 256, 10, 5.5, cm->lit_cost[k]);
        }
    } else {
        cm->ctx_mode = 0;
        total_bits += o0_bits;
        float tmpc[256];
        paca_tans_stream_bits(o0_cnt, 256, 10, 5.5, tmpc);
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) memcpy(cm->lit_cost[k], tmpc, sizeof(tmpc));
    }
    free(o1_cnt);
    free(d2_cnt);
    return total_bits;
}

typedef struct {
    double bits;
    double bpb;
    int ctx_mode;
    int use_dlt;
    size_t n_toks;
    size_t n_lits;
    size_t n_matches;
} PacaEvalResult;

/* Evaluate PACA v0 LZ+EM on a buffer (returns total bits & bpb relative to orig_n) */
static PacaEvalResult paca_v0_eval_buf(const uint8_t *buf, size_t n, size_t orig_n,
                                       int try_both_dlt, int em_iters) {
    PacaEvalResult res;
    memset(&res, 0, sizeof(res));
    res.bits = 1e30;
    if (n == 0) { res.bits = 0; res.bpb = 0; return res; }

    PacaPosMatches *pm = paca_precompute_matches(buf, n);
    PacaToken *toks = (PacaToken *)malloc(n * sizeof(PacaToken));

    int dlt_max = try_both_dlt ? 1 : 0;
    for (int dlt = 0; dlt <= dlt_max; dlt++) {
        PacaCostModel cm;
        paca_init_costs(&cm, dlt);
        for (int it = 0; it < em_iters; it++) {
            size_t tc = paca_parse_viterbi(buf, n, pm, &cm, toks);
            double bits = paca_m_step(buf, n, toks, tc, &cm);
            if (bits < res.bits) {
                res.bits = bits;
                res.bpb = bits / (double)orig_n;
                res.ctx_mode = cm.ctx_mode;
                res.use_dlt = dlt;
                res.n_toks = tc;
                size_t nl = 0, nm = 0;
                for (size_t t = 0; t < tc; t++) {
                    if (toks[t].len == 0) nl++; else nm++;
                }
                res.n_lits = nl; res.n_matches = nm;
            }
        }
    }
    free(toks);
    free(pm);
    return res;
}

/* Standard PACA v0 Direction B: 64KB Block Transpose + Per-Column {Id, D1, A2, XOR1} */
static double paca_v0_colalg_forward(const uint8_t *in, uint8_t *out, size_t n, int *activated) {
    const int widths[] = {2, 4, 8, 16, 32};
    const size_t BLK = 65536;
    uint8_t *tmp = (uint8_t *)malloc(BLK);
    uint8_t *col_in = (uint8_t *)malloc(BLK);
    uint8_t *col_best = (uint8_t *)malloc(BLK);
    uint8_t *col_try = (uint8_t *)malloc(BLK);
    double meta_bits = 0.0;
    *activated = 0;

    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        const uint8_t *src = in + off;
        uint8_t *dst = out + off;
        double best_score = paca_byte_h0(src, len) * (double)len;
        memcpy(dst, src, len);
        int best_W = 1;

        for (int wi = 0; wi < 5; wi++) {
            int W = widths[wi];
            size_t rows = len / (size_t)W;
            size_t rem = len - rows * (size_t)W;
            double score = 8.0 + 2.0 * W;
            size_t out_pos = 0;
            for (int c = 0; c < W; c++) {
                for (size_t r = 0; r < rows; r++) col_in[r] = src[r * (size_t)W + (size_t)c];
                double cb = paca_byte_h0(col_in, rows);
                memcpy(col_best, col_in, rows);
                for (size_t r = 0; r < rows; r++) col_try[r] = r ? (uint8_t)(col_in[r] - col_in[r-1]) : col_in[r];
                double h = paca_byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); }
                for (size_t r = 0; r < rows; r++) {
                    if (r >= 2) col_try[r] = (uint8_t)((int)col_in[r] - (2*(int)col_in[r-1] - (int)col_in[r-2]));
                    else if (r == 1) col_try[r] = (uint8_t)(col_in[1] - col_in[0]);
                    else col_try[r] = col_in[0];
                }
                h = paca_byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); }
                for (size_t r = 0; r < rows; r++) col_try[r] = r ? (uint8_t)(col_in[r] ^ col_in[r-1]) : col_in[r];
                h = paca_byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); }

                score += cb * (double)rows;
                memcpy(tmp + out_pos, col_best, rows);
                out_pos += rows;
            }
            if (rem) { memcpy(tmp + out_pos, src + rows*(size_t)W, rem); score += 8.0*(double)rem; }
            if (score + 0.40 * (double)len < best_score) {
                best_score = score;
                memcpy(dst, tmp, len);
                best_W = W;
            }
        }
        if (best_W > 1) *activated = 1;
        meta_bits += 8.0 + 2.0 * best_W;
    }
    free(tmp); free(col_in); free(col_best); free(col_try);
    return meta_bits;
}

/* Invertible ARM64 BL/B PC-relative -> Absolute Address Linearization */
static void paca_arm64_bcj_forward(const uint8_t *in, uint8_t *out, size_t n) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn;
        memcpy(&insn, out + i, 4);
        /* BL: 0x94000000..0x97FFFFFF */
        if ((insn & 0xFC000000u) == 0x94000000u) {
            uint32_t imm = insn & 0x03FFFFFFu;
            uint32_t abs_target = (imm + (uint32_t)(i >> 2)) & 0x03FFFFFFu;
            insn = (insn & 0xFC000000u) | abs_target;
            memcpy(out + i, &insn, 4);
        }
    }
}

static void paca_arm64_bcj_inverse(const uint8_t *in, uint8_t *out, size_t n) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn;
        memcpy(&insn, out + i, 4);
        if ((insn & 0xFC000000u) == 0x94000000u) {
            uint32_t abs_target = insn & 0x03FFFFFFu;
            uint32_t imm = (abs_target - (uint32_t)(i >> 2)) & 0x03FFFFFFu;
            insn = (insn & 0xFC000000u) | imm;
            memcpy(out + i, &insn, 4);
        }
    }
}

/* Full 14-file corpus list */
static const char *PACA_DOMAINS[7] = {
    "binary.macho",
    "prose.txt",
    "source.code",
    "structured.json",
    "tabular.csv",
    "tensors.bin",
    "web.html"
};

/* Arena baselines from arena/baselines.json */
static const double ARENA_ZSTD19[2][7] = {
    {2.1373, 1.7890, 1.2723, 0.8007, 1.8515, 6.5008, 1.2309}, /* train */
    {2.6602, 1.9560, 1.3412, 0.7841, 1.6185, 6.6180, 1.2192}  /* holdout */
};
static const double ARENA_BROTLI11[2][7] = {
    {1.9667, 1.7357, 1.2206, 0.7687, 1.7297, 6.1476, 1.1788}, /* train */
    {2.4526, 1.8936, 1.2781, 0.7533, 1.4903, 6.2900, 1.1667}  /* holdout */
};
static const double ARENA_XZ6[2][7] = {
    {1.8909, 1.7508, 1.2419, 0.8066, 1.7054, 6.1274, 1.2117}, /* train */
    {2.3675, 1.9153, 1.2989, 0.7890, 1.4623, 6.2323, 1.1948}  /* holdout */
};

#endif
