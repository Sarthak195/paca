/*
 * PACA v3 Shared Core & Exact Evaluator (math_lab_v3)
 *
 * Maintains 100% honest bit accounting matching math_lab_v2/exp5b_joint_ml_off.c:
 *   - Real quantized tANS stream bits (every active symbol gets weight >= 1 in 2^table_log)
 *   - Exact table header bits (hdr_per_nz * nz + 16), LUT header bits, block headers, dict bits
 *   - Deep match finder (hash2 [opt] + hash3 + hash4 + hash8), 4-rep MTF, Joint P(OFF|ML_CAT), P(ML|LL==0)
 */
#ifndef PACA_V3_CORE_H
#define PACA_V3_CORE_H

#include "../math_lab_v2/paca_core.h"
#include <arm_neon.h>
#include <pthread.h>

static inline uint32_t v3_hash8(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return (uint32_t)((v * 11400714819323198485ULL) >> (64 - PACA_HASH_BITS));
}

typedef struct {
    PacaMatchCand cands[12];
    uint8_t count;
} V3DeepPM;

static V3DeepPM *v3_precompute_deep(const uint8_t *data, size_t n, int enable_min2) {
    V3DeepPM *pm = (V3DeepPM *)calloc(n, sizeof(V3DeepPM));
    int32_t *head2 = enable_min2 ? (int32_t *)malloc(65536 * sizeof(int32_t)) : NULL;
    int32_t *head3 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev3 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head8 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev8 = (int32_t *)malloc(n * sizeof(int32_t));
    if (head2) memset(head2, -1, 65536 * sizeof(int32_t));
    memset(head3, -1, PACA_HASH_SIZE * sizeof(int32_t));
    memset(head4, -1, PACA_HASH_SIZE * sizeof(int32_t));
    memset(head8, -1, PACA_HASH_SIZE * sizeof(int32_t));

    for (size_t i = 0; i < n; i++) {
        uint16_t best_len = 1;
        uint8_t cnt = 0;
        size_t max_ml = n - i;
        if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;

        if (enable_min2 && i + 2 <= n) {
            uint16_t h2 = (uint16_t)data[i] | ((uint16_t)data[i + 1] << 8);
            int32_t cur = head2[h2];
            head2[h2] = (int32_t)i;
            if (cur >= 0 && (i - (size_t)cur) <= 32768) {
                uint16_t ml = (uint16_t)(2 + paca_match_len(data + cur + 2, data + i + 2, max_ml - 2));
                best_len = ml;
                pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur);
                pm[i].cands[cnt].len = ml;
                cnt++;
            }
        }
        if (best_len < 2) best_len = 2;

        if (i + 3 <= n) {
            uint32_t h3 = paca_hash3(data + i);
            int32_t cur = head3[h3];
            prev3[i] = cur;
            head3[h3] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 64 && best_len < max_ml) {
                if (data[cur] == data[i] && data[cur + 1] == data[i + 1] && data[cur + 2] == data[i + 2]) {
                    uint16_t ml = (uint16_t)(3 + paca_match_len(data + cur + 3, data + i + 3, max_ml - 3));
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                        else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                        if (ml >= max_ml) break;
                    }
                }
                cur = prev3[cur];
                st++;
            }
        }
        if (i + 4 <= n) {
            uint32_t h4 = paca_hash4(data + i);
            int32_t cur = head4[h4];
            prev4[i] = cur;
            head4[h4] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 384 && best_len < max_ml) {
                if (best_len < 4 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 4) == 0) {
                        uint16_t ml = (uint16_t)(4 + paca_match_len(data + cur + 4, data + i + 4, max_ml - 4));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                }
                cur = prev4[cur];
                st++;
            }
        }
        if (i + 8 <= n) {
            uint32_t h8 = v3_hash8(data + i);
            int32_t cur = head8[h8];
            prev8[i] = cur;
            head8[h8] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 256 && best_len < max_ml) {
                if (best_len < 8 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 8) == 0) {
                        uint16_t ml = (uint16_t)(8 + paca_match_len(data + cur + 8, data + i + 8, max_ml - 8));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                }
                cur = prev8[cur];
                st++;
            }
        }
        pm[i].count = cnt;
    }
    if (head2) free(head2);
    free(head3); free(prev3);
    free(head4); free(prev4);
    free(head8); free(prev8);
    return pm;
}

/* Quantized tANS supporting up to 1024 symbols */
static inline double v3_tans_stream_bits(const uint32_t *cnt, int nsym, int table_log,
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
        if (out_costs) for (int s = 0; s < nsym; s++) out_costs[s] = cnt[s] ? 0.01f : 14.0f;
        return 12.0;
    }
    int L = 1 << table_log;
    if ((int)nz > L) return 1e29; /* infeasible table_log */
    int norm[1024];
    int sum = 0, max_s = 0;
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
    double bits = hdr_per_nz * (double)nz + 16.0;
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

/* Exact PACA v1 baselines (from math_lab_v2/MATH_V2_REPORT.md) */
static const int TARGET_DOMAINS[4] = {0, 1, 2, 6}; /* binary.macho, prose.txt, source.code, web.html */
static const double V1_STATIC[2][7] = {
    {1.8222, 1.7432, 1.2387, 0.7636, 1.1796, 5.0698, 1.1968},
    {2.4108, 1.9170, 1.3160, 0.7456, 0.7299, 5.1596, 1.1959}
};
static const double V1_FULL[2][7] = {
    {1.8093, 1.7342, 1.2280, 0.7589, 1.1796, 5.0698, 1.1842},
    {2.3992, 1.9082, 1.3024, 0.7411, 0.7299, 5.1596, 1.1864}
};

#define V3_MAX_CL 64

static inline int v3_ml_to_cat(uint16_t len) {
    if (len <= 2) return 0;
    if (len == 3) return 1;
    if (len <= 5) return 2;
    return 3;
}

static inline uint8_t v3_ctx_key(const uint8_t *data, size_t pos, int mode) {
    uint8_t p1 = (pos >= 1) ? data[pos - 1] : 0;
    if (mode == 2) return (uint8_t)(((pos & 3u) << 6) | (p1 >> 2));
    if (mode == 3) { uint8_t p4 = (pos >= 4) ? data[pos - 4] : 0; return (uint8_t)(((pos & 3u) << 6) | (p4 >> 2)); }
    return p1;
}

static double v3_cluster_K(uint32_t (*ctx_cnt)[256], int n_ctx, int K, int tlog,
                           uint8_t *out_lut, uint32_t out_cl[V3_MAX_CL][256]) {
    uint32_t *ct = (uint32_t *)calloc((size_t)n_ctx, sizeof(uint32_t));
    for (int p = 0; p < n_ctx; p++) {
        uint32_t t = 0;
        for (int s = 0; s < 256; s++) t += ctx_cnt[p][s];
        ct[p] = t;
        out_lut[p] = (uint8_t)(p % K);
    }
    uint8_t *used = (uint8_t *)calloc((size_t)n_ctx, 1);
    float (*clp)[256] = (float (*)[256])malloc((size_t)K * sizeof(float[256]));
    for (int k = 0; k < K; k++) {
        int bp = 0; uint32_t bt = 0;
        for (int p = 0; p < n_ctx; p++) if (!used[p] && ct[p] > bt) { bt = ct[p]; bp = p; }
        used[bp] = 1;
        double tot = (double)ct[bp] + 25.6;
        for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((ctx_cnt[bp][s] + 0.1) / tot));
    }
    for (int it = 0; it < 6; it++) {
        for (int p = 0; p < n_ctx; p++) {
            if (!ct[p]) { out_lut[p] = 0; continue; }
            double bc = 1e30; int bk = 0;
            for (int k = 0; k < K; k++) {
                double c = 0.0;
                for (int s = 0; s < 256; s++) if (ctx_cnt[p][s]) c += (double)ctx_cnt[p][s] * clp[k][s];
                if (c < bc) { bc = c; bk = k; }
            }
            out_lut[p] = (uint8_t)bk;
        }
        memset(out_cl, 0, (size_t)K * sizeof(uint32_t[256]));
        for (int p = 0; p < n_ctx; p++) {
            int k = out_lut[p];
            for (int s = 0; s < 256; s++) out_cl[k][s] += ctx_cnt[p][s];
        }
        for (int k = 0; k < K; k++) {
            double tot = 25.6;
            for (int s = 0; s < 256; s++) tot += out_cl[k][s];
            for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((out_cl[k][s] + 0.1) / tot));
        }
    }
    free(clp); free(ct); free(used);

    int bits_per_lut = (K <= 16) ? 4 : (K <= 32 ? 5 : 6);
    double bits = (double)(n_ctx * bits_per_lut);
    for (int k = 0; k < K; k++) bits += v3_tans_stream_bits(out_cl[k], 256, tlog, 5.5, NULL);
    return bits;
}

typedef struct {
    int ctx_mode, num_cl, use_dlt, tlog;
    uint8_t ctx_lut[256];
    float lit_cost[V3_MAX_CL][256];
    float post_dlt_cost[256];
    float ll_cost[48];
    float ml_cost[2][48];
    float off_cost[4][56];
    float align_cost[16];
    float seq_overhead[2];
} V3JointCM;

typedef struct {
    float cost;
    uint32_t prev_pos, dist;
    int8_t rep_idx;
    uint8_t pwm;
    uint32_t rep[4];
} V3DPNode4;

typedef struct {
    double bits_total;
    double bits_lit;
    double bits_lit_hdr;
    double bits_ll;
    double bits_ml;
    double bits_off;
    double bits_align;
    double bits_extra;
    double bits_dlt;
    size_t n_lits;
    size_t n_matches;
    size_t n_dlt;
} V3BitBreakdown;

static double v3_joint_m_step(const uint8_t *data, const PacaToken *toks, size_t tcnt,
                              V3JointCM *cm, int is_bin, int max_cl, V3BitBreakdown *bd) {
    uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c2)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c3)[256] = is_bin ? (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256])) : NULL;
    uint32_t o0[256] = {0}, dlt[256] = {0}, ll_c[48] = {0}, ml_c[2][48], off_c[4][56], al_c[16] = {0};
    memset(ml_c, 0, sizeof(ml_c)); memset(off_c, 0, sizeof(off_c));

    uint32_t lit_tot = 0, dlt_tot = 0, ll_tot = 0, cur_ll = 0, nm = 0;
    uint8_t pwm = 0;
    double extra = 0.0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        if (toks[t].len == 0) {
            uint8_t ch = data[pos];
            if (cm->use_dlt && pwm && toks[t].dist > 0 && toks[t].dist <= pos) {
                dlt[(uint8_t)(ch - data[pos - toks[t].dist])]++;
                dlt_tot++;
            } else {
                o0[ch]++;
                c1[v3_ctx_key(data, pos, 1)][ch]++;
                c2[v3_ctx_key(data, pos, 2)][ch]++;
                if (c3) c3[v3_ctx_key(data, pos, 3)][ch]++;
                lit_tot++;
            }
            cur_ll++; pwm = 0;
        } else {
            nm++;
            int ex = 0;
            ll_c[paca_len_to_bin(cur_ll, &ex)]++; ll_tot++; extra += ex;
            int lst = (cur_ll == 0) ? 1 : 0;
            ml_c[lst][paca_len_to_bin((uint32_t)(toks[t].len - 2), &ex)]++; extra += ex;
            int mc = v3_ml_to_cat(toks[t].len);
            if (toks[t].rep_idx >= 0) off_c[mc][toks[t].rep_idx]++;
            else {
                int rb = 0, ua = 0, asym = 0;
                int slot = paca_dist_to_slot(toks[t].dist, &rb, &ua, &asym);
                int bin = 4 + slot; if (bin >= 56) bin = 55;
                off_c[mc][bin]++; extra += rb;
                if (ua) al_c[asym]++;
            }
            cur_ll = 0; pwm = 1;
        }
    }
    if (cur_ll > 0) { int ex = 0; ll_c[paca_len_to_bin(cur_ll, &ex)]++; ll_tot++; extra += ex; }

    double b_ll = v3_tans_stream_bits(ll_c, 48, 10, 5.5, cm->ll_cost);
    double b_ml = v3_tans_stream_bits(ml_c[0], 48, 10, 5.5, cm->ml_cost[0])
                + v3_tans_stream_bits(ml_c[1], 48, 10, 5.5, cm->ml_cost[1]);
    double b_off = 0.0;
    for (int mc = 0; mc < 4; mc++) b_off += v3_tans_stream_bits(off_c[mc], 56, 10, 5.5, cm->off_cost[mc]);
    double b_al = v3_tans_stream_bits(al_c, 16, 8, 4.5, cm->align_cost);
    double b_dlt = (cm->use_dlt && dlt_tot > 0) ? v3_tans_stream_bits(dlt, 256, 10, 5.5, cm->post_dlt_cost) : 0.0;

    cm->seq_overhead[1] = cm->ll_cost[0];
    cm->seq_overhead[0] = (ll_tot > ll_c[0] && ll_tot > 0)
        ? (float)(-log2((double)(ll_tot - ll_c[0]) / (double)ll_tot)) + 1.2f : 2.0f;

    double blit = v3_tans_stream_bits(o0, 256, 10, 5.5, NULL);
    int bmode = 0, bK = 1, btlog = 10;
    uint8_t blut[256] = {0}; uint32_t bcl[V3_MAX_CL][256];
    if (lit_tot >= 512) {
        uint32_t (*tabs[3])[256] = {c1, c2, c3};
        int modes[3] = {1, 2, 3}, nm_m = is_bin ? 3 : 2;
        int Ks[3] = {16, 32, 64}, tls[3] = {10, 9, 9};
        int nK = (max_cl >= 64) ? 3 : 2;
        for (int mi = 0; mi < nm_m; mi++) for (int ki = 0; ki < nK; ki++) {
            uint8_t lut[256]; uint32_t cl[V3_MAX_CL][256];
            double b = v3_cluster_K(tabs[mi], 256, Ks[ki], tls[ki], lut, cl);
            if (b < blit) {
                blit = b; bmode = modes[mi]; bK = Ks[ki]; btlog = tls[ki];
                memcpy(blut, lut, 256);
                memcpy(bcl, cl, (size_t)Ks[ki] * sizeof(uint32_t[256]));
            }
        }
    }
    cm->ctx_mode = bmode; cm->num_cl = bK; cm->tlog = btlog;
    if (bmode == 0) {
        float tmp[256]; v3_tans_stream_bits(o0, 256, 10, 5.5, tmp);
        for (int k = 0; k < V3_MAX_CL; k++) memcpy(cm->lit_cost[k], tmp, sizeof(tmp));
    } else {
        memcpy(cm->ctx_lut, blut, 256);
        for (int k = 0; k < bK; k++) v3_tans_stream_bits(bcl[k], 256, btlog, 5.5, cm->lit_cost[k]);
    }
    double tot = extra + 128.0 + b_ll + b_ml + b_off + b_al + b_dlt + blit;
    if (bd) {
        bd->bits_total = tot;
        bd->bits_lit = blit;
        bd->bits_ll = b_ll;
        bd->bits_ml = b_ml;
        bd->bits_off = b_off;
        bd->bits_align = b_al;
        bd->bits_extra = extra;
        bd->bits_dlt = b_dlt;
        bd->n_lits = lit_tot;
        bd->n_matches = nm;
        bd->n_dlt = dlt_tot;
    }
    free(c1); free(c2); if (c3) free(c3);
    return tot;
}

/* Single-block parse helper */
static size_t v3_parse_block(const uint8_t *buf, size_t off, size_t len, const V3DeepPM *pm,
                             const V3JointCM *cm, int enable_min2, PacaToken *toks) {
    V3DPNode4 *dp = (V3DPNode4 *)malloc((len + 1) * sizeof(V3DPNode4));
    for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0; dp[0].prev_pos = 0; dp[0].pwm = 0;
    dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8; dp[0].rep[3] = 16;

    for (size_t i = 0; i < len; i++) {
        float base = dp[i].cost;
        if (base >= 1e29f) continue;
        size_t gpos = off + i;
        uint8_t pwm = dp[i].pwm;
        uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2], r3 = dp[i].rep[3];
        float lc;
        if (cm->use_dlt && pwm && r0 > 0 && r0 <= gpos) {
            lc = cm->post_dlt_cost[(uint8_t)(buf[gpos] - buf[gpos - r0])];
        } else {
            int cl = (cm->ctx_mode == 0) ? 0 : cm->ctx_lut[v3_ctx_key(buf, gpos, cm->ctx_mode)];
            lc = cm->lit_cost[cl][buf[gpos]];
        }
        float nc = base + lc + (pwm ? 0.35f : 0.0f);
        if (nc < dp[i + 1].cost) {
            dp[i + 1].cost = nc; dp[i + 1].prev_pos = (uint32_t)i; dp[i + 1].dist = r0;
            dp[i + 1].rep_idx = -2; dp[i + 1].pwm = 0;
            dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2; dp[i + 1].rep[3] = r3;
        }
        float sov = cm->seq_overhead[pwm];
        uint32_t reps[4] = {r0, r1, r2, r3};
        for (int r = 0; r < 4; r++) {
            uint32_t d = reps[r];
            if (d == 0 || d > gpos) continue;
            size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
            uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
            if (max_l < 2) continue;
            for (uint16_t l = 2; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + sov + cm->off_cost[v3_ml_to_cat(l)][r] + cm->ml_cost[pwm][mb] + (float)ex;
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                    dp[i + l].dist = d; dp[i + l].rep_idx = (int8_t)r; dp[i + l].pwm = 1;
                    if (r == 0) { dp[i+l].rep[0]=r0; dp[i+l].rep[1]=r1; dp[i+l].rep[2]=r2; dp[i+l].rep[3]=r3; }
                    else if (r == 1) { dp[i+l].rep[0]=r1; dp[i+l].rep[1]=r0; dp[i+l].rep[2]=r2; dp[i+l].rep[3]=r3; }
                    else if (r == 2) { dp[i+l].rep[0]=r2; dp[i+l].rep[1]=r0; dp[i+l].rep[2]=r1; dp[i+l].rep[3]=r3; }
                    else { dp[i+l].rep[0]=r3; dp[i+l].rep[1]=r0; dp[i+l].rep[2]=r1; dp[i+l].rep[3]=r2; }
                }
            }
        }
        const V3DeepPM *p = &pm[gpos];
        uint16_t prev_l = 1, min_l = enable_min2 ? 2 : 3;
        for (int c = 0; c < p->count; c++) {
            uint32_t d = p->cands[c].dist; uint16_t max_l = p->cands[c].len;
            if (i + max_l > len) max_l = (uint16_t)(len - i);
            if (max_l < min_l) continue;
            int rb = 0, ua = 0, asym = 0;
            int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
            int bin = 4 + slot; if (bin >= 56) bin = 55;
            float base_oc = (float)rb + (ua ? cm->align_cost[asym] : 0.0f) + sov;
            uint16_t sl = (prev_l + 1 > min_l) ? (prev_l + 1) : min_l;
            for (uint16_t l = sl; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + base_oc + cm->off_cost[v3_ml_to_cat(l)][bin] + cm->ml_cost[pwm][mb] + (float)ex;
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                    dp[i + l].dist = d; dp[i + l].rep_idx = -1; dp[i + l].pwm = 1;
                    dp[i + l].rep[0]=d; dp[i + l].rep[1]=r0; dp[i + l].rep[2]=r1; dp[i + l].rep[3]=r2;
                }
            }
            prev_l = max_l;
        }
    }
    size_t rc = 0, cur = len;
    while (cur > 0) {
        V3DPNode4 *nd = &dp[cur]; uint32_t pp = nd->prev_pos;
        toks[rc].pos = (uint32_t)(off + pp);
        toks[rc].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
        toks[rc].dist = nd->dist; toks[rc].rep_idx = nd->rep_idx;
        rc++; cur = pp;
    }
    for (size_t a = 0, b = rc - 1; a < b; a++, b--) {
        PacaToken t = toks[a]; toks[a] = toks[b]; toks[b] = t;
    }
    free(dp);
    return rc;
}

static void v3_init_cm(V3JointCM *cm, int use_dlt) {
    memset(cm, 0, sizeof(*cm));
    cm->ctx_mode = 1; cm->num_cl = 16; cm->use_dlt = use_dlt; cm->tlog = 10;
    for (int i = 0; i < 256; i++) cm->ctx_lut[i] = (uint8_t)(i >> 4);
    for (int c = 0; c < V3_MAX_CL; c++) for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int s = 0; s < 256; s++) cm->post_dlt_cost[s] = 6.0f;
    for (int i = 0; i < 48; i++) {
        cm->ll_cost[i] = 3.0f + 0.25f * i;
        cm->ml_cost[0][i] = 3.0f + 0.25f * i;
        cm->ml_cost[1][i] = 3.0f + 0.25f * i;
    }
    for (int m = 0; m < 4; m++) for (int i = 0; i < 56; i++) cm->off_cost[m][i] = (i < 4) ? (2.0f + 0.8f * i) : 4.5f;
    for (int i = 0; i < 16; i++) cm->align_cost[i] = 4.0f;
    cm->seq_overhead[0] = 2.0f; cm->seq_overhead[1] = 1.5f;
}

/* Standard Full ARM64 BCJ (BL + B + ADRP) with arbitrary starting PC offset */
static inline void v3_arm64_bcj_fwd_off(const uint8_t *in, uint8_t *out, size_t n, size_t base_off) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn; memcpy(&insn, out + i, 4);
        uint32_t op6 = insn & 0xFC000000u;
        size_t pc = base_off + i;
        if (op6 == 0x94000000u || op6 == 0x14000000u) {
            insn = op6 | (((insn & 0x03FFFFFFu) + (uint32_t)(pc >> 2)) & 0x03FFFFFFu);
            memcpy(out + i, &insn, 4);
        } else if ((insn & 0x9F000000u) == 0x90000000u) {
            uint32_t im = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t ap = (im + (uint32_t)(pc >> 12)) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((ap & 3u) << 29) | (((ap >> 2) & 0x7FFFFu) << 5);
            memcpy(out + i, &insn, 4);
        }
    }
}

static inline void v3_arm64_bcj_inv_off(const uint8_t *in, uint8_t *out, size_t n, size_t base_off) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn; memcpy(&insn, out + i, 4);
        uint32_t op6 = insn & 0xFC000000u;
        size_t pc = base_off + i;
        if (op6 == 0x94000000u || op6 == 0x14000000u) {
            insn = op6 | (((insn & 0x03FFFFFFu) - (uint32_t)(pc >> 2)) & 0x03FFFFFFu);
            memcpy(out + i, &insn, 4);
        } else if ((insn & 0x9F000000u) == 0x90000000u) {
            uint32_t ap = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t im = (ap - (uint32_t)(pc >> 12)) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((im & 3u) << 29) | (((im >> 2) & 0x7FFFFu) << 5);
            memcpy(out + i, &insn, 4);
        }
    }
}

#endif
