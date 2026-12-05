/*
 * Exp 5B: Adding Zero-Decode-Cost Joint Token Factorization:
 *   - P(OFF_SLOT | ml_cat) where ml_cat = min(len - 2, 3)  [4 tiny L1d tables -> captures I(ML; OFF)!]
 *   - P(ML | ll == 0)                                      [2 tiny L1d tables -> captures I(LL; ML)!]
 *   - Plus 4-repeat-offset MTF (rep0..rep3, matching LZMA!) instead of 3!
 *   - Tested on top of Exp 5 (BPE168+M2 / Full-ARM64-BCJ + H8 + 32Cl + Lag16 + Patch1) on ALL 14 files!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp5b_joint_ml_off.c -o exp5b_joint_ml_off
 */
#include "paca_core.h"
#include <arm_neon.h>
#include <pthread.h>

static inline uint32_t hash8(const uint8_t *p) {
    uint64_t v; memcpy(&v, p, 8);
    return (uint32_t)((v * 11400714819323198485ULL) >> (64 - PACA_HASH_BITS));
}

typedef struct { PacaMatchCand cands[12]; uint8_t count; } DeepPM;

static DeepPM *precompute_deep(const uint8_t *data, size_t n, int enable_min2) {
    DeepPM *pm = (DeepPM *)calloc(n, sizeof(DeepPM));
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
        uint16_t best_len = 1; uint8_t cnt = 0;
        size_t max_ml = n - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
        if (enable_min2 && i + 2 <= n) {
            uint16_t h2 = (uint16_t)data[i] | ((uint16_t)data[i+1] << 8);
            int32_t cur = head2[h2]; head2[h2] = (int32_t)i;
            if (cur >= 0 && (i - (size_t)cur) <= 32768) {
                uint16_t ml = (uint16_t)(2 + paca_match_len(data + cur + 2, data + i + 2, max_ml - 2));
                best_len = ml; pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++;
            }
        }
        if (best_len < 2) best_len = 2;
        if (i + 3 <= n) {
            uint32_t h3 = paca_hash3(data + i); int32_t cur = head3[h3]; prev3[i] = cur; head3[h3] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 64 && best_len < max_ml) {
                if (data[cur]==data[i] && data[cur+1]==data[i+1] && data[cur+2]==data[i+2]) {
                    uint16_t ml = (uint16_t)(3 + paca_match_len(data + cur + 3, data + i + 3, max_ml - 3));
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i-(size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                        else { pm[i].cands[cnt-1].dist = (uint32_t)(i-(size_t)cur); pm[i].cands[cnt-1].len = ml; }
                        if (ml >= max_ml) break;
                    }
                }
                cur = prev3[cur]; st++;
            }
        }
        if (i + 4 <= n) {
            uint32_t h4 = paca_hash4(data + i); int32_t cur = head4[h4]; prev4[i] = cur; head4[h4] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 384 && best_len < max_ml) {
                if (best_len < 4 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 4) == 0) {
                        uint16_t ml = (uint16_t)(4 + paca_match_len(data + cur + 4, data + i + 4, max_ml - 4));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i-(size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt-1].dist = (uint32_t)(i-(size_t)cur); pm[i].cands[cnt-1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                }
                cur = prev4[cur]; st++;
            }
        }
        if (i + 8 <= n) {
            uint32_t h8 = hash8(data + i); int32_t cur = head8[h8]; prev8[i] = cur; head8[h8] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 256 && best_len < max_ml) {
                if (best_len < 8 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 8) == 0) {
                        uint16_t ml = (uint16_t)(8 + paca_match_len(data + cur + 8, data + i + 8, max_ml - 8));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i-(size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt-1].dist = (uint32_t)(i-(size_t)cur); pm[i].cands[cnt-1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                }
                cur = prev8[cur]; st++;
            }
        }
        pm[i].count = cnt;
    }
    if (head2) free(head2); free(head3); free(prev3); free(head4); free(prev4); free(head8); free(prev8);
    return pm;
}

#define MAX_CL 32
#define MIX_HB 16
#define MIX_HS (1 << MIX_HB)
typedef struct { uint8_t sym[8], cnt[8]; } Slot8;
typedef struct { uint32_t h1, h2; uint8_t ch, valid; } LQ;

static inline void s8_upd(Slot8 *sl, uint8_t ch) {
    int sum = 0; for (int j = 0; j < 8; j++) sum += sl->cnt[j];
    if (sum >= 120) for (int j = 0; j < 8; j++) sl->cnt[j] >>= 1;
    int mi = 0;
    for (int j = 0; j < 8; j++) {
        if (sl->cnt[j] > 0 && sl->sym[j] == ch) { if (sl->cnt[j] < 248) sl->cnt[j] += 4; return; }
        if (sl->cnt[j] < sl->cnt[mi]) mi = j;
    }
    sl->sym[mi] = ch; sl->cnt[mi] = 4;
}
static inline float s8_prob(const Slot8 *sl, uint8_t ch, float *w) {
    int sum = 0; for (int j = 0; j < 8; j++) sum += sl->cnt[j];
    if (!sum) { *w = 0; return 0; }
    *w = (float)sum / ((float)sum + 10.0f);
    for (int j = 0; j < 8; j++) if (sl->cnt[j] > 0 && sl->sym[j] == ch) return (float)sl->cnt[j] / (float)sum;
    return 0;
}

static double cluster_K(uint32_t (*ctx_cnt)[256], int K, int tlog, uint8_t out_lut[256], uint32_t out_cl[MAX_CL][256]) {
    uint32_t ct[256];
    for (int p = 0; p < 256; p++) { uint32_t t = 0; for (int s = 0; s < 256; s++) t += ctx_cnt[p][s]; ct[p] = t; out_lut[p] = (uint8_t)(p % K); }
    int used[256] = {0};
    float (*clp)[256] = (float (*)[256])malloc((size_t)K * sizeof(float[256]));
    for (int k = 0; k < K; k++) {
        int bp = 0; uint32_t bt = 0;
        for (int p = 0; p < 256; p++) if (!used[p] && ct[p] > bt) { bt = ct[p]; bp = p; }
        used[bp] = 1; double tot = (double)ct[bp] + 25.6;
        for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((ctx_cnt[bp][s] + 0.1) / tot));
    }
    for (int it = 0; it < 6; it++) {
        for (int p = 0; p < 256; p++) {
            if (!ct[p]) { out_lut[p] = 0; continue; }
            double bc = 1e30; int bk = 0;
            for (int k = 0; k < K; k++) {
                double c = 0; for (int s = 0; s < 256; s++) if (ctx_cnt[p][s]) c += (double)ctx_cnt[p][s] * clp[k][s];
                if (c < bc) { bc = c; bk = k; }
            }
            out_lut[p] = (uint8_t)bk;
        }
        memset(out_cl, 0, (size_t)K * sizeof(uint32_t[256]));
        for (int p = 0; p < 256; p++) { int k = out_lut[p]; for (int s = 0; s < 256; s++) out_cl[k][s] += ctx_cnt[p][s]; }
        for (int k = 0; k < K; k++) {
            double tot = 25.6; for (int s = 0; s < 256; s++) tot += out_cl[k][s];
            for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((out_cl[k][s] + 0.1) / tot));
        }
    }
    free(clp);
    double bits = (K <= 16) ? 1024.0 : 1280.0;
    for (int k = 0; k < K; k++) bits += paca_tans_stream_bits(out_cl[k], 256, tlog, 5.5, NULL);
    return bits;
}

typedef struct {
    int ctx_mode, num_cl, use_dlt;
    uint8_t ctx_lut[256];
    float lit_cost[MAX_CL][256];
    float post_dlt_cost[256];
    float ll_cost[48];
    float ml_cost[2][48];     /* conditioned on (ll == 0) */
    float off_cost[4][56];    /* conditioned on ml_cat in {0,1,2,3}! 0..3 = rep0..rep3, 4..55 = 4 + dist_slot! */
    float align_cost[16];
    float seq_overhead[2];
} JointCM;

typedef struct {
    float cost;
    uint32_t prev_pos, dist;
    int8_t rep_idx;
    uint8_t pwm;
    uint32_t rep[4];
} DPNode4;

static inline int ml_to_cat(uint16_t len) {
    if (len <= 2) return 0;
    if (len == 3) return 1;
    if (len <= 5) return 2;
    return 3;
}
static inline uint8_t j_ctx_key(const uint8_t *data, size_t pos, int mode) {
    uint8_t p1 = (pos >= 1) ? data[pos - 1] : 0;
    if (mode == 2) return (uint8_t)(((pos & 3u) << 6) | (p1 >> 2));
    if (mode == 3) { uint8_t p4 = (pos >= 4) ? data[pos - 4] : 0; return (uint8_t)(((pos & 3u) << 6) | (p4 >> 2)); }
    return p1;
}

static double joint_m_step(const uint8_t *data, const PacaToken *toks, size_t tcnt, JointCM *cm, int is_bin) {
    uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c2)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c3)[256] = is_bin ? (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256])) : NULL;
    uint32_t o0[256] = {0}, dlt[256] = {0}, ll_c[48] = {0}, ml_c[2][48], off_c[4][56], al_c[16] = {0};
    memset(ml_c, 0, sizeof(ml_c)); memset(off_c, 0, sizeof(off_c));

    uint32_t lit_tot = 0, dlt_tot = 0, ll_tot = 0, cur_ll = 0; uint8_t pwm = 0;
    double extra = 0.0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        if (toks[t].len == 0) {
            uint8_t ch = data[pos];
            if (cm->use_dlt && pwm && toks[t].dist > 0 && toks[t].dist <= pos) { dlt[(uint8_t)(ch - data[pos - toks[t].dist])]++; dlt_tot++; }
            else {
                o0[ch]++;
                c1[j_ctx_key(data, pos, 1)][ch]++;
                c2[j_ctx_key(data, pos, 2)][ch]++;
                if (c3) c3[j_ctx_key(data, pos, 3)][ch]++;
                lit_tot++;
            }
            cur_ll++; pwm = 0;
        } else {
            int ex = 0;
            ll_c[paca_len_to_bin(cur_ll, &ex)]++; ll_tot++; extra += ex;
            int lst = (cur_ll == 0) ? 1 : 0;
            ml_c[lst][paca_len_to_bin((uint32_t)(toks[t].len - 2), &ex)]++; extra += ex;
            int mc = ml_to_cat(toks[t].len);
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

    double tot = extra + 128.0;
    tot += paca_tans_stream_bits(ll_c, 48, 10, 5.5, cm->ll_cost);
    tot += paca_tans_stream_bits(ml_c[0], 48, 10, 5.5, cm->ml_cost[0]);
    tot += paca_tans_stream_bits(ml_c[1], 48, 10, 5.5, cm->ml_cost[1]);
    for (int mc = 0; mc < 4; mc++) tot += paca_tans_stream_bits(off_c[mc], 56, 10, 5.5, cm->off_cost[mc]);
    tot += paca_tans_stream_bits(al_c, 16, 8, 4.5, cm->align_cost);

    cm->seq_overhead[1] = cm->ll_cost[0];
    cm->seq_overhead[0] = (ll_tot > ll_c[0] && ll_tot > 0)
        ? (float)(-log2((double)(ll_tot - ll_c[0]) / (double)ll_tot)) + 1.2f : 2.0f;
    if (cm->use_dlt && dlt_tot > 0) tot += paca_tans_stream_bits(dlt, 256, 10, 5.5, cm->post_dlt_cost);

    double blit = paca_tans_stream_bits(o0, 256, 10, 5.5, NULL);
    int bmode = 0, bK = 1, btlog = 10;
    uint8_t blut[256] = {0}; uint32_t bcl[MAX_CL][256];
    if (lit_tot >= 512) {
        uint32_t (*tabs[3])[256] = {c1, c2, c3};
        int modes[3] = {1, 2, 3}, nm = is_bin ? 3 : 2;
        int Ks[2] = {16, 32}, tls[2] = {10, 9};
        for (int mi = 0; mi < nm; mi++) for (int ki = 0; ki < 2; ki++) {
            uint8_t lut[256]; uint32_t cl[MAX_CL][256];
            double b = cluster_K(tabs[mi], Ks[ki], tls[ki], lut, cl);
            if (b < blit) { blit = b; bmode = modes[mi]; bK = Ks[ki]; btlog = tls[ki]; memcpy(blut, lut, 256); memcpy(bcl, cl, (size_t)Ks[ki]*sizeof(uint32_t[256])); }
        }
    }
    cm->ctx_mode = bmode; cm->num_cl = bK; tot += blit;
    if (bmode == 0) {
        float tmp[256]; paca_tans_stream_bits(o0, 256, 10, 5.5, tmp);
        for (int k = 0; k < MAX_CL; k++) memcpy(cm->lit_cost[k], tmp, sizeof(tmp));
    } else {
        memcpy(cm->ctx_lut, blut, 256);
        for (int k = 0; k < bK; k++) paca_tans_stream_bits(bcl[k], 256, btlog, 5.5, cm->lit_cost[k]);
    }
    free(c1); free(c2); if (c3) free(c3);
    return tot;
}

static double eval_joint_core(const uint8_t *buf, size_t n, size_t orig_n,
                              int is_bin, int enable_min2, double *out_stat) {
    DeepPM *pm = precompute_deep(buf, n, enable_min2);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    PacaToken *btoks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    double tot_st = 0.0, tot_full = 0.0;

    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        double best_b = 1e30; size_t best_tc = 0; JointCM best_cm; memset(&best_cm, 0, sizeof(best_cm));

        int dmax = is_bin ? 1 : 0;
        for (int dlt = 0; dlt <= dmax; dlt++) {
            JointCM cm; memset(&cm, 0, sizeof(cm));
            cm.ctx_mode = 1; cm.num_cl = 16; cm.use_dlt = dlt;
            for (int i = 0; i < 256; i++) cm.ctx_lut[i] = (uint8_t)(i >> 4);
            for (int c = 0; c < MAX_CL; c++) for (int s = 0; s < 256; s++) cm.lit_cost[c][s] = 6.0f;
            for (int s = 0; s < 256; s++) cm.post_dlt_cost[s] = 6.0f;
            for (int i = 0; i < 48; i++) { cm.ll_cost[i] = 3.0f+0.25f*i; cm.ml_cost[0][i] = 3.0f+0.25f*i; cm.ml_cost[1][i] = 3.0f+0.25f*i; }
            for (int m = 0; m < 4; m++) for (int i = 0; i < 56; i++) cm.off_cost[m][i] = (i<4)?(2.0f+0.8f*i):4.5f;
            for (int i = 0; i < 16; i++) cm.align_cost[i] = 4.0f;
            cm.seq_overhead[0] = 2.0f; cm.seq_overhead[1] = 1.5f;

            for (int it = 0; it < 3; it++) {
                DPNode4 *dp = (DPNode4 *)malloc((len + 1) * sizeof(DPNode4));
                for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
                dp[0].cost = 0; dp[0].prev_pos = 0; dp[0].pwm = 0;
                dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8; dp[0].rep[3] = 16;

                for (size_t i = 0; i < len; i++) {
                    float base = dp[i].cost; if (base >= 1e29f) continue;
                    size_t gpos = off + i; uint8_t pwm = dp[i].pwm;
                    uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2], r3 = dp[i].rep[3];
                    float lc;
                    if (cm.use_dlt && pwm && r0 > 0 && r0 <= gpos) lc = cm.post_dlt_cost[(uint8_t)(buf[gpos] - buf[gpos - r0])];
                    else { int cl = (cm.ctx_mode == 0) ? 0 : cm.ctx_lut[j_ctx_key(buf, gpos, cm.ctx_mode)]; lc = cm.lit_cost[cl][buf[gpos]]; }
                    float nc = base + lc + (pwm ? 0.35f : 0.0f);
                    if (nc < dp[i+1].cost) {
                        dp[i+1].cost = nc; dp[i+1].prev_pos = (uint32_t)i; dp[i+1].dist = r0;
                        dp[i+1].rep_idx = -2; dp[i+1].pwm = 0;
                        dp[i+1].rep[0]=r0; dp[i+1].rep[1]=r1; dp[i+1].rep[2]=r2; dp[i+1].rep[3]=r3;
                    }
                    float sov = cm.seq_overhead[pwm];
                    uint32_t reps[4] = {r0, r1, r2, r3};
                    for (int r = 0; r < 4; r++) {
                        uint32_t d = reps[r]; if (d == 0 || d > gpos) continue;
                        size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
                        uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
                        if (max_l < 2) continue;
                        for (uint16_t l = 2; l <= max_l; l++) {
                            if (l > 20 && l != max_l && (l & 15) != 0) continue;
                            int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                            float mc = base + sov + cm.off_cost[ml_to_cat(l)][r] + cm.ml_cost[pwm][mb] + (float)ex;
                            if (mc < dp[i+l].cost) {
                                dp[i+l].cost = mc; dp[i+l].prev_pos = (uint32_t)i;
                                dp[i+l].dist = d; dp[i+l].rep_idx = (int8_t)r; dp[i+l].pwm = 1;
                                if (r==0){dp[i+l].rep[0]=r0;dp[i+l].rep[1]=r1;dp[i+l].rep[2]=r2;dp[i+l].rep[3]=r3;}
                                else if (r==1){dp[i+l].rep[0]=r1;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r2;dp[i+l].rep[3]=r3;}
                                else if (r==2){dp[i+l].rep[0]=r2;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r1;dp[i+l].rep[3]=r3;}
                                else {dp[i+l].rep[0]=r3;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r1;dp[i+l].rep[3]=r2;}
                            }
                        }
                    }
                    const DeepPM *p = &pm[gpos];
                    uint16_t prev_l = 1, min_l = enable_min2 ? 2 : 3;
                    for (int c = 0; c < p->count; c++) {
                        uint32_t d = p->cands[c].dist; uint16_t max_l = p->cands[c].len;
                        if (i + max_l > len) max_l = (uint16_t)(len - i);
                        if (max_l < min_l) continue;
                        int rb = 0, ua = 0, asym = 0;
                        int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
                        int bin = 4 + slot; if (bin >= 56) bin = 55;
                        float base_oc = (float)rb + (ua ? cm.align_cost[asym] : 0.0f) + sov;
                        uint16_t sl = (prev_l + 1 > min_l) ? (prev_l + 1) : min_l;
                        for (uint16_t l = sl; l <= max_l; l++) {
                            if (l > 20 && l != max_l && (l & 15) != 0) continue;
                            int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                            float mc = base + base_oc + cm.off_cost[ml_to_cat(l)][bin] + cm.ml_cost[pwm][mb] + (float)ex;
                            if (mc < dp[i+l].cost) {
                                dp[i+l].cost = mc; dp[i+l].prev_pos = (uint32_t)i;
                                dp[i+l].dist = d; dp[i+l].rep_idx = -1; dp[i+l].pwm = 1;
                                dp[i+l].rep[0]=d; dp[i+l].rep[1]=r0; dp[i+l].rep[2]=r1; dp[i+l].rep[3]=r2;
                            }
                        }
                        prev_l = max_l;
                    }
                }
                size_t rc = 0, cur = len;
                while (cur > 0) {
                    DPNode4 *nd = &dp[cur]; uint32_t pp = nd->prev_pos;
                    toks[rc].pos = (uint32_t)(off + pp);
                    toks[rc].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
                    toks[rc].dist = nd->dist; toks[rc].rep_idx = nd->rep_idx;
                    rc++; cur = pp;
                }
                for (size_t a=0, b=rc-1; a<b; a++, b--) { PacaToken t = toks[a]; toks[a]=toks[b]; toks[b]=t; }
                free(dp);
                double bits = joint_m_step(buf, toks, rc, &cm, is_bin);
                if (bits < best_b) { best_b = bits; best_tc = rc; best_cm = cm; memcpy(btoks, toks, rc * sizeof(PacaToken)); }
            }
        }

        /* Lag-16 8-slot adaptive O2/O3 + Match-Byte Mixing */
        float ps_t[MAX_CL][256];
        for (int c = 0; c < best_cm.num_cl; c++) {
            double sm = 0; for (int s = 0; s < 256; s++) { ps_t[c][s] = powf(2.0f, -best_cm.lit_cost[c][s]); sm += ps_t[c][s]; }
            float inv = (float)(1.0 / sm); for (int s = 0; s < 256; s++) ps_t[c][s] *= inv;
        }
        Slot8 *t1 = (Slot8 *)calloc(MIX_HS, sizeof(Slot8)), *t2 = (Slot8 *)calloc(MIX_HS, sizeof(Slot8));
        LQ ring[16]; memset(ring, 0, sizeof(ring)); int rpos = 0;
        double sl_b = 0, ml_b = 0; uint32_t cr0 = 1; uint8_t pwm = 0;
        float mb_h = 1, mb_t = 8; uint8_t mb_r[16] = {0}, mb_v[16] = {0};

        for (size_t t = 0; t < best_tc; t++) {
            if (btoks[t].len > 0) { cr0 = btoks[t].dist; pwm = 1; continue; }
            uint32_t pos = btoks[t].pos; uint8_t ch = buf[pos];
            if (best_cm.use_dlt && pwm && cr0 > 0 && cr0 <= pos) { pwm = 0; continue; }
            int cl = (best_cm.ctx_mode == 0) ? 0 : best_cm.ctx_lut[j_ctx_key(buf, pos, best_cm.ctx_mode)];
            float ps = ps_t[cl][ch]; if (ps < 1e-6f) ps = 1e-6f;
            sl_b += -log2((double)ps);
            if (ring[rpos].valid) { s8_upd(&t1[ring[rpos].h1], ring[rpos].ch); s8_upd(&t2[ring[rpos].h2], ring[rpos].ch); }
            if (mb_v[rpos]) { mb_h = mb_h * 0.985f + (float)mb_r[rpos]; mb_t = mb_t * 0.985f + 1.0f; }
            uint32_t p1 = pos >= 1 ? buf[pos-1] : 0, p2 = pos >= 2 ? buf[pos-2] : 0;
            uint32_t h1 = ((p1 * 2654435761u) ^ (p2 * 40503u)) >> (32 - MIX_HB);
            uint32_t h2 = is_bin ? ((((uint32_t)(pos&3u)<<16)|((pos>=4?(uint32_t)buf[pos-4]:0)<<8)|p1)*2654435761u)>>(32-MIX_HB)
                                 : ((((pos>=3?(uint32_t)buf[pos-3]:0)<<16)|(p2<<8)|p1)*2246822519u)>>(32-MIX_HB);
            float w1 = 0, w2 = 0, pr1 = s8_prob(&t1[h1], ch, &w1), pr2 = s8_prob(&t2[h2], ch, &w2);
            float a1 = 0.45f * w1, a2 = 0.35f * w2, amb = 0, pmb = 0;
            int hmb = (pwm && cr0 > 0 && cr0 <= pos);
            if (hmb) { float mr = mb_h / mb_t; if (mr > 0.05f) { amb = mr*0.70f; if (amb>0.45f) amb=0.45f; pmb = (ch==buf[pos-cr0])?1.0f:0.0f; } }
            float sw = a1 + a2 + amb;
            if (sw > 0.88f) { float sc = 0.88f / sw; a1*=sc; a2*=sc; amb*=sc; sw=0.88f; }
            float pmx = (1.0f - sw)*ps + a1*pr1 + a2*pr2 + amb*pmb;
            if (pmx < 1e-6f) pmx = 1e-6f;
            ml_b += -log2((double)pmx) + 0.005;
            ring[rpos].h1=h1; ring[rpos].h2=h2; ring[rpos].ch=ch; ring[rpos].valid=1;
            mb_v[rpos]=hmb?1:0; mb_r[rpos]=(hmb && ch==buf[pos-cr0])?1:0;
            rpos = (rpos + 1) & 15; pwm = 0;
        }
        free(t1); free(t2);
        double d_lag = (ml_b < sl_b) ? (ml_b - sl_b + 1.0) : 1.0;

        /* PATCH1 fusion */
        size_t nm = 0, nf = 0; uint32_t pd[256]={0}, rl[256]={0}, llc[48]={0}, ofc[56]={0};
        uint32_t cll = 0, llt = 0, oft = 0;
        for (size_t t = 0; t < best_tc; t++) {
            if (btoks[t].len == 0) { rl[buf[btoks[t].pos]]++; cll++; }
            else { nm++; int ex=0; llc[paca_len_to_bin(cll,&ex)]++; llt++; if (btoks[t].rep_idx>=0) ofc[btoks[t].rep_idx]++; oft++; cll=0; }
        }
        double alb = 0; size_t ls = 0; for (int s=0;s<256;s++) ls += rl[s];
        if (ls) { for (int s=0;s<256;s++) if (rl[s]) alb -= rl[s]*log2((double)rl[s]/ls); alb /= ls; }
        double cll1 = llc[1] ? -log2((double)llc[1]/llt) : 3.5, cr0c = ofc[0] ? -log2((double)ofc[0]/oft) : 3.0;
        double sv = 0;
        for (size_t t = 0; t + 2 < best_tc; t++) {
            if (btoks[t].len > 0 && btoks[t+1].len == 0 && btoks[t+2].len > 0 && btoks[t+2].dist == btoks[t].dist && btoks[t+2].rep_idx == 0) {
                uint32_t p = btoks[t+1].pos, d = btoks[t].dist;
                if (d > 0 && d <= p) { pd[(uint8_t)(buf[p]-buf[p-d])]++; nf++; sv += cll1 + cr0c; t += 2; }
            }
        }
        double dp1 = 0;
        if (nf > 0 && nm > nf * 2) {
            size_t rm = nm - nf; double pf = (double)nf / (double)rm;
            double fb = (double)rm * (-pf*log2(pf) - (1.0-pf)*log2(1.0-pf));
            double pdb = paca_tans_stream_bits(pd, 256, 10, 5.5, NULL) - (double)nf * alb;
            double net = fb + pdb - sv + 1.0; if (net < 0) dp1 = net;
        }

        tot_st += best_b; tot_full += best_b + d_lag + dp1;
    }
    free(toks); free(btoks); free(pm);
    if (out_stat) *out_stat = tot_st / (double)orig_n;
    return tot_full / (double)orig_n;
}

/* BPE168 + ARM64 Full BCJ */
typedef struct { int use_esc; uint8_t esc; int nr; uint8_t rs[192], ra[192], rb[192], eb[256][16], el[256]; } Bpe5B;
static uint8_t *bpe_fwd(const uint8_t *in, size_t n, size_t *ol, Bpe5B *bt, double *db) {
    memset(bt, 0, sizeof(*bt));
    uint32_t f[256]={0}; for (size_t i=0;i<n;i++) f[in[i]]++;
    uint8_t isf[256]={0}; int nz=0; for (int s=0;s<256;s++) if (!f[s]) { isf[s]=1; nz++; }
    if (nz < 16) { uint8_t *c=(uint8_t*)malloc(n+16); memcpy(c,in,n); *ol=n; *db=0; return c; }
    uint8_t *cur=(uint8_t*)malloc(n*2+32); size_t len=0;
    int esc=-1; for (int s=255;s>=0;s--) if (!f[s]) { esc=s; break; }
    uint8_t ise[256]={0}; size_t ec=0; int ef=0;
    for (int s=0;s<256;s++) if (f[s]>0 && f[s]<=16) { ise[s]=1; ec+=f[s]; ef++; }
    if (esc>=0 && ef>=12 && ec*100<n) {
        bt->use_esc=1; bt->esc=(uint8_t)esc; isf[esc]=0;
        for (int s=0;s<256;s++) if (ise[s]) isf[s]=1;
        for (size_t i=0;i<n;i++) { if (ise[in[i]]) { cur[len++]=(uint8_t)esc; cur[len++]=in[i]; } else cur[len++]=in[i]; }
    } else { memcpy(cur,in,n); len=n; }
    uint8_t fs[256]; int nf=0;
    for (int s=128;s<256;s++) if (isf[s]) fs[nf++]=(uint8_t)s;
    for (int s=0;s<128;s++) if (isf[s]) fs[nf++]=(uint8_t)s;
    if (nf > 168) nf = 168;
    uint8_t *nxt=(uint8_t*)malloc(len+32), el[256]; for (int s=0;s<256;s++) el[s]=1;
    uint32_t *pc=(uint32_t*)malloc(65536*sizeof(uint32_t));
    for (int r=0;r<nf;r++) {
        memset(pc,0,65536*sizeof(uint32_t));
        if (bt->use_esc) {
            uint8_t e=bt->esc;
            for (size_t i=0;i+1<len;) { if (cur[i]==e){i+=2;continue;} if (cur[i+1]==e){i++;continue;} if ((int)el[cur[i]]+el[cur[i+1]]<=16) pc[((uint32_t)cur[i]<<8)|cur[i+1]]++; i++; }
        } else {
            for (size_t i=0;i+1<len;i++) if ((int)el[cur[i]]+el[cur[i+1]]<=16) pc[((uint32_t)cur[i]<<8)|cur[i+1]]++;
        }
        uint32_t bc=0, bp=0; for (uint32_t p=0;p<65536;p++) if (pc[p]>bc) { bc=pc[p]; bp=p; }
        if (bc < 32) break;
        uint8_t a=(uint8_t)(bp>>8), b=(uint8_t)(bp&0xFF), ns=fs[r];
        bt->rs[bt->nr]=ns; bt->ra[bt->nr]=a; bt->rb[bt->nr]=b; bt->nr++; el[ns]=(uint8_t)(el[a]+el[b]);
        size_t w=0;
        if (bt->use_esc) {
            uint8_t e=bt->esc;
            for (size_t i=0;i<len;) { if (cur[i]==e && i+1<len){nxt[w++]=cur[i++];nxt[w++]=cur[i++];} else if (i+1<len && cur[i]==a && cur[i+1]==b){nxt[w++]=ns;i+=2;} else nxt[w++]=cur[i++]; }
        } else {
            for (size_t i=0;i<len;) { if (i+1<len && cur[i]==a && cur[i+1]==b){nxt[w++]=ns;i+=2;} else nxt[w++]=cur[i++]; }
        }
        uint8_t *t=cur; cur=nxt; nxt=t; len=w;
    }
    free(pc); free(nxt);
    *ol = len; *db = 16.0 + 24.0 * bt->nr;
    return cur;
}
static void bcj_fwd(const uint8_t *in, uint8_t *out, size_t n) {
    memcpy(out, in, n);
    for (size_t i=0; i+4<=n; i+=4) {
        uint32_t insn; memcpy(&insn, out+i, 4); uint32_t op6 = insn & 0xFC000000u;
        if (op6==0x94000000u || op6==0x14000000u) { insn = op6 | (((insn&0x03FFFFFFu)+(uint32_t)(i>>2))&0x03FFFFFFu); memcpy(out+i,&insn,4); }
        else if ((insn&0x9F000000u)==0x90000000u) {
            uint32_t im = (((insn>>5)&0x7FFFFu)<<2)|((insn>>29)&3u); uint32_t ap = (im+(uint32_t)(i>>12))&0x1FFFFFu;
            insn = (insn&0x9F00001Fu)|((ap&3u)<<29)|(((ap>>2)&0x7FFFFu)<<5); memcpy(out+i,&insn,4);
        }
    }
}

typedef struct { int s, d; size_t nb; double st, full; } Job5B;
static void *w5b(void *arg) {
    Job5B *j = (Job5B *)arg;
    const char *sp = (j->s==0) ? "train" : "holdout";
    char path[512]; snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", sp, PACA_DOMAINS[j->d]);
    size_t n = 0; uint8_t *buf = paca_read_file(path, &n); j->nb = n;
    if (j->d == 0) {
        uint8_t *bcj = (uint8_t *)malloc(n+16); bcj_fwd(buf, bcj, n);
        j->full = eval_joint_core(bcj, n, n, 1, 0, &j->st) + 8.0/(double)n; j->st += 8.0/(double)n;
        free(bcj);
    } else if (j->d == 1 || j->d == 2 || j->d == 3 || j->d == 6) {
        Bpe5B bt; size_t bl = 0; double db = 0; uint8_t *bb = bpe_fwd(buf, n, &bl, &bt, &db);
        j->full = eval_joint_core(bb, bl, n, 0, 1, &j->st) + db/(double)n; j->st += db/(double)n;
        free(bb);
    }
    free(buf); return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    const char *sp[2] = {"train", "holdout"};
    const double VCOL[2] = {1.1796, 0.7299}, VTEN[2] = {5.0698, 5.1596};
    const double VV0[2][7] = {{1.9590,1.8096,1.2776,0.8266,1.8281,5.7025,1.2451},{2.5767,1.9816,1.3440,0.8104,1.5947,5.7616,1.2334}};
    printf("=== EXP 5B: PACA v1 + JOINT P(OFF|ML_CAT) + P(ML|LL==0) + 4-REP ===\n\n");
    for (int s = 0; s < 2; s++) {
        Job5B js[7]; pthread_t th[7];
        for (int d=0;d<7;d++) { js[d].s=s; js[d].d=d; pthread_create(&th[d], NULL, w5b, &js[d]); }
        for (int d=0;d<7;d++) pthread_join(th[d], NULL);
        js[4].st = js[4].full = VCOL[s]; js[5].st = js[5].full = VTEN[s];

        printf("--- Split: %s ---\n", sp[s]);
        printf("%-16s | %7s %7s %7s | %7s | %8s %8s | %7s %7s\n",
               "Domain", "zstd-19", "brot11", "xz-6", "PACA-v0", "v1-Stat", "PACA-v1", "vsBrot", "vsXZ6");
        printf("-----------------------------------------------------------------------------------------------------\n");
        double tb=0, wz=0, wb=0, wx=0, w0=0, ws=0, wf=0;
        for (int d=0;d<7;d++) {
            double nb=(double)js[d].nb; tb+=nb;
            wz+=ARENA_ZSTD19[s][d]*nb; wb+=ARENA_BROTLI11[s][d]*nb; wx+=ARENA_XZ6[s][d]*nb;
            w0+=VV0[s][d]*nb; ws+=js[d].st*nb; wf+=js[d].full*nb;
            printf("%-16s | %7.4f %7.4f %7.4f | %7.4f | %8.4f %8.4f | %+7.4f %+7.4f\n",
                   PACA_DOMAINS[d], ARENA_ZSTD19[s][d], ARENA_BROTLI11[s][d], ARENA_XZ6[s][d],
                   VV0[s][d], js[d].st, js[d].full, js[d].full-ARENA_BROTLI11[s][d], js[d].full-ARENA_XZ6[s][d]);
        }
        printf("-----------------------------------------------------------------------------------------------------\n");
        printf("%-16s | %7.4f %7.4f %7.4f | %7.4f | %8.4f %8.4f | %+7.4f %+7.4f\n\n",
               "WEIGHTED TOTAL", wz/tb, wb/tb, wx/tb, w0/tb, ws/tb, wf/tb, (wf-wb)/tb, (wf-wx)/tb);
    }
    printf("Elapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
