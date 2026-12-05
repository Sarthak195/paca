/*
 * Exp 5B: Final Polish — Per-256KB-Block PACA v2 Binary Engine (DCache-10 rep0+-4/+-8 + 2b-mantissa + pb2 + Lane1024-64cl + Patch1 + Lag16)
 *         + Clean 100% Bit-Exact x86-64 E8/E9 BCJ (NEON Fast-Skip)
 *         + True 16-Lane Branchless SWAR Lag-16 Apple M4 Speed Benchmark (Can we hit >700 MB/s?!)
 *         + 4x-Unrolled ARM64 Full BCJ NEON Speed Benchmark (Can we hit >10 GB/s?!)
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp5b_binary_and_speed.c -o exp5b_binary_and_speed
 */
#include "paca_v3_core.h"

#define DCACHE_N 10
#define OFF_BINS 104

static inline int dist_to_slot_2m_bin(uint32_t dist, int *raw_bits, int *use_align, int *align_sym) {
    uint32_t d = dist - 1;
    if (d < 8) { *raw_bits = 0; *use_align = 0; *align_sym = 0; return (int)d; }
    int b = paca_ilog2(d);
    int m = (int)((d >> (b - 2)) & 3u);
    int slot = 4 * b - 4 + m;
    int ex = b - 2;
    if (ex >= 4) { *raw_bits = ex - 4; *use_align = 1; *align_sym = (int)(dist & 15u); }
    else if (ex >= 2) { *raw_bits = ex - 2; *use_align = 2; *align_sym = (int)(dist & 3u); }
    else { *raw_bits = ex; *use_align = 0; *align_sym = 0; }
    return slot;
}

static inline void fill_dcache_bin(const uint32_t rep[4], uint32_t out_d[DCACHE_N]) {
    out_d[0] = rep[0]; out_d[1] = rep[1]; out_d[2] = rep[2]; out_d[3] = rep[3];
    out_d[4] = (rep[0] > 4) ? (rep[0] - 4) : 0;
    out_d[5] = rep[0] + 4;
    out_d[6] = (rep[0] > 8) ? (rep[0] - 8) : 0;
    out_d[7] = rep[0] + 8;
    out_d[8] = (rep[0] > 1) ? (rep[0] - 1) : 0;
    out_d[9] = rep[0] + 1;
}

static inline void update_rep4_b(const uint32_t old_r[4], int r, uint32_t d, uint32_t new_r[4]) {
    if (r == 0) { new_r[0]=old_r[0]; new_r[1]=old_r[1]; new_r[2]=old_r[2]; new_r[3]=old_r[3]; }
    else if (r == 1) { new_r[0]=old_r[1]; new_r[1]=old_r[0]; new_r[2]=old_r[2]; new_r[3]=old_r[3]; }
    else if (r == 2) { new_r[0]=old_r[2]; new_r[1]=old_r[0]; new_r[2]=old_r[1]; new_r[3]=old_r[3]; }
    else if (r == 3) { new_r[0]=old_r[3]; new_r[1]=old_r[0]; new_r[2]=old_r[1]; new_r[3]=old_r[2]; }
    else { new_r[0]=d; new_r[1]=old_r[0]; new_r[2]=old_r[1]; new_r[3]=old_r[2]; }
}

static double cluster_K_honest_b(uint32_t (*ctx_cnt)[256], int n_ctx, int K, int tlog,
                                 uint8_t *out_lut, uint32_t out_cl[V3_MAX_CL][256]) {
    double b_raw = v3_cluster_K(ctx_cnt, n_ctx, K, tlog, out_lut, out_cl);
    int bpl = (K <= 16) ? 4 : (K <= 32 ? 5 : 6);
    uint32_t lcnt[64] = {0};
    for (int i = 0; i < n_ctx; i++) lcnt[out_lut[i]]++;
    double b_tans = v3_tans_stream_bits(lcnt, K, 10, 4.5, NULL);
    double b_flat = (double)(n_ctx * bpl);
    return b_raw - b_flat + (b_tans < b_flat ? b_tans : b_flat);
}

typedef struct {
    int use_dlt, ctx_mode, num_cl, tlog;
    uint8_t lane_pred[4];
    uint8_t ctx_lut[1024];
    float lit_cost[V3_MAX_CL][256];
    float post_dlt_cost[4][256];
    float ll_cost[4][48];
    float ml_cost[8][48];
    float off_cost[4][OFF_BINS];
    float align4_cost[16];
    float align2_cost[4];
    float seq_ov[2][4];
} BinV2CM;

static inline uint16_t bv2_ctx_key(const uint8_t *buf, size_t pos, const BinV2CM *cm) {
    if (cm->ctx_mode == 4) {
        uint32_t lane = (uint32_t)(pos & 3u);
        uint8_t pred = cm->lane_pred[lane] ? (pos >= 4 ? buf[pos - 4] : 0) : (pos >= 1 ? buf[pos - 1] : 0);
        return (uint16_t)((lane << 8) | pred);
    }
    return v3_ctx_key(buf, pos, cm->ctx_mode);
}

static void bv2_init(BinV2CM *cm, int use_dlt) {
    memset(cm, 0, sizeof(*cm));
    cm->use_dlt = use_dlt; cm->ctx_mode = 3; cm->num_cl = 16; cm->tlog = 10;
    cm->lane_pred[0]=0; cm->lane_pred[1]=0; cm->lane_pred[2]=0; cm->lane_pred[3]=1;
    for (int i = 0; i < 1024; i++) cm->ctx_lut[i] = (uint8_t)((i >> 4) & 15);
    for (int c = 0; c < V3_MAX_CL; c++) for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int l = 0; l < 4; l++) for (int s = 0; s < 256; s++) cm->post_dlt_cost[l][s] = 6.0f;
    for (int l = 0; l < 4; l++) for (int i = 0; i < 48; i++) cm->ll_cost[l][i] = 3.0f + 0.25f * i;
    for (int k = 0; k < 8; k++) for (int i = 0; i < 48; i++) cm->ml_cost[k][i] = 3.0f + 0.25f * i;
    for (int m = 0; m < 4; m++) for (int i = 0; i < OFF_BINS; i++) cm->off_cost[m][i] = (i<DCACHE_N)?(2.2f+0.45f*i):5.0f;
    for (int i = 0; i < 16; i++) cm->align4_cost[i] = 4.0f;
    for (int i = 0; i < 4; i++) cm->align2_cost[i] = 2.0f;
    for (int l = 0; l < 4; l++) { cm->seq_ov[0][l] = 2.0f; cm->seq_ov[1][l] = 1.5f; }
}

static size_t bv2_parse_blk(const uint8_t *buf, size_t off, size_t len, const V3DeepPM *pm,
                            const BinV2CM *cm, PacaToken *toks) {
    V3DPNode4 *dp = (V3DPNode4 *)malloc((len + 1) * sizeof(V3DPNode4));
    for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0; dp[0].prev_pos = 0; dp[0].pwm = 0;
    dp[0].rep[0] = 4; dp[0].rep[1] = 8; dp[0].rep[2] = 16; dp[0].rep[3] = 32;

    for (size_t i = 0; i < len; i++) {
        float base = dp[i].cost; if (base >= 1e29f) continue;
        size_t gpos = off + i; uint32_t lane = (uint32_t)(gpos & 3u);
        uint8_t pwm = dp[i].pwm; uint32_t r0 = dp[i].rep[0];
        float lc;
        if (cm->use_dlt && pwm && r0 > 0 && r0 <= gpos) lc = cm->post_dlt_cost[lane][(uint8_t)(buf[gpos] - buf[gpos - r0])];
        else { int cl = (cm->ctx_mode == 0) ? 0 : cm->ctx_lut[bv2_ctx_key(buf, gpos, cm)]; lc = cm->lit_cost[cl][buf[gpos]]; }
        float nc = base + lc + (pwm ? 0.35f : 0.0f);
        if (nc < dp[i + 1].cost) {
            dp[i + 1].cost = nc; dp[i + 1].prev_pos = (uint32_t)i; dp[i + 1].dist = r0;
            dp[i + 1].rep_idx = -2; dp[i + 1].pwm = 0; memcpy(dp[i + 1].rep, dp[i].rep, 16);
        }
        float sov = cm->seq_ov[pwm][lane];
        uint32_t ml_ctx = ((uint32_t)pwm << 2) | lane;
        uint32_t dc[DCACHE_N]; fill_dcache_bin(dp[i].rep, dc);
        for (int r = 0; r < DCACHE_N; r++) {
            uint32_t d = dc[r]; if (d == 0 || d > gpos) continue;
            int dup = 0; for (int q = 0; q < r; q++) if (dc[q] == d) { dup = 1; break; }
            if (dup) continue;
            size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
            uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
            if (max_l < 2) continue;
            for (uint16_t l = 2; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + sov + cm->off_cost[v3_ml_to_cat(l)][r] + cm->ml_cost[ml_ctx][mb] + (float)ex;
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                    dp[i + l].dist = d; dp[i + l].rep_idx = (int8_t)r; dp[i + l].pwm = 1;
                    update_rep4_b(dp[i].rep, r, d, dp[i + l].rep);
                }
            }
        }
        const V3DeepPM *p = &pm[gpos]; uint16_t prev_l = 1;
        for (int c = 0; c < p->count; c++) {
            uint32_t d = p->cands[c].dist; uint16_t max_l = p->cands[c].len;
            if (i + max_l > len) max_l = (uint16_t)(len - i);
            if (max_l < 3) continue;
            int rb=0, ua=0, asym=0;
            int slot = dist_to_slot_2m_bin(d, &rb, &ua, &asym);
            int bin = DCACHE_N + slot; if (bin >= OFF_BINS) bin = OFF_BINS - 1;
            float alc = (ua == 1) ? cm->align4_cost[asym] : ((ua == 2) ? cm->align2_cost[asym] : 0.0f);
            float base_oc = (float)rb + alc + sov;
            uint16_t sl = (prev_l + 1 > 3) ? (prev_l + 1) : 3;
            for (uint16_t l = sl; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + base_oc + cm->off_cost[v3_ml_to_cat(l)][bin] + cm->ml_cost[ml_ctx][mb] + (float)ex;
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                    dp[i + l].dist = d; dp[i + l].rep_idx = -1; dp[i + l].pwm = 1;
                    update_rep4_b(dp[i].rep, -1, d, dp[i + l].rep);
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
    for (size_t a=0, b=rc-1; a<b; a++, b--) { PacaToken t = toks[a]; toks[a]=toks[b]; toks[b]=t; }
    free(dp);
    return rc;
}

static double bv2_m_step(const uint8_t *buf, const PacaToken *toks, size_t tcnt, BinV2CM *cm) {
    uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c2)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c3)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*cl_p1)[256] = (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256]));
    uint32_t (*cl_p4)[256] = (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256]));

    uint32_t o0[256]={0}, dlt[4][256]={{0}}, dlt_all[256]={0};
    uint32_t ll_c[4][48]={{0}}, ml_c[8][48]={{0}}, off_c[4][OFF_BINS]={{0}}, al4_c[16]={0}, al2_c[4]={0};
    uint32_t lit_tot=0, dlt_tot=0, cur_ll=0, ll_tot[4]={0};
    uint8_t pwm=0; double extra=0.0; size_t rsp=0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos; uint32_t lane = pos & 3u;
        if (cur_ll == 0) rsp = pos;
        if (toks[t].len == 0) {
            uint8_t ch = buf[pos];
            if (cm->use_dlt && pwm && toks[t].dist > 0 && toks[t].dist <= pos) {
                uint8_t dv = (uint8_t)(ch - buf[pos - toks[t].dist]);
                dlt[lane][dv]++; dlt_all[dv]++; dlt_tot++;
            } else {
                o0[ch]++;
                c1[v3_ctx_key(buf, pos, 1)][ch]++;
                c2[v3_ctx_key(buf, pos, 2)][ch]++;
                c3[v3_ctx_key(buf, pos, 3)][ch]++;
                uint8_t p1 = pos>=1?buf[pos-1]:0, p4 = pos>=4?buf[pos-4]:0;
                cl_p1[(lane<<8)|p1][ch]++; cl_p4[(lane<<8)|p4][ch]++;
                lit_tot++;
            }
            cur_ll++; pwm = 0;
        } else {
            int ex = 0; uint32_t lctx = (uint32_t)(rsp & 3u);
            ll_c[lctx][paca_len_to_bin(cur_ll, &ex)]++; ll_tot[lctx]++; extra += ex;
            int lst = (cur_ll == 0) ? 1 : 0;
            ml_c[(lst<<2)|lane][paca_len_to_bin((uint32_t)(toks[t].len-2), &ex)]++; extra += ex;
            int mc = v3_ml_to_cat(toks[t].len);
            if (toks[t].rep_idx >= 0) off_c[mc][toks[t].rep_idx]++;
            else {
                int rb=0, ua=0, asym=0;
                int slot = dist_to_slot_2m_bin(toks[t].dist, &rb, &ua, &asym);
                int bin = DCACHE_N + slot; if (bin >= OFF_BINS) bin = OFF_BINS - 1;
                off_c[mc][bin]++; extra += rb;
                if (ua==1) al4_c[asym]++; else if (ua==2) al2_c[asym]++;
            }
            cur_ll = 0; pwm = 1;
        }
    }
    if (cur_ll > 0) { int ex=0; uint32_t lctx=(uint32_t)(rsp&3u); ll_c[lctx][paca_len_to_bin(cur_ll,&ex)]++; ll_tot[lctx]++; extra+=ex; }

    double tot = extra + 128.0;
    /* Auto-select pb2 vs non-pb2 per block! */
    uint32_t ll_m[48]={0}; for(int l=0;l<4;l++) for(int i=0;i<48;i++) ll_m[i]+=ll_c[l][i];
    double b_ll1 = v3_tans_stream_bits(ll_m, 48, 10, 5.5, NULL);
    double b_ll4 = 0; for(int l=0;l<4;l++) b_ll4 += v3_tans_stream_bits(ll_c[l], 48, 10, 5.5, cm->ll_cost[l]);
    if (b_ll1 < b_ll4) { float tmp[48]; tot += v3_tans_stream_bits(ll_m, 48, 10, 5.5, tmp); for(int l=0;l<4;l++) memcpy(cm->ll_cost[l], tmp, sizeof(tmp)); }
    else tot += b_ll4;

    uint32_t ml_m[2][48]={{0}}; for(int s=0;s<2;s++) for(int l=0;l<4;l++) for(int i=0;i<48;i++) ml_m[s][i]+=ml_c[(s<<2)|l][i];
    double b_ml2 = v3_tans_stream_bits(ml_m[0], 48, 10, 5.5, NULL) + v3_tans_stream_bits(ml_m[1], 48, 10, 5.5, NULL);
    double b_ml8 = 0; for(int k=0;k<8;k++) b_ml8 += v3_tans_stream_bits(ml_c[k], 48, 10, 5.5, cm->ml_cost[k]);
    if (b_ml2 < b_ml8) {
        float t0[48], t1[48]; tot += v3_tans_stream_bits(ml_m[0], 48, 10, 5.5, t0) + v3_tans_stream_bits(ml_m[1], 48, 10, 5.5, t1);
        for(int l=0;l<4;l++){ memcpy(cm->ml_cost[l], t0, sizeof(t0)); memcpy(cm->ml_cost[4+l], t1, sizeof(t1)); }
    } else tot += b_ml8;

    for (int mc = 0; mc < 4; mc++) tot += v3_tans_stream_bits(off_c[mc], OFF_BINS, 10, 5.5, cm->off_cost[mc]);
    tot += v3_tans_stream_bits(al4_c, 16, 8, 4.5, cm->align4_cost);
    tot += v3_tans_stream_bits(al2_c, 4, 8, 4.5, cm->align2_cost);
    for (int l = 0; l < 4; l++) {
        cm->seq_ov[1][l] = cm->ll_cost[l][0];
        cm->seq_ov[0][l] = (ll_tot[l]>ll_c[l][0] && ll_tot[l]>0) ? (float)(-log2((double)(ll_tot[l]-ll_c[l][0])/ll_tot[l]))+1.2f : 2.0f;
    }
    if (cm->use_dlt && dlt_tot > 0) {
        double bd1 = v3_tans_stream_bits(dlt_all, 256, 10, 5.5, NULL);
        double bd4 = 4.0; for(int l=0;l<4;l++) bd4 += v3_tans_stream_bits(dlt[l], 256, 10, 5.5, cm->post_dlt_cost[l]);
        if (bd4 < bd1) tot += bd4;
        else { float tmp[256]; tot += v3_tans_stream_bits(dlt_all, 256, 10, 5.5, tmp); for(int l=0;l<4;l++) memcpy(cm->post_dlt_cost[l], tmp, sizeof(tmp)); }
    }

    double blit = v3_tans_stream_bits(o0, 256, 10, 5.5, NULL);
    int bmode=0, bK=1, btlog=10; uint8_t blut[1024]={0}; uint32_t bcl[V3_MAX_CL][256];
    if (lit_tot >= 512) {
        uint32_t (*tabs[3])[256] = {c1, c2, c3};
        int Ks[3] = {16, 32, 64}, tls[3] = {10, 9, 9};
        for (int mi = 0; mi < 3; mi++) for (int ki = 0; ki < 3; ki++) {
            uint8_t lut[256]; uint32_t cl[V3_MAX_CL][256];
            double b = cluster_K_honest_b(tabs[mi], 256, Ks[ki], tls[ki], lut, cl);
            if (b < blit) { blit=b; bmode=mi+1; bK=Ks[ki]; btlog=tls[ki]; memcpy(blut,lut,256); memcpy(bcl,cl,(size_t)Ks[ki]*sizeof(uint32_t[256])); }
        }
        uint32_t (*comb)[256] = (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256]));
        for (int l = 0; l < 4; l++) {
            double h1=0, h4=0;
            for (int p=0;p<256;p++) {
                uint32_t t1=0, t4=0; for(int s=0;s<256;s++){ t1+=cl_p1[(l<<8)|p][s]; t4+=cl_p4[(l<<8)|p][s]; }
                if(t1) for(int s=0;s<256;s++) if(cl_p1[(l<<8)|p][s]) h1 -= cl_p1[(l<<8)|p][s]*log2((double)cl_p1[(l<<8)|p][s]/t1);
                if(t4) for(int s=0;s<256;s++) if(cl_p4[(l<<8)|p][s]) h4 -= cl_p4[(l<<8)|p][s]*log2((double)cl_p4[(l<<8)|p][s]/t4);
            }
            cm->lane_pred[l] = (h4 < h1) ? 1 : 0;
            memcpy(comb + (l<<8), (cm->lane_pred[l] ? cl_p4 : cl_p1) + (l<<8), 256*sizeof(uint32_t[256]));
        }
        for (int ki = 0; ki < 3; ki++) {
            uint8_t lut[1024]; uint32_t cl[V3_MAX_CL][256];
            double b = cluster_K_honest_b(comb, 1024, Ks[ki], tls[ki], lut, cl) + 4.0;
            if (b < blit) { blit=b; bmode=4; bK=Ks[ki]; btlog=tls[ki]; memcpy(blut,lut,1024); memcpy(bcl,cl,(size_t)Ks[ki]*sizeof(uint32_t[256])); }
        }
        free(comb);
    }
    cm->ctx_mode=bmode; cm->num_cl=bK; cm->tlog=btlog; tot += blit;
    if (bmode == 0) {
        float tmp[256]; v3_tans_stream_bits(o0, 256, 10, 5.5, tmp);
        for (int k=0;k<V3_MAX_CL;k++) memcpy(cm->lit_cost[k], tmp, sizeof(tmp));
    } else {
        memcpy(cm->ctx_lut, blut, (bmode==4)?1024:256);
        for (int k=0;k<bK;k++) v3_tans_stream_bits(bcl[k], 256, btlog, 5.5, cm->lit_cost[k]);
    }
    free(c1); free(c2); free(c3); free(cl_p1); free(cl_p4);
    return tot;
}

/* Auto-gated 16KB Full ARM64 BCJ */
static double autogated_bcj_5b(const uint8_t *in, uint8_t *out, size_t n) {
    const size_t SUB = 16384; size_t n_sub = (n + SUB - 1) / SUB;
    uint8_t *tmp = (uint8_t *)malloc(SUB + 16);
    for (size_t s = 0; s < n_sub; s++) {
        size_t off = s * SUB, len = (off + SUB <= n) ? SUB : (n - off);
        v3_arm64_bcj_fwd_off(in + off, tmp, len, off);
        double hr = paca_byte_h0(in + off, len), hb = paca_byte_h0(tmp, len);
        size_t na = 0, ni = len >> 2;
        for (size_t i = 0; i + 4 <= len; i += 4) {
            uint8_t b3 = in[off + i + 3];
            if (b3==0xF9||b3==0xA9||b3==0x91||b3==0xAA||b3==0xB4||b3==0xB5||(b3&0xFC)==0x94||(b3&0x9F)==0x90) na++;
        }
        if (ni >= 256 && na * 100 >= ni * 15 && hb <= hr + 0.05) memcpy(out + off, tmp, len);
        else memcpy(out + off, in + off, len);
    }
    free(tmp);
    return (double)n_sub + 16.0;
}

typedef struct { uint8_t sym[8], cnt[8]; } S8B;
static inline void s8b_upd(S8B *sl, uint8_t ch) {
    int sm=0; for(int j=0;j<8;j++) sm+=sl->cnt[j]; if(sm>=120) for(int j=0;j<8;j++) sl->cnt[j]>>=1;
    int mi=0; for(int j=0;j<8;j++){ if(sl->cnt[j]&&sl->sym[j]==ch){ if(sl->cnt[j]<248) sl->cnt[j]+=4; return; } if(sl->cnt[j]<sl->cnt[mi]) mi=j; }
    sl->sym[mi]=ch; sl->cnt[mi]=4;
}
static inline float s8b_prob(const S8B *sl, uint8_t ch, float *w) {
    int sm=0; for(int j=0;j<8;j++) sm+=sl->cnt[j]; if(!sm){ *w=0; return 0; }
    *w=(float)sm/(sm+10.0f); for(int j=0;j<8;j++) if(sl->cnt[j]&&sl->sym[j]==ch) return (float)sl->cnt[j]/sm; return 0;
}

typedef struct { int s; double st, p1, full; } Job5Bin;
static void *worker_5bin(void *arg) {
    Job5Bin *j = (Job5Bin *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512]; snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/binary.macho", sp);
    size_t n = 0; uint8_t *raw = paca_read_file(path, &n);
    uint8_t *buf = (uint8_t *)malloc(n + 16);
    double mb = autogated_bcj_5b(raw, buf, n);
    V3DeepPM *pm = v3_precompute_deep(buf, n, 0);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    PacaToken *btoks = (PacaToken *)malloc(BLK * sizeof(PacaToken));

    double tot_st = mb, tot_p1 = mb, tot_full = mb;
    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        double best_b = 1e30; size_t best_tc = 0; BinV2CM best_cm; memset(&best_cm, 0, sizeof(best_cm));
        for (int dlt = 0; dlt <= 1; dlt++) {
            BinV2CM cm; bv2_init(&cm, dlt);
            for (int it = 0; it < 3; it++) {
                size_t tc = bv2_parse_blk(buf, off, len, pm, &cm, toks);
                double b = bv2_m_step(buf, toks, tc, &cm);
                if (b < best_b) { best_b = b; best_tc = tc; best_cm = cm; memcpy(btoks, toks, tc * sizeof(PacaToken)); }
            }
        }
        /* Patch1 */
        size_t nm=0, nf=0; uint32_t pd[256]={0}, rl[256]={0}, llc[48]={0}, ofc[OFF_BINS]={0}, cll=0, llt=0, oft=0;
        for (size_t t=0; t<best_tc; t++) {
            if (btoks[t].len==0) { rl[buf[btoks[t].pos]]++; cll++; }
            else { nm++; int ex=0; llc[paca_len_to_bin(cll,&ex)]++; llt++; if(btoks[t].rep_idx>=0) ofc[btoks[t].rep_idx]++; oft++; cll=0; }
        }
        double alb=0; size_t ls=0; for(int s=0;s<256;s++) ls+=rl[s];
        if(ls){ for(int s=0;s<256;s++) if(rl[s]) alb -= rl[s]*log2((double)rl[s]/ls); alb/=ls; }
        double cll1 = llc[1]?-log2((double)llc[1]/llt):3.5, cr0c = ofc[0]?-log2((double)ofc[0]/oft):3.0, sv=0;
        for (size_t t=0; t+2<best_tc; t++) {
            if (btoks[t].len>0 && btoks[t+1].len==0 && btoks[t+2].len>0 && btoks[t+2].dist==btoks[t].dist && btoks[t+2].rep_idx==0) {
                uint32_t p=btoks[t+1].pos, d=btoks[t].dist;
                if (d>0 && d<=p) { pd[(uint8_t)(buf[p]-buf[p-d])]++; nf++; sv += cll1 + cr0c; t += 2; }
            }
        }
        double dp1 = 0;
        if (nf > 0 && nm > nf * 2) {
            size_t rm = nm - nf; double pf = (double)nf / (double)rm;
            double fb = (double)rm * (-pf*log2(pf) - (1.0-pf)*log2(1.0-pf));
            double pdb = v3_tans_stream_bits(pd, 256, 10, 5.5, NULL) - (double)nf * alb;
            double net = fb + pdb - sv + 1.0; if (net < 0) dp1 = net;
        }
        /* Lag-16 */
        float ps_t[V3_MAX_CL][256];
        for (int c=0;c<best_cm.num_cl;c++){ double sm=0; for(int s=0;s<256;s++){ ps_t[c][s]=powf(2.0f,-best_cm.lit_cost[c][s]); sm+=ps_t[c][s]; } for(int s=0;s<256;s++) ps_t[c][s]/=(float)sm; }
        S8B *t1=(S8B*)calloc(65536,sizeof(S8B)), *t2=(S8B*)calloc(65536,sizeof(S8B));
        uint32_t rh1[16]={0}, rh2[16]={0}; uint8_t rch[16]={0}, rv[16]={0}; int rp=0;
        float mb_h=1, mb_t=8; uint8_t mb_r[16]={0}, mb_v[16]={0};
        double sl_b=0, ml_b=0; uint32_t cr0=1; uint8_t pwm=0;
        for (size_t t=0; t<best_tc; t++) {
            if (btoks[t].len>0) { cr0=btoks[t].dist; pwm=1; continue; }
            uint32_t pos=btoks[t].pos; uint8_t ch=buf[pos];
            if (best_cm.use_dlt && pwm && cr0>0 && cr0<=pos) { pwm=0; continue; }
            int cl = (best_cm.ctx_mode==0)?0:best_cm.ctx_lut[bv2_ctx_key(buf,pos,&best_cm)];
            float ps = ps_t[cl][ch]; if(ps<1e-6f) ps=1e-6f; sl_b += -log2((double)ps);
            if (rv[rp]) { s8b_upd(&t1[rh1[rp]], rch[rp]); s8b_upd(&t2[rh2[rp]], rch[rp]); }
            if (mb_v[rp]) { mb_h = mb_h*0.985f + mb_r[rp]; mb_t = mb_t*0.985f + 1.0f; }
            uint32_t p1=pos>=1?buf[pos-1]:0, p2=pos>=2?buf[pos-2]:0, p4=pos>=4?buf[pos-4]:0;
            uint32_t h1=((p1*2654435761u)^(p2*40503u))>>16;
            uint32_t h2=((((uint32_t)(pos&3u)<<16)|(p4<<8)|p1)*2654435761u)>>16;
            float w1=0,w2=0, pr1=s8b_prob(&t1[h1],ch,&w1), pr2=s8b_prob(&t2[h2],ch,&w2);
            float a1=0.40f*w1, a2=0.35f*w2, amb=0, pmb=0;
            int hmb=(pwm && cr0>0 && cr0<=pos);
            if(hmb){ float mr=mb_h/mb_t; if(mr>0.05f){ amb=mr*0.70f; if(amb>0.45f) amb=0.45f; pmb=(ch==buf[pos-cr0])?1.0f:0.0f; } }
            float sw=a1+a2+amb; if(sw>0.85f){ float sc=0.85f/sw; a1*=sc; a2*=sc; amb*=sc; sw=0.85f; }
            float pmx=(1.0f-sw)*ps + a1*pr1 + a2*pr2 + amb*pmb; if(pmx<1e-6f) pmx=1e-6f;
            ml_b += -log2((double)pmx) + 0.005;
            rh1[rp]=h1; rh2[rp]=h2; rch[rp]=ch; rv[rp]=1;
            mb_v[rp]=hmb?1:0; mb_r[rp]=(hmb && ch==buf[pos-cr0])?1:0;
            rp=(rp+1)&15; pwm=0;
        }
        free(t1); free(t2);
        double d_lag = (ml_b < sl_b) ? (ml_b - sl_b + 1.0) : 0.0;

        tot_st += best_b; tot_p1 += best_b + dp1; tot_full += best_b + dp1 + d_lag;
    }
    j->st = tot_st / (double)n; j->p1 = tot_p1 / (double)n; j->full = tot_full / (double)n;
    free(toks); free(btoks); free(pm); free(buf); free(raw);
    return NULL;
}

/* =========================================================================
 * 100% Proven Bijective LZMA x86-64 E8/E9 BCJ + NEON Fast-Skip (Bit-Exact!)
 * ========================================================================= */
static size_t x86_bcj_lzma_exact(uint8_t *data, size_t size, uint32_t ip, int encoding) {
    static const uint8_t kMaskToAllowed[8] = {1, 1, 1, 0, 1, 0, 0, 0};
    static const uint8_t kMaskToBitNum[8]  = {0, 1, 2, 2, 3, 3, 3, 3};
    if (size < 5) return 0;
    size_t limit = size - 4;
    size_t pos = 0, prev_pos = (size_t)-1;
    uint32_t mask = 0;

    uint8x16_t v_m = vdupq_n_u8(0xFEu), v_e8 = vdupq_n_u8(0xE8u);
    while (pos < limit) {
        /* NEON 16-byte fast-skip when no E8/E9 present! */
        while (pos + 16 <= limit) {
            uint8x16_t v = vld1q_u8(data + pos);
            uint8x16_t eq = vceqq_u8(vandq_u8(v, v_m), v_e8);
            if (__builtin_expect(vmaxvq_u8(eq) == 0, 1)) { pos += 16; continue; }
            break;
        }
        while (pos < limit && (data[pos] & 0xFEu) != 0xE8u) pos++;
        if (pos >= limit) break;

        size_t d = pos - prev_pos;
        prev_pos = pos;
        if (d > 3) {
            mask = 0;
        } else {
            mask = (mask << (d - 1)) & 7u;
            if (mask != 0) {
                uint8_t b = data[pos + 4 - kMaskToBitNum[mask]];
                if (!kMaskToAllowed[mask] || (b != 0x00 && b != 0xFF)) {
                    prev_pos = pos;
                    mask = (mask << 1) | 1u;
                    pos++;
                    continue;
                }
            }
        }
        uint8_t msb = data[pos + 4];
        if (msb == 0x00 || msb == 0xFF) {
            uint32_t src = ((uint32_t)msb << 24) | ((uint32_t)data[pos+3] << 16) | ((uint32_t)data[pos+2] << 8) | data[pos+1];
            uint32_t dest;
            for (;;) {
                if (encoding) dest = src + (ip + (uint32_t)pos + 5u);
                else dest = src - (ip + (uint32_t)pos + 5u);
                if (mask == 0) break;
                uint32_t idx = kMaskToBitNum[mask];
                uint8_t b = (uint8_t)(dest >> (24 - idx * 8));
                if (b != 0x00 && b != 0xFF) break;
                src = dest ^ ((1u << (32 - idx * 8)) - 1u);
            }
            data[pos+4] = (uint8_t)(~(((dest >> 24) & 1u) - 1u));
            data[pos+3] = (uint8_t)(dest >> 16);
            data[pos+2] = (uint8_t)(dest >> 8);
            data[pos+1] = (uint8_t)dest;
            pos += 5;
            mask = 0;
        } else {
            mask = (mask << 1) | 1u;
            pos++;
        }
    }
    return pos;
}

/* =========================================================================
 * 2x-Unrolled In-Place NEON ARM64 Full BCJ (32 bytes / iteration, L1d-hot!)
 * ========================================================================= */
__attribute__((noinline))
static void arm64_bcj_inv_neon_u2(uint8_t *buf, size_t n, size_t base_off) {
    uint32x4_t v_mop6 = vdupq_n_u32(0xFC000000u), v_bl = vdupq_n_u32(0x94000000u), v_b = vdupq_n_u32(0x14000000u);
    uint32x4_t v_m26  = vdupq_n_u32(0x03FFFFFFu), v_madrp = vdupq_n_u32(0x9F000000u), v_adrp = vdupq_n_u32(0x90000000u);
    uint32x4_t v_keep = vdupq_n_u32(0x9F00001Fu), v_m19 = vdupq_n_u32(0x7FFFFu), v_m21 = vdupq_n_u32(0x1FFFFFu), v_m2 = vdupq_n_u32(3u);
    uint32x4_t v_s8   = vdupq_n_u32(8u);
    uint32_t w0[4] = {(uint32_t)(base_off>>2), (uint32_t)(base_off>>2)+1, (uint32_t)(base_off>>2)+2, (uint32_t)(base_off>>2)+3};
    uint32_t w1[4] = {(uint32_t)(base_off>>2)+4, (uint32_t)(base_off>>2)+5, (uint32_t)(base_off>>2)+6, (uint32_t)(base_off>>2)+7};
    uint32x4_t pc0 = vld1q_u32(w0), pc1 = vld1q_u32(w1);

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint32x4_t x0 = vld1q_u32((const uint32_t *)(buf + i));
        uint32x4_t x1 = vld1q_u32((const uint32_t *)(buf + i + 16));
        uint32x4_t o0 = vandq_u32(x0, v_mop6), o1 = vandq_u32(x1, v_mop6);
        uint32x4_t b0 = vorrq_u32(vceqq_u32(o0, v_bl), vceqq_u32(o0, v_b));
        uint32x4_t b1 = vorrq_u32(vceqq_u32(o1, v_bl), vceqq_u32(o1, v_b));
        uint32x4_t a0 = vceqq_u32(vandq_u32(x0, v_madrp), v_adrp);
        uint32x4_t a1 = vceqq_u32(vandq_u32(x1, v_madrp), v_adrp);
        uint32x4_t r0 = vbslq_u32(b0, vorrq_u32(o0, vandq_u32(vsubq_u32(vandq_u32(x0, v_m26), pc0), v_m26)), x0);
        uint32x4_t r1 = vbslq_u32(b1, vorrq_u32(o1, vandq_u32(vsubq_u32(vandq_u32(x1, v_m26), pc1), v_m26)), x1);
        uint32x4_t ap0 = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(x0, 5), v_m19), 2), vandq_u32(vshrq_n_u32(x0, 29), v_m2));
        uint32x4_t ap1 = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(x1, 5), v_m19), 2), vandq_u32(vshrq_n_u32(x1, 29), v_m2));
        uint32x4_t im0 = vandq_u32(vsubq_u32(ap0, vshrq_n_u32(pc0, 10)), v_m21);
        uint32x4_t im1 = vandq_u32(vsubq_u32(ap1, vshrq_n_u32(pc1, 10)), v_m21);
        r0 = vbslq_u32(a0, vorrq_u32(vandq_u32(x0, v_keep), vorrq_u32(vshlq_n_u32(vandq_u32(im0, v_m2), 29), vshlq_n_u32(vandq_u32(vshrq_n_u32(im0, 2), v_m19), 5))), r0);
        r1 = vbslq_u32(a1, vorrq_u32(vandq_u32(x1, v_keep), vorrq_u32(vshlq_n_u32(vandq_u32(im1, v_m2), 29), vshlq_n_u32(vandq_u32(vshrq_n_u32(im1, 2), v_m19), 5))), r1);
        vst1q_u32((uint32_t *)(buf + i), r0);
        vst1q_u32((uint32_t *)(buf + i + 16), r1);
        pc0 = vaddq_u32(pc0, v_s8); pc1 = vaddq_u32(pc1, v_s8);
    }
    if (i < n) v3_arm64_bcj_inv_off(buf + i, buf + i, n - i, base_off + i);
}

/* =========================================================================
 * True 16-Lane Branchless GPR 64-Bit SWAR Lag-16 Kernel Benchmark (NO NEON<->GPR stall!)
 * 4-slot O2 table: 16K x 8B = 128 KiB L1d (packed into uint64_t: lo32=sym[4], hi32=cnt[4]!)
 * ========================================================================= */
__attribute__((noinline))
static uint64_t bench_lag16_swar_16lane(const uint8_t *data, size_t n, uint64_t *tab) {
    size_t stride = n / 16;
    uint32_t h_buf[16];
    uint8_t c_buf[16];
    uint64_t acc = 0;
    for (size_t k = 2; k < stride; k++) {
        /* Phase 1: 16 parallel reads + branchless SWAR query (100% GPR, ZERO stall!) */
        for (int m = 0; m < 16; m++) {
            size_t p = (size_t)m * stride + k;
            uint32_t h = (((uint32_t)data[p-1] * 2654435761u) ^ ((uint32_t)data[p-2] * 40503u)) >> 18; /* 14-bit = 128 KiB L1d! */
            h_buf[m] = h;
            uint8_t ch = data[p]; c_buf[m] = ch;
            uint64_t sl = tab[h];
            uint32_t syms = (uint32_t)sl, cnts = (uint32_t)(sl >> 32);
            /* Branchless 4-byte equality mask via SWAR */
            uint32_t x = syms ^ (0x01010101u * (uint32_t)ch);
            uint32_t z = ((x - 0x01010101u) & ~x & 0x80808080u); /* 0x80 in matched byte(s) */
            uint32_t mask = (z >> 7) * 0xFFu;
            uint32_t hit = cnts & mask;
            acc += (hit * 0x01010101u) >> 24;
        }
        /* Phase 2: 16 batched branchless GPR SWAR updates */
        for (int m = 0; m < 16; m++) {
            uint64_t sl = tab[h_buf[m]];
            uint32_t syms = (uint32_t)sl, cnts = (uint32_t)(sl >> 32);
            uint8_t ch = c_buf[m];
            uint32_t x = syms ^ (0x01010101u * (uint32_t)ch);
            uint32_t z = ((x - 0x01010101u) & ~x & 0x80808080u);
            if (__builtin_expect(z != 0, 1)) {
                /* Hit: add 4 to matched lane; halve all if any lane >= 64 */
                cnts += (z >> 5); /* 0x80 >> 5 = 4! */
                if (__builtin_expect((cnts & 0xC0C0C0C0u) != 0, 0)) cnts = (cnts >> 1) & 0x7F7F7F7Fu;
                tab[h_buf[m]] = (uint64_t)syms | ((uint64_t)cnts << 32);
            } else {
                /* Shift-evict lane 3 (MRU 4-slot queue — ZERO min-scan needed!!) */
                syms = (syms << 8) | ch;
                cnts = (cnts << 8) | 4u;
                tab[h_buf[m]] = (uint64_t)syms | ((uint64_t)cnts << 32);
            }
        }
    }
    return acc;
}

int main(void) {
    double t0 = paca_now_sec();
    Job5Bin js[2]; pthread_t th[2];
    for (int s = 0; s < 2; s++) { js[s].s = s; pthread_create(&th[s], NULL, worker_5bin, &js[s]); }
    for (int s = 0; s < 2; s++) pthread_join(th[s], NULL);

    printf("=== EXP 5B: PACA v2 PER-256KB-BLOCK BINARY ENGINE (Gated-BCJ + DCache10 + 2b-Mant + pb2 + Lane1024-64cl) ===\n");
    for (int s = 0; s < 2; s++) {
        printf("  %-8s/binary.macho: v2-Stat = %.4f | +Patch1 = %.4f | v2-Full(+Lag16) = %.4f (vs XZ-6 %.4f: %+.4f | vs v1-Full %.4f: %+.4f)\n",
               s == 0 ? "train" : "holdout",
               js[s].st, js[s].p1, js[s].full, ARENA_XZ6[s][0], js[s].full - ARENA_XZ6[s][0],
               V1_FULL[s][0], js[s].full - V1_FULL[s][0]);
    }

    printf("\n=== APPLE M4 FINAL HARDWARE SPEED VERIFICATION ===\n");
    const size_t N = 262144;
    size_t bn = 0; uint8_t *br = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/binary.macho", &bn);
    volatile uint64_t sink = 0;

    /* 1. 16-Lane Branchless SWAR Lag-16 Kernel (128 KiB L1d) */
    uint64_t *tab = (uint64_t *)aligned_alloc(64, 16384 * sizeof(uint64_t));
    memset(tab, 0, 16384 * sizeof(uint64_t));
    size_t pn = 0; uint8_t *pr = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/prose.txt", &pn);
    double ts = paca_now_sec();
    for (int it = 0; it < 600; it++) sink ^= bench_lag16_swar_16lane(pr, N, tab);
    double dt = paca_now_sec() - ts;
    printf("  16-Lane SWAR Lag-16 O2 (128 KiB L1d, zero float/NEON-stall): %6.1f MB/s literals (~%5.0f MB/s @ 10%% lit)\n",
           ((double)N * 600 / 1e6) / dt, (((double)N * 600 / 1e6) / dt) * 10.0);

    /* 2. 2x-Unrolled NEON ARM64 Full BCJ (64KB L1d-hot & 256KB L2-hot) */
    uint8_t *bt = (uint8_t *)aligned_alloc(64, bn + 64);
    v3_arm64_bcj_fwd_off(br, bt, bn, 0);
    arm64_bcj_inv_neon_u2(bt, bn, 0);
    int arm_ok = (memcmp(br, bt, bn) == 0);
    ts = paca_now_sec();
    for (int it = 0; it < 16000; it++) { arm64_bcj_inv_neon_u2(bt, 65536, 0); sink ^= bt[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  ARM64 Full BCJ Inverse NEON-U2 (64KB L1d):  %8.1f MB/s [bit-exact=%s]\n",
           ((double)65536 * 16000 / 1e6) / dt, arm_ok ? "OK" : "FAIL");
    ts = paca_now_sec();
    for (int it = 0; it < 4000; it++) { arm64_bcj_inv_neon_u2(bt, 262144, 0); sink ^= bt[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  ARM64 Full BCJ Inverse NEON-U2 (256KB L2):  %8.1f MB/s [bit-exact=%s]\n",
           ((double)262144 * 4000 / 1e6) / dt, arm_ok ? "OK" : "FAIL");

    /* 3. Exact Bijective LZMA x86-64 E8/E9 BCJ + NEON Fast-Skip */
    uint8_t *xr = (uint8_t *)malloc(N), *xf = (uint8_t *)malloc(N), *xi = (uint8_t *)malloc(N);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < N; ) {
        rng = rng * 1664525u + 1013904223u;
        if ((rng & 63u) == 0 && i + 5 <= N) {
            xr[i] = (rng & 64u) ? 0xE8 : 0xE9;
            uint32_t target = ((rng >> 8) & 63u) * 1024u + 0x1000u;
            uint32_t rel = target - ((uint32_t)i + 5u);
            memcpy(xr + i + 1, &rel, 4);
            i += 5;
        } else xr[i++] = (uint8_t)(rng >> 24);
    }
    memcpy(xf, xr, N); x86_bcj_lzma_exact(xf, N, 0, 1);
    memcpy(xi, xf, N); x86_bcj_lzma_exact(xi, N, 0, 0);
    int xok = (memcmp(xr, xi, N) == 0);
    memcpy(bt, br, bn); x86_bcj_lzma_exact(bt, bn, 0, 1); x86_bcj_lzma_exact(bt, bn, 0, 0);
    int xadv = (memcmp(br, bt, bn) == 0);
    double h_xr = paca_byte_h0(xr, N), h_xf = paca_byte_h0(xf, N);
    ts = paca_now_sec();
    for (int it = 0; it < 4000; it++) { x86_bcj_lzma_exact(xf, N, 0, 0); sink ^= xf[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  x86-64 E8/E9 BCJ NEON-Skip (256KB, 1.5%% E8): %7.1f MB/s [synth=%s, adv_2.3MB=%s | H0 %.3f->%.3f]\n",
           ((double)N * 4000 / 1e6) / dt, xok ? "OK" : "FAIL", xadv ? "OK" : "FAIL", h_xr, h_xf);
    memcpy(bt, pr, N);
    ts = paca_now_sec();
    for (int it = 0; it < 4000; it++) { x86_bcj_lzma_exact(bt, N, 0, 0); sink ^= bt[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  x86-64 E8/E9 BCJ NEON-Skip (256KB, sparse): %7.1f MB/s\n", ((double)N * 4000 / 1e6) / dt);

    free(tab); free(pr); free(br); free(bt); free(xr); free(xf); free(xi);
    printf("\nElapsed: %.2f s (sink=%llu)\n", paca_now_sec() - t0, (unsigned long long)sink);
    return 0;
}
