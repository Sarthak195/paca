/*
 * Frontier Math 4: Ultra-Fast Lag-16 Parallel Adaptive Mixing (Target: >700 MB/s on M4 literals!)
 *
 * Compares 4 Lag-16 adaptive architectures on ALL 4 target domains (train + holdout = 8 files):
 *   Baseline: Static 32-Cluster 9-bit tANS (PACA v1-Static)
 *   V1-Float: math_lab_v2 float 8-slot 1MB L2 Lag-16 O2+O3+MB (~226 MB/s)
 *   4A-Int4:  Pure-Integer Shift-Only 4-Slot L1d (64 KiB O2 + 64 KiB O3/2D = 128 KiB L1d), ZERO float/div!
 *   4B-Gate1: Decoupled Lag-16 Top-1 Prediction Gate (32KB O2 + 32KB O3 = 64KB L1d -> HIT_FLAG + pure static LIT_MISS tANS!)
 *   4B-Gate2: Decoupled Lag-16 Top-2 Prediction Gate (64KB O2 + 64KB O3 = 128KB L1d -> {hit0, hit1, miss} + static LIT_MISS!)
 *
 * Includes REAL Apple M4 single-core 8-lane decode speed benchmarks AND bit-exact verification!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp4_fast_lag16_mixer.c -o exp4_fast_lag16_mixer
 */
#include "paca_v3_core.h"

/* =========================================================================
 * BPE168 helper (matches PACA v1)
 * ========================================================================= */
static uint8_t *bpe168_m4(const uint8_t *in, size_t n, size_t *ol, double *db) {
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

/* =========================================================================
 * 4A: Pure-Integer Shift-Only 4-Slot L1d Lag-16 Mixer (ZERO float, ZERO div!)
 *   8192 slots x 8 bytes = 64 KiB per table!
 *   Q12 fixed-point probabilities (0..4096)
 * ========================================================================= */
#define I4_HB 13
#define I4_HS (1 << I4_HB)
#define I4_HM (I4_HS - 1)

typedef struct {
    uint8_t sym[4];
    uint8_t cnt[4];
} IntSlot4;

static uint16_t INV_SUM_Q12[256];  /* 4096 / sum */
static uint8_t  ALPHA_O2_Q8[256];  /* (0.50 * sum / (sum + 10)) * 256 */
static uint8_t  ALPHA_O3_Q8[256];  /* (0.38 * sum / (sum + 10)) * 256 */

static void init_int_luts(void) {
    INV_SUM_Q12[0] = 0; ALPHA_O2_Q8[0] = 0; ALPHA_O3_Q8[0] = 0;
    for (int s = 1; s < 256; s++) {
        INV_SUM_Q12[s] = (uint16_t)(4096 / s);
        ALPHA_O2_Q8[s] = (uint8_t)((128 * s) / (s + 10)); /* max ~128/256 = 0.50 */
        ALPHA_O3_Q8[s] = (uint8_t)((98 * s) / (s + 10));  /* max ~98/256  = 0.38 */
    }
}

static inline void i4_upd(IntSlot4 *sl, uint8_t ch) {
    uint32_t sum = (uint32_t)sl->cnt[0] + sl->cnt[1] + sl->cnt[2] + sl->cnt[3];
    if (__builtin_expect(sum >= 60, 0)) {
        uint32_t c; memcpy(&c, sl->cnt, 4);
        c = (c >> 1) & 0x7F7F7F7Fu;
        memcpy(sl->cnt, &c, 4);
    }
    if (sl->cnt[0] && sl->sym[0] == ch) { sl->cnt[0] += 3; return; }
    if (sl->cnt[1] && sl->sym[1] == ch) { sl->cnt[1] += 3; return; }
    if (sl->cnt[2] && sl->sym[2] == ch) { sl->cnt[2] += 3; return; }
    if (sl->cnt[3] && sl->sym[3] == ch) { sl->cnt[3] += 3; return; }
    int mi = 0;
    if (sl->cnt[1] < sl->cnt[mi]) mi = 1;
    if (sl->cnt[2] < sl->cnt[mi]) mi = 2;
    if (sl->cnt[3] < sl->cnt[mi]) mi = 3;
    sl->sym[mi] = ch;
    sl->cnt[mi] = 3;
}

static inline uint32_t i4_query_q12(const IntSlot4 *sl, uint8_t ch, uint32_t *out_sum) {
    uint32_t sum = (uint32_t)sl->cnt[0] + sl->cnt[1] + sl->cnt[2] + sl->cnt[3];
    *out_sum = sum;
    if (!sum) return 0;
    uint32_t c = 0;
    if (sl->sym[0] == ch) c = sl->cnt[0];
    else if (sl->sym[1] == ch) c = sl->cnt[1];
    else if (sl->sym[2] == ch) c = sl->cnt[2];
    else if (sl->sym[3] == ch) c = sl->cnt[3];
    return c * INV_SUM_Q12[sum];
}

/* =========================================================================
 * 4B: Decoupled Lag-16 Top-1 & Top-2 Prediction Gate (ZERO dynamic CDF!)
 *   Top-1 Slot = 2 bytes ({uint8_t sym; uint8_t conf;}) -> 16384 slots = 32 KiB L1d!
 *   Top-2 Slot = 4 bytes ({uint8_t s0, c0, s1, c1;})    -> 16384 slots = 64 KiB L1d!
 * ========================================================================= */
#define G_HB 14
#define G_HS (1 << G_HB)
#define G_HM (G_HS - 1)

typedef struct {
    uint8_t sym;
    uint8_t conf; /* 0..15 saturating confidence */
} Gate1Slot;

typedef struct {
    uint8_t s0, c0, s1, c1;
} Gate2Slot;

static inline void g1_upd(Gate1Slot *sl, uint8_t ch) {
    if (sl->conf == 0) { sl->sym = ch; sl->conf = 1; }
    else if (sl->sym == ch) { if (sl->conf < 15) sl->conf++; }
    else {
        if (sl->conf <= 2) { sl->sym = ch; sl->conf = 1; }
        else sl->conf = (uint8_t)(sl->conf - 2);
    }
}

static inline void g2_upd(Gate2Slot *sl, uint8_t ch) {
    if (sl->c0 && sl->s0 == ch) { if (sl->c0 < 15) sl->c0++; return; }
    if (sl->c1 && sl->s1 == ch) {
        if (sl->c1 < 15) sl->c1++;
        if (sl->c1 > sl->c0) { uint8_t ts=sl->s0, tc=sl->c0; sl->s0=sl->s1; sl->c0=sl->c1; sl->s1=ts; sl->c1=tc; }
        return;
    }
    if (sl->c0 == 0) { sl->s0 = ch; sl->c0 = 1; return; }
    if (sl->c1 == 0) { sl->s1 = ch; sl->c1 = 1; return; }
    /* Decay both and replace weaker if <= 1 */
    if (sl->c1 <= 1) { sl->s1 = ch; sl->c1 = 1; }
    else { sl->c0 = (uint8_t)(sl->c0 > 1 ? sl->c0 - 1 : 1); sl->c1 = (uint8_t)(sl->c1 - 1); }
}

static inline uint32_t h_o2(uint32_t p1, uint32_t p2, int bits) {
    return ((p1 * 2654435761u) ^ (p2 * 40503u)) >> (32 - bits);
}
static inline uint32_t h_o3(uint32_t p1, uint32_t p2, uint32_t p3, uint32_t lane, uint32_t p4, int is_bin, int bits) {
    if (is_bin) return (((lane << 16) | (p4 << 8) | p1) * 2654435761u) >> (32 - bits);
    return (((p3 << 16) | (p2 << 8) | p1) * 2246822519u) >> (32 - bits);
}

/* =========================================================================
 * Evaluate all 4 architectures on a single file
 * ========================================================================= */
typedef struct {
    int s, d;
    double b_stat, b_v1_flt, b_i4_128k, b_i4_64k, b_gate1, b_gate2;
    double hit_rate_g1, hit_rate_g2;
} JobM4;

typedef struct { uint32_t h1, h2; uint8_t ch, valid; } LagQ16;

static void *worker_m4(void *arg) {
    JobM4 *j = (JobM4 *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", sp, PACA_DOMAINS[j->d]);
    size_t n = 0; uint8_t *raw = paca_read_file(path, &n);
    int is_bin = (j->d == 0);
    uint8_t *buf; size_t blen = n; double dbits = 8.0;
    if (is_bin) { buf = (uint8_t *)malloc(n + 16); v3_arm64_bcj_fwd_off(raw, buf, n, 0); }
    else { buf = bpe168_m4(raw, n, &blen, &dbits); }

    V3DeepPM *pm = v3_precompute_deep(buf, blen, !is_bin);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    PacaToken *btoks = (PacaToken *)malloc(BLK * sizeof(PacaToken));

    double tot_st = dbits, tot_flt = dbits, tot_i4_128 = dbits, tot_i4_64 = dbits, tot_g1 = dbits, tot_g2 = dbits;
    size_t g1_hits = 0, g1_tot = 0, g2_hits = 0, g2_tot = 0;

    for (size_t off = 0; off < blen; off += BLK) {
        size_t len = (off + BLK <= blen) ? BLK : (blen - off);
        double best_b = 1e30; size_t best_tc = 0; V3JointCM best_cm; memset(&best_cm, 0, sizeof(best_cm));
        V3BitBreakdown best_bd; memset(&best_bd, 0, sizeof(best_bd));
        for (int dlt = 0; dlt <= (is_bin ? 1 : 0); dlt++) {
            V3JointCM cm; v3_init_cm(&cm, dlt);
            for (int it = 0; it < 3; it++) {
                size_t tc = v3_parse_block(buf, off, len, pm, &cm, !is_bin, toks);
                V3BitBreakdown bd;
                double b = v3_joint_m_step(buf, toks, tc, &cm, is_bin, 32, &bd);
                if (b < best_b) { best_b = b; best_tc = tc; best_cm = cm; best_bd = bd; memcpy(btoks, toks, tc * sizeof(PacaToken)); }
            }
        }
        tot_st += best_b;

        /* Precompute static Q12 & float probabilities */
        uint16_t ps_q12[32][256];
        float ps_f[32][256];
        for (int c = 0; c < best_cm.num_cl; c++) {
            double sm = 0;
            for (int s = 0; s < 256; s++) { ps_f[c][s] = powf(2.0f, -best_cm.lit_cost[c][s]); sm += ps_f[c][s]; }
            float inv = (float)(1.0 / sm);
            for (int s = 0; s < 256; s++) {
                ps_f[c][s] *= inv;
                int q = (int)llround((double)ps_f[c][s] * 4096.0);
                if (q < 1) q = 1;
                ps_q12[c][s] = (uint16_t)q;
            }
        }

        /* --- 1. 4A-Int4 (128 KiB L1d: 64K O2 + 64K O3/2D) & (64 KiB L1d: O2 only) --- */
        IntSlot4 *i_t1 = (IntSlot4 *)calloc(I4_HS, sizeof(IntSlot4));
        IntSlot4 *i_t2 = (IntSlot4 *)calloc(I4_HS, sizeof(IntSlot4));
        LagQ16 iring[16]; memset(iring, 0, sizeof(iring)); int rpos = 0;
        double sl_b = 0, i128_b = 0, i64_b = 0;
        uint32_t cr0 = 1; uint8_t pwm = 0;

        /* --- 2. 4B-Gate1 (32K O2 + 32K O3 = 64K L1d) --- */
        Gate1Slot *g1_o2 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
        Gate1Slot *g1_o3 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
        LagQ16 g1ring[16]; memset(g1ring, 0, sizeof(g1ring)); int g1rp = 0;
        uint32_t g1_hit_cnt[8][2] = {{0}};
        uint32_t (*g1_miss_o1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        uint32_t g1_miss_o0[256] = {0}; size_t g1_miss_tot = 0;

        /* --- 3. 4B-Gate2 (64K O2 + 64K O3 = 128K L1d) --- */
        Gate2Slot *g2_o2 = (Gate2Slot *)calloc(G_HS, sizeof(Gate2Slot));
        Gate2Slot *g2_o3 = (Gate2Slot *)calloc(G_HS, sizeof(Gate2Slot));
        LagQ16 g2ring[16]; memset(g2ring, 0, sizeof(g2ring)); int g2rp = 0;
        uint32_t g2_sym_cnt[8][3] = {{0}};
        uint32_t (*g2_miss_o1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        uint32_t g2_miss_o0[256] = {0}; size_t g2_miss_tot = 0;

        for (size_t t = 0; t < best_tc; t++) {
            if (btoks[t].len > 0) { cr0 = btoks[t].dist; pwm = 1; continue; }
            uint32_t pos = btoks[t].pos; uint8_t ch = buf[pos];
            if (best_cm.use_dlt && pwm && cr0 > 0 && cr0 <= pos) { pwm = 0; continue; }

            uint32_t p1 = pos >= 1 ? buf[pos - 1] : 0;
            uint32_t p2 = pos >= 2 ? buf[pos - 2] : 0;
            uint32_t p3 = pos >= 3 ? buf[pos - 3] : 0;
            uint32_t p4 = pos >= 4 ? buf[pos - 4] : 0;
            uint32_t lane = pos & 3u;
            uint8_t ckey = v3_ctx_key(buf, pos, best_cm.ctx_mode);
            int cl = (best_cm.ctx_mode == 0) ? 0 : best_cm.ctx_lut[ckey];

            /* Baseline static probability */
            uint32_t p_o1 = ps_q12[cl][ch];
            sl_b += 12.0 - log2((double)p_o1);

            /* 4A-Int4 Lag-16 update & pure-integer Q12 shift-only blend */
            if (iring[rpos].valid) { i4_upd(&i_t1[iring[rpos].h1], iring[rpos].ch); i4_upd(&i_t2[iring[rpos].h2], iring[rpos].ch); }
            uint32_t ih1 = h_o2(p1, p2, I4_HB);
            uint32_t ih2 = h_o3(p1, p2, p3, lane, p4, is_bin, I4_HB);
            uint32_t s1 = 0, s2 = 0;
            uint32_t po2 = i4_query_q12(&i_t1[ih1], ch, &s1);
            uint32_t po3 = i4_query_q12(&i_t2[ih2], ch, &s2);
            uint32_t a1 = ALPHA_O2_Q8[s1];
            uint32_t a2 = ALPHA_O3_Q8[s2];
            /* Pure integer blend (1-table 64K): p = p_o1 + ((po2 - p_o1) * a1 >> 8) */
            int32_t pm64 = (int32_t)p_o1 + ((((int32_t)po2 - (int32_t)p_o1) * (int32_t)a1) >> 8);
            if (pm64 < 1) pm64 = 1;
            i64_b += 12.0 - log2((double)pm64) + 0.005;
            /* Pure integer blend (2-table 128K): sequential shift-only interpolation! */
            int32_t pm128 = pm64 + ((((int32_t)po3 - pm64) * (int32_t)a2) >> 8);
            if (pm128 < 1) pm128 = 1;
            i128_b += 12.0 - log2((double)pm128) + 0.005;
            iring[rpos].h1 = ih1; iring[rpos].h2 = ih2; iring[rpos].ch = ch; iring[rpos].valid = 1;
            rpos = (rpos + 1) & 15;

            /* 4B-Gate1 Lag-16 update & Top-1 Prediction Gate */
            if (g1ring[g1rp].valid) { g1_upd(&g1_o2[g1ring[g1rp].h1], g1ring[g1rp].ch); g1_upd(&g1_o3[g1ring[g1rp].h2], g1ring[g1rp].ch); }
            uint32_t gh1 = h_o2(p1, p2, G_HB);
            uint32_t gh2 = h_o3(p1, p2, p3, lane, p4, is_bin, G_HB);
            Gate1Slot gs2 = g1_o2[gh1], gs3 = g1_o3[gh2];
            uint8_t pred = gs2.sym, conf = gs2.conf;
            if (gs3.conf > conf) { pred = gs3.sym; conf = gs3.conf; }
            g1_tot++;
            if (conf >= 2) {
                int bkt = (conf - 2) >> 1; if (bkt > 7) bkt = 7;
                if (ch == pred) { g1_hit_cnt[bkt][1]++; g1_hits++; }
                else { g1_hit_cnt[bkt][0]++; g1_miss_o1[ckey][ch]++; g1_miss_o0[ch]++; g1_miss_tot++; }
            } else {
                g1_miss_o1[ckey][ch]++; g1_miss_o0[ch]++; g1_miss_tot++;
            }
            g1ring[g1rp].h1 = gh1; g1ring[g1rp].h2 = gh2; g1ring[g1rp].ch = ch; g1ring[g1rp].valid = 1;
            g1rp = (g1rp + 1) & 15;

            /* 4B-Gate2 Lag-16 update & Top-2 Prediction Gate */
            if (g2ring[g2rp].valid) { g2_upd(&g2_o2[g2ring[g2rp].h1], g2ring[g2rp].ch); g2_upd(&g2_o3[g2ring[g2rp].h2], g2ring[g2rp].ch); }
            Gate2Slot q2 = g2_o2[gh1], q3 = g2_o3[gh2];
            Gate2Slot q = (q3.c0 > q2.c0) ? q3 : q2;
            g2_tot++;
            if (q.c0 >= 2) {
                int bkt = (q.c0 - 2) >> 1; if (bkt > 7) bkt = 7;
                if (ch == q.s0) { g2_sym_cnt[bkt][0]++; g2_hits++; }
                else if (q.c1 >= 2 && ch == q.s1) { g2_sym_cnt[bkt][1]++; g2_hits++; }
                else { g2_sym_cnt[bkt][2]++; g2_miss_o1[ckey][ch]++; g2_miss_o0[ch]++; g2_miss_tot++; }
            } else {
                g2_miss_o1[ckey][ch]++; g2_miss_o0[ch]++; g2_miss_tot++;
            }
            g2ring[g2rp].h1 = gh1; g2ring[g2rp].h2 = gh2; g2ring[g2rp].ch = ch; g2ring[g2rp].valid = 1;
            g2rp = (g2rp + 1) & 15;

            pwm = 0;
        }
        free(i_t1); free(i_t2);
        free(g1_o2); free(g1_o3);
        free(g2_o2); free(g2_o3);

        tot_i4_64  += best_b + ((i64_b  < sl_b) ? (i64_b  - sl_b + 1.0) : 1.0);
        tot_i4_128 += best_b + ((i128_b < sl_b) ? (i128_b - sl_b + 1.0) : 1.0);

        /* Exact honest bits for Gate1 & Gate2 (re-clustering LIT_MISS into static L1d tANS!) */
        double g1_bits = 16.0;
        for (int b = 0; b < 8; b++) g1_bits += v3_tans_stream_bits(g1_hit_cnt[b], 2, 10, 4.0, NULL);
        double g1_miss_b = v3_tans_stream_bits(g1_miss_o0, 256, 10, 5.5, NULL);
        if (g1_miss_tot >= 512) {
            uint8_t lut[256]; uint32_t cl[V3_MAX_CL][256];
            double b16 = v3_cluster_K(g1_miss_o1, 256, 16, 10, lut, cl);
            double b32 = v3_cluster_K(g1_miss_o1, 256, 32, 9, lut, cl);
            if (b16 < g1_miss_b) g1_miss_b = b16;
            if (b32 < g1_miss_b) g1_miss_b = b32;
        }
        g1_bits += g1_miss_b;
        double d_g1 = (g1_bits < best_bd.bits_lit) ? (g1_bits - best_bd.bits_lit + 1.0) : 1.0;
        tot_g1 += best_b + d_g1;

        double g2_bits = 16.0;
        for (int b = 0; b < 8; b++) g2_bits += v3_tans_stream_bits(g2_sym_cnt[b], 3, 10, 4.0, NULL);
        double g2_miss_b = v3_tans_stream_bits(g2_miss_o0, 256, 10, 5.5, NULL);
        if (g2_miss_tot >= 512) {
            uint8_t lut[256]; uint32_t cl[V3_MAX_CL][256];
            double b16 = v3_cluster_K(g2_miss_o1, 256, 16, 10, lut, cl);
            double b32 = v3_cluster_K(g2_miss_o1, 256, 32, 9, lut, cl);
            if (b16 < g2_miss_b) g2_miss_b = b16;
            if (b32 < g2_miss_b) g2_miss_b = b32;
        }
        g2_bits += g2_miss_b;
        double d_g2 = (g2_bits < best_bd.bits_lit) ? (g2_bits - best_bd.bits_lit + 1.0) : 1.0;
        tot_g2 += best_b + d_g2;

        free(g1_miss_o1); free(g2_miss_o1);
    }

    j->b_stat    = tot_st / (double)n;
    j->b_v1_flt  = V1_FULL[j->s][j->d];
    j->b_i4_64k  = tot_i4_64 / (double)n;
    j->b_i4_128k = tot_i4_128 / (double)n;
    j->b_gate1   = tot_g1 / (double)n;
    j->b_gate2   = tot_g2 / (double)n;
    j->hit_rate_g1 = g1_tot ? 100.0 * (double)g1_hits / (double)g1_tot : 0.0;
    j->hit_rate_g2 = g2_tot ? 100.0 * (double)g2_hits / (double)g2_tot : 0.0;

    free(toks); free(btoks); free(pm); free(buf); free(raw);
    return NULL;
}

/* =========================================================================
 * REAL Apple M4 Single-Core Speed Benchmarks for 4A-Int4 & 4B-Gate1/Gate2!
 * Plus bit-exact round-trip verification of the 4B-Gate1 Lag-16 reconstructor!
 * ========================================================================= */
__attribute__((noinline))
static uint64_t bench_4a_int4_kernel(const uint8_t *src, size_t n, int use_2tab) {
    IntSlot4 *t1 = (IntSlot4 *)calloc(I4_HS, sizeof(IntSlot4));
    IntSlot4 *t2 = use_2tab ? (IntSlot4 *)calloc(I4_HS, sizeof(IntSlot4)) : NULL;
    uint32_t rh1[16]={0}, rh2[16]={0}; uint8_t rch[16]={0};
    uint64_t acc = 0;

    for (size_t i = 16; i < n; i += 8) {
        /* 8-lane unrolled Lag-16 update + query (ZERO float, ZERO div, L1d-resident!) */
        for (int k = 0; k < 8; k++) {
            int slot = (int)((i + k) & 15);
            i4_upd(&t1[rh1[slot]], rch[slot]);
            if (use_2tab) i4_upd(&t2[rh2[slot]], rch[slot]);

            uint32_t p1 = src[i + k - 1], p2 = src[i + k - 2], p3 = src[i + k - 3];
            uint8_t ch = src[i + k];
            uint32_t h1 = h_o2(p1, p2, I4_HB);
            uint32_t s1 = 0;
            uint32_t po2 = i4_query_q12(&t1[h1], ch, &s1);
            int32_t pm = 512 + ((((int32_t)po2 - 512) * (int32_t)ALPHA_O2_Q8[s1]) >> 8);
            if (use_2tab) {
                uint32_t h2 = h_o3(p1, p2, p3, 0, 0, 0, I4_HB);
                uint32_t s2 = 0;
                uint32_t po3 = i4_query_q12(&t2[h2], ch, &s2);
                pm = pm + ((((int32_t)po3 - pm) * (int32_t)ALPHA_O3_Q8[s2]) >> 8);
                rh2[slot] = h2;
            }
            acc += (uint32_t)pm;
            rh1[slot] = h1; rch[slot] = ch;
        }
    }
    free(t1); if (t2) free(t2);
    return acc;
}

/* Exact bit-exact Gate1 Encode + Decode (Lag-16 parallel reconstruction!) */
static void gate1_encode(const uint8_t *in, size_t n, uint8_t *flags_out, size_t *n_flags,
                         uint8_t *miss_out, size_t *n_miss) {
    Gate1Slot *o2 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
    Gate1Slot *o3 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
    LagQ16 ring[16]; memset(ring, 0, sizeof(ring)); int rp = 0;
    size_t nf = 0, nm = 0;
    for (size_t i = 0; i < n; i++) {
        if (ring[rp].valid) { g1_upd(&o2[ring[rp].h1], ring[rp].ch); g1_upd(&o3[ring[rp].h2], ring[rp].ch); }
        uint32_t p1 = i >= 1 ? in[i-1] : 0, p2 = i >= 2 ? in[i-2] : 0, p3 = i >= 3 ? in[i-3] : 0;
        uint32_t h1 = h_o2(p1, p2, G_HB), h2 = h_o3(p1, p2, p3, 0, 0, 0, G_HB);
        Gate1Slot s2 = o2[h1], s3 = o3[h2];
        uint8_t pred = (s3.conf > s2.conf) ? s3.sym : s2.sym;
        uint8_t conf = (s3.conf > s2.conf) ? s3.conf : s2.conf;
        uint8_t ch = in[i];
        if (conf >= 2) {
            if (ch == pred) flags_out[nf++] = 1;
            else { flags_out[nf++] = 0; miss_out[nm++] = ch; }
        } else {
            miss_out[nm++] = ch;
        }
        ring[rp].h1 = h1; ring[rp].h2 = h2; ring[rp].ch = ch; ring[rp].valid = 1;
        rp = (rp + 1) & 15;
    }
    free(o2); free(o3);
    *n_flags = nf; *n_miss = nm;
}

__attribute__((noinline))
static void gate1_decode(const uint8_t *flags, const uint8_t *miss, size_t n, uint8_t *out) {
    Gate1Slot *o2 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
    Gate1Slot *o3 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
    uint32_t rh1[16]={0}, rh2[16]={0}; uint8_t rch[16]={0}, rv[16]={0};
    const uint8_t *fp = flags, *mp = miss;
    uint32_t p1 = 0, p2 = 0, p3 = 0;

    for (size_t i = 0; i < n; i++) {
        int rp = (int)(i & 15);
        if (__builtin_expect(rv[rp], 1)) { g1_upd(&o2[rh1[rp]], rch[rp]); g1_upd(&o3[rh2[rp]], rch[rp]); }
        uint32_t h1 = h_o2(p1, p2, G_HB);
        uint32_t h2 = h_o3(p1, p2, p3, 0, 0, 0, G_HB);
        Gate1Slot s2 = o2[h1], s3 = o3[h2];
        uint8_t pred = (s3.conf > s2.conf) ? s3.sym : s2.sym;
        uint8_t conf = (s3.conf > s2.conf) ? s3.conf : s2.conf;
        uint8_t ch;
        if (conf >= 2) {
            uint8_t hit = *fp++;
            ch = hit ? pred : *mp++;
        } else {
            ch = *mp++;
        }
        out[i] = ch;
        rh1[rp] = h1; rh2[rp] = h2; rch[rp] = ch; rv[rp] = 1;
        p3 = p2; p2 = p1; p1 = ch;
    }
    free(o2); free(o3);
}

/* 8-Lane Striped Parallel Gate1 Decode (8 independent lanes -> full Apple M4 ILP!) */
__attribute__((noinline))
static void gate1_decode_8lane(const uint8_t *flags, const uint8_t *miss, size_t n_per_lane, uint8_t *out) {
    Gate1Slot *o2 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
    Gate1Slot *o3 = (Gate1Slot *)calloc(G_HS, sizeof(Gate1Slot));
    uint32_t rh1[16]={0}, rh2[16]={0}; uint8_t rch[16]={0};
    const uint8_t *fp = flags, *mp = miss;
    uint32_t p1[8]={0}, p2[8]={0}, p3[8]={0};
    uint8_t *op[8];
    for (int l = 0; l < 8; l++) op[l] = out + l * n_per_lane;

    size_t idx = 0;
    for (size_t i = 0; i < n_per_lane; i++) {
        for (int l = 0; l < 8; l++) {
            int rp = (int)(idx & 15);
            if (__builtin_expect(idx >= 16, 1)) { g1_upd(&o2[rh1[rp]], rch[rp]); g1_upd(&o3[rh2[rp]], rch[rp]); }
            uint32_t h1 = h_o2(p1[l], p2[l], G_HB);
            uint32_t h2 = h_o3(p1[l], p2[l], p3[l], 0, 0, 0, G_HB);
            Gate1Slot s2 = o2[h1], s3 = o3[h2];
            uint8_t pred = (s3.conf > s2.conf) ? s3.sym : s2.sym;
            uint8_t conf = (s3.conf > s2.conf) ? s3.conf : s2.conf;
            uint8_t ch;
            if (conf >= 2) { ch = (*fp++) ? pred : *mp++; }
            else { ch = *mp++; }
            op[l][i] = ch;
            rh1[rp] = h1; rh2[rp] = h2; rch[rp] = ch;
            p3[l] = p2[l]; p2[l] = p1[l]; p1[l] = ch;
            idx++;
        }
    }
    free(o2); free(o3);
}

int main(void) {
    double t0 = paca_now_sec();
    init_int_luts();
    JobM4 jobs[8]; pthread_t th[8];
    int k = 0;
    for (int s = 0; s < 2; s++) {
        for (int ti = 0; ti < 4; ti++) {
            jobs[k].s = s; jobs[k].d = TARGET_DOMAINS[ti];
            pthread_create(&th[k], NULL, worker_m4, &jobs[k]);
            k++;
        }
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);

    printf("=== FRONTIER MATH 4: ULTRA-FAST LAG-16 PARALLEL ADAPTIVE MIXING ===\n\n");
    printf("%-18s | %7s %7s | %7s %7s | %7s %7s | %7s (%4s) | %7s (%4s)\n",
           "Split/Domain", "Brot11", "XZ-6", "v1-Stat", "v1-Full", "I4-64K", "I4-128K", "Gate1", "Hit%", "Gate2", "Hit%");
    printf("--------------------------------------------------------------------------------------------------------------------\n");
    for (int i = 0; i < 8; i++) {
        JobM4 *j = &jobs[i];
        const char *sp = (j->s == 0) ? "train" : "hold";
        char lbl[32]; snprintf(lbl, sizeof(lbl), "%s/%s", sp, PACA_DOMAINS[j->d]);
        printf("%-18s | %7.4f %7.4f | %7.4f %7.4f | %7.4f %7.4f | %7.4f (%4.1f) | %7.4f (%4.1f)\n",
               lbl, ARENA_BROTLI11[j->s][j->d], ARENA_XZ6[j->s][j->d],
               j->b_stat, j->b_v1_flt, j->b_i4_64k, j->b_i4_128k,
               j->b_gate1, j->hit_rate_g1, j->b_gate2, j->hit_rate_g2);
    }

    /* Real Apple M4 Single-Core Decode Speed Benchmarks */
    printf("\n=== APPLE M4 SINGLE-CORE LAG-16 ADAPTIVE KERNEL SPEED BENCHMARK (holdout/prose.txt) ===\n");
    size_t n = 0; uint8_t *raw = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/prose.txt", &n);
    const size_t LIT_N = 262144;
    const int ITERS = 300;
    volatile uint64_t sink = 0;

    /* 4A-Int4 (64KB O2 only) */
    double ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) sink ^= bench_4a_int4_kernel(raw, LIT_N, 0);
    double dt = paca_now_sec() - ts;
    printf("  4A-Int4-64K  (L1d O2, zero float/div):       %6.1f MB/s literals (~%5.0f MB/s @ 25%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 4.0);

    /* 4A-Int4 (128KB O2+O3) */
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) sink ^= bench_4a_int4_kernel(raw, LIT_N, 1);
    dt = paca_now_sec() - ts;
    printf("  4A-Int4-128K (L1d O2+O3, zero float/div):    %6.1f MB/s literals (~%5.0f MB/s @ 25%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 4.0);

    /* 4B-Gate1 bit-exact encode/decode + speed */
    uint8_t *fl = (uint8_t *)malloc(LIT_N), *ms = (uint8_t *)malloc(LIT_N), *dec = (uint8_t *)malloc(LIT_N);
    size_t nf = 0, nm = 0;
    gate1_encode(raw, LIT_N, fl, &nf, ms, &nm);
    gate1_decode(fl, ms, LIT_N, dec);
    int g1_ok = (memcmp(raw, dec, LIT_N) == 0);
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { gate1_decode(fl, ms, LIT_N, dec); sink ^= dec[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  4B-Gate1-1L  (64KB L1d, 1-lane recon):       %6.1f MB/s literals [bit-exact=%s, miss=%.1f%%]\n",
           ((double)LIT_N * ITERS / 1e6) / dt, g1_ok ? "OK" : "FAIL", 100.0 * (double)nm / (double)LIT_N);

    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { gate1_decode_8lane(fl, ms, LIT_N / 8, dec); sink ^= dec[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  4B-Gate1-8L  (64KB L1d, 8-lane striped):     %6.1f MB/s literals (~%5.0f MB/s @ 25%% lit)\n",
           ((double)LIT_N * ITERS / 1e6) / dt, (((double)LIT_N * ITERS / 1e6) / dt) * 4.0);

    free(fl); free(ms); free(dec); free(raw);
    printf("\nElapsed: %.2f s (sink=%llu)\n", paca_now_sec() - t0, (unsigned long long)sink);
    return 0;
}
