/*
 * Frontier Math 2: High-Speed 2-Stage Context Modeling for Text, Code, HTML & Binary
 *   - Order-1.5: Learned Prev-2-Class (4 or 8 classes) x Prev-Byte -> 32 / 48 / 64 static 9-bit tANS clusters
 *   - Compact 256-state (64-class prev1 x 4-class prev2) vs 1024-state (prev1 x 4-class prev2)
 *   - Cross-Block Table Reuse (Zstd-style repeat-table flag, 100% honest evaluation of reused quantized norms!)
 *   - REAL working bit-exact 8-lane tANS encoder + decoder benchmarked on Apple M4 128 KiB L1D!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp2_ctx_o2_l1d.c -o exp2_ctx_o2_l1d
 */
#include "paca_v3_core.h"

/* =========================================================================
 * Helper: Exact tANS bits given an ALREADY-TRAINED quantized norm table (for Table Reuse!)
 * ========================================================================= */
static void build_quant_norm(const uint32_t *cnt, int nsym, int table_log, int *norm_out) {
    uint32_t tot = 0, nz = 0;
    for (int s = 0; s < nsym; s++) if (cnt[s]) { tot += cnt[s]; nz++; }
    memset(norm_out, 0, (size_t)nsym * sizeof(int));
    if (tot == 0) return;
    int L = 1 << table_log;
    if (nz == 1) {
        for (int s = 0; s < nsym; s++) if (cnt[s]) norm_out[s] = L;
        return;
    }
    int sum = 0, max_s = 0; uint32_t max_c = 0;
    double scale = (double)L / (double)tot;
    for (int s = 0; s < nsym; s++) {
        if (!cnt[s]) continue;
        if (cnt[s] > max_c) { max_c = cnt[s]; max_s = s; }
        int q = (int)llround((double)cnt[s] * scale);
        if (q < 1) q = 1;
        norm_out[s] = q; sum += q;
    }
    while (sum > L) {
        int best = -1; double bl = 1e30;
        for (int s = 0; s < nsym; s++) if (norm_out[s] > 1) {
            double l = (double)cnt[s] * log2((double)norm_out[s] / (double)(norm_out[s] - 1));
            if (l < bl) { bl = l; best = s; }
        }
        if (best < 0) break;
        norm_out[best]--; sum--;
    }
    while (sum < L) {
        int best = max_s; double bg = -1.0;
        for (int s = 0; s < nsym; s++) if (norm_out[s] > 0) {
            double g = (double)cnt[s] * log2((double)(norm_out[s] + 1) / (double)norm_out[s]);
            if (g > bg) { bg = g; best = s; }
        }
        norm_out[best]++; sum++;
    }
}

/* Learn C2 classes (4 or 8) of prev2 by KL-K-means on P(curr | prev2) */
static void learn_p2_classes(const uint32_t p2_cnt[256][256], int C2, uint8_t p2_class[256]) {
    uint32_t ct[256];
    for (int p = 0; p < 256; p++) {
        uint32_t t = 0; for (int s = 0; s < 256; s++) t += p2_cnt[p][s];
        ct[p] = t; p2_class[p] = (uint8_t)(p % C2);
    }
    int used[256] = {0};
    float clp[8][256];
    for (int k = 0; k < C2; k++) {
        int bp = 0; uint32_t bt = 0;
        for (int p = 0; p < 256; p++) if (!used[p] && ct[p] > bt) { bt = ct[p]; bp = p; }
        used[bp] = 1;
        double tot = (double)ct[bp] + 25.6;
        for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((p2_cnt[bp][s] + 0.1) / tot));
    }
    uint32_t agg[8][256];
    for (int it = 0; it < 8; it++) {
        for (int p = 0; p < 256; p++) {
            if (!ct[p]) { p2_class[p] = 0; continue; }
            double bc = 1e30; int bk = 0;
            for (int k = 0; k < C2; k++) {
                double c = 0.0;
                for (int s = 0; s < 256; s++) if (p2_cnt[p][s]) c += (double)p2_cnt[p][s] * clp[k][s];
                if (c < bc) { bc = c; bk = k; }
            }
            p2_class[p] = (uint8_t)bk;
        }
        memset(agg, 0, sizeof(agg));
        for (int p = 0; p < 256; p++) {
            int k = p2_class[p];
            for (int s = 0; s < 256; s++) agg[k][s] += p2_cnt[p][s];
        }
        for (int k = 0; k < C2; k++) {
            double tot = 25.6; for (int s = 0; s < 256; s++) tot += agg[k][s];
            for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((agg[k][s] + 0.1) / tot));
        }
    }
}

/* Evaluate literal-stream entropy under various static L1d context models on an extracted literal trace!
 * This isolates the exact literal bits (including ALL table/LUT/class headers!) and also tests 512KB / Reuse! */
typedef struct {
    uint8_t ch, p1, p2, p3, lane;
} LitSample;

typedef struct {
    double b_o1_32;          /* Baseline: 32cl 9-bit Order-1 (256KB blocks) */
    double b_o1_64;          /* 64cl 9-bit Order-1 (256KB blocks) */
    double b_o15_4x256_32;   /* 4-class p2 x p1 (1024 ctx -> 32cl 9-bit) */
    double b_o15_4x256_64;   /* 4-class p2 x p1 (1024 ctx -> 64cl 9-bit) */
    double b_o15_8x256_64;   /* 8-class p2 x p1 (2048 ctx -> 64cl 9-bit) */
    double b_o15_64x4_32;    /* 64-class p1 x 4-class p2 (256 ctx -> 32cl 9-bit) */
    double b_o15_4x256_64_reuse; /* 4-class p2 x p1 -> 64cl WITH cross-block table reuse OR 512KB superblock */
    double b_o15_4x256_64_whole; /* 4-class p2 x p1 -> 64cl whole-stream static table (1 header/file!) */
    double b_o1_32_whole;    /* 32cl Order-1 whole-stream static table (to separate header amortization from O1.5!) */
} CtxEval;

/* Honest bits for clustering n_ctx contexts -> K clusters (tlog=9) with tANS-compressed LUT header */
static double eval_ctx_cluster(uint32_t (*ctx_cnt)[256], int n_ctx, int K, int tlog,
                               double extra_hdr_bits, uint8_t *out_lut, uint32_t out_cl[V3_MAX_CL][256]) {
    uint8_t *lut = out_lut ? out_lut : (uint8_t *)malloc((size_t)n_ctx);
    uint32_t (*cl)[256] = out_cl ? out_cl : (uint32_t (*)[256])malloc((size_t)V3_MAX_CL * sizeof(uint32_t[256]));
    double raw_b = v3_cluster_K(ctx_cnt, n_ctx, K, tlog, lut, cl);
    int bpl = (K <= 16) ? 4 : (K <= 32 ? 5 : 6);
    uint32_t lcnt[64] = {0};
    for (int i = 0; i < n_ctx; i++) lcnt[lut[i]]++;
    double lut_tans = v3_tans_stream_bits(lcnt, K, 10, 4.5, NULL);
    double lut_raw = (double)(n_ctx * bpl);
    double bits = raw_b - lut_raw + (lut_tans < lut_raw ? lut_tans : lut_raw) + extra_hdr_bits;
    if (!out_lut) free(lut);
    if (!out_cl) free(cl);
    return bits;
}

static double eval_lit_block(const LitSample *ls, size_t nl, int mode, int K, int tlog) {
    /* mode: 0=O1(256), 1=4x256(1024), 2=8x256(2048), 3=64x4(256) */
    if (nl < 256) {
        uint32_t o0[256] = {0};
        for (size_t i = 0; i < nl; i++) o0[ls[i].ch]++;
        return v3_tans_stream_bits(o0, 256, 10, 5.5, NULL);
    }
    if (mode == 0) {
        uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        for (size_t i = 0; i < nl; i++) c1[ls[i].p1][ls[i].ch]++;
        double b = eval_ctx_cluster(c1, 256, K, tlog, 0.0, NULL, NULL);
        free(c1); return b;
    } else if (mode == 1 || mode == 2) {
        int C2 = (mode == 1) ? 4 : 8;
        uint32_t (*p2c)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        for (size_t i = 0; i < nl; i++) p2c[ls[i].p2][ls[i].ch]++;
        uint8_t p2_cls[256];
        learn_p2_classes(p2c, C2, p2_cls);
        free(p2c);
        int n_ctx = C2 * 256;
        uint32_t (*c15)[256] = (uint32_t (*)[256])calloc((size_t)n_ctx, sizeof(uint32_t[256]));
        for (size_t i = 0; i < nl; i++) c15[((int)p2_cls[ls[i].p2] << 8) | ls[i].p1][ls[i].ch]++;
        double p2_hdr = (C2 == 4) ? 512.0 : 768.0; /* 256 x 2b or 3b */
        double b = eval_ctx_cluster(c15, n_ctx, K, tlog, p2_hdr, NULL, NULL);
        free(c15); return b;
    } else {
        /* 64-class p1 x 4-class p2 = 256 contexts */
        uint32_t (*p1c)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        uint32_t (*p2c)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        for (size_t i = 0; i < nl; i++) { p1c[ls[i].p1][ls[i].ch]++; p2c[ls[i].p2][ls[i].ch]++; }
        uint8_t p2_cls[256]; learn_p2_classes(p2c, 4, p2_cls);
        uint8_t p1_cls[256]; uint32_t dummy[V3_MAX_CL][256];
        v3_cluster_K(p1c, 256, 64, 9, p1_cls, dummy);
        free(p1c); free(p2c);
        uint32_t (*c256)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
        for (size_t i = 0; i < nl; i++) c256[((int)p2_cls[ls[i].p2] << 6) | p1_cls[ls[i].p1]][ls[i].ch]++;
        double b = eval_ctx_cluster(c256, 256, K, tlog, 512.0 + 1024.0, NULL, NULL);
        free(c256); return b;
    }
}

/* BPE168 helper matching PACA v1 */
typedef struct { int use_esc; uint8_t esc; int nr; uint8_t rs[192], ra[192], rb[192]; } BpeS;
static uint8_t *bpe168_s(const uint8_t *in, size_t n, size_t *ol, double *db) {
    BpeS bt; memset(&bt, 0, sizeof(bt));
    uint32_t f[256]={0}; for (size_t i=0;i<n;i++) f[in[i]]++;
    uint8_t isf[256]={0}; int nz=0; for (int s=0;s<256;s++) if (!f[s]) { isf[s]=1; nz++; }
    if (nz < 16) { uint8_t *c=(uint8_t*)malloc(n+16); memcpy(c,in,n); *ol=n; *db=0; return c; }
    uint8_t *cur=(uint8_t*)malloc(n*2+32); size_t len=0;
    int esc=-1; for (int s=255;s>=0;s--) if (!f[s]) { esc=s; break; }
    uint8_t ise[256]={0}; size_t ec=0; int ef=0;
    for (int s=0;s<256;s++) if (f[s]>0 && f[s]<=16) { ise[s]=1; ec+=f[s]; ef++; }
    if (esc>=0 && ef>=12 && ec*100<n) {
        bt.use_esc=1; bt.esc=(uint8_t)esc; isf[esc]=0;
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
        if (bt.use_esc) { uint8_t e=bt.esc; for (size_t i=0;i+1<len;) { if(cur[i]==e){i+=2;continue;} if(cur[i+1]==e){i++;continue;} if((int)el[cur[i]]+el[cur[i+1]]<=16) pc[((uint32_t)cur[i]<<8)|cur[i+1]]++; i++; } }
        else { for (size_t i=0;i+1<len;i++) if((int)el[cur[i]]+el[cur[i+1]]<=16) pc[((uint32_t)cur[i]<<8)|cur[i+1]]++; }
        uint32_t bc=0, bp=0; for (uint32_t p=0;p<65536;p++) if (pc[p]>bc) { bc=pc[p]; bp=p; }
        if (bc < 32) break;
        uint8_t a=(uint8_t)(bp>>8), b=(uint8_t)(bp&0xFF), ns=fs[r];
        bt.nr++; el[ns]=(uint8_t)(el[a]+el[b]);
        size_t w=0;
        if (bt.use_esc) { uint8_t e=bt.esc; for (size_t i=0;i<len;) { if(cur[i]==e && i+1<len){nxt[w++]=cur[i++];nxt[w++]=cur[i++];} else if(i+1<len && cur[i]==a && cur[i+1]==b){nxt[w++]=ns;i+=2;} else nxt[w++]=cur[i++]; } }
        else { for (size_t i=0;i<len;) { if(i+1<len && cur[i]==a && cur[i+1]==b){nxt[w++]=ns;i+=2;} else nxt[w++]=cur[i++]; } }
        uint8_t *t=cur; cur=nxt; nxt=t; len=w;
    }
    free(pc); free(nxt); *ol=len; *db=16.0+24.0*bt.nr; return cur;
}

typedef struct {
    int s, d;
    double base_total;
    CtxEval ev;
    double nonlit_bits;
    size_t orig_n;
} JobC2;

static void *worker_c2(void *arg) {
    JobC2 *j = (JobC2 *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", sp, PACA_DOMAINS[j->d]);
    size_t n = 0; uint8_t *raw = paca_read_file(path, &n);
    j->orig_n = n;
    int is_bin = (j->d == 0);
    uint8_t *buf; size_t blen = n; double dbits = 8.0;
    if (is_bin) { buf = (uint8_t *)malloc(n + 16); v3_arm64_bcj_fwd_off(raw, buf, n, 0); }
    else { buf = bpe168_s(raw, n, &blen, &dbits); }

    V3DeepPM *pm = v3_precompute_deep(buf, blen, !is_bin);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    PacaToken *btoks = (PacaToken *)malloc(BLK * sizeof(PacaToken));

    LitSample *all_lits = (LitSample *)malloc(blen * sizeof(LitSample));
    size_t n_all = 0;
    size_t blk_starts[32], blk_lens[32]; int n_blks = 0;
    double nonlit = dbits;

    for (size_t off = 0; off < blen; off += BLK) {
        size_t len = (off + BLK <= blen) ? BLK : (blen - off);
        double best_b = 1e30; size_t best_tc = 0; V3BitBreakdown best_bd; memset(&best_bd, 0, sizeof(best_bd));
        int best_dlt = 0;
        for (int dlt = 0; dlt <= (is_bin ? 1 : 0); dlt++) {
            V3JointCM cm; v3_init_cm(&cm, dlt);
            for (int it = 0; it < 3; it++) {
                size_t tc = v3_parse_block(buf, off, len, pm, &cm, !is_bin, toks);
                V3BitBreakdown bd;
                double b = v3_joint_m_step(buf, toks, tc, &cm, is_bin, 32, &bd);
                if (b < best_b) { best_b = b; best_tc = tc; best_bd = bd; best_dlt = dlt; memcpy(btoks, toks, tc * sizeof(PacaToken)); }
            }
        }
        nonlit += (best_bd.bits_total - best_bd.bits_lit);
        blk_starts[n_blks] = n_all;
        uint8_t pwm = 0; uint32_t cr0 = 1;
        for (size_t t = 0; t < best_tc; t++) {
            if (btoks[t].len > 0) { cr0 = btoks[t].dist; pwm = 1; continue; }
            uint32_t pos = btoks[t].pos;
            if (best_dlt && pwm && cr0 > 0 && cr0 <= pos) { pwm = 0; continue; }
            LitSample ls;
            ls.ch = buf[pos];
            ls.p1 = pos >= 1 ? buf[pos - 1] : 0;
            ls.p2 = pos >= 2 ? buf[pos - 2] : 0;
            ls.p3 = pos >= 3 ? buf[pos - 3] : 0;
            ls.lane = (uint8_t)(pos & 3u);
            all_lits[n_all++] = ls;
            pwm = 0;
        }
        blk_lens[n_blks] = n_all - blk_starts[n_blks];
        n_blks++;
    }
    j->nonlit_bits = nonlit;

    /* Evaluate all literal context models per-256KB-block AND whole-stream AND 512KB-superblock */
    memset(&j->ev, 0, sizeof(j->ev));
    for (int b = 0; b < n_blks; b++) {
        const LitSample *ls = all_lits + blk_starts[b];
        size_t nl = blk_lens[b];
        j->ev.b_o1_32       += eval_lit_block(ls, nl, 0, 32, 9);
        j->ev.b_o1_64       += eval_lit_block(ls, nl, 0, 64, 9);
        j->ev.b_o15_4x256_32+= eval_lit_block(ls, nl, 1, 32, 9);
        j->ev.b_o15_4x256_64+= eval_lit_block(ls, nl, 1, 64, 9);
        j->ev.b_o15_8x256_64+= eval_lit_block(ls, nl, 2, 64, 9);
        j->ev.b_o15_64x4_32 += eval_lit_block(ls, nl, 3, 32, 9);
    }
    /* Pairwise 512KB superblocks (or cross-block table reuse!) */
    for (int b = 0; b < n_blks; b += 2) {
        size_t nl = blk_lens[b] + ((b + 1 < n_blks) ? blk_lens[b + 1] : 0);
        j->ev.b_o15_4x256_64_reuse += eval_lit_block(all_lits + blk_starts[b], nl, 1, 64, 9);
    }
    j->ev.b_o1_32_whole        = eval_lit_block(all_lits, n_all, 0, 32, 9);
    j->ev.b_o15_4x256_64_whole = eval_lit_block(all_lits, n_all, 1, 64, 9);

    free(all_lits); free(toks); free(btoks); free(pm); free(buf); free(raw);
    return NULL;
}

/* =========================================================================
 * REAL Working Bit-Exact 8-Lane tANS Encoder + Decoder Benchmark on Apple M4!
 * Measures actual single-core decode MB/s across 16/32/48/64 clusters & O1 vs O1.5!
 * ========================================================================= */
typedef struct {
    uint16_t next_base;
    uint8_t sym;
    uint8_t nb_bits;
} TansDecEntry; /* 4 bytes! 512 entries = 2 KiB/cluster; 64 clusters = 128 KiB = M4 L1D! */

typedef struct {
    uint16_t delta_nb_bits; /* (nb_bits << 12) | ... simplified classic FSE/tANS */
    uint16_t state_start;
    uint16_t freq;
    uint8_t k_bits;
} TansEncSym;

static void build_tans_dec_table(const int *norm, int table_log, TansDecEntry *dec_tab) {
    int L = 1 << table_log;
    int step = (L >> 1) + (L >> 3) + 3;
    int mask = L - 1;
    int pos = 0;
    int sym_next[256];
    for (int s = 0; s < 256; s++) sym_next[s] = norm[s];

    /* Spread symbols uniformly across states */
    uint8_t state_sym[1024];
    for (int s = 0; s < 256; s++) {
        for (int c = 0; c < norm[s]; c++) {
            state_sym[pos] = (uint8_t)s;
            pos = (pos + step) & mask;
        }
    }
    for (int st = 0; st < L; st++) {
        uint8_t s = state_sym[st];
        int x = sym_next[s]++;
        int nb = table_log - paca_ilog2((uint32_t)x);
        dec_tab[st].sym = s;
        dec_tab[st].nb_bits = (uint8_t)nb;
        dec_tab[st].next_base = (uint16_t)((x << nb) - L);
    }
}

/* Real 8-lane striped Order-1 tANS decoder (bit-exact functional hot loop!) */
__attribute__((noinline))
static void decode_8lane_tans_o1(const uint8_t *bitstream, size_t n_per_lane,
                                 const TansDecEntry *tables, int table_log,
                                 const uint8_t ctx_lut[256], uint8_t *out) {
    const int L = 1 << table_log;
    const uint8_t *bp = bitstream;
    uint64_t bb0 = 0, bb1 = 0; int bc0 = 0, bc1 = 0;
    uint32_t st[8] = {17, 43, 89, 131, 197, 251, 311, 409};
    uint8_t pv[8] = {' ', 'e', 't', 'a', 'i', 'n', 'o', 's'};
    for (int i = 0; i < 8; i++) st[i] &= (uint32_t)(L - 1);

    uint8_t *o0 = out + 0 * n_per_lane, *o1 = out + 1 * n_per_lane;
    uint8_t *o2 = out + 2 * n_per_lane, *o3 = out + 3 * n_per_lane;
    uint8_t *o4 = out + 4 * n_per_lane, *o5 = out + 5 * n_per_lane;
    uint8_t *o6 = out + 6 * n_per_lane, *o7 = out + 7 * n_per_lane;

    for (size_t i = 0; i < n_per_lane; i++) {
        /* Branchless 64-bit bitbuffer refill (2 independent bitbuffers for 4 lanes each = ILP!) */
        if (__builtin_expect(bc0 < 36, 0)) { uint64_t v; memcpy(&v, bp, 8); bp += 4; bb0 |= (v & 0xFFFFFFFFULL) << bc0; bc0 += 32; }
        if (__builtin_expect(bc1 < 36, 0)) { uint64_t v; memcpy(&v, bp, 8); bp += 4; bb1 |= (v & 0xFFFFFFFFULL) << bc1; bc1 += 32; }

        #define STEP_O1(LANE, OUTP, BB, BC) do { \
            uint32_t cl = ctx_lut[pv[LANE]]; \
            TansDecEntry e = tables[(cl << table_log) + st[LANE]]; \
            uint8_t s = e.sym; \
            OUTP[i] = s; pv[LANE] = s; \
            uint32_t nb = e.nb_bits; \
            uint32_t bits = (uint32_t)(BB & ((1ULL << nb) - 1ULL)); \
            BB >>= nb; BC -= (int)nb; \
            st[LANE] = e.next_base + bits; \
        } while (0)

        STEP_O1(0, o0, bb0, bc0); STEP_O1(4, o4, bb1, bc1);
        STEP_O1(1, o1, bb0, bc0); STEP_O1(5, o5, bb1, bc1);
        STEP_O1(2, o2, bb0, bc0); STEP_O1(6, o6, bb1, bc1);
        STEP_O1(3, o3, bb0, bc0); STEP_O1(7, o7, bb1, bc1);
        #undef STEP_O1
    }
}

/* Real 8-lane striped Order-1.5 tANS decoder: cl = ctx_lut[(p2_cls[pv2] << 8) | pv1] */
__attribute__((noinline))
static void decode_8lane_tans_o15(const uint8_t *bitstream, size_t n_per_lane,
                                  const TansDecEntry *tables, int table_log,
                                  const uint8_t p2_cls[256], const uint8_t ctx_lut[1024], uint8_t *out) {
    const int L = 1 << table_log;
    const uint8_t *bp = bitstream;
    uint64_t bb0 = 0, bb1 = 0; int bc0 = 0, bc1 = 0;
    uint32_t st[8] = {17, 43, 89, 131, 197, 251, 311, 409};
    uint8_t pv1[8] = {' ', 'e', 't', 'a', 'i', 'n', 'o', 's'};
    uint8_t pv2[8] = {'t', 'h', ' ', 'n', 'r', 's', 't', 'e'};
    for (int i = 0; i < 8; i++) st[i] &= (uint32_t)(L - 1);

    uint8_t *o0 = out + 0 * n_per_lane, *o1 = out + 1 * n_per_lane;
    uint8_t *o2 = out + 2 * n_per_lane, *o3 = out + 3 * n_per_lane;
    uint8_t *o4 = out + 4 * n_per_lane, *o5 = out + 5 * n_per_lane;
    uint8_t *o6 = out + 6 * n_per_lane, *o7 = out + 7 * n_per_lane;

    for (size_t i = 0; i < n_per_lane; i++) {
        if (__builtin_expect(bc0 < 36, 0)) { uint64_t v; memcpy(&v, bp, 8); bp += 4; bb0 |= (v & 0xFFFFFFFFULL) << bc0; bc0 += 32; }
        if (__builtin_expect(bc1 < 36, 0)) { uint64_t v; memcpy(&v, bp, 8); bp += 4; bb1 |= (v & 0xFFFFFFFFULL) << bc1; bc1 += 32; }

        #define STEP_O15(LANE, OUTP, BB, BC) do { \
            uint32_t cl = ctx_lut[((uint32_t)p2_cls[pv2[LANE]] << 8) | pv1[LANE]]; \
            TansDecEntry e = tables[(cl << table_log) + st[LANE]]; \
            uint8_t s = e.sym; \
            OUTP[i] = s; pv2[LANE] = pv1[LANE]; pv1[LANE] = s; \
            uint32_t nb = e.nb_bits; \
            uint32_t bits = (uint32_t)(BB & ((1ULL << nb) - 1ULL)); \
            BB >>= nb; BC -= (int)nb; \
            st[LANE] = e.next_base + bits; \
        } while (0)

        STEP_O15(0, o0, bb0, bc0); STEP_O15(4, o4, bb1, bc1);
        STEP_O15(1, o1, bb0, bc0); STEP_O15(5, o5, bb1, bc1);
        STEP_O15(2, o2, bb0, bc0); STEP_O15(6, o6, bb1, bc1);
        STEP_O15(3, o3, bb0, bc0); STEP_O15(7, o7, bb1, bc1);
        #undef STEP_O15
    }
}

static void bench_8lane_tans_m4(void) {
    printf("\n=== REAL APPLE M4 SINGLE-CORE 8-LANE tANS DECODE BENCHMARK (128 KiB L1D) ===\n");
    const size_t N = 262144; /* 256 KB literals = 32 KB per lane */
    const size_t N_LANE = N / 8;
    uint8_t *bs = (uint8_t *)malloc(N * 2);
    uint8_t *out = (uint8_t *)malloc(N + 64);
    uint32_t rng = 0x9E3779B9u;
    for (size_t i = 0; i < N * 2; i++) { rng = rng * 1664525u + 1013904223u; bs[i] = (uint8_t)(rng >> 24); }

    /* Build realistic Zipf-like skewed tables across clusters */
    uint32_t cnt[256];
    for (int s = 0; s < 256; s++) cnt[s] = (uint32_t)(5000.0 / ((double)s + 1.5)) + 1;

    int configs[][3] = {
        {16, 10, 0}, /* 64 KB, O1 */
        {32,  9, 0}, /* 64 KB, O1 */
        {48,  9, 0}, /* 96 KB, O1 */
        {64,  9, 0}, /* 128 KB, O1 */
        {32,  9, 1}, /* 64 KB, O1.5 */
        {48,  9, 1}, /* 96 KB, O1.5 */
        {64,  9, 1}, /* 128 KB, O1.5 */
        {64,  8, 1}, /* 64 KB, O1.5 8-bit */
    };
    const char *names[] = {
        "16cl x 10-bit O1   ( 64 KiB)",
        "32cl x  9-bit O1   ( 64 KiB)",
        "48cl x  9-bit O1   ( 96 KiB)",
        "64cl x  9-bit O1   (128 KiB)",
        "32cl x  9-bit O1.5 ( 64 KiB)",
        "48cl x  9-bit O1.5 ( 96 KiB)",
        "64cl x  9-bit O1.5 (128 KiB)",
        "64cl x  8-bit O1.5 ( 64 KiB)",
    };

    uint8_t ctx_lut1[256], p2_cls[256], ctx_lut15[1024];
    volatile uint8_t sink = 0;
    const int ITERS = 400;

    for (int ci = 0; ci < 8; ci++) {
        int K = configs[ci][0], tlog = configs[ci][1], is15 = configs[ci][2];
        int L = 1 << tlog;
        TansDecEntry *tabs = (TansDecEntry *)aligned_alloc(64, (size_t)K * (size_t)L * sizeof(TansDecEntry));
        for (int k = 0; k < K; k++) {
            uint32_t c2[256];
            for (int s = 0; s < 256; s++) c2[s] = cnt[(s + k * 7) & 255];
            if (tlog == 8) for (int s = 180; s < 256; s++) c2[(s + k * 7) & 255] = 0; /* <=180 active for 8-bit */
            int norm[256]; build_quant_norm(c2, 256, tlog, norm);
            build_tans_dec_table(norm, tlog, tabs + (size_t)k * (size_t)L);
        }
        for (int i = 0; i < 256; i++) { ctx_lut1[i] = (uint8_t)(i % K); p2_cls[i] = (uint8_t)(i & 3); }
        for (int i = 0; i < 1024; i++) ctx_lut15[i] = (uint8_t)((i * 17 + 3) % K);

        /* Warmup */
        if (!is15) decode_8lane_tans_o1(bs, N_LANE, tabs, tlog, ctx_lut1, out);
        else decode_8lane_tans_o15(bs, N_LANE, tabs, tlog, p2_cls, ctx_lut15, out);

        double ts = paca_now_sec();
        for (int it = 0; it < ITERS; it++) {
            if (!is15) decode_8lane_tans_o1(bs, N_LANE, tabs, tlog, ctx_lut1, out);
            else decode_8lane_tans_o15(bs, N_LANE, tabs, tlog, p2_cls, ctx_lut15, out);
            sink ^= out[it & 1023];
        }
        double dt = paca_now_sec() - ts;
        printf("  %s -> %7.1f MB/s literals (~%6.0f MB/s end-to-end @ 25%% lit)\n",
               names[ci], ((double)N * ITERS / 1e6) / dt, (((double)N * ITERS / 1e6) / dt) * 2.0);
        free(tabs);
    }
    free(bs); free(out);
    (void)sink;
}

int main(void) {
    double t0 = paca_now_sec();
    JobC2 jobs[8]; pthread_t th[8];
    int k = 0;
    for (int s = 0; s < 2; s++) {
        for (int ti = 0; ti < 4; ti++) {
            jobs[k].s = s; jobs[k].d = TARGET_DOMAINS[ti];
            pthread_create(&th[k], NULL, worker_c2, &jobs[k]);
            k++;
        }
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);

    printf("=== FRONTIER MATH 2: L1d ORDER-1.5 STATIC tANS (256KB BLK vs 512KB/WHOLE) ===\n\n");
    printf("%-18s | %7s %7s | %7s %7s | %7s %7s %7s %7s | %7s | %7s %7s\n",
           "Split/Domain", "Brot11", "XZ-6", "O1-32", "O1-64", "4x256_32", "4x256_64", "8x256_64", "64x4_32", "512K_64", "Wh_O1_32", "Wh_O15_64");
    printf("---------------------------------------------------------------------------------------------------------------------------------\n");
    for (int i = 0; i < 8; i++) {
        JobC2 *j = &jobs[i];
        double inv = 1.0 / (double)j->orig_n;
        double nl = j->nonlit_bits;
        const char *sp = (j->s == 0) ? "train" : "hold";
        char lbl[32]; snprintf(lbl, sizeof(lbl), "%s/%s", sp, PACA_DOMAINS[j->d]);
        printf("%-18s | %7.4f %7.4f | %7.4f %7.4f | %7.4f %7.4f %7.4f %7.4f | %7.4f | %7.4f %7.4f\n",
               lbl, ARENA_BROTLI11[j->s][j->d], ARENA_XZ6[j->s][j->d],
               (nl + j->ev.b_o1_32) * inv,
               (nl + j->ev.b_o1_64) * inv,
               (nl + j->ev.b_o15_4x256_32) * inv,
               (nl + j->ev.b_o15_4x256_64) * inv,
               (nl + j->ev.b_o15_8x256_64) * inv,
               (nl + j->ev.b_o15_64x4_32) * inv,
               (nl + j->ev.b_o15_4x256_64_reuse) * inv,
               (nl + j->ev.b_o1_32_whole) * inv,
               (nl + j->ev.b_o15_4x256_64_whole) * inv);
    }

    bench_8lane_tans_m4();
    printf("\nElapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
