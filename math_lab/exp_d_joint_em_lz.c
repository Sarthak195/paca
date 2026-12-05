/*
 * Experiment D: Joint / Factorized Token-Stream Math & Iterative EM Optimal Parsing
 * (+ Grand Unification Preview: Direction B Algebraic Transform + Direction D EM Optimal LZ)
 *
 * Rigorous ablation study on full 1 MiB/file (6 MiB total) with 1 MiB sliding window:
 *   D0: Greedy LZ77 (1 MiB window) + Order-0 entropy (baseline)
 *   D1: + Viterbi DP Optimal Parsing (Pass 1 heuristic bit-costs)
 *   D2: + 3 Repeat-Offsets (LZMA/Zstd rep0, rep1, rep2 in Viterbi DP)
 *   D3: + Clustered Order-1 Literal Tables (C=16 JS-clustered contexts + pos&3 alignment option, incl. LUT+table overhead!)
 *   D4: + Post-Match Sub-Literal Delta (x[i]-x[i-rep0]) + Joint Token Transition State (match-after-match vs after-lit)
 *   D5: + Multi-Pass Iterative EM (Pass 1 -> Pass 2 -> Pass 3 -> Pass 4 fixed-point Viterbi <-> Entropy Tables)
 *   D6: + Direction B Adaptive Byte-Transpose + Per-Column Affine/Delta/XOR Pre-Transform ("PACA v0" candidate!)
 *
 * All reported bpb numbers INCLUDE realistic table, cluster-LUT, and transform metadata costs!
 *
 * Compile: clang -O3 -march=native -lm exp_d_joint_em_lz.c -o exp_d_joint_em_lz
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HASH_BITS 18
#define HASH_SIZE (1 << HASH_BITS)
#define MAX_CHAIN 48
#define MIN_MATCH 3
#define MAX_MATCH 258
#define NUM_CLUSTERS 16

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

/* Match candidate list precomputed at each position for fast multi-pass EM Viterbi! */
typedef struct {
    uint32_t dist;
    uint16_t len;
} MatchCand;

#define MAX_CANDS_PER_POS 6

typedef struct {
    MatchCand cands[MAX_CANDS_PER_POS];
    uint8_t count;
} PosMatches;

/* Precompute Pareto-optimal match candidates (1 MiB window) using dual 3-byte + 4-byte hash chains */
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

        /* 3-byte hash chain (finds short nearby matches) */
        if (i + 3 <= n) {
            uint32_t h3 = hash3(data + i);
            int32_t cur = head3[h3];
            prev3[i] = cur;
            head3[h3] = (int32_t)i;

            int steps = 0;
            while (cur >= 0 && steps < 16) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (data[cur] == data[i] && data[cur + 1] == data[i + 1] && data[cur + 2] == data[i + 2]) {
                    size_t max_ml = n - i;
                    if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
                    uint16_t ml = 3;
                    while (ml < max_ml && data[cur + ml] == data[i + ml]) ml++;
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < MAX_CANDS_PER_POS) {
                            pm[i].cands[cnt].dist = dist;
                            pm[i].cands[cnt].len = ml;
                            cnt++;
                        } else {
                            pm[i].cands[cnt - 1].dist = dist;
                            pm[i].cands[cnt - 1].len = ml;
                        }
                        if (ml == MAX_MATCH) break;
                    }
                }
                cur = prev3[cur];
                steps++;
            }
        }

        /* 4-byte hash chain (finds deep long-range matches up to 1 MiB) */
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
                        size_t max_ml = n - i;
                        if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
                        uint16_t ml = 4;
                        while (ml < max_ml && data[cur + ml] == data[i + ml]) ml++;
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < MAX_CANDS_PER_POS) {
                                pm[i].cands[cnt].dist = dist;
                                pm[i].cands[cnt].len = ml;
                                cnt++;
                            } else {
                                pm[i].cands[cnt - 1].dist = dist;
                                pm[i].cands[cnt - 1].len = ml;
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

/* Entropy Cost Model used by both EM E-step (Viterbi DP) and M-step (evaluation + re-estimation) */
typedef struct {
    int use_rep;
    int use_o1_clusters;   /* 0 = O0, 1 = 16-cluster O1, 2 = 16-cluster O1 OR pos&3 */
    int use_pos_mod;       /* whether pos&3 won over O1 */
    int use_postmatch_dlt; /* delta literal (x[i] - x[i-rep0]) for 1st literal right after match */
    int use_joint_state;   /* condition match/lit decision & rep0 on prev_was_match */

    uint8_t ctx_lut[256];            /* maps prev_byte -> cluster [0..NUM_CLUSTERS-1] */
    float lit_cost[NUM_CLUSTERS][256];
    float post_dlt_cost[256];        /* cost of 1st literal after match coded as delta vs rep0 */
    float ll_cost[32];               /* literal run length bin cost */
    float ml_cost[32];               /* match length bin cost (ml - 2) */
    float off_cost[2][32];           /* [prev_was_match][off_bin]: 0..2=rep0..2, 3..=log2(dist)+3 */
    float seq_overhead[2];           /* transition cost for starting a match given prev_was_match */
    double table_header_bits;        /* exact table serialization overhead */
} CostModel;

static void init_heuristic_costs(CostModel *cm, int use_rep, int use_o1, int use_dlt, int use_joint) {
    memset(cm, 0, sizeof(*cm));
    cm->use_rep = use_rep;
    cm->use_o1_clusters = use_o1;
    cm->use_postmatch_dlt = use_dlt;
    cm->use_joint_state = use_joint;
    for (int i = 0; i < 256; i++) cm->ctx_lut[i] = (uint8_t)(i >> 4);
    for (int c = 0; c < NUM_CLUSTERS; c++)
        for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int s = 0; s < 256; s++) cm->post_dlt_cost[s] = 6.0f;
    for (int i = 0; i < 32; i++) {
        cm->ll_cost[i] = 3.0f + 0.3f * (float)i;
        cm->ml_cost[i] = 3.0f + 0.3f * (float)i;
        for (int st = 0; st < 2; st++) {
            if (i < 3) cm->off_cost[st][i] = 2.0f + (float)i * 1.2f;
            else cm->off_cost[st][i] = 4.5f + (float)(i - 3); /* includes extra bits? No, extra bits added separately! */
        }
    }
    for (int st = 0; st < 2; st++) {
        for (int i = 3; i < 32; i++) cm->off_cost[st][i] = 4.5f;
    }
    cm->seq_overhead[0] = 2.0f;
    cm->seq_overhead[1] = 2.0f;
}

static inline int ll_to_bin(uint32_t ll, int *extra) {
    if (ll < 16) { *extra = 0; return (int)ll; }
    int b = ilog2_u32(ll - 15);
    *extra = b;
    int bin = 16 + b;
    return bin < 32 ? bin : 31;
}

static inline int ml_to_bin(uint32_t ml, int *extra) {
    uint32_t a = (ml >= 2) ? (ml - 2) : 0;
    if (a < 16) { *extra = 0; return (int)a; }
    int b = ilog2_u32(a - 15);
    *extra = b;
    int bin = 16 + b;
    return bin < 32 ? bin : 31;
}

/* Parsed token representation */
typedef struct {
    uint32_t pos;
    uint16_t len;     /* 0 = literal, >=2 = match */
    uint32_t dist;    /* match distance */
    int8_t   rep_idx; /* -1 = new dist, 0..2 = rep0..2 */
} Token;

/* Greedy LZ77 parse (D0 baseline) */
static size_t parse_greedy(const uint8_t *data, size_t n, const PosMatches *pm, int use_rep, Token *out_toks) {
    uint32_t rep[3] = {1, 4, 8};
    size_t tcnt = 0;
    size_t i = 0;
    while (i < n) {
        uint16_t best_len = 0;
        uint32_t best_dist = 0;
        int8_t best_rep = -1;

        if (use_rep) {
            for (int r = 0; r < 3; r++) {
                uint32_t d = rep[r];
                if (d > 0 && d <= i) {
                    size_t max_ml = n - i; if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
                    uint16_t ml = 0;
                    while (ml < max_ml && data[i + ml] == data[i - d + ml]) ml++;
                    if (ml >= 2 && ml > best_len) { best_len = ml; best_dist = d; best_rep = (int8_t)r; }
                }
            }
        }
        const PosMatches *p = &pm[i];
        for (int c = 0; c < p->count; c++) {
            uint16_t ml = p->cands[c].len;
            uint32_t d = p->cands[c].dist;
            int thresh = (best_rep >= 0) ? (best_len + 2) : best_len;
            if (ml >= MIN_MATCH && ml > thresh) {
                best_len = ml; best_dist = d; best_rep = -1;
            }
        }
        if (best_len >= MIN_MATCH || (best_rep >= 0 && best_len >= 2)) {
            out_toks[tcnt].pos = (uint32_t)i;
            out_toks[tcnt].len = best_len;
            out_toks[tcnt].dist = best_dist;
            out_toks[tcnt].rep_idx = best_rep;
            tcnt++;
            if (use_rep) {
                if (best_rep == 1) { uint32_t d = rep[1]; rep[1] = rep[0]; rep[0] = d; }
                else if (best_rep == 2) { uint32_t d = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = d; }
                else if (best_rep < 0) { rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = best_dist; }
            }
            i += best_len;
        } else {
            out_toks[tcnt].pos = (uint32_t)i;
            out_toks[tcnt].len = 0;
            out_toks[tcnt].dist = rep[0];
            out_toks[tcnt].rep_idx = -1;
            tcnt++;
            i++;
        }
    }
    return tcnt;
}

/* Exact Forward Viterbi DP Optimal Parse with Rep-Offset State Tracking! */
typedef struct {
    float cost;
    uint32_t prev_pos;
    uint32_t dist;
    int8_t rep_idx;
    uint8_t prev_was_match;
    uint32_t rep[3];
} DPNode;

static size_t parse_viterbi_dp(const uint8_t *data, size_t n, const PosMatches *pm,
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

        /* 1. Transition: Literal at i */
        float lc;
        if (cm->use_postmatch_dlt && pwm && r0 > 0 && r0 <= i) {
            uint8_t dlt = (uint8_t)(data[i] - data[i - r0]);
            lc = cm->post_dlt_cost[dlt];
        } else {
            int ctx = 0;
            if (cm->use_o1_clusters) {
                if (cm->use_pos_mod) ctx = (int)(i & 3);
                else ctx = (i > 0) ? cm->ctx_lut[data[i - 1]] : 0;
            }
            lc = cm->lit_cost[ctx][data[i]];
        }
        /* Amortized small literal-run transition penalty when breaking a match run */
        float lit_trans = (pwm && cm->use_joint_state) ? 0.5f : 0.0f;
        float ncost = base + lc + lit_trans;
        if (ncost < dp[i + 1].cost) {
            dp[i + 1].cost = ncost;
            dp[i + 1].prev_pos = (uint32_t)i;
            dp[i + 1].dist = r0;
            dp[i + 1].rep_idx = -2; /* literal marker */
            dp[i + 1].prev_was_match = 0;
            dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
        }

        int st_idx = cm->use_joint_state ? pwm : 0;
        float seq_ov = cm->seq_overhead[st_idx];

        /* 2. Transitions: Repeat-offset matches */
        if (cm->use_rep) {
            uint32_t reps[3] = {r0, r1, r2};
            for (int r = 0; r < 3; r++) {
                uint32_t d = reps[r];
                if (d == 0 || d > i) continue;
                size_t max_ml = n - i; if (max_ml > MAX_MATCH) max_ml = MAX_MATCH;
                uint16_t max_l = 0;
                while (max_l < max_ml && data[i + max_l] == data[i - d + max_l]) max_l++;
                if (max_l < 2) continue;

                float oc = cm->off_cost[st_idx][r] + seq_ov;
                /* Evaluate key lengths (short lengths 2..12 + max_l, avoiding O(MAX_MATCH) inner loop) */
                uint16_t step_limit = (max_l < 16) ? max_l : 16;
                for (uint16_t l = 2; l <= max_l; l++) {
                    if (l > step_limit && l != max_l && (l & 7) != 0) continue;
                    int ex = 0;
                    int mb = ml_to_bin(l, &ex);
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
        }

        /* 3. Transitions: Normal dictionary matches */
        const PosMatches *p = &pm[i];
        uint16_t prev_l = 2;
        for (int c = 0; c < p->count; c++) {
            uint32_t d = p->cands[c].dist;
            uint16_t max_l = p->cands[c].len;
            int ob = ilog2_u32(d);
            int bin = 3 + ob; if (bin >= 32) bin = 31;
            float oc = cm->off_cost[st_idx][bin] + (float)ob + seq_ov;

            uint16_t start_l = (prev_l + 1 > MIN_MATCH) ? (prev_l + 1) : MIN_MATCH;
            for (uint16_t l = start_l; l <= max_l; l++) {
                if (l > 16 && l != max_l && (l & 7) != 0) continue;
                int ex = 0;
                int mb = ml_to_bin(l, &ex);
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

    /* Backtrack optimal token path */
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
    /* Reverse in place */
    for (size_t a = 0, b = rev_cnt - 1; a < b; a++, b--) {
        Token t = out_toks[a]; out_toks[a] = out_toks[b]; out_toks[b] = t;
    }
    free(dp);
    return rev_cnt;
}

/* M-Step: Re-estimate exact empirical probabilities, cluster 256 Order-1 contexts into NUM_CLUSTERS
 * via iterative KL-divergence K-means, update CostModel, and return exact total compressed bits
 * (INCLUDING ALL table headers + 256-byte cluster LUT overhead)!
 */
static double m_step_eval_and_update(const uint8_t *data, size_t n, const Token *toks, size_t tcnt,
                                     CostModel *cm) {
    uint32_t o1_cnt[256][256];
    uint32_t pos4_cnt[4][256];
    uint32_t o0_cnt[256] = {0};
    uint32_t dlt_cnt[256] = {0};
    uint32_t ll_cnt[32] = {0};
    uint32_t ml_cnt[32] = {0};
    uint32_t off_cnt[2][32];
    memset(o1_cnt, 0, sizeof(o1_cnt));
    memset(pos4_cnt, 0, sizeof(pos4_cnt));
    memset(off_cnt, 0, sizeof(off_cnt));

    uint32_t lit_total = 0, dlt_total = 0, ll_total = 0, ml_total = 0;
    uint32_t off_total[2] = {0, 0};
    double extra_bits = 0.0;

    uint32_t cur_ll = 0;
    uint8_t prev_was_match = 0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        if (toks[t].len == 0) {
            uint8_t ch = data[pos];
            if (cm->use_postmatch_dlt && prev_was_match && toks[t].dist > 0 && toks[t].dist <= pos) {
                uint8_t dlt = (uint8_t)(ch - data[pos - toks[t].dist]);
                dlt_cnt[dlt]++;
                dlt_total++;
            } else {
                o0_cnt[ch]++;
                uint8_t pb = (pos > 0) ? data[pos - 1] : 0;
                o1_cnt[pb][ch]++;
                pos4_cnt[pos & 3][ch]++;
                lit_total++;
            }
            cur_ll++;
            prev_was_match = 0;
        } else {
            int ex = 0;
            int lb = ll_to_bin(cur_ll, &ex);
            ll_cnt[lb]++; ll_total++;
            extra_bits += ex;

            int mb = ml_to_bin(toks[t].len, &ex);
            ml_cnt[mb]++; ml_total++;
            extra_bits += ex;

            int st = cm->use_joint_state ? (cur_ll == 0 ? 1 : 0) : 0;
            if (cm->use_rep && toks[t].rep_idx >= 0) {
                off_cnt[st][toks[t].rep_idx]++;
            } else {
                int ob = ilog2_u32(toks[t].dist);
                int bin = 3 + ob; if (bin >= 32) bin = 31;
                off_cnt[st][bin]++;
                extra_bits += ob;
            }
            off_total[st]++;
            cur_ll = 0;
            prev_was_match = 1;
        }
    }
    if (cur_ll > 0) {
        int ex = 0;
        int lb = ll_to_bin(cur_ll, &ex);
        ll_cnt[lb]++; ll_total++;
        extra_bits += ex;
    }

    double total_bits = extra_bits;
    double header_bits = 0.0;

    /* 1. Compute LL, ML, OFF entropy + update costs */
    auto_entropy:;
    {
        uint32_t nz = 0;
        double inv = ll_total ? 1.0 / (double)ll_total : 0.0;
        for (int i = 0; i < 32; i++) {
            if (ll_cnt[i]) {
                nz++;
                double p = (double)ll_cnt[i] * inv;
                total_bits -= (double)ll_cnt[i] * log2(p);
                cm->ll_cost[i] = (float)(-log2(p));
            } else cm->ll_cost[i] = 12.0f;
        }
        header_bits += nz * 6.0;

        nz = 0; inv = ml_total ? 1.0 / (double)ml_total : 0.0;
        for (int i = 0; i < 32; i++) {
            if (ml_cnt[i]) {
                nz++;
                double p = (double)ml_cnt[i] * inv;
                total_bits -= (double)ml_cnt[i] * log2(p);
                cm->ml_cost[i] = (float)(-log2(p));
            } else cm->ml_cost[i] = 12.0f;
        }
        header_bits += nz * 6.0;

        int n_st = cm->use_joint_state ? 2 : 1;
        for (int st = 0; st < n_st; st++) {
            nz = 0; inv = off_total[st] ? 1.0 / (double)off_total[st] : 0.0;
            for (int i = 0; i < 32; i++) {
                if (off_cnt[st][i]) {
                    nz++;
                    double p = (double)off_cnt[st][i] * inv;
                    total_bits -= (double)off_cnt[st][i] * log2(p);
                    cm->off_cost[st][i] = (float)(-log2(p));
                } else cm->off_cost[st][i] = 14.0f;
            }
            header_bits += nz * 6.0;
        }
        if (!cm->use_joint_state) {
            for (int i = 0; i < 32; i++) cm->off_cost[1][i] = cm->off_cost[0][i];
        }
        /* Match sequence overhead = expected LL=0 cost vs LL>0 cost */
        cm->seq_overhead[1] = cm->ll_cost[0];
        cm->seq_overhead[0] = (ll_total > ll_cnt[0] && ll_total > 0)
            ? (float)(-log2((double)(ll_total - ll_cnt[0]) / (double)ll_total)) + 1.5f
            : 2.0f;
    }

    /* 2. Post-match delta literal entropy */
    if (cm->use_postmatch_dlt && dlt_total > 0) {
        uint32_t nz = 0;
        double inv = 1.0 / (double)dlt_total;
        for (int s = 0; s < 256; s++) {
            if (dlt_cnt[s]) {
                nz++;
                double p = (double)dlt_cnt[s] * inv;
                total_bits -= (double)dlt_cnt[s] * log2(p);
                cm->post_dlt_cost[s] = (float)(-log2(p));
            } else cm->post_dlt_cost[s] = 14.0f;
        }
        header_bits += nz * 6.0;
    }

    /* 3. Main literals: O0 vs 16-Cluster O1 vs Pos-Mod-4 */
    double o0_bits = 0.0;
    uint32_t o0_nz = 0;
    if (lit_total > 0) {
        double inv = 1.0 / (double)lit_total;
        for (int s = 0; s < 256; s++) {
            if (o0_cnt[s]) {
                o0_nz++;
                o0_bits -= (double)o0_cnt[s] * log2((double)o0_cnt[s] * inv);
            }
        }
        o0_bits += o0_nz * 6.0;
    }

    if (!cm->use_o1_clusters || lit_total < 512) {
        total_bits += o0_bits;
        double inv = lit_total ? 1.0 / (double)lit_total : 1.0;
        for (int s = 0; s < 256; s++) {
            float c = o0_cnt[s] ? (float)(-log2((double)o0_cnt[s] * inv)) : 14.0f;
            for (int k = 0; k < NUM_CLUSTERS; k++) cm->lit_cost[k][s] = c;
        }
        cm->use_pos_mod = 0;
    } else {
        /* Cluster 256 prev_byte contexts into NUM_CLUSTERS via KL-K-means! */
        uint8_t lut[256];
        /* Initialize clusters by frequency-sorted stride or top-16 most frequent contexts */
        uint32_t ctx_tot[256];
        for (int p = 0; p < 256; p++) {
            uint32_t t = 0;
            for (int s = 0; s < 256; s++) t += o1_cnt[p][s];
            ctx_tot[p] = t;
            lut[p] = (uint8_t)(p % NUM_CLUSTERS);
        }
        /* Seed cluster centers with the 16 heaviest contexts */
        int used[256] = {0};
        float c_logp[NUM_CLUSTERS][256];
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            int best_p = 0; uint32_t best_t = 0;
            for (int p = 0; p < 256; p++) {
                if (!used[p] && ctx_tot[p] > best_t) { best_t = ctx_tot[p]; best_p = p; }
            }
            used[best_p] = 1;
            double tot = (double)ctx_tot[best_p] + 256.0 * 0.1;
            for (int s = 0; s < 256; s++) c_logp[k][s] = (float)(-log2((o1_cnt[best_p][s] + 0.1) / tot));
        }

        uint32_t cl_cnt[NUM_CLUSTERS][256];
        for (int it = 0; it < 6; it++) {
            /* Assign each context p to cluster k minimizing cross-entropy */
            for (int p = 0; p < 256; p++) {
                if (!ctx_tot[p]) { lut[p] = 0; continue; }
                double best_c = 1e30; int best_k = 0;
                for (int k = 0; k < NUM_CLUSTERS; k++) {
                    double c = 0.0;
                    for (int s = 0; s < 256; s++) {
                        if (o1_cnt[p][s]) c += (double)o1_cnt[p][s] * c_logp[k][s];
                    }
                    if (c < best_c) { best_c = c; best_k = k; }
                }
                lut[p] = (uint8_t)best_k;
            }
            /* Recompute cluster distributions */
            memset(cl_cnt, 0, sizeof(cl_cnt));
            for (int p = 0; p < 256; p++) {
                int k = lut[p];
                for (int s = 0; s < 256; s++) cl_cnt[k][s] += o1_cnt[p][s];
            }
            for (int k = 0; k < NUM_CLUSTERS; k++) {
                double tot = 256.0 * 0.1;
                for (int s = 0; s < 256; s++) tot += cl_cnt[k][s];
                for (int s = 0; s < 256; s++) c_logp[k][s] = (float)(-log2((cl_cnt[k][s] + 0.1) / tot));
            }
        }

        /* Compute exact bits for 16-cluster O1 (including 256 * 4 bits = 1024 bits LUT + per-cluster table headers!) */
        double cl_bits = 1024.0;
        for (int k = 0; k < NUM_CLUSTERS; k++) {
            uint32_t tot = 0, nz = 0;
            for (int s = 0; s < 256; s++) { if (cl_cnt[k][s]) { tot += cl_cnt[k][s]; nz++; } }
            if (!tot) continue;
            double inv = 1.0 / (double)tot;
            for (int s = 0; s < 256; s++) {
                if (cl_cnt[k][s]) cl_bits -= (double)cl_cnt[k][s] * log2((double)cl_cnt[k][s] * inv);
            }
            cl_bits += nz * 5.5;
        }

        /* Also compute Pos-Mod-4 bits (for 4-byte aligned binaries/floats!) */
        double p4_bits = 8.0;
        for (int k = 0; k < 4; k++) {
            uint32_t tot = 0, nz = 0;
            for (int s = 0; s < 256; s++) { if (pos4_cnt[k][s]) { tot += pos4_cnt[k][s]; nz++; } }
            if (!tot) continue;
            double inv = 1.0 / (double)tot;
            for (int s = 0; s < 256; s++) {
                if (pos4_cnt[k][s]) p4_bits -= (double)pos4_cnt[k][s] * log2((double)pos4_cnt[k][s] * inv);
            }
            p4_bits += nz * 5.5;
        }

        /* Pick best among O0, 16-cluster O1, and Pos-Mod-4 (1-byte mode header) */
        if (cm->use_o1_clusters == 2 && p4_bits < cl_bits && p4_bits < o0_bits) {
            cm->use_pos_mod = 1;
            total_bits += p4_bits;
            for (int k = 0; k < 4; k++) {
                double tot = 256.0 * 0.05;
                for (int s = 0; s < 256; s++) tot += pos4_cnt[k][s];
                for (int s = 0; s < 256; s++) cm->lit_cost[k][s] = (float)(-log2((pos4_cnt[k][s] + 0.05) / tot));
            }
        } else if (cl_bits < o0_bits) {
            cm->use_pos_mod = 0;
            memcpy(cm->ctx_lut, lut, 256);
            total_bits += cl_bits;
            for (int k = 0; k < NUM_CLUSTERS; k++) {
                double tot = 256.0 * 0.05;
                for (int s = 0; s < 256; s++) tot += cl_cnt[k][s];
                for (int s = 0; s < 256; s++) cm->lit_cost[k][s] = (float)(-log2((cl_cnt[k][s] + 0.05) / tot));
            }
        } else {
            cm->use_pos_mod = 0;
            total_bits += o0_bits;
            double inv = 1.0 / (double)lit_total;
            for (int s = 0; s < 256; s++) {
                float c = o0_cnt[s] ? (float)(-log2((double)o0_cnt[s] * inv)) : 14.0f;
                for (int k = 0; k < NUM_CLUSTERS; k++) cm->lit_cost[k][s] = c;
            }
        }
    }

    cm->table_header_bits = header_bits;
    return total_bits + header_bits;
}

/* Direction B Adaptive Transpose + Per-Column Algebraic Transform (same as Exp B, 64KB blocks) */
static double byte_h0(const uint8_t *buf, size_t n) {
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[buf[i]]++;
    double h = 0.0, inv = 1.0 / (double)n;
    for (int i = 0; i < 256; i++) if (cnt[i]) { double p = cnt[i]*inv; h -= p*log2(p); }
    return h;
}

static double apply_alg_pretransform(const uint8_t *in, uint8_t *out, size_t n, int *activated) {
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
        double best_score = byte_h0(src, len) * (double)len;
        memcpy(dst, src, len);
        int best_W = 1;

        for (int wi = 0; wi < 5; wi++) {
            int W = widths[wi];
            size_t rows = len / (size_t)W;
            size_t rem = len - rows * (size_t)W;
            double score = 4.0 + 2.0 * W;
            size_t out_pos = 0;
            for (int c = 0; c < W; c++) {
                for (size_t r = 0; r < rows; r++) col_in[r] = src[r * (size_t)W + (size_t)c];
                double cb = byte_h0(col_in, rows);
                memcpy(col_best, col_in, rows);
                /* Delta-1 */
                for (size_t r = 0; r < rows; r++) col_try[r] = r ? (uint8_t)(col_in[r] - col_in[r-1]) : col_in[r];
                double h = byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); }
                /* Affine-2 */
                for (size_t r = 0; r < rows; r++) {
                    if (r >= 2) col_try[r] = (uint8_t)((int)col_in[r] - (2*(int)col_in[r-1] - (int)col_in[r-2]));
                    else if (r == 1) col_try[r] = (uint8_t)(col_in[1] - col_in[0]);
                    else col_try[r] = col_in[0];
                }
                h = byte_h0(col_try, rows);
                if (h < cb) { cb = h; memcpy(col_best, col_try, rows); }
                /* XOR-1 */
                for (size_t r = 0; r < rows; r++) col_try[r] = r ? (uint8_t)(col_in[r] ^ col_in[r-1]) : col_in[r];
                h = byte_h0(col_try, rows);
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
    const int NF = 6;

    printf("=== EXPERIMENT D: ABLATION OF FACTORIZED TOKEN-STREAM MATH & ITERATIVE EM OPTIMAL PARSING ===\n");
    printf("All configs use 1 MiB sliding window and INCLUDE realistic table/cluster/transform headers.\n\n");
    printf("%-20s | %7s | %7s | %7s | %7s | %7s | %7s %7s %7s | %7s\n",
           "File", "D0 Grdy", "D1 DP1", "D2 +Rep", "D3 +O1C", "D4 +Dlt",
           "EM-It2", "EM-It3", "EM-It4", "D6 PACA");
    printf("--------------------------------------------------------------------------------------------------------------------\n");

    double avg[9] = {0};
    Token *toks = (Token *)malloc(1048576 * sizeof(Token));

    for (int f = 0; f < NF; f++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/math_lab/corpus/%s", files[f]);
        size_t n = 0;
        uint8_t *buf = read_file(path, &n);
        PosMatches *pm = precompute_matches(buf, n);
        CostModel cm;

        /* D0: Greedy, no rep, O0 */
        init_heuristic_costs(&cm, 0, 0, 0, 0);
        size_t tc = parse_greedy(buf, n, pm, 0, toks);
        double d0 = m_step_eval_and_update(buf, n, toks, tc, &cm) / (double)n;

        /* D1: Viterbi DP Pass 1, no rep, O0 */
        init_heuristic_costs(&cm, 0, 0, 0, 0);
        tc = parse_viterbi_dp(buf, n, pm, &cm, toks);
        double d1 = m_step_eval_and_update(buf, n, toks, tc, &cm) / (double)n;

        /* D2: + 3 Repeat Offsets */
        init_heuristic_costs(&cm, 1, 0, 0, 0);
        tc = parse_viterbi_dp(buf, n, pm, &cm, toks);
        double d2 = m_step_eval_and_update(buf, n, toks, tc, &cm) / (double)n;

        /* D3: + 16-Cluster Order-1 / Pos-Mod-4 Literals */
        init_heuristic_costs(&cm, 1, 2, 0, 0);
        tc = parse_viterbi_dp(buf, n, pm, &cm, toks);
        double d3 = m_step_eval_and_update(buf, n, toks, tc, &cm) / (double)n;

        /* D4: + Post-Match Sub-Literal Delta + Joint Token State (Pass 1) */
        init_heuristic_costs(&cm, 1, 2, 1, 1);
        tc = parse_viterbi_dp(buf, n, pm, &cm, toks);
        double d4 = m_step_eval_and_update(buf, n, toks, tc, &cm) / (double)n;

        /* D5: Iterative EM Iterations 2, 3, 4 on D4! */
        double em[3];
        for (int it = 0; it < 3; it++) {
            tc = parse_viterbi_dp(buf, n, pm, &cm, toks);
            em[it] = m_step_eval_and_update(buf, n, toks, tc, &cm) / (double)n;
        }

        /* D6: Grand Unification (Direction B Adaptive Algebraic Transform + D5 EM Optimal LZ!) */
        uint8_t *alg = (uint8_t *)malloc(n);
        int activated = 0;
        double meta_bits = apply_alg_pretransform(buf, alg, n, &activated);
        double d6 = em[2];
        if (activated) {
            PosMatches *pm_alg = precompute_matches(alg, n);
            CostModel cm_a;
            init_heuristic_costs(&cm_a, 1, 2, 1, 1);
            double best_a = 1e30;
            for (int it = 0; it < 4; it++) {
                tc = parse_viterbi_dp(alg, n, pm_alg, &cm_a, toks);
                double v = (m_step_eval_and_update(alg, n, toks, tc, &cm_a) + meta_bits) / (double)n;
                if (v < best_a) best_a = v;
            }
            if (best_a < d6) d6 = best_a;
            free(pm_alg);
        }

        double vals[9] = {d0, d1, d2, d3, d4, em[0], em[1], em[2], d6};
        for (int j = 0; j < 9; j++) avg[j] += vals[j] / NF;

        printf("%-20s | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f %7.4f %7.4f | %7.4f\n",
               files[f], d0, d1, d2, d3, d4, em[0], em[1], em[2], d6);
        fflush(stdout);

        free(alg);
        free(pm);
        free(buf);
    }

    printf("--------------------------------------------------------------------------------------------------------------------\n");
    printf("%-20s | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f %7.4f %7.4f | %7.4f\n",
           "AVERAGE (6 MiB)", avg[0], avg[1], avg[2], avg[3], avg[4], avg[5], avg[6], avg[7], avg[8]);

    free(toks);
    return 0;
}
