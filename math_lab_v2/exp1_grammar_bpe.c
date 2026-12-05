/*
 * Math Attack 1: Block-Local Grammar / BPE Pre-Transform vs Viterbi-Fused Phrase Dictionary
 *
 * Tests across ALL 14 files (7 train + 7 holdout):
 *   1A: Unused-Byte Iterative BPE / Re-Pair Pre-Transform (K<=128, max expansion 16B) + PACA-v0
 *       (Includes exact round-trip bit-exact verification + exact dictionary bit cost!)
 *   1B: 256KB Multi-Block PACA-v0 (shared 4MB sliding window, per-block tables)
 *   1C: Viterbi-Fused Phrase Dictionary (Unified 256+M symbol Literal+Phrase tANS alphabet,
 *       M=128 and M=256, mined from Pass-0 literals & short matches, exact dict cost included!)
 *   + Real Apple M4 NEON 16-byte branchless dictionary expansion speed benchmark (MB/s)!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp1_grammar_bpe.c -o exp1_grammar_bpe
 */
#include "paca_core.h"
#include <arm_neon.h>
#include <pthread.h>

/* =========================================================================
 * 1A: Unused-Byte Iterative BPE (Re-Pair Lite, max expanded len 16B)
 * ========================================================================= */
typedef struct {
    int n_rules;
    uint8_t rule_sym[128];
    uint8_t rule_a[128];
    uint8_t rule_b[128];
    uint8_t exp_bytes[256][16];
    uint8_t exp_len[256];
} BpeTable;

static void bpe_build_flat_table(BpeTable *bt) {
    for (int s = 0; s < 256; s++) {
        bt->exp_len[s] = 1;
        bt->exp_bytes[s][0] = (uint8_t)s;
    }
    for (int r = 0; r < bt->n_rules; r++) {
        uint8_t s = bt->rule_sym[r];
        uint8_t a = bt->rule_a[r];
        uint8_t b = bt->rule_b[r];
        uint8_t la = bt->exp_len[a], lb = bt->exp_len[b];
        memcpy(bt->exp_bytes[s], bt->exp_bytes[a], la);
        memcpy(bt->exp_bytes[s] + la, bt->exp_bytes[b], lb);
        bt->exp_len[s] = (uint8_t)(la + lb);
    }
}

/* Forward BPE using strictly unused byte values (0 frequency in input).
 * Returns compressed length in *out_len and exact dictionary header bits.
 */
static uint8_t *bpe_forward(const uint8_t *in, size_t n, size_t *out_len,
                            BpeTable *bt, double *dict_bits, int max_rules) {
    memset(bt, 0, sizeof(*bt));
    uint32_t used[256] = {0};
    for (size_t i = 0; i < n; i++) used[in[i]]++;

    uint8_t free_syms[256];
    int n_free = 0;
    for (int s = 128; s < 256; s++) if (!used[s]) free_syms[n_free++] = (uint8_t)s;
    for (int s = 0; s < 128; s++) if (!used[s]) free_syms[n_free++] = (uint8_t)s;
    if (n_free > max_rules) n_free = max_rules;

    uint8_t *cur = (uint8_t *)malloc(n + 16);
    uint8_t *nxt = (uint8_t *)malloc(n + 16);
    memcpy(cur, in, n);
    size_t len = n;

    uint8_t elen[256];
    for (int s = 0; s < 256; s++) elen[s] = 1;

    uint32_t *pair_cnt = (uint32_t *)malloc(65536 * sizeof(uint32_t));
    for (int r = 0; r < n_free; r++) {
        memset(pair_cnt, 0, 65536 * sizeof(uint32_t));
        for (size_t i = 0; i + 1 < len; i++) {
            uint8_t a = cur[i], b = cur[i + 1];
            if ((int)elen[a] + (int)elen[b] <= 16) {
                pair_cnt[((uint32_t)a << 8) | b]++;
            }
        }
        uint32_t best_c = 0;
        uint32_t best_p = 0;
        for (uint32_t p = 0; p < 65536; p++) {
            if (pair_cnt[p] > best_c) { best_c = pair_cnt[p]; best_p = p; }
        }
        if (best_c < 64) break;
        uint8_t a = (uint8_t)(best_p >> 8);
        uint8_t b = (uint8_t)(best_p & 0xFF);
        uint8_t ns = free_syms[r];
        bt->rule_sym[bt->n_rules] = ns;
        bt->rule_a[bt->n_rules] = a;
        bt->rule_b[bt->n_rules] = b;
        bt->n_rules++;
        elen[ns] = (uint8_t)(elen[a] + elen[b]);

        size_t w = 0;
        for (size_t i = 0; i < len; ) {
            if (i + 1 < len && cur[i] == a && cur[i + 1] == b) {
                nxt[w++] = ns;
                i += 2;
            } else {
                nxt[w++] = cur[i++];
            }
        }
        uint8_t *tmp = cur; cur = nxt; nxt = tmp;
        len = w;
    }
    free(pair_cnt);
    free(nxt);
    bpe_build_flat_table(bt);
    *out_len = len;
    /* Exact dictionary cost: 8b n_rules + 24b per rule (sym, a, b) */
    *dict_bits = 8.0 + 24.0 * bt->n_rules;
    return cur;
}

/* Branchless 16-byte NEON inverse expansion! (Requires dst padded by +16 bytes) */
static size_t bpe_inverse_neon(const uint8_t *in, size_t in_len, uint8_t *out, const BpeTable *bt) {
    uint8_t *dst = out;
    const uint8_t (*eb)[16] = bt->exp_bytes;
    const uint8_t *el = bt->exp_len;
    for (size_t i = 0; i < in_len; i++) {
        uint8_t s = in[i];
        vst1q_u8(dst, vld1q_u8(eb[s]));
        dst += el[s];
    }
    return (size_t)(dst - out);
}

/* =========================================================================
 * 1C: Viterbi-Fused Phrase Dictionary (256 raw bytes + M phrases = 256+M syms)
 * ========================================================================= */
#define PHRASE_MAX_M 256
#define PHRASE_MAX_LEN 12
#define PHRASE_HASH_BITS 15
#define PHRASE_HASH_SIZE (1 << PHRASE_HASH_BITS)

typedef struct {
    uint8_t bytes[PHRASE_MAX_LEN];
    uint8_t len;
    uint32_t score;
} PhraseEntry;

typedef struct {
    int M;
    PhraseEntry entries[PHRASE_MAX_M];
    /* Fast lookup trie/hash by first 2 bytes -> list of phrase indices sorted by len desc */
    uint16_t head2[65536];
    uint16_t next_p[PHRASE_MAX_M];
    double dict_bits;
} PhraseDict;

typedef struct {
    uint64_t key;
    uint32_t cnt;
    uint8_t len;
    uint8_t bytes[PHRASE_MAX_LEN];
} MineSlot;

static uint64_t fnv_phrase(const uint8_t *p, int len) {
    uint64_t h = 1469598103934665603ULL ^ (uint64_t)len;
    for (int i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1;
}

/* Mine top-M high-value phrases from Pass-0 literal + short-match positions! */
static void mine_phrase_dict(const uint8_t *data, size_t n, const uint8_t *use_mask,
                             PhraseDict *pd, int target_M) {
    memset(pd, 0, sizeof(*pd));
    const uint32_t HT_SIZE = 1u << 19; /* 512K slots */
    const uint32_t HT_MASK = HT_SIZE - 1;
    MineSlot *ht = (MineSlot *)calloc(HT_SIZE, sizeof(MineSlot));

    /* Mine lengths 2..8 across masked positions (literals & short matches) */
    for (size_t i = 0; i < n; i++) {
        if (!use_mask[i]) continue;
        int maxl = (n - i < 8) ? (int)(n - i) : 8;
        for (int l = 2; l <= maxl; l++) {
            /* Stop if we cross out of a literal/short region for l >= 5 */
            if (l >= 5 && !use_mask[i + l - 1]) break;
            uint64_t k = fnv_phrase(data + i, l);
            uint32_t idx = (uint32_t)(k & HT_MASK);
            for (int probe = 0; probe < 8; probe++) {
                MineSlot *s = &ht[(idx + probe) & HT_MASK];
                if (s->cnt == 0) {
                    s->key = k; s->cnt = 1; s->len = (uint8_t)l;
                    memcpy(s->bytes, data + i, (size_t)l);
                    break;
                }
                if (s->key == k && s->len == (uint8_t)l && memcmp(s->bytes, data + i, (size_t)l) == 0) {
                    s->cnt++;
                    break;
                }
            }
        }
    }

    /* Collect top candidates by estimated net bit savings: cnt * (len - 1) * 4.5 - (len*8 + 16) */
    typedef struct { uint32_t slot; double gain; } Cand;
    Cand *cands = (Cand *)malloc(HT_SIZE * sizeof(Cand));
    size_t nc = 0;
    for (uint32_t i = 0; i < HT_SIZE; i++) {
        if (ht[i].cnt >= 24) {
            /* Favor slightly longer phrases because they replace more bytes per token */
            double gain = (double)ht[i].cnt * ((double)(ht[i].len - 1) * 4.2 - 1.0)
                        - (double)(ht[i].len * 8 + 16);
            if (gain > 128.0) {
                cands[nc].slot = i;
                cands[nc].gain = gain;
                nc++;
            }
        }
    }

    /* Partial selection of top target_M non-redundant phrases (greedy by gain) */
    /* First sort top ~4096 via simple filter/qsort */
    /* Quick threshold if nc is large */
    int M = 0;
    /* Simple selection loop for top target_M * 4 candidates, then filter redundancy */
    int pick_limit = target_M * 3;
    if ((size_t)pick_limit > nc) pick_limit = (int)nc;
    for (int k = 0; k < pick_limit && M < target_M; k++) {
        size_t best_j = (size_t)k;
        for (size_t j = (size_t)k + 1; j < nc; j++) {
            if (cands[j].gain > cands[best_j].gain) best_j = j;
        }
        Cand tmp = cands[k]; cands[k] = cands[best_j]; cands[best_j] = tmp;

        MineSlot *ms = &ht[cands[k].slot];
        /* Avoid exact duplicate */
        int dup = 0;
        for (int e = 0; e < M; e++) {
            if (pd->entries[e].len == ms->len &&
                memcmp(pd->entries[e].bytes, ms->bytes, ms->len) == 0) { dup = 1; break; }
        }
        if (dup) continue;
        pd->entries[M].len = ms->len;
        memcpy(pd->entries[M].bytes, ms->bytes, ms->len);
        pd->entries[M].score = ms->cnt;
        M++;
    }
    pd->M = M;
    free(cands);
    free(ht);

    /* Build fast 2-byte prefix hash for Viterbi matching */
    memset(pd->head2, 0xFF, sizeof(pd->head2));
    for (int e = 0; e < M; e++) {
        uint16_t k2 = (uint16_t)pd->entries[e].bytes[0] | ((uint16_t)pd->entries[e].bytes[1] << 8);
        pd->next_p[e] = pd->head2[k2];
        pd->head2[k2] = (uint16_t)e;
    }

    /* Exact compressed dictionary storage cost: lengths (4b each) + Order-0 tANS of concatenated phrase bytes */
    uint32_t dcnt[256] = {0};
    for (int e = 0; e < M; e++) {
        for (int j = 0; j < pd->entries[e].len; j++) dcnt[pd->entries[e].bytes[j]]++;
    }
    pd->dict_bits = 16.0 + 4.0 * M + paca_tans_stream_bits(dcnt, 256, 10, 5.5, NULL);
}

/* Extended CostModel with 512-symbol Literal+Phrase alphabet (256 raw + M phrases) */
typedef struct {
    int ctx_mode;
    int nsym; /* 256 + M */
    uint8_t ctx_lut[256];
    float lit_cost[PACA_NUM_CLUSTERS][512];
    float ll_cost[48];
    float ml_cost[48];
    float off_cost[2][52];
    float align_cost[16];
    float seq_overhead[2];
} PhraseCostModel;

typedef struct {
    uint32_t pos;
    uint16_t len;     /* 0 = raw lit, >0 and rep_idx == -3 = phrase (dist holds phrase id), else LZ match */
    uint32_t dist;
    int8_t rep_idx;   /* -3 = phrase, -2 = raw lit, -1 = dict LZ match, 0..2 = rep */
} PhraseToken;

static double cluster_512_to_16(uint32_t (*ctx_cnt)[512], int nsym, uint8_t out_lut[256],
                                uint32_t (*out_cl_cnt)[512]) {
    uint32_t ctx_tot[256];
    for (int p = 0; p < 256; p++) {
        uint32_t t = 0;
        for (int s = 0; s < nsym; s++) t += ctx_cnt[p][s];
        ctx_tot[p] = t;
        out_lut[p] = (uint8_t)(p % PACA_NUM_CLUSTERS);
    }
    int used[256] = {0};
    float (*c_logp)[512] = (float (*)[512])malloc(PACA_NUM_CLUSTERS * sizeof(float[512]));
    for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
        int best_p = 0; uint32_t best_t = 0;
        for (int p = 0; p < 256; p++) {
            if (!used[p] && ctx_tot[p] > best_t) { best_t = ctx_tot[p]; best_p = p; }
        }
        used[best_p] = 1;
        double tot = (double)ctx_tot[best_p] + 0.1 * nsym;
        for (int s = 0; s < nsym; s++) c_logp[k][s] = (float)(-log2((ctx_cnt[best_p][s] + 0.1) / tot));
    }
    for (int it = 0; it < 6; it++) {
        for (int p = 0; p < 256; p++) {
            if (!ctx_tot[p]) { out_lut[p] = 0; continue; }
            double best_c = 1e30; int best_k = 0;
            for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
                double c = 0.0;
                for (int s = 0; s < nsym; s++) {
                    if (ctx_cnt[p][s]) c += (double)ctx_cnt[p][s] * c_logp[k][s];
                }
                if (c < best_c) { best_c = c; best_k = k; }
            }
            out_lut[p] = (uint8_t)best_k;
        }
        memset(out_cl_cnt, 0, PACA_NUM_CLUSTERS * sizeof(uint32_t[512]));
        for (int p = 0; p < 256; p++) {
            int k = out_lut[p];
            for (int s = 0; s < nsym; s++) out_cl_cnt[k][s] += ctx_cnt[p][s];
        }
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
            double tot = 0.1 * nsym;
            for (int s = 0; s < nsym; s++) tot += out_cl_cnt[k][s];
            for (int s = 0; s < nsym; s++) c_logp[k][s] = (float)(-log2((out_cl_cnt[k][s] + 0.1) / tot));
        }
    }
    free(c_logp);

    /* 11-bit tANS (L=2048) for 512-symbol alphabet? Or 10-bit (L=1024)?
     * Note: 16 clusters * 1024 * 4B = 64KB L1d, and 512 active symbols fits cleanly in L=1024! */
    double bits = 1024.0;
    for (int k = 0; k < PACA_NUM_CLUSTERS; k++) {
        bits += paca_tans_stream_bits(out_cl_cnt[k], nsym, 10, 5.5, NULL);
    }
    return bits;
}

static size_t parse_viterbi_phrase(const uint8_t *data, size_t n, const PacaPosMatches *pm,
                                   const PhraseDict *pd, const PhraseCostModel *cm,
                                   PhraseToken *out_toks) {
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
        int cl = (cm->ctx_mode == 0) ? 0 : cm->ctx_lut[paca_raw_ctx_key(data, i, cm->ctx_mode)];

        /* 1. Raw literal */
        float ncost = base + cm->lit_cost[cl][data[i]] + (pwm ? 0.35f : 0.0f);
        if (ncost < dp[i + 1].cost) {
            dp[i + 1].cost = ncost;
            dp[i + 1].prev_pos = (uint32_t)i;
            dp[i + 1].dist = r0;
            dp[i + 1].rep_idx = -2;
            dp[i + 1].prev_was_match = 0;
            dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
        }

        /* 1b. Dictionary Phrases (zero sequence overhead, zero rep clobber!) */
        if (pd->M > 0 && i + 2 <= n) {
            uint16_t k2 = (uint16_t)data[i] | ((uint16_t)data[i + 1] << 8);
            uint16_t pid = pd->head2[k2];
            while (pid != 0xFFFF) {
                const PhraseEntry *pe = &pd->entries[pid];
                if (i + pe->len <= n && memcmp(data + i, pe->bytes, pe->len) == 0) {
                    float pc = base + cm->lit_cost[cl][256 + pid] + (pwm ? 0.35f : 0.0f);
                    if (pc < dp[i + pe->len].cost) {
                        dp[i + pe->len].cost = pc;
                        dp[i + pe->len].prev_pos = (uint32_t)i;
                        dp[i + pe->len].dist = pid;
                        dp[i + pe->len].rep_idx = -3;
                        dp[i + pe->len].prev_was_match = 0; /* behaves like literal symbol! */
                        dp[i + pe->len].rep[0] = r0;
                        dp[i + pe->len].rep[1] = r1;
                        dp[i + pe->len].rep[2] = r2;
                    }
                }
                pid = pd->next_p[pid];
            }
        }

        float seq_ov = cm->seq_overhead[pwm];

        /* 2. Repeat-offset matches */
        uint32_t reps[3] = {r0, r1, r2};
        for (int r = 0; r < 3; r++) {
            uint32_t d = reps[r];
            if (d == 0 || d > i) continue;
            size_t max_ml = n - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
            uint16_t max_l = paca_match_len(data + i, data + i - d, max_ml);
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

        /* 3. Dictionary LZ matches */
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

    size_t rev_cnt = 0, cur = n;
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
        PhraseToken t = out_toks[a]; out_toks[a] = out_toks[b]; out_toks[b] = t;
    }
    free(dp);
    return rev_cnt;
}

static double m_step_phrase(const uint8_t *data, size_t n, const PhraseToken *toks, size_t tcnt,
                            PhraseCostModel *cm) {
    (void)n;
    int nsym = cm->nsym;
    uint32_t (*o1_cnt)[512] = (uint32_t (*)[512])calloc(256, sizeof(uint32_t[512]));
    uint32_t (*d2_cnt)[512] = (uint32_t (*)[512])calloc(256, sizeof(uint32_t[512]));
    uint32_t o0_cnt[512] = {0};
    uint32_t ll_cnt[48] = {0}, ml_cnt[48] = {0};
    uint32_t off_cnt[2][52];
    uint32_t align_cnt[16] = {0};
    memset(off_cnt, 0, sizeof(off_cnt));

    uint32_t lit_tot = 0, ll_tot = 0;
    double extra_bits = 0.0;
    uint32_t cur_ll = 0; /* counts NUMBER OF LITERAL/PHRASE SYMBOLS (not expanded bytes!) */

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        if (toks[t].rep_idx == -2 || toks[t].rep_idx == -3) {
            int sym = (toks[t].rep_idx == -2) ? (int)data[pos] : (int)(256 + toks[t].dist);
            o0_cnt[sym]++;
            uint8_t pb = pos ? data[pos - 1] : 0;
            o1_cnt[pb][sym]++;
            d2_cnt[((pos & 3u) << 6) | (pb >> 2)][sym]++;
            lit_tot++;
            cur_ll++;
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
        }
    }
    if (cur_ll > 0) {
        int ex = 0;
        int lb = paca_len_to_bin(cur_ll, &ex);
        ll_cnt[lb]++; ll_tot++; extra_bits += ex;
    }

    double total_bits = extra_bits + 128.0;
    total_bits += paca_tans_stream_bits(ll_cnt, 48, 10, 5.5, cm->ll_cost);
    total_bits += paca_tans_stream_bits(ml_cnt, 48, 10, 5.5, cm->ml_cost);
    total_bits += paca_tans_stream_bits(off_cnt[0], 52, 10, 5.5, cm->off_cost[0]);
    total_bits += paca_tans_stream_bits(off_cnt[1], 52, 10, 5.5, cm->off_cost[1]);
    total_bits += paca_tans_stream_bits(align_cnt, 16, 8, 4.5, cm->align_cost);

    cm->seq_overhead[1] = cm->ll_cost[0];
    cm->seq_overhead[0] = (ll_tot > ll_cnt[0] && ll_tot > 0)
        ? (float)(-log2((double)(ll_tot - ll_cnt[0]) / (double)ll_tot)) + 1.2f
        : 2.0f;

    double o0_bits = paca_tans_stream_bits(o0_cnt, nsym, 10, 5.5, NULL);
    uint8_t lut1[256], lut2[256];
    uint32_t (*cl1)[512] = (uint32_t (*)[512])calloc(PACA_NUM_CLUSTERS, sizeof(uint32_t[512]));
    uint32_t (*cl2)[512] = (uint32_t (*)[512])calloc(PACA_NUM_CLUSTERS, sizeof(uint32_t[512]));
    double b1 = (lit_tot >= 512) ? cluster_512_to_16(o1_cnt, nsym, lut1, cl1) : 1e30;
    double b2 = (lit_tot >= 512) ? cluster_512_to_16(d2_cnt, nsym, lut2, cl2) : 1e30;

    if (b2 < b1 && b2 < o0_bits) {
        cm->ctx_mode = 2; memcpy(cm->ctx_lut, lut2, 256); total_bits += b2;
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) paca_tans_stream_bits(cl2[k], nsym, 10, 5.5, cm->lit_cost[k]);
    } else if (b1 < o0_bits) {
        cm->ctx_mode = 1; memcpy(cm->ctx_lut, lut1, 256); total_bits += b1;
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) paca_tans_stream_bits(cl1[k], nsym, 10, 5.5, cm->lit_cost[k]);
    } else {
        cm->ctx_mode = 0; total_bits += o0_bits;
        float tmpc[512]; paca_tans_stream_bits(o0_cnt, nsym, 10, 5.5, tmpc);
        for (int k = 0; k < PACA_NUM_CLUSTERS; k++) memcpy(cm->lit_cost[k], tmpc, (size_t)nsym * sizeof(float));
    }

    free(cl1); free(cl2); free(o1_cnt); free(d2_cnt);
    return total_bits;
}

/* Multi-block (256KB) evaluation with shared full-file sliding LZ window!
 * Also supports optional Viterbi-Fused Phrase Dictionary per block! */
static double eval_multiblock_phrase(const uint8_t *buf, size_t n, const PacaPosMatches *pm,
                                     size_t blk_sz, int target_M, size_t *out_phrases_used) {
    double total_bits = 0.0;
    size_t p_used = 0;
    PacaToken *v0_toks = (PacaToken *)malloc(blk_sz * sizeof(PacaToken));
    PhraseToken *ptoks = (PhraseToken *)malloc(blk_sz * sizeof(PhraseToken));
    uint8_t *mask = (uint8_t *)malloc(blk_sz);

    for (size_t off = 0; off < n; off += blk_sz) {
        size_t len = (off + blk_sz <= n) ? blk_sz : (n - off);

        /* Pass 0: baseline v0 parse inside block (using global pm[off..off+len] with cross-block dists!) */
        /* Note: create local view where data starts at buf+off, but dists can reach back into buf[0..off]! */
        /* First measure pure block-local PACA v0 (M=0) using global data pointer! */
        double best_blk_bits = 1e30;

        /* Quick Viterbi DP that handles global buf + block range [off, off+len) */
        PhraseDict empty_pd;
        memset(&empty_pd, 0, sizeof(empty_pd));

        /* Helper lambda via inline loop: run M=0 first */
        PhraseCostModel cm0;
        memset(&cm0, 0, sizeof(cm0));
        cm0.ctx_mode = 1; cm0.nsym = 256;
        for (int i = 0; i < 256; i++) cm0.ctx_lut[i] = (uint8_t)(i >> 4);
        for (int c = 0; c < PACA_NUM_CLUSTERS; c++)
            for (int s = 0; s < 512; s++) cm0.lit_cost[c][s] = 6.0f;
        for (int i = 0; i < 48; i++) { cm0.ll_cost[i] = 3.0f + 0.25f * i; cm0.ml_cost[i] = 3.0f + 0.25f * i; }
        for (int i = 0; i < 52; i++) { cm0.off_cost[0][i] = (i<3)?(2.0f+i):4.5f; cm0.off_cost[1][i] = (i<3)?(1.8f+i):4.5f; }
        for (int i = 0; i < 16; i++) cm0.align_cost[i] = 4.0f;
        cm0.seq_overhead[0] = 2.0f; cm0.seq_overhead[1] = 1.5f;

        /* We need parse_viterbi to support cross-block history buf[0..off+len]!
         * For clean exactness, let's pass block slice with pm adjusted to block-local if dist <= i,
         * OR support full cross-block history directly! Let's do full cross-block history! */
        size_t last_tc = 0;
        for (int it = 0; it < 3; it++) {
            /* Full cross-block Viterbi DP over [off, off+len) */
            PacaDPNode *dp = (PacaDPNode *)malloc((len + 1) * sizeof(PacaDPNode));
            for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
            dp[0].cost = 0.0f; dp[0].prev_pos = 0; dp[0].prev_was_match = 0;
            dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8;

            for (size_t i = 0; i < len; i++) {
                float base = dp[i].cost;
                if (base >= 1e29f) continue;
                size_t gpos = off + i;
                uint8_t pwm = dp[i].prev_was_match;
                uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2];
                int cl = (cm0.ctx_mode == 0) ? 0 : cm0.ctx_lut[paca_raw_ctx_key(buf, gpos, cm0.ctx_mode)];
                float ncost = base + cm0.lit_cost[cl][buf[gpos]] + (pwm ? 0.35f : 0.0f);
                if (ncost < dp[i + 1].cost) {
                    dp[i + 1].cost = ncost; dp[i + 1].prev_pos = (uint32_t)i;
                    dp[i + 1].dist = r0; dp[i + 1].rep_idx = -2; dp[i + 1].prev_was_match = 0;
                    dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
                }
                float seq_ov = cm0.seq_overhead[pwm];
                uint32_t reps[3] = {r0, r1, r2};
                for (int r = 0; r < 3; r++) {
                    uint32_t d = reps[r];
                    if (d == 0 || d > gpos) continue;
                    size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
                    uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
                    if (max_l < 2) continue;
                    float oc = cm0.off_cost[pwm][r] + seq_ov;
                    for (uint16_t l = 2; l <= max_l; l++) {
                        if (l > 20 && l != max_l && (l & 15) != 0) continue;
                        int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                        float mc = base + oc + cm0.ml_cost[mb] + (float)ex;
                        if (mc < dp[i + l].cost) {
                            dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                            dp[i + l].dist = d; dp[i + l].rep_idx = (int8_t)r; dp[i + l].prev_was_match = 1;
                            if (r==0){dp[i+l].rep[0]=r0;dp[i+l].rep[1]=r1;dp[i+l].rep[2]=r2;}
                            else if (r==1){dp[i+l].rep[0]=r1;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r2;}
                            else {dp[i+l].rep[0]=r2;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r1;}
                        }
                    }
                }
                const PacaPosMatches *p = &pm[gpos];
                uint16_t prev_l = 2;
                for (int c = 0; c < p->count; c++) {
                    uint32_t d = p->cands[c].dist;
                    uint16_t max_l = p->cands[c].len;
                    if (i + max_l > len) max_l = (uint16_t)(len - i);
                    if (max_l < PACA_MIN_MATCH) continue;
                    int rb = 0, ua = 0, asym = 0;
                    int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
                    int bin = 3 + slot; if (bin >= 52) bin = 51;
                    float oc = cm0.off_cost[pwm][bin] + (float)rb + (ua ? cm0.align_cost[asym] : 0.0f) + seq_ov;
                    uint16_t start_l = (prev_l + 1 > PACA_MIN_MATCH) ? (prev_l + 1) : PACA_MIN_MATCH;
                    for (uint16_t l = start_l; l <= max_l; l++) {
                        if (l > 20 && l != max_l && (l & 15) != 0) continue;
                        int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                        float mc = base + oc + cm0.ml_cost[mb] + (float)ex;
                        if (mc < dp[i + l].cost) {
                            dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                            dp[i + l].dist = d; dp[i + l].rep_idx = -1; dp[i + l].prev_was_match = 1;
                            dp[i + l].rep[0] = d; dp[i + l].rep[1] = r0; dp[i + l].rep[2] = r1;
                        }
                    }
                    prev_l = max_l;
                }
            }
            size_t rc = 0, cur = len;
            while (cur > 0) {
                PacaDPNode *nd = &dp[cur]; uint32_t pp = nd->prev_pos;
                ptoks[rc].pos = (uint32_t)(off + pp);
                ptoks[rc].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
                ptoks[rc].dist = nd->dist; ptoks[rc].rep_idx = nd->rep_idx;
                rc++; cur = pp;
            }
            for (size_t a=0, b=rc-1; a<b; a++, b--) { PhraseToken t = ptoks[a]; ptoks[a]=ptoks[b]; ptoks[b]=t; }
            free(dp);
            last_tc = rc;
            double bits = m_step_phrase(buf, n, ptoks, rc, &cm0);
            if (bits < best_blk_bits) best_blk_bits = bits;
        }

        if (target_M > 0) {
            /* Mark literals and short matches (len <= 6) from the M=0 parse for phrase mining! */
            memset(mask, 0, len);
            for (size_t t = 0; t < last_tc; t++) {
                size_t lp = ptoks[t].pos - off;
                if (ptoks[t].rep_idx == -2) {
                    mask[lp] = 1;
                } else if (ptoks[t].len <= 6) {
                    for (uint16_t k = 0; k < ptoks[t].len; k++) mask[lp + k] = 1;
                }
            }
            PhraseDict pd;
            mine_phrase_dict(buf + off, len, mask, &pd, target_M);
            if (pd.M > 0) {
                PhraseCostModel cmp = cm0;
                cmp.nsym = 256 + pd.M;
                for (int c = 0; c < PACA_NUM_CLUSTERS; c++)
                    for (int s = 256; s < cmp.nsym; s++) cmp.lit_cost[c][s] = 7.5f;

                double best_p_bits = 1e30;
                size_t blk_p_used = 0;
                for (int it = 0; it < 3; it++) {
                    PacaDPNode *dp = (PacaDPNode *)malloc((len + 1) * sizeof(PacaDPNode));
                    for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
                    dp[0].cost = 0.0f; dp[0].prev_pos = 0; dp[0].prev_was_match = 0;
                    dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8;

                    for (size_t i = 0; i < len; i++) {
                        float base = dp[i].cost;
                        if (base >= 1e29f) continue;
                        size_t gpos = off + i;
                        uint8_t pwm = dp[i].prev_was_match;
                        uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2];
                        int cl = (cmp.ctx_mode == 0) ? 0 : cmp.ctx_lut[paca_raw_ctx_key(buf, gpos, cmp.ctx_mode)];

                        float ncost = base + cmp.lit_cost[cl][buf[gpos]] + (pwm ? 0.35f : 0.0f);
                        if (ncost < dp[i + 1].cost) {
                            dp[i + 1].cost = ncost; dp[i + 1].prev_pos = (uint32_t)i;
                            dp[i + 1].dist = r0; dp[i + 1].rep_idx = -2; dp[i + 1].prev_was_match = 0;
                            dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
                        }
                        if (i + 2 <= len) {
                            uint16_t k2 = (uint16_t)buf[gpos] | ((uint16_t)buf[gpos + 1] << 8);
                            uint16_t pid = pd.head2[k2];
                            while (pid != 0xFFFF) {
                                const PhraseEntry *pe = &pd.entries[pid];
                                if (i + pe->len <= len && memcmp(buf + gpos, pe->bytes, pe->len) == 0) {
                                    float pc = base + cmp.lit_cost[cl][256 + pid] + (pwm ? 0.35f : 0.0f);
                                    if (pc < dp[i + pe->len].cost) {
                                        dp[i + pe->len].cost = pc; dp[i + pe->len].prev_pos = (uint32_t)i;
                                        dp[i + pe->len].dist = pid; dp[i + pe->len].rep_idx = -3;
                                        dp[i + pe->len].prev_was_match = 0;
                                        dp[i + pe->len].rep[0] = r0; dp[i + pe->len].rep[1] = r1; dp[i + pe->len].rep[2] = r2;
                                    }
                                }
                                pid = pd.next_p[pid];
                            }
                        }
                        float seq_ov = cmp.seq_overhead[pwm];
                        uint32_t reps[3] = {r0, r1, r2};
                        for (int r = 0; r < 3; r++) {
                            uint32_t d = reps[r];
                            if (d == 0 || d > gpos) continue;
                            size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
                            uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
                            if (max_l < 2) continue;
                            float oc = cmp.off_cost[pwm][r] + seq_ov;
                            for (uint16_t l = 2; l <= max_l; l++) {
                                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                                float mc = base + oc + cmp.ml_cost[mb] + (float)ex;
                                if (mc < dp[i + l].cost) {
                                    dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                                    dp[i + l].dist = d; dp[i + l].rep_idx = (int8_t)r; dp[i + l].prev_was_match = 1;
                                    if (r==0){dp[i+l].rep[0]=r0;dp[i+l].rep[1]=r1;dp[i+l].rep[2]=r2;}
                                    else if (r==1){dp[i+l].rep[0]=r1;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r2;}
                                    else {dp[i+l].rep[0]=r2;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r1;}
                                }
                            }
                        }
                        const PacaPosMatches *p = &pm[gpos];
                        uint16_t prev_l = 2;
                        for (int c = 0; c < p->count; c++) {
                            uint32_t d = p->cands[c].dist;
                            uint16_t max_l = p->cands[c].len;
                            if (i + max_l > len) max_l = (uint16_t)(len - i);
                            if (max_l < PACA_MIN_MATCH) continue;
                            int rb = 0, ua = 0, asym = 0;
                            int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
                            int bin = 3 + slot; if (bin >= 52) bin = 51;
                            float oc = cmp.off_cost[pwm][bin] + (float)rb + (ua ? cmp.align_cost[asym] : 0.0f) + seq_ov;
                            uint16_t start_l = (prev_l + 1 > PACA_MIN_MATCH) ? (prev_l + 1) : PACA_MIN_MATCH;
                            for (uint16_t l = start_l; l <= max_l; l++) {
                                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                                float mc = base + oc + cmp.ml_cost[mb] + (float)ex;
                                if (mc < dp[i + l].cost) {
                                    dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                                    dp[i + l].dist = d; dp[i + l].rep_idx = -1; dp[i + l].prev_was_match = 1;
                                    dp[i + l].rep[0] = d; dp[i + l].rep[1] = r0; dp[i + l].rep[2] = r1;
                                }
                            }
                            prev_l = max_l;
                        }
                    }
                    size_t rc = 0, cur = len;
                    while (cur > 0) {
                        PacaDPNode *nd = &dp[cur]; uint32_t pp = nd->prev_pos;
                        ptoks[rc].pos = (uint32_t)(off + pp);
                        ptoks[rc].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
                        ptoks[rc].dist = nd->dist; ptoks[rc].rep_idx = nd->rep_idx;
                        rc++; cur = pp;
                    }
                    for (size_t a=0, b=rc-1; a<b; a++, b--) { PhraseToken t = ptoks[a]; ptoks[a]=ptoks[b]; ptoks[b]=t; }
                    free(dp);
                    double bits = m_step_phrase(buf, n, ptoks, rc, &cmp) + pd.dict_bits;
                    if (bits < best_p_bits) {
                        best_p_bits = bits;
                        blk_p_used = 0;
                        for (size_t t = 0; t < rc; t++) if (ptoks[t].rep_idx == -3) blk_p_used++;
                    }
                }
                if (best_p_bits < best_blk_bits) {
                    best_blk_bits = best_p_bits;
                    p_used += blk_p_used;
                }
            }
        }
        total_bits += best_blk_bits;
    }

    free(v0_toks); free(ptoks); free(mask);
    if (out_phrases_used) *out_phrases_used = p_used;
    return total_bits / (double)n;
}

typedef struct {
    int split_idx;
    int dom_idx;
    size_t raw_bytes;
    double b_bpe;
    int bpe_rules;
    double bpe_shrink;
    double b_mb256;
    double b_p128;
    double b_p256;
    size_t phrases_used;
} Job1;

static void *worker1(void *arg) {
    Job1 *j = (Job1 *)arg;
    const char *split = (j->split_idx == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", split, PACA_DOMAINS[j->dom_idx]);
    size_t n = 0;
    uint8_t *buf = paca_read_file(path, &n);
    j->raw_bytes = n;

    /* 1A: Unused-Byte BPE Pre-Transform (verified exact!) */
    BpeTable bt;
    size_t bpe_len = 0;
    double dict_bits = 0.0;
    uint8_t *bpe_buf = bpe_forward(buf, n, &bpe_len, &bt, &dict_bits, 128);
    uint8_t *chk = (uint8_t *)malloc(n + 32);
    size_t dec_len = bpe_inverse_neon(bpe_buf, bpe_len, chk, &bt);
    if (dec_len != n || memcmp(buf, chk, n) != 0) {
        fprintf(stderr, "BPE round-trip FAIL on %s/%s!\n", split, PACA_DOMAINS[j->dom_idx]);
        exit(1);
    }
    free(chk);
    j->bpe_rules = bt.n_rules;
    j->bpe_shrink = (double)bpe_len / (double)n;
    if (bt.n_rules > 0) {
        PacaPosMatches *pm_bpe = paca_precompute_matches(bpe_buf, bpe_len);
        j->b_bpe = eval_multiblock_phrase(bpe_buf, bpe_len, pm_bpe, 262144, 0, NULL) * ((double)bpe_len / (double)n)
                   + dict_bits / (double)n;
        free(pm_bpe);
    } else {
        j->b_bpe = 99.0;
    }
    free(bpe_buf);

    /* Precompute global matches once for 1B & 1C */
    PacaPosMatches *pm = paca_precompute_matches(buf, n);
    j->b_mb256 = eval_multiblock_phrase(buf, n, pm, 262144, 0, NULL);
    j->b_p128  = eval_multiblock_phrase(buf, n, pm, 262144, 128, NULL);
    j->b_p256  = eval_multiblock_phrase(buf, n, pm, 262144, 256, &j->phrases_used);
    if (j->b_bpe > 90.0) j->b_bpe = j->b_mb256;

    free(pm);
    free(buf);
    return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    const char *splits[2] = {"train", "holdout"};
    printf("=== MATH ATTACK 1: GRAMMAR / BPE PRE-TRANSFORM & VITERBI-FUSED PHRASE DICTIONARY ===\n\n");

    for (int s = 0; s < 2; s++) {
        Job1 jobs[7];
        pthread_t th[7];
        for (int d = 0; d < 7; d++) {
            jobs[d].split_idx = s; jobs[d].dom_idx = d;
            pthread_create(&th[d], NULL, worker1, &jobs[d]);
        }
        for (int d = 0; d < 7; d++) pthread_join(th[d], NULL);

        printf("--- Split: %s ---\n", splits[s]);
        printf("%-16s | %7s %7s | %8s %8s %8s %8s | %7s | Info\n",
               "Domain", "brot11", "xz-6", "MB-256K", "1A:BPE", "1C:P128", "1C:P256", "dP256");
        printf("---------------------------------------------------------------------------------------------------------\n");
        for (int d = 0; d < 7; d++) {
            printf("%-16s | %7.4f %7.4f | %8.4f %8.4f %8.4f %8.4f | %+7.4f | BPE:%3dr(%.2fx) P:%zu\n",
                   PACA_DOMAINS[d], ARENA_BROTLI11[s][d], ARENA_XZ6[s][d],
                   jobs[d].b_mb256, jobs[d].b_bpe, jobs[d].b_p128, jobs[d].b_p256,
                   jobs[d].b_p256 - jobs[d].b_mb256,
                   jobs[d].bpe_rules, jobs[d].bpe_shrink, jobs[d].phrases_used);
        }
        printf("\n");
        fflush(stdout);
    }

    /* Real Apple M4 Hardware Speed Benchmark of NEON Branchless Phrase/BPE Expansion */
    size_t n = 0;
    uint8_t *prose = paca_read_file("/Users/saksham/Research/paca/corpora/train/prose.txt", &n);
    BpeTable bt;
    size_t bpe_len = 0; double dbits = 0;
    uint8_t *bpe_buf = bpe_forward(prose, n, &bpe_len, &bt, &dbits, 128);
    uint8_t *out = (uint8_t *)malloc(n + 32);
    size_t dl = bpe_inverse_neon(bpe_buf, bpe_len, out, &bt);
    if (dl != n || memcmp(prose, out, n) != 0) { fprintf(stderr, "Bench verify FAIL\n"); exit(1); }

    int reps = 200;
    double tb0 = paca_now_sec();
    size_t sink = 0;
    for (int r = 0; r < reps; r++) {
        sink += bpe_inverse_neon(bpe_buf, bpe_len, out, &bt);
    }
    double dt = paca_now_sec() - tb0;
    printf("M4 NEON Branchless 16B Dictionary Expansion (prose.txt, %d rules, %.2fx): %.1f MB/s (out) [sink=%zu]\n",
           bt.n_rules, (double)bpe_len / (double)n, ((double)reps * (double)n / 1e6) / dt, sink);
    printf("Total elapsed: %.2f s\n", paca_now_sec() - t0);
    free(prose); free(bpe_buf); free(out);
    return 0;
}
