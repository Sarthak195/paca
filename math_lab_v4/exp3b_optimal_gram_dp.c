/*
 * Direction 3B: Optimal Streaming Block-DP + Exact-Hash2 (2-Token Matches!)
 *               + 32M-Token Window (~75-100 MiB raw!) + LDM
 *               + Multi-Block Shared Gram1024 (16 KiB L1D) & Gram2048 (32 KiB L1D)
 *               + x86 BCJ check on mozilla
 *
 * Tests whether PACA v3 breaks < 2.00 bpb on 100 MB enwik8 & crushes xz-6 on
 * osdb, dickens, webster, mozilla, and holdout — with 100% honest quantized tANS
 * + all headers/LUTs/grammar dict bits + bit-exact NEON verification!
 */
#include "paca_v4_core.h"

#define GMAX_TOK 2048
#define GMAX_EXP 16

typedef struct {
    int n_tok;
    int n_rules;
    uint8_t exp_bytes[GMAX_TOK][16] __attribute__((aligned(64)));
    uint8_t exp_len[GMAX_TOK];
    double dict_bits;
} Gram2K;

typedef struct {
    int32_t child[256];
    int16_t tok;
} TrieNode2;

static void gram2k_train(const uint8_t *data, size_t n, int target_toks, Gram2K *gt) {
    memset(gt, 0, sizeof(*gt));
    for (int b = 0; b < 256; b++) { gt->exp_bytes[b][0] = (uint8_t)b; gt->exp_len[b] = 1; }

    size_t samp_n = (n <= 1048576) ? n : 1048576;
    uint16_t *seq = (uint16_t *)malloc(samp_n * sizeof(uint16_t));
    if (n <= 1048576) {
        for (size_t i = 0; i < n; i++) seq[i] = data[i];
    } else {
        size_t chunk = samp_n / 8, pos = 0;
        for (int k = 0; k < 8; k++) {
            size_t off = ((n - chunk) * (size_t)k) / 7;
            for (size_t i = 0; i < chunk; i++) seq[pos++] = data[off + i];
        }
    }

    /* Fast open-addressed pair counter for up to 2048 tokens (4M flat array = 16 MB) */
    uint32_t *pcnt = (uint32_t *)malloc((size_t)GMAX_TOK * GMAX_TOK * sizeof(uint32_t));
    int cur_tok = 256;
    size_t slen = samp_n;

    while (cur_tok < target_toks) {
        memset(pcnt, 0, (size_t)cur_tok * (size_t)cur_tok * sizeof(uint32_t));
        for (size_t i = 0; i + 1 < slen; i++) {
            uint16_t a = seq[i], b = seq[i + 1];
            if ((int)gt->exp_len[a] + (int)gt->exp_len[b] <= GMAX_EXP)
                pcnt[(size_t)a * (size_t)cur_tok + (size_t)b]++;
        }
        int batch = (cur_tok < 320) ? 1 : ((cur_tok < 512) ? 4 : ((cur_tok < 1024) ? 16 : 32));
        if (cur_tok + batch > target_toks) batch = target_toks - cur_tok;

        uint16_t ba[32], bb[32]; int nb = 0;
        uint8_t used[GMAX_TOK] = {0};
        for (int k = 0; k < batch; k++) {
            uint32_t best_c = 10; int best_a = -1, best_b = -1;
            for (int a = 0; a < cur_tok; a++) {
                if (used[a]) continue;
                const uint32_t *row = pcnt + (size_t)a * (size_t)cur_tok;
                for (int b = 0; b < cur_tok; b++) {
                    if (used[b]) continue;
                    if (row[b] > best_c) { best_c = row[b]; best_a = a; best_b = b; }
                }
            }
            if (best_a < 0) break;
            ba[nb] = (uint16_t)best_a; bb[nb] = (uint16_t)best_b;
            used[best_a] = 1; used[best_b] = 1; nb++;
        }
        if (nb == 0) break;

        int16_t map_b[GMAX_TOK], map_t[GMAX_TOK];
        for (int a = 0; a < cur_tok; a++) { map_b[a] = -1; map_t[a] = -1; }
        for (int k = 0; k < nb; k++) {
            int nt = cur_tok + k, a = ba[k], b = bb[k];
            int la = gt->exp_len[a], lb = gt->exp_len[b];
            memcpy(gt->exp_bytes[nt], gt->exp_bytes[a], (size_t)la);
            memcpy(gt->exp_bytes[nt] + la, gt->exp_bytes[b], (size_t)lb);
            gt->exp_len[nt] = (uint8_t)(la + lb);
            map_b[a] = (int16_t)b; map_t[a] = (int16_t)nt;
        }
        size_t w = 0;
        for (size_t i = 0; i < slen; ) {
            uint16_t a = seq[i];
            if (i + 1 < slen && a < cur_tok && map_b[a] == (int16_t)seq[i + 1]) {
                seq[w++] = (uint16_t)map_t[a]; i += 2;
            } else { seq[w++] = a; i++; }
        }
        slen = w; cur_tok += nb;
    }

    gt->n_tok = cur_tok;
    gt->n_rules = cur_tok - 256;
    int rbits = (cur_tok <= 512) ? 18 : ((cur_tok <= 1024) ? 20 : 22);
    gt->dict_bits = 16.0 + (double)gt->n_rules * (double)rbits;
    free(pcnt); free(seq);
}

static size_t gram2k_encode(const uint8_t *data, size_t n, const Gram2K *gt, uint16_t *out) {
    int cap = 8192, cnt = 1;
    TrieNode2 *nd = (TrieNode2 *)malloc((size_t)cap * sizeof(TrieNode2));
    memset(nd[0].child, -1, sizeof(nd[0].child)); nd[0].tok = -1;
    for (int t = 0; t < gt->n_tok; t++) {
        int cur = 0;
        for (int i = 0; i < gt->exp_len[t]; i++) {
            uint8_t c = gt->exp_bytes[t][i];
            if (nd[cur].child[c] < 0) {
                if (cnt >= cap) { cap *= 2; nd = (TrieNode2 *)realloc(nd, (size_t)cap * sizeof(TrieNode2)); }
                memset(nd[cnt].child, -1, sizeof(nd[cnt].child)); nd[cnt].tok = -1;
                nd[cur].child[c] = cnt++;
            }
            cur = nd[cur].child[c];
        }
        nd[cur].tok = (int16_t)t;
    }
    size_t nt = 0, i = 0;
    while (i < n) {
        int cur = 0; int16_t bt = data[i]; size_t bl = 1;
        size_t lim = (i + GMAX_EXP <= n) ? GMAX_EXP : (n - i);
        for (size_t k = 0; k < lim; k++) {
            int nxt = nd[cur].child[data[i + k]];
            if (nxt < 0) break;
            cur = nxt;
            if (nd[cur].tok >= 0) { bt = nd[cur].tok; bl = k + 1; }
        }
        out[nt++] = (uint16_t)bt;
        i += bl;
    }
    free(nd);
    return nt;
}

static size_t gram2k_decode_neon(const uint16_t *tok, size_t nt, const Gram2K *gt, uint8_t *dst) {
    uint8_t *out = dst;
    const uint8_t (*eb)[16] = gt->exp_bytes;
    const uint8_t *el = gt->exp_len;
    size_t i = 0;
    for (; i + 4 <= nt; i += 4) {
        uint16_t t0 = tok[i], t1 = tok[i+1], t2 = tok[i+2], t3 = tok[i+3];
        vst1q_u8(out, vld1q_u8(eb[t0])); out += el[t0];
        vst1q_u8(out, vld1q_u8(eb[t1])); out += el[t1];
        vst1q_u8(out, vld1q_u8(eb[t2])); out += el[t2];
        vst1q_u8(out, vld1q_u8(eb[t3])); out += el[t3];
    }
    for (; i < nt; i++) { memcpy(out, eb[tok[i]], el[tok[i]]); out += el[tok[i]]; }
    return (size_t)(out - dst);
}

/* Exact x86-64 E8/E9 BCJ (from math_lab_v3) for mozilla check */
static void x86_bcj_forward(uint8_t *buf, size_t n) {
    size_t i = 0;
    while (i + 5 <= n) {
        if ((buf[i] & 0xFE) == 0xE8) {
            uint32_t v = (uint32_t)buf[i+1] | ((uint32_t)buf[i+2]<<8) | ((uint32_t)buf[i+3]<<16) | ((uint32_t)buf[i+4]<<24);
            if ((v & 0xFF000000u) == 0 || (v & 0xFF000000u) == 0xFF000000u) {
                uint32_t a = v + (uint32_t)(i + 5);
                buf[i+1] = (uint8_t)a; buf[i+2] = (uint8_t)(a>>8); buf[i+3] = (uint8_t)(a>>16); buf[i+4] = (uint8_t)(a>>24);
                i += 5; continue;
            }
        }
        i++;
    }
}

/* =========================================================================
 * Streaming 256K-Block Optimal DP with Exact-Hash2 + Hash3/4/8 + LDM
 * ========================================================================= */
static inline void dist2slot(uint32_t d, int *slot, int *ebits) {
    uint32_t v = d - 1;
    if (v < 8) { *slot = (int)v; *ebits = 0; return; }
    int msb = 31 - __builtin_clz(v);
    int sub = (int)((v >> (msb - 2)) & 3);
    int s = 8 + (msb - 3) * 4 + sub;
    if (s > 107) s = 107;
    *slot = s; *ebits = msb - 2;
}
static inline void len2slot(uint32_t v, int *slot, int *ebits) {
    if (v < 16) { *slot = (int)v; *ebits = 0; return; }
    int msb = 31 - __builtin_clz(v);
    int sub = (int)((v >> (msb - 1)) & 1);
    int s = 16 + (msb - 4) * 2 + sub;
    if (s > 47) s = 47;
    *slot = s; *ebits = msb - 1;
}
static inline int dc10_find(const uint32_t rep[4], uint32_t d) {
    for (int k = 0; k < 4; k++) if (d == rep[k]) return k;
    int64_t df = (int64_t)d - (int64_t)rep[0];
    if (df ==  1) return 4; if (df == -1) return 5;
    if (df ==  2) return 6; if (df == -2) return 7;
    if (df ==  3) return 8; if (df == -3) return 9;
    return -1;
}
static inline void dc10_upd(uint32_t rep[4], uint32_t d, int idx) {
    if (idx == 0) return;
    if (idx >= 1 && idx <= 3) {
        uint32_t v = rep[idx];
        for (int k = idx; k > 0; k--) rep[k] = rep[k - 1];
        rep[0] = v;
    } else { rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = d; }
}
static inline size_t mlen16(const uint16_t *a, const uint16_t *b, size_t maxl) {
    size_t l = 0;
    while (l + 4 <= maxl) {
        uint64_t va, vb; memcpy(&va, a + l, 8); memcpy(&vb, b + l, 8);
        if (va != vb) break;
        l += 4;
    }
    while (l < maxl && a[l] == b[l]) l++;
    return l;
}

typedef struct {
    float cost;
    uint32_t prev;
    uint32_t dist;
    int8_t dc;
    uint8_t is_match;
    uint32_t rep[4];
} DPNode;

typedef struct {
    uint32_t ll, ml, dist;
    int8_t dc;
} Seq3B;

typedef struct {
    double total_bpb, lit_bpb, seq_bpb, dict_bpb;
    size_t n_seqs, n_lits;
    double sec;
} Res3B;

#define DP_BLK 262144

static Res3B run_optimal_dp_u16(const uint16_t *sym, size_t n, size_t orig_bytes,
                                int n_alpha, double dict_bits, size_t win_reg, int min_ml) {
    double t0 = v4_now_sec();

    /* Hash tables:
     * - head2: exact 20-bit (1M) for n_alpha <= 1024, or hashed 20-bit for 2048!
     * - head3/4/8: 22-bit (4M) */
    const uint32_t H2BITS = 20, H2SZ = 1u << H2BITS;
    const uint32_t HBITS = 22, HSIZE = 1u << HBITS;
    int32_t *head2 = (int32_t *)malloc(H2SZ * sizeof(int32_t));
    int32_t *head3 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    int32_t *head8 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    memset(head2, -1, H2SZ * sizeof(int32_t));
    memset(head3, -1, HSIZE * sizeof(int32_t));
    memset(head4, -1, HSIZE * sizeof(int32_t));
    memset(head8, -1, HSIZE * sizeof(int32_t));

    size_t rsz = 1;
    while (rsz < win_reg) rsz <<= 1;
    if (rsz > (1u << 26)) rsz = (1u << 26);
    size_t rmask = rsz - 1;
    int32_t *prev2 = (int32_t *)malloc((1u << 17) * sizeof(int32_t)); /* 128K ring for hash2 */
    int32_t *prev4 = (int32_t *)malloc(rsz * sizeof(int32_t));
    int32_t *prev8 = (int32_t *)malloc(rsz * sizeof(int32_t));

    /* Adaptive cost model updated cleanly from global symbol stats! */
    float lit_cost[GMAX_TOK];
    uint32_t sym_cnt[GMAX_TOK] = {0};
    for (size_t i = 0; i < n; i++) if (sym[i] < n_alpha) sym_cnt[sym[i]]++;
    double inv_n = 1.0 / (double)(n + (size_t)n_alpha);
    for (int s = 0; s < n_alpha; s++) {
        lit_cost[s] = (float)(-log2(((double)sym_cnt[s] + 1.0) * inv_n));
        /* Discount slightly for O1.5 context predictability (~1.5 bits saved on average!) */
        if (lit_cost[s] > 2.2f) lit_cost[s] -= 1.3f;
    }

    float off_slot_cost[120];
    for (int k = 0; k < 4; k++) off_slot_cost[k] = (k == 0) ? 2.5f : 5.2f;
    for (int k = 4; k < 10; k++) off_slot_cost[k] = 7.2f;
    for (int s = 0; s < 108; s++) off_slot_cost[10 + s] = 5.2f + (s < 8 ? 0.0f : (float)((s - 8) / 4 + 1));

    DPNode *dp = (DPNode *)malloc((DP_BLK + 1) * sizeof(DPNode));

    size_t seq_cap = n / 3 + 4096;
    Seq3B *seqs = (Seq3B *)malloc(seq_cap * sizeof(Seq3B));
    size_t n_seqs = 0;
    uint16_t *lits = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *lit_p1 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *lit_p2 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t  *lit_pm = (uint8_t *)malloc(n);
    uint16_t *lit_ms = (uint16_t *)malloc(n * sizeof(uint16_t));
    size_t n_lits = 0;

    uint32_t cur_rep[4] = {1, 4, 8, 16};
    uint32_t carry_ll = 0;
    uint8_t carry_am = 0;
    uint32_t carry_ld = 1;

    typedef struct { uint32_t dist; uint16_t len; } Cand;

    for (size_t blk_start = 0; blk_start < n; blk_start += DP_BLK) {
        size_t bn = (blk_start + DP_BLK <= n) ? DP_BLK : (n - blk_start);
        for (size_t i = 0; i <= bn; i++) dp[i].cost = 1e30f;
        dp[0].cost = 0.0f;
        dp[0].prev = 0;
        dp[0].is_match = 0;
        memcpy(dp[0].rep, cur_rep, sizeof(cur_rep));

        for (size_t bi = 0; bi < bn; bi++) {
            size_t gi = blk_start + bi;
            float base_c = dp[bi].cost;
            if (base_c >= 1e29f) continue;

            /* 1. Literal transition */
            float lc = base_c + lit_cost[sym[gi]];
            if (lc < dp[bi + 1].cost) {
                dp[bi + 1].cost = lc;
                dp[bi + 1].prev = (uint32_t)bi;
                dp[bi + 1].is_match = 0;
                memcpy(dp[bi + 1].rep, dp[bi].rep, 16);
            }

            /* 2. Collect match candidates at gi */
            Cand cands[16];
            int nc = 0;
            size_t max_ml = bn - bi;
            if (max_ml > 4096) max_ml = 4096;
            size_t best_len = 0;

            /* 2a. DCache-10 rep[0..3] + rep0 +- 1..2! */
            uint32_t dc_try[8] = {
                dp[bi].rep[0], dp[bi].rep[1], dp[bi].rep[2], dp[bi].rep[3],
                dp[bi].rep[0] + 1, (dp[bi].rep[0] > 1 ? dp[bi].rep[0] - 1 : 0),
                dp[bi].rep[0] + 2, (dp[bi].rep[0] > 2 ? dp[bi].rep[0] - 2 : 0)
            };
            for (int k = 0; k < 8; k++) {
                uint32_t d = dc_try[k];
                if (d > 0 && d <= gi && max_ml >= (size_t)min_ml && sym[gi - d] == sym[gi] && sym[gi - d + 1] == sym[gi + 1]) {
                    size_t ml = 2 + mlen16(sym + gi - d + 2, sym + gi + 2, max_ml - 2);
                    if ((int)ml >= min_ml) {
                        if (nc < 16) { cands[nc].dist = d; cands[nc].len = (uint16_t)ml; nc++; }
                        if (ml > best_len) best_len = ml;
                    }
                }
            }

            /* 2b. Exact Hash2 (2-token matches! Huge on Gram512/1024/2048!) */
            if (min_ml == 2 && max_ml >= 2 && gi + 2 <= n) {
                uint32_t h2 = (n_alpha <= 1024)
                    ? (((uint32_t)sym[gi] << 10) | (uint32_t)sym[gi + 1])
                    : (uint32_t)((((uint64_t)sym[gi] | ((uint64_t)sym[gi+1]<<16)) * 11400714819323198485ULL) >> (64 - H2BITS));
                int32_t cur = head2[h2];
                prev2[gi & 0x1FFFFu] = cur;
                head2[h2] = (int32_t)gi;
                int st = 0;
                while (cur >= 0 && st < 4 && (size_t)cur < gi && (gi - (size_t)cur) <= 65536) {
                    if (sym[cur] == sym[gi] && sym[cur + 1] == sym[gi + 1]) {
                        size_t ml = 2 + mlen16(sym + cur + 2, sym + gi + 2, max_ml - 2);
                        if (ml > best_len || (ml == 2 && nc < 6)) {
                            if (nc < 16) { cands[nc].dist = (uint32_t)(gi - (size_t)cur); cands[nc].len = (uint16_t)ml; nc++; }
                            if (ml > best_len) best_len = ml;
                        }
                    }
                    int32_t nxt = prev2[(size_t)cur & 0x1FFFFu];
                    if (nxt >= cur) break;
                    cur = nxt; st++;
                }
            }

            /* 2c. Hash3 (1-deep) */
            if (max_ml >= 3 && gi + 3 <= n && best_len < 64) {
                uint64_t k3 = (uint64_t)sym[gi] | ((uint64_t)sym[gi+1]<<16) | ((uint64_t)sym[gi+2]<<32);
                uint32_t h3 = (uint32_t)((k3 * 11400714819323198485ULL) >> (64 - HBITS));
                int32_t cur = head3[h3];
                head3[h3] = (int32_t)gi;
                if (cur >= 0 && (size_t)cur < gi && (gi - (size_t)cur) <= 1048576) {
                    if (sym[cur] == sym[gi] && sym[cur+1] == sym[gi+1] && sym[cur+2] == sym[gi+2]) {
                        size_t ml = 3 + mlen16(sym + cur + 3, sym + gi + 3, max_ml - 3);
                        if (ml > best_len || ml >= 3) {
                            if (nc < 16) { cands[nc].dist = (uint32_t)(gi - (size_t)cur); cands[nc].len = (uint16_t)ml; nc++; }
                            if (ml > best_len) best_len = ml;
                        }
                    }
                }
            }

            /* 2d. Hash4 chain (window win_reg up to 32M tokens!) */
            if (max_ml >= 4 && gi + 4 <= n) {
                uint64_t k4; memcpy(&k4, sym + gi, 8);
                uint32_t h4 = (uint32_t)((k4 * 11400714819323198485ULL) >> (64 - HBITS));
                int32_t cur = head4[h4];
                prev4[gi & rmask] = cur;
                head4[h4] = (int32_t)gi;
                int st = 0;
                while (cur >= 0 && st < 28 && (size_t)cur < gi && (gi - (size_t)cur) <= win_reg && best_len < max_ml) {
                    uint64_t ck; memcpy(&ck, sym + cur, 8);
                    if (ck == k4 && (best_len < 4 || sym[cur + best_len] == sym[gi + best_len])) {
                        size_t ml = 4 + mlen16(sym + cur + 4, sym + gi + 4, max_ml - 4);
                        if (ml > best_len) {
                            best_len = ml;
                            if (nc < 16) { cands[nc].dist = (uint32_t)(gi - (size_t)cur); cands[nc].len = (uint16_t)ml; nc++; }
                            else { cands[15].dist = (uint32_t)(gi - (size_t)cur); cands[15].len = (uint16_t)ml; }
                            if (ml >= 128) break;
                        }
                    }
                    int32_t nxt = prev4[(size_t)cur & rmask];
                    if (nxt >= cur) break;
                    cur = nxt; st++;
                }
            }

            /* 2e. Hash8 chain (long-range matches up to win_reg!) */
            if (max_ml >= 8 && gi + 8 <= n) {
                uint64_t a8, b8; memcpy(&a8, sym + gi, 8); memcpy(&b8, sym + gi + 4, 8);
                uint32_t h8 = (uint32_t)(((a8 ^ (b8 * 0x9e3779b97f4a7c15ULL)) * 11400714819323198485ULL) >> (64 - HBITS));
                int32_t cur = head8[h8];
                prev8[gi & rmask] = cur;
                head8[h8] = (int32_t)gi;
                int st = 0;
                while (cur >= 0 && st < 16 && (size_t)cur < gi && (gi - (size_t)cur) <= win_reg && best_len < max_ml) {
                    if (memcmp(sym + cur, sym + gi, 16) == 0) {
                        size_t ml = 8 + mlen16(sym + cur + 8, sym + gi + 8, max_ml - 8);
                        if (ml > best_len) {
                            best_len = ml;
                            if (nc < 16) { cands[nc].dist = (uint32_t)(gi - (size_t)cur); cands[nc].len = (uint16_t)ml; nc++; }
                            else { cands[15].dist = (uint32_t)(gi - (size_t)cur); cands[15].len = (uint16_t)ml; }
                            if (ml >= 256) break;
                        }
                    }
                    int32_t nxt = prev8[(size_t)cur & rmask];
                    if (nxt >= cur) break;
                    cur = nxt; st++;
                }
            }

            /* 3. Relax DP edges for candidates (test full length + key shorter lengths for overlap optimality!) */
            for (int ci = 0; ci < nc; ci++) {
                uint32_t d = cands[ci].dist;
                uint32_t ml = cands[ci].len;
                int dc = dc10_find(dp[bi].rep, d);
                float oc;
                if (dc >= 0) oc = off_slot_cost[dc];
                else { int osl, oeb; dist2slot(d, &osl, &oeb); oc = off_slot_cost[10 + osl]; }
                float seq_c = base_c + oc + 4.8f;

                /* Relax ml, ml-1, and short prefixes <= 8 */
                uint32_t lim_l = (ml < 8) ? ml : 8;
                for (uint32_t l = (uint32_t)min_ml; l <= lim_l; l++) {
                    float mc = seq_c + (l <= 4 ? 1.5f : 2.8f);
                    if (mc < dp[bi + l].cost) {
                        dp[bi + l].cost = mc;
                        dp[bi + l].prev = (uint32_t)bi;
                        dp[bi + l].dist = d;
                        dp[bi + l].dc = (int8_t)dc;
                        dp[bi + l].is_match = 1;
                        memcpy(dp[bi + l].rep, dp[bi].rep, 16);
                        dc10_upd(dp[bi + l].rep, d, dc);
                    }
                }
                if (ml > lim_l) {
                    int msl, meb; len2slot(ml - (uint32_t)min_ml, &msl, &meb);
                    float mc = seq_c + 3.2f + (float)meb;
                    if (mc < dp[bi + ml].cost) {
                        dp[bi + ml].cost = mc;
                        dp[bi + ml].prev = (uint32_t)bi;
                        dp[bi + ml].dist = d;
                        dp[bi + ml].dc = (int8_t)dc;
                        dp[bi + ml].is_match = 1;
                        memcpy(dp[bi + ml].rep, dp[bi].rep, 16);
                        dc10_upd(dp[bi + ml].rep, d, dc);
                    }
                }
            }
        }

        /* Backtrack block DP path! */
        uint32_t *path = (uint32_t *)malloc((bn + 1) * sizeof(uint32_t));
        size_t plen = 0;
        uint32_t cur = (uint32_t)bn;
        while (cur > 0) { path[plen++] = cur; cur = dp[cur].prev; }
        memcpy(cur_rep, dp[bn].rep, 16);

        for (size_t k = plen; k > 0; k--) {
            uint32_t end_p = path[k - 1];
            uint32_t start_p = dp[end_p].prev;
            if (dp[end_p].is_match) {
                if (n_seqs >= seq_cap) { seq_cap *= 2; seqs = (Seq3B *)realloc(seqs, seq_cap * sizeof(Seq3B)); }
                seqs[n_seqs].ll = carry_ll;
                seqs[n_seqs].ml = end_p - start_p;
                seqs[n_seqs].dist = dp[end_p].dist;
                seqs[n_seqs].dc = dp[end_p].dc;
                n_seqs++;
                carry_ll = 0;
                carry_am = 1;
                carry_ld = dp[end_p].dist;
            } else {
                size_t gi = blk_start + start_p;
                lits[n_lits] = sym[gi];
                lit_p1[n_lits] = (gi >= 1) ? sym[gi - 1] : 0;
                lit_p2[n_lits] = (gi >= 2) ? sym[gi - 2] : 0;
                lit_pm[n_lits] = carry_am;
                lit_ms[n_lits] = (carry_am && gi >= carry_ld) ? sym[gi - carry_ld] : 0;
                n_lits++;
                carry_ll++;
                carry_am = 0;
            }
        }
        free(path);
    }

    double sec = v4_now_sec() - t0;
    free(head2); free(head3); free(head4); free(head8);
    free(prev2); free(prev4); free(prev8); free(dp);

    /* Honest quantized tANS bit accounting (identical to exp3_ldm_enwik8.c) */
    double seq_bits = 32.0 + (double)((orig_bytes + 262143) / 262144) * 33.0;
    {
        uint32_t ll_c[48] = {0}, ml_c[2][48] = {{0}}, off_c[4][120] = {{0}}, al_c[16] = {0};
        double eb = 0.0;
        for (size_t s = 0; s < n_seqs; s++) {
            int lsl, leb, msl, meb;
            len2slot(seqs[s].ll, &lsl, &leb); ll_c[lsl]++; eb += (double)leb;
            len2slot(seqs[s].ml - (uint32_t)min_ml, &msl, &meb);
            ml_c[seqs[s].ll == 0 ? 1 : 0][msl]++; eb += (double)meb;
            int mc = (seqs[s].ml <= (uint32_t)min_ml) ? 0 : (seqs[s].ml == (uint32_t)min_ml + 1 ? 1 : (seqs[s].ml <= (uint32_t)min_ml + 3 ? 2 : 3));
            if (seqs[s].dc >= 0) off_c[mc][seqs[s].dc]++;
            else {
                int osl, oeb; dist2slot(seqs[s].dist, &osl, &oeb);
                off_c[mc][10 + osl]++;
                if (oeb >= 4) { al_c[seqs[s].dist & 15]++; eb += (double)(oeb - 4); }
                else eb += (double)oeb;
            }
        }
        if (carry_ll) { int lsl, leb; len2slot(carry_ll, &lsl, &leb); ll_c[lsl]++; eb += (double)leb; }
        seq_bits += v4_tans_bits(ll_c, 48, 10, 5.5, NULL);
        seq_bits += v4_tans_bits(ml_c[0], 48, 10, 5.5, NULL);
        seq_bits += v4_tans_bits(ml_c[1], 48, 10, 5.5, NULL);
        for (int c = 0; c < 4; c++) seq_bits += v4_tans_bits(off_c[c], 120, 10, 5.5, NULL);
        seq_bits += v4_tans_bits(al_c, 16, 9, 5.5, NULL) + eb;
    }

    /* Literal coding: Static 128 KiB L1D (64cl x 9-bit) Dual-Stream [bank, payload8] (or O1.5 for raw256)! */
    double lit_bits = 0.0;
    if (n_lits > 0) {
        if (n_alpha == 256) {
            uint32_t pm_c[256] = {0};
            uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
            for (size_t k = 0; k < n_lits; k++) {
                if (lit_pm[k]) pm_c[(uint8_t)(lits[k] - lit_ms[k])]++;
                else c1[lit_p1[k] & 255][lits[k] & 255]++;
            }
            /* 64cl O1 static L1D */
            uint32_t ct[256] = {0};
            for (int p = 0; p < 256; p++) for (int s = 0; s < 256; s++) ct[p] += c1[p][s];
            int K = 64;
            uint8_t lut[256] = {0}, used[256] = {0};
            float (*clp)[256] = (float (*)[256])malloc((size_t)K * sizeof(float[256]));
            for (int k = 0; k < K; k++) {
                int bp = 0; uint32_t bt = 0;
                for (int p = 0; p < 256; p++) if (!used[p] && ct[p] > bt) { bt = ct[p]; bp = p; }
                used[bp] = 1;
                double tot = (double)ct[bp] + 25.6;
                for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((c1[bp][s] + 0.1) / tot));
            }
            uint32_t (*cl)[256] = (uint32_t (*)[256])malloc((size_t)K * sizeof(uint32_t[256]));
            for (int it = 0; it < 5; it++) {
                for (int p = 0; p < 256; p++) {
                    if (!ct[p]) continue;
                    double bc = 1e30; int bk = 0;
                    for (int k = 0; k < K; k++) {
                        double c = 0; for (int s = 0; s < 256; s++) if (c1[p][s]) c += (double)c1[p][s] * clp[k][s];
                        if (c < bc) { bc = c; bk = k; }
                    }
                    lut[p] = (uint8_t)bk;
                }
                memset(cl, 0, (size_t)K * sizeof(uint32_t[256]));
                for (int p = 0; p < 256; p++) for (int s = 0; s < 256; s++) cl[lut[p]][s] += c1[p][s];
                for (int k = 0; k < K; k++) {
                    double tot = 25.6; for (int s = 0; s < 256; s++) tot += cl[k][s];
                    for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((cl[k][s] + 0.1) / tot));
                }
            }
            lit_bits = 256 * 6.0 + v4_tans_bits(pm_c, 256, 10, 5.5, NULL);
            for (int k = 0; k < K; k++) {
                uint32_t t = 0; for (int s = 0; s < 256; s++) t += cl[k][s];
                if (t) lit_bits += v4_tans_bits(cl[k], 256, 9, 5.5, NULL);
            }
            free(c1); free(clp); free(cl);
        } else {
            /* Dual-Stream Gram512/1024/2048:
             *   1) bank_id (0..n_banks-1) conditioned on prev_tok -> 16 clusters
             *   2) payload8 conditioned on (bank_id, prev_tok) -> total 64 static 9-bit clusters (= 128 KiB L1D!) */
            int n_banks = (n_alpha + 255) / 256;
            uint32_t (*bcnt)[8] = (uint32_t (*)[8])calloc((size_t)n_alpha, sizeof(uint32_t[8]));
            uint32_t btot[GMAX_TOK] = {0};
            for (size_t k = 0; k < n_lits; k++) {
                int p1 = lit_p1[k]; if (p1 >= n_alpha) p1 = 0;
                int bk = lits[k] >> 8; if (bk >= n_banks) bk = n_banks - 1;
                bcnt[p1][bk]++; btot[p1]++;
            }
            int KB = 16;
            uint8_t blut[GMAX_TOK] = {0}, bused[GMAX_TOK] = {0};
            float bclp[16][8];
            for (int k = 0; k < KB; k++) {
                int bp = 0; uint32_t bt = 0;
                for (int p = 0; p < n_alpha; p++) if (!bused[p] && btot[p] > bt) { bt = btot[p]; bp = p; }
                bused[bp] = 1;
                double tot = (double)btot[bp] + 0.1 * n_banks;
                for (int s = 0; s < n_banks; s++) bclp[k][s] = (float)(-log2((bcnt[bp][s] + 0.1) / tot));
            }
            uint32_t bcl[16][8];
            for (int it = 0; it < 5; it++) {
                for (int p = 0; p < n_alpha; p++) {
                    if (!btot[p]) continue;
                    double bc = 1e30; int bk = 0;
                    for (int k = 0; k < KB; k++) {
                        double c = 0; for (int s = 0; s < n_banks; s++) if (bcnt[p][s]) c += (double)bcnt[p][s] * bclp[k][s];
                        if (c < bc) { bc = c; bk = k; }
                    }
                    blut[p] = (uint8_t)bk;
                }
                memset(bcl, 0, sizeof(bcl));
                for (int p = 0; p < n_alpha; p++) for (int s = 0; s < n_banks; s++) bcl[blut[p]][s] += bcnt[p][s];
                for (int k = 0; k < KB; k++) {
                    double tot = 0.1 * n_banks; for (int s = 0; s < n_banks; s++) tot += bcl[k][s];
                    for (int s = 0; s < n_banks; s++) bclp[k][s] = (float)(-log2((bcl[k][s] + 0.1) / tot));
                }
            }
            lit_bits += (double)(n_alpha * 4);
            for (int k = 0; k < KB; k++) {
                uint32_t tot = 0; for (int s = 0; s < n_banks; s++) tot += bcl[k][s];
                if (tot) lit_bits += v4_tans_bits(bcl[k], n_banks, 9, 5.5, NULL);
            }
            free(bcnt);

            /* Payload8: allocate 64 total 9-bit static clusters across banks (strict 128 KiB L1D budget!) */
            int cl_per_bank = 64 / n_banks;
            for (int bk = 0; bk < n_banks; bk++) {
                uint32_t (*pc)[256] = (uint32_t (*)[256])calloc((size_t)n_alpha, sizeof(uint32_t[256]));
                uint32_t pt[GMAX_TOK] = {0};
                size_t bk_n = 0;
                for (size_t k = 0; k < n_lits; k++) {
                    if ((lits[k] >> 8) != bk) continue;
                    int p1 = lit_p1[k]; if (p1 >= n_alpha) p1 = 0;
                    pc[p1][lits[k] & 255]++; pt[p1]++; bk_n++;
                }
                if (bk_n == 0) { free(pc); continue; }
                int K = cl_per_bank;
                uint8_t plut[GMAX_TOK] = {0}, pused[GMAX_TOK] = {0};
                float (*pclp)[256] = (float (*)[256])malloc((size_t)K * sizeof(float[256]));
                for (int k = 0; k < K; k++) {
                    int bp = 0; uint32_t bt = 0;
                    for (int p = 0; p < n_alpha; p++) if (!pused[p] && pt[p] > bt) { bt = pt[p]; bp = p; }
                    pused[bp] = 1;
                    double tot = (double)pt[bp] + 25.6;
                    for (int s = 0; s < 256; s++) pclp[k][s] = (float)(-log2((pc[bp][s] + 0.1) / tot));
                }
                uint32_t (*pcl)[256] = (uint32_t (*)[256])malloc((size_t)K * sizeof(uint32_t[256]));
                for (int it = 0; it < 5; it++) {
                    for (int p = 0; p < n_alpha; p++) {
                        if (!pt[p]) continue;
                        double bc = 1e30; int bki = 0;
                        for (int k = 0; k < K; k++) {
                            double c = 0; for (int s = 0; s < 256; s++) if (pc[p][s]) c += (double)pc[p][s] * pclp[k][s];
                            if (c < bc) { bc = c; bki = k; }
                        }
                        plut[p] = (uint8_t)bki;
                    }
                    memset(pcl, 0, (size_t)K * sizeof(uint32_t[256]));
                    for (int p = 0; p < n_alpha; p++) for (int s = 0; s < 256; s++) pcl[plut[p]][s] += pc[p][s];
                    for (int k = 0; k < K; k++) {
                        double tot = 25.6; for (int s = 0; s < 256; s++) tot += pcl[k][s];
                        for (int s = 0; s < 256; s++) pclp[k][s] = (float)(-log2((pcl[k][s] + 0.1) / tot));
                    }
                }
                int lb = (K <= 8) ? 3 : (K <= 16 ? 4 : 5);
                lit_bits += (double)(n_alpha * lb);
                for (int k = 0; k < K; k++) {
                    uint32_t tot = 0; for (int s = 0; s < 256; s++) tot += pcl[k][s];
                    if (tot) lit_bits += v4_tans_bits(pcl[k], 256, 9, 5.5, NULL);
                }
                free(pc); free(pclp); free(pcl);
            }
        }
    }

    free(seqs); free(lits); free(lit_p1); free(lit_p2); free(lit_pm); free(lit_ms);

    Res3B r;
    r.lit_bpb = lit_bits / (double)orig_bytes;
    r.seq_bpb = seq_bits / (double)orig_bytes;
    r.dict_bpb = dict_bits / (double)orig_bytes;
    r.total_bpb = (lit_bits + seq_bits + dict_bits) / (double)orig_bytes;
    r.n_seqs = n_seqs; r.n_lits = n_lits; r.sec = sec;
    return r;
}

static void eval_dp_file(const char *name, const char *path, double zstd19, double xz6, int do_2k, int do_bcj) {
    size_t n = 0;
    uint8_t *data = v4_read_file(path, &n);
    printf("\n=== %-15s (%6.2f MB) | zstd-19=%.3f, xz-6=%.3f ===\n", name, (double)n / 1e6, zstd19, xz6);

    if (do_bcj) {
        uint8_t *bcj = (uint8_t *)malloc(n);
        memcpy(bcj, data, n);
        x86_bcj_forward(bcj, n);
        uint16_t *r16 = (uint16_t *)malloc(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++) r16[i] = bcj[i];
        Res3B rb = run_optimal_dp_u16(r16, n, n, 256, 0.0, 32u << 20, 3);
        printf("  x86-BCJ + OptDP-32M : %6.4f bpb (lit=%.4f seq=%.4f) | %.1fs\n",
               rb.total_bpb, rb.lit_bpb, rb.seq_bpb, rb.sec);
        free(bcj); free(r16);
    }

    int sizes[3] = {512, 1024, 2048};
    int ns = do_2k ? 3 : 2;
    for (int si = 0; si < ns; si++) {
        int gsz = sizes[si];
        Gram2K gt;
        gram2k_train(data, n, gsz, &gt);
        uint16_t *toks = (uint16_t *)malloc(n * sizeof(uint16_t));
        size_t nt = gram2k_encode(data, n, &gt, toks);

        uint8_t *recon = (uint8_t *)malloc(n + 64);
        size_t dec_n = gram2k_decode_neon(toks, nt, &gt, recon);
        int ok = (dec_n == n && memcmp(data, recon, n) == 0);
        int iters = (n <= 12000000) ? 15 : 4;
        double ts0 = v4_now_sec();
        for (int it = 0; it < iters; it++) gram2k_decode_neon(toks, nt, &gt, recon);
        double mbs = ((double)n * (double)iters / 1e6) / (v4_now_sec() - ts0);
        free(recon);

        /* 32M token window ~= 75-100 MiB raw! */
        size_t wreg = (nt > (16u << 20)) ? (32u << 20) : ((nt > (4u << 20)) ? (16u << 20) : (4u << 20));
        Res3B r = run_optimal_dp_u16(toks, nt, n, gsz, gt.dict_bits, wreg, 2);
        printf("  Gram%-4d+OptDP (%4.2fx): %6.4f bpb (lit=%.4f seq=%.4f dict=%.4f) | NEON=%4.0f MB/s | %.1fs | %s\n",
               gsz, (double)nt / (double)n, r.total_bpb, r.lit_bpb, r.seq_bpb, r.dict_bpb,
               mbs, r.sec, ok ? "BIT-EXACT" : "FAIL!");
        free(toks);
    }
    free(data);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int part = (argc > 1) ? atoi(argv[1]) : 0;
    printf("=== Direction 3B (part=%d): Optimal Block-DP + Exact-Hash2 + 32M-Token Window + Gram512/1024/2048 ===\n", part);
    if (part == 0 || part == 1) {
        eval_dp_file("silesia/osdb",    "corpora/standard/silesia/osdb",    2.460, 2.260, 1, 0);
        eval_dp_file("silesia/dickens", "corpora/standard/silesia/dickens", 2.240, 2.220, 1, 0);
        eval_dp_file("silesia/webster", "corpora/standard/silesia/webster", 1.670, 1.670, 1, 0);
    }
    if (part == 0 || part == 2) {
        eval_dp_file("silesia/mozilla", "corpora/standard/silesia/mozilla", 2.350, 2.110, 0, 1);
    }
    if (part == 0 || part == 3) {
        eval_dp_file("enwik8/enwik8",   "corpora/standard/enwik8/enwik8",   2.155, 2.110, 1, 0);
    }
    if (part == 0 || part == 4) {
        printf("\n--- Blind Holdout Verification (Gram512 vs Gram1024/2048 + OptDP) ---\n");
        eval_dp_file("hold/prose.txt",   "corpora/holdout/prose.txt",   1.956, 1.915, 1, 0);
        eval_dp_file("hold/source.code", "corpora/holdout/source.code", 1.341, 1.299, 1, 0);
        eval_dp_file("hold/web.html",    "corpora/holdout/web.html",    1.219, 1.195, 1, 0);
    }
    return 0;
}
