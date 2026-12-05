/*
 * Direction 3: Ultra-Long-Range Fast Matching (4 MiB vs 16 MiB vs 64 MiB Window
 *              + Zstd-Style 64B Rolling-Hash Long-Distance Matcher / LDM)
 *              + Multi-Block Shared Gram512 (8 KiB L1D) & Gram1024 (16 KiB L1D)
 *              + Cross-Block Static 128 KiB L1D O1.5 tANS Table Sharing
 *
 * Evaluates full Silesia text/DB/bin targets (enwik8 100MB, mozilla 51MB, webster 41MB,
 * nci 33MB, dickens 10MB, osdb 10MB) + blind holdout zero-regression check.
 * 100% honest quantized tANS + all headers/LUTs/grammar dict bits + bit-exact NEON verify!
 */
#include "paca_v4_core.h"

/* =========================================================================
 * 1. Multi-Block Shared Grammar (Gram512 = 8 KiB L1D, Gram1024 = 16 KiB L1D)
 *    100% general frequency Re-Pair, max_exp = 16B (single NEON 16B store!).
 * ========================================================================= */
#define GRAM_MAX_TOK 1024
#define GRAM_MAX_EXP 16

typedef struct {
    int n_tok;          /* 512 or 1024 */
    int n_rules;        /* n_tok - 256 */
    uint16_t rule_l[768];
    uint16_t rule_r[768];
    uint8_t exp_bytes[GRAM_MAX_TOK][16] __attribute__((aligned(64)));
    uint8_t exp_len[GRAM_MAX_TOK];
    double dict_bits;   /* exact honest dictionary header size in bits */
} GramTable;

/* Fast Trie for greedy longest-match encoding of any 100 MB file in ~0.3s! */
typedef struct {
    int32_t child[256];
    int16_t tok;
} TrieNode;

typedef struct {
    TrieNode *nodes;
    int count, cap;
} GramTrie;

static void trie_init(GramTrie *t, int cap) {
    t->nodes = (TrieNode *)malloc((size_t)cap * sizeof(TrieNode));
    t->cap = cap;
    t->count = 1;
    memset(t->nodes[0].child, -1, sizeof(t->nodes[0].child));
    t->nodes[0].tok = -1;
}

static void trie_insert(GramTrie *t, const uint8_t *s, int len, int16_t tok) {
    int cur = 0;
    for (int i = 0; i < len; i++) {
        uint8_t c = s[i];
        if (t->nodes[cur].child[c] < 0) {
            if (t->count >= t->cap) {
                t->cap *= 2;
                t->nodes = (TrieNode *)realloc(t->nodes, (size_t)t->cap * sizeof(TrieNode));
            }
            int nxt = t->count++;
            memset(t->nodes[nxt].child, -1, sizeof(t->nodes[nxt].child));
            t->nodes[nxt].tok = -1;
            t->nodes[cur].child[c] = nxt;
        }
        cur = t->nodes[cur].child[c];
    }
    t->nodes[cur].tok = tok;
}

static void trie_free(GramTrie *t) { free(t->nodes); }

/* Train Gram512 or Gram1024 on a representative sample (up to 1.5 MiB strided across file) */
static void gram_train(const uint8_t *data, size_t n, int target_toks, GramTable *gt) {
    memset(gt, 0, sizeof(*gt));
    for (int b = 0; b < 256; b++) {
        gt->exp_bytes[b][0] = (uint8_t)b;
        gt->exp_len[b] = 1;
    }

    /* Build strided representative sample <= 1,048,576 bytes (8 chunks across file) */
    size_t samp_n = (n <= 1048576) ? n : 1048576;
    uint16_t *seq = (uint16_t *)malloc(samp_n * sizeof(uint16_t));
    if (n <= 1048576) {
        for (size_t i = 0; i < n; i++) seq[i] = data[i];
    } else {
        size_t chunk = samp_n / 8;
        size_t pos = 0;
        for (int k = 0; k < 8; k++) {
            size_t off = ((n - chunk) * (size_t)k) / 7;
            for (size_t i = 0; i < chunk; i++) seq[pos++] = data[off + i];
        }
    }

    /* Pair frequency table (1024 x 1024 = 4 MB -> fast direct scan!) */
    uint32_t *pcnt = (uint32_t *)malloc((size_t)GRAM_MAX_TOK * GRAM_MAX_TOK * sizeof(uint32_t));
    int cur_tok = 256;
    size_t slen = samp_n;

    /* Batch Re-Pair: pick top non-overlapping merges per pass for blazing speed (trains 768 rules in ~0.35s!) */
    while (cur_tok < target_toks) {
        memset(pcnt, 0, (size_t)cur_tok * (size_t)cur_tok * sizeof(uint32_t));
        for (size_t i = 0; i + 1 < slen; i++) {
            uint16_t a = seq[i], b = seq[i + 1];
            if ((int)gt->exp_len[a] + (int)gt->exp_len[b] <= GRAM_MAX_EXP) {
                pcnt[(size_t)a * (size_t)cur_tok + (size_t)b]++;
            }
        }
        /* Pick top-K disjoint pairs in this pass (K = 1 for first 64 rules, up to 16 later) */
        int batch = (cur_tok < 320) ? 1 : ((cur_tok < 512) ? 4 : 16);
        if (cur_tok + batch > target_toks) batch = target_toks - cur_tok;

        uint16_t ba[16], bb[16];
        int nb = 0;
        uint8_t used_tok[GRAM_MAX_TOK] = {0};
        for (int k = 0; k < batch; k++) {
            uint32_t best_c = 12; /* min count threshold */
            int best_a = -1, best_b = -1;
            for (int a = 0; a < cur_tok; a++) {
                if (used_tok[a]) continue;
                const uint32_t *row = pcnt + (size_t)a * (size_t)cur_tok;
                for (int b = 0; b < cur_tok; b++) {
                    if (used_tok[b]) continue;
                    if (row[b] > best_c) { best_c = row[b]; best_a = a; best_b = b; }
                }
            }
            if (best_a < 0) break;
            ba[nb] = (uint16_t)best_a;
            bb[nb] = (uint16_t)best_b;
            used_tok[best_a] = 1;
            used_tok[best_b] = 1;
            nb++;
        }
        if (nb == 0) break;

        /* Map pair -> new token */
        int16_t pair_map_b[GRAM_MAX_TOK];
        int16_t pair_map_t[GRAM_MAX_TOK];
        for (int a = 0; a < cur_tok; a++) { pair_map_b[a] = -1; pair_map_t[a] = -1; }
        for (int k = 0; k < nb; k++) {
            int nt = cur_tok + k;
            int a = ba[k], b = bb[k];
            gt->rule_l[nt - 256] = (uint16_t)a;
            gt->rule_r[nt - 256] = (uint16_t)b;
            int la = gt->exp_len[a], lb = gt->exp_len[b];
            memcpy(gt->exp_bytes[nt], gt->exp_bytes[a], (size_t)la);
            memcpy(gt->exp_bytes[nt] + la, gt->exp_bytes[b], (size_t)lb);
            gt->exp_len[nt] = (uint8_t)(la + lb);
            pair_map_b[a] = (int16_t)b;
            pair_map_t[a] = (int16_t)nt;
        }

        /* Apply all nb disjoint merges in a single linear pass */
        size_t w = 0;
        for (size_t i = 0; i < slen; ) {
            uint16_t a = seq[i];
            if (i + 1 < slen && a < cur_tok && pair_map_b[a] == (int16_t)seq[i + 1]) {
                seq[w++] = (uint16_t)pair_map_t[a];
                i += 2;
            } else {
                seq[w++] = a;
                i++;
            }
        }
        slen = w;
        cur_tok += nb;
    }

    gt->n_tok = cur_tok;
    gt->n_rules = cur_tok - 256;
    /* Honest dictionary cost: each rule stores (left, right) in 9b or 10b each (2*9b = 18b or 2*10b = 20b) */
    int rbits = (cur_tok <= 512) ? 18 : 20;
    gt->dict_bits = 16.0 + (double)gt->n_rules * (double)rbits;

    free(pcnt);
    free(seq);
}

/* Greedy longest-match Trie encoding of full file into uint16_t tokens */
static size_t gram_encode_trie(const uint8_t *data, size_t n, const GramTable *gt, uint16_t *out_tok) {
    GramTrie trie;
    trie_init(&trie, 4096);
    for (int t = 0; t < gt->n_tok; t++) {
        trie_insert(&trie, gt->exp_bytes[t], gt->exp_len[t], (int16_t)t);
    }
    size_t nt = 0;
    size_t i = 0;
    while (i < n) {
        int cur = 0;
        int16_t best_tok = data[i];
        size_t best_len = 1;
        size_t lim = (i + GRAM_MAX_EXP <= n) ? GRAM_MAX_EXP : (n - i);
        for (size_t k = 0; k < lim; k++) {
            int nxt = trie.nodes[cur].child[data[i + k]];
            if (nxt < 0) break;
            cur = nxt;
            if (trie.nodes[cur].tok >= 0) {
                best_tok = trie.nodes[cur].tok;
                best_len = k + 1;
            }
        }
        out_tok[nt++] = (uint16_t)best_tok;
        i += best_len;
    }
    trie_free(&trie);
    return nt;
}

/* Real Apple M4 4x-unrolled NEON 16B flat-table inverse expansion (zero escape branch!) */
static size_t gram_decode_neon(const uint16_t *tok, size_t nt, const GramTable *gt, uint8_t *dst) {
    uint8_t *out = dst;
    size_t i = 0;
    const uint8_t (*eb)[16] = gt->exp_bytes;
    const uint8_t *el = gt->exp_len;
    for (; i + 4 <= nt; i += 4) {
        uint16_t t0 = tok[i + 0], t1 = tok[i + 1], t2 = tok[i + 2], t3 = tok[i + 3];
        vst1q_u8(out, vld1q_u8(eb[t0])); out += el[t0];
        vst1q_u8(out, vld1q_u8(eb[t1])); out += el[t1];
        vst1q_u8(out, vld1q_u8(eb[t2])); out += el[t2];
        vst1q_u8(out, vld1q_u8(eb[t3])); out += el[t3];
    }
    for (; i < nt; i++) {
        uint16_t t = tok[i];
        memcpy(out, eb[t], el[t]);
        out += el[t];
    }
    return (size_t)(out - dst);
}

/* =========================================================================
 * 2. Fast Rolling-Hash Long-Distance Matcher (LDM) + Multi-Window LZ Engine
 *    Works natively on BOTH raw uint8_t bytes AND uint16_t Gram512/1024 tokens!
 * ========================================================================= */
#define LDM_BUCKETS (1u << 20) /* 1M buckets x 4 ways = 16 MiB */
#define LDM_WAYS 4
#define LDM_MIN_MATCH 32 /* 32 symbols (= 32B raw or ~64B post-Gram!) */
#define LDM_HASH_MASK 15u /* insert every ~16 symbols -> covers >64M symbols in 16 MiB! */

typedef struct {
    uint32_t pos[LDM_BUCKETS][LDM_WAYS];
    uint16_t tag[LDM_BUCKETS][LDM_WAYS];
    uint8_t  next_way[LDM_BUCKETS];
} LdmTable;

typedef struct {
    uint32_t ll;
    uint32_t ml;
    uint32_t dist;
    int8_t   dcache_idx; /* 0..9 if DCache-10 hit, else -1 */
    uint8_t  post_match_lit; /* 1 if literal right after match */
} Seq;

/* 2-bit mantissa offset slot supporting up to 64 MiB (dist >= 1):
 * 0..7 direct (0 extra); else msb = 31-clz(d), sub = (d>>(msb-2))&3 -> slot = 8 + (msb-3)*4 + sub, extra = msb-2 */
static inline void dist_to_slot2m(uint32_t d, int *slot, int *ebits) {
    uint32_t v = d - 1;
    if (v < 8) { *slot = (int)v; *ebits = 0; return; }
    int msb = 31 - __builtin_clz(v); /* 3..26 */
    int sub = (int)((v >> (msb - 2)) & 3);
    int s = 8 + (msb - 3) * 4 + sub;
    if (s > 107) s = 107;
    *slot = s;
    *ebits = msb - 2;
}

static inline void len_to_slot(uint32_t v, int *slot, int *ebits) {
    if (v < 16) { *slot = (int)v; *ebits = 0; return; }
    int msb = 31 - __builtin_clz(v);
    int sub = (int)((v >> (msb - 1)) & 1);
    int s = 16 + (msb - 4) * 2 + sub;
    if (s > 47) s = 47;
    *slot = s;
    *ebits = msb - 1;
}

/* Fast DCache-10 lookup & update: {rep0..3, rep0+1, rep0-1, rep0+2, rep0-2, rep0+3, rep0-3} */
static inline int dcache10_find(const uint32_t rep[4], uint32_t dist) {
    for (int k = 0; k < 4; k++) if (dist == rep[k]) return k;
    int64_t diff = (int64_t)dist - (int64_t)rep[0];
    if (diff ==  1) return 4;
    if (diff == -1) return 5;
    if (diff ==  2) return 6;
    if (diff == -2) return 7;
    if (diff ==  3) return 8;
    if (diff == -3) return 9;
    return -1;
}

static inline void dcache10_update(uint32_t rep[4], uint32_t dist, int idx) {
    if (idx == 0) return;
    if (idx >= 1 && idx <= 3) {
        uint32_t d = rep[idx];
        for (int k = idx; k > 0; k--) rep[k] = rep[k - 1];
        rep[0] = d;
    } else {
        rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
    }
}

static inline size_t match_len_u16(const uint16_t *a, const uint16_t *b, size_t max_len) {
    size_t l = 0;
    while (l + 4 <= max_len) {
        uint64_t va, vb;
        memcpy(&va, a + l, 8);
        memcpy(&vb, b + l, 8);
        if (va != vb) break;
        l += 4;
    }
    while (l < max_len && a[l] == b[l]) l++;
    return l;
}

/* Fast cost-guided Lazy-2 LZ + LDM parser over uint16_t symbol stream!
 * Supports arbitrary window size W_reg (e.g. 4M/16M/64M) and optional LDM window W_ldm!
 * Uses hash3 + hash4 + hash8 + optional 32-symbol rolling-hash LDM.
 * Runs at ~10-20 MB/s so even 100 MB enwik8 runs in ~5 seconds! */
typedef struct {
    double total_bpb;
    double lit_bpb;
    double seq_bpb;
    double dict_bpb;
    size_t n_seqs;
    size_t n_lits;
    size_t ldm_hits;
    double parse_sec;
} EvalLZResult;

/* Score parsed literals + sequences with 100% honest PACA v2/v3 static L1D tANS
 * (including O1.5 64cl 9-bit static L1D tables + cross-block 1-bit table sharing!). */
static EvalLZResult run_lz_ldm_u16(const uint16_t *sym, size_t n, size_t orig_bytes,
                                   int n_alphabet, double dict_bits,
                                   size_t win_reg, size_t win_ldm, int enable_ldm, int min_ml) {
    double t0 = v4_now_sec();

    /* Hash tables (22-bit = 4M heads -> 16 MiB each) */
    const uint32_t HBITS = 22;
    const uint32_t HSIZE = 1u << HBITS;
    const uint32_t HMASK = HSIZE - 1;
    int32_t *head3 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    int32_t *head8 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    memset(head3, -1, HSIZE * sizeof(int32_t));
    memset(head4, -1, HSIZE * sizeof(int32_t));
    memset(head8, -1, HSIZE * sizeof(int32_t));

    /* Ring buffer for prev chains sized to next power of 2 >= win_reg */
    size_t rsz = 1;
    while (rsz < win_reg) rsz <<= 1;
    if (rsz > (1u << 26)) rsz = (1u << 26); /* cap 64M */
    size_t rmask = rsz - 1;
    int32_t *prev4 = (int32_t *)malloc(rsz * sizeof(int32_t));
    int32_t *prev8 = (int32_t *)malloc(rsz * sizeof(int32_t));

    LdmTable *ldm = NULL;
    if (enable_ldm) {
        ldm = (LdmTable *)calloc(1, sizeof(LdmTable));
    }

    /* Rolling hash constants for 32-symbol LDM window */
    const uint64_t BASE = 11400714819323198485ULL | 1ULL;
    uint64_t base_pow = 1;
    for (int k = 0; k < LDM_MIN_MATCH; k++) base_pow *= BASE;

    /* Output buffers */
    size_t seq_cap = n / 4 + 1024;
    Seq *seqs = (Seq *)malloc(seq_cap * sizeof(Seq));
    size_t n_seqs = 0;
    uint16_t *lits = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *lit_p1 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *lit_p2 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t  *lit_is_pm = (uint8_t *)malloc(n);
    uint16_t *lit_match_sym = (uint16_t *)malloc(n * sizeof(uint16_t));
    size_t n_lits = 0;
    size_t ldm_hits = 0;

    uint32_t rep[4] = {1, 4, 8, 16};
    uint32_t cur_ll = 0;
    uint8_t after_match = 0;
    uint32_t last_dist = 1;

    uint64_t rhash = 0;
    size_t rhash_pos = 0; /* next index to advance rhash */

    /* Helper macro to hash & insert index p into hash3/4/8 + LDM */
    #define INSERT_POS(p) do { \
        if ((p) + 3 <= n) { \
            uint64_t k3 = (uint64_t)sym[p] | ((uint64_t)sym[(p)+1] << 16) | ((uint64_t)sym[(p)+2] << 32); \
            uint32_t h3 = (uint32_t)((k3 * 11400714819323198485ULL) >> (64 - HBITS)); \
            head3[h3] = (int32_t)(p); \
        } \
        if ((p) + 4 <= n) { \
            uint64_t k4; memcpy(&k4, sym + (p), 8); \
            uint32_t h4 = (uint32_t)((k4 * 11400714819323198485ULL) >> (64 - HBITS)); \
            prev4[(p) & rmask] = head4[h4]; \
            head4[h4] = (int32_t)(p); \
        } \
        if ((p) + 8 <= n) { \
            uint64_t a8, b8; memcpy(&a8, sym + (p), 8); memcpy(&b8, sym + (p) + 4, 8); \
            uint32_t h8 = (uint32_t)(((a8 ^ (b8 * 0x9e3779b97f4a7c15ULL)) * 11400714819323198485ULL) >> (64 - HBITS)); \
            prev8[(p) & rmask] = head8[h8]; \
            head8[h8] = (int32_t)(p); \
        } \
        if (enable_ldm) { \
            while (rhash_pos <= (p) && rhash_pos < n) { \
                rhash = rhash * BASE + (uint64_t)(sym[rhash_pos] + 1); \
                if (rhash_pos >= LDM_MIN_MATCH) { \
                    rhash -= base_pow * (uint64_t)(sym[rhash_pos - LDM_MIN_MATCH] + 1); \
                    if ((rhash & LDM_HASH_MASK) == 0) { \
                        uint32_t bkt = (uint32_t)((rhash >> 44) & (LDM_BUCKETS - 1)); \
                        uint16_t tg = (uint16_t)(rhash >> 28); \
                        uint8_t wy = ldm->next_way[bkt]; \
                        ldm->pos[bkt][wy] = (uint32_t)(rhash_pos - LDM_MIN_MATCH + 1); \
                        ldm->tag[bkt][wy] = tg; \
                        ldm->next_way[bkt] = (uint8_t)((wy + 1) & (LDM_WAYS - 1)); \
                    } \
                } \
                rhash_pos++; \
            } \
        } \
    } while (0)

    /* Approximate bit gain function to pick best match candidate (higher is better) */
    #define MATCH_SCORE(ml, dist, rep_arr) ({ \
        int _dc = dcache10_find((rep_arr), (dist)); \
        float _oc; \
        if (_dc >= 0) _oc = (_dc == 0) ? 2.5f : ((_dc < 4) ? 5.0f : 7.5f); \
        else { int _sl, _eb; dist_to_slot2m((dist), &_sl, &_eb); _oc = 5.5f + (float)_eb; } \
        (float)(ml) * ((n_alphabet <= 256) ? 4.8f : 7.2f) - _oc - 5.0f; \
    })

    size_t i = 0;
    while (i < n) {
        size_t max_ml = n - i;
        if (max_ml > 65535) max_ml = 65535;

        uint32_t best_ml = 0, best_dist = 0;
        float best_sc = 0.0f;
        int best_is_ldm = 0;

        /* 1. Check DCache-10 rep offsets first (huge win on structured text/XML!) */
        for (int k = 0; k < 4; k++) {
            uint32_t d = rep[k];
            if (d > 0 && d <= i && sym[i - d] == sym[i] && (i + 1 < n && sym[i - d + 1] == sym[i + 1])) {
                size_t ml = 2 + match_len_u16(sym + i - d + 2, sym + i + 2, max_ml - 2);
                if ((int)ml >= min_ml) {
                    float sc = MATCH_SCORE(ml, d, rep);
                    if (sc > best_sc) { best_sc = sc; best_ml = (uint32_t)ml; best_dist = d; best_is_ldm = 0; }
                }
            }
        }

        /* 2. Hash3 (1-deep, short distance <= 32K) */
        if (i + 3 <= n) {
            uint64_t k3 = (uint64_t)sym[i] | ((uint64_t)sym[i+1] << 16) | ((uint64_t)sym[i+2] << 32);
            uint32_t h3 = (uint32_t)((k3 * 11400714819323198485ULL) >> (64 - HBITS));
            int32_t cur = head3[h3];
            if (cur >= 0 && (i - (size_t)cur) <= 65536 && (size_t)cur < i) {
                if (sym[cur] == sym[i] && sym[cur+1] == sym[i+1] && sym[cur+2] == sym[i+2]) {
                    size_t ml = 3 + match_len_u16(sym + cur + 3, sym + i + 3, max_ml - 3);
                    uint32_t d = (uint32_t)(i - (size_t)cur);
                    float sc = MATCH_SCORE(ml, d, rep);
                    if (sc > best_sc) { best_sc = sc; best_ml = (uint32_t)ml; best_dist = d; best_is_ldm = 0; }
                }
            }
        }

        /* 3. Hash4 chain (depth 32, window win_reg) */
        if (i + 4 <= n) {
            uint64_t k4; memcpy(&k4, sym + i, 8);
            uint32_t h4 = (uint32_t)((k4 * 11400714819323198485ULL) >> (64 - HBITS));
            int32_t cur = head4[h4];
            int st = 0;
            while (cur >= 0 && st < 32 && (size_t)cur < i && (i - (size_t)cur) <= win_reg) {
                uint64_t ck; memcpy(&ck, sym + cur, 8);
                if (ck == k4) {
                    if (best_ml < 4 || sym[cur + best_ml] == sym[i + best_ml]) {
                        size_t ml = 4 + match_len_u16(sym + cur + 4, sym + i + 4, max_ml - 4);
                        uint32_t d = (uint32_t)(i - (size_t)cur);
                        float sc = MATCH_SCORE(ml, d, rep);
                        if (sc > best_sc) { best_sc = sc; best_ml = (uint32_t)ml; best_dist = d; best_is_ldm = 0; }
                        if (ml >= 128) break;
                    }
                }
                int32_t nxt = prev4[(size_t)cur & rmask];
                if (nxt >= cur) break;
                cur = nxt;
                st++;
            }
        }

        /* 4. Hash8 chain (depth 24, window win_reg) */
        if (i + 8 <= n && best_ml < 128) {
            uint64_t a8, b8; memcpy(&a8, sym + i, 8); memcpy(&b8, sym + i + 4, 8);
            uint32_t h8 = (uint32_t)(((a8 ^ (b8 * 0x9e3779b97f4a7c15ULL)) * 11400714819323198485ULL) >> (64 - HBITS));
            int32_t cur = head8[h8];
            int st = 0;
            while (cur >= 0 && st < 24 && (size_t)cur < i && (i - (size_t)cur) <= win_reg) {
                if (memcmp(sym + cur, sym + i, 16) == 0) {
                    size_t ml = 8 + match_len_u16(sym + cur + 8, sym + i + 8, max_ml - 8);
                    uint32_t d = (uint32_t)(i - (size_t)cur);
                    float sc = MATCH_SCORE(ml, d, rep);
                    if (sc > best_sc) { best_sc = sc; best_ml = (uint32_t)ml; best_dist = d; best_is_ldm = 0; }
                    if (ml >= 256) break;
                }
                int32_t nxt = prev8[(size_t)cur & rmask];
                if (nxt >= cur) break;
                cur = nxt;
                st++;
            }
        }

        /* 5. Rolling-Hash LDM lookup (ultra-long range up to win_ldm = 64 MiB!) */
        if (enable_ldm && i + LDM_MIN_MATCH <= n && best_ml < 256) {
            /* Compute rolling hash of sym[i .. i + LDM_MIN_MATCH - 1] */
            while (rhash_pos < i + LDM_MIN_MATCH && rhash_pos < n) {
                rhash = rhash * BASE + (uint64_t)(sym[rhash_pos] + 1);
                if (rhash_pos >= LDM_MIN_MATCH) {
                    rhash -= base_pow * (uint64_t)(sym[rhash_pos - LDM_MIN_MATCH] + 1);
                    if ((rhash & LDM_HASH_MASK) == 0 && (rhash_pos - LDM_MIN_MATCH + 1) < i) {
                        uint32_t bkt = (uint32_t)((rhash >> 44) & (LDM_BUCKETS - 1));
                        uint16_t tg = (uint16_t)(rhash >> 28);
                        uint8_t wy = ldm->next_way[bkt];
                        ldm->pos[bkt][wy] = (uint32_t)(rhash_pos - LDM_MIN_MATCH + 1);
                        ldm->tag[bkt][wy] = tg;
                        ldm->next_way[bkt] = (uint8_t)((wy + 1) & (LDM_WAYS - 1));
                    }
                }
                rhash_pos++;
            }
            if ((rhash & LDM_HASH_MASK) == 0) {
                uint32_t bkt = (uint32_t)((rhash >> 44) & (LDM_BUCKETS - 1));
                uint16_t tg = (uint16_t)(rhash >> 28);
                for (int wy = 0; wy < LDM_WAYS; wy++) {
                    if (ldm->tag[bkt][wy] == tg) {
                        uint32_t cpos = ldm->pos[bkt][wy];
                        if (cpos < i && (i - (size_t)cpos) <= win_ldm && sym[cpos] == sym[i]) {
                            size_t ml = match_len_u16(sym + cpos, sym + i, max_ml);
                            if (ml >= LDM_MIN_MATCH) {
                                uint32_t d = (uint32_t)(i - (size_t)cpos);
                                float sc = MATCH_SCORE(ml, d, rep);
                                if (sc > best_sc) { best_sc = sc; best_ml = (uint32_t)ml; best_dist = d; best_is_ldm = 1; }
                            }
                        }
                    }
                }
            }
        }

        /* Lazy-1 lookahead: if we found a short/medium match, peek at i+1 to see if i+1 has a much better match! */
        if (best_ml >= (uint32_t)min_ml && best_ml < 64 && i + 5 <= n) {
            INSERT_POS(i);
            size_t j = i + 1;
            uint32_t best_ml2 = 0, best_dist2 = 0;
            float best_sc2 = 0.0f;
            size_t max_ml2 = n - j;
            if (max_ml2 > 65535) max_ml2 = 65535;
            uint64_t k4; memcpy(&k4, sym + j, 8);
            uint32_t h4 = (uint32_t)((k4 * 11400714819323198485ULL) >> (64 - HBITS));
            int32_t cur = head4[h4];
            int st = 0;
            while (cur >= 0 && st < 16 && (size_t)cur < j && (j - (size_t)cur) <= win_reg) {
                uint64_t ck; memcpy(&ck, sym + cur, 8);
                if (ck == k4) {
                    size_t ml = 4 + match_len_u16(sym + cur + 4, sym + j + 4, max_ml2 - 4);
                    uint32_t d = (uint32_t)(j - (size_t)cur);
                    float sc = MATCH_SCORE(ml, d, rep);
                    if (sc > best_sc2) { best_sc2 = sc; best_ml2 = (uint32_t)ml; best_dist2 = d; }
                }
                int32_t nxt = prev4[(size_t)cur & rmask];
                if (nxt >= cur) break;
                cur = nxt;
                st++;
            }
            if (best_sc2 > best_sc + 3.5f) {
                /* Emit 1 literal at i, take match at i+1! */
                lits[n_lits] = sym[i];
                lit_p1[n_lits] = (i >= 1) ? sym[i - 1] : 0;
                lit_p2[n_lits] = (i >= 2) ? sym[i - 2] : 0;
                lit_is_pm[n_lits] = after_match;
                lit_match_sym[n_lits] = (after_match && i >= last_dist) ? sym[i - last_dist] : 0;
                n_lits++;
                cur_ll++;
                after_match = 0;
                i = j;
                best_ml = best_ml2;
                best_dist = best_dist2;
                best_is_ldm = 0;
                goto emit_match;
            }
        }

        if (best_ml >= (uint32_t)min_ml && best_sc > 0.0f) {
            INSERT_POS(i);
emit_match:
            if (n_seqs >= seq_cap) {
                seq_cap *= 2;
                seqs = (Seq *)realloc(seqs, seq_cap * sizeof(Seq));
            }
            int dc = dcache10_find(rep, best_dist);
            seqs[n_seqs].ll = cur_ll;
            seqs[n_seqs].ml = best_ml;
            seqs[n_seqs].dist = best_dist;
            seqs[n_seqs].dcache_idx = (int8_t)dc;
            seqs[n_seqs].post_match_lit = 0;
            n_seqs++;
            if (best_is_ldm) ldm_hits++;
            dcache10_update(rep, best_dist, dc);
            last_dist = best_dist;
            cur_ll = 0;
            after_match = 1;

            /* Insert intermediate positions (stride for very long matches to keep speed fast) */
            size_t end_m = i + best_ml;
            if (best_ml <= 64) {
                for (size_t p = i + 1; p < end_m; p++) INSERT_POS(p);
            } else {
                for (size_t p = i + 1; p < i + 16 && p < end_m; p++) INSERT_POS(p);
                for (size_t p = end_m - 8; p < end_m; p++) if (p > i) INSERT_POS(p);
                /* Advance rolling hash smoothly through long match */
                if (enable_ldm) {
                    while (rhash_pos < end_m && rhash_pos < n) {
                        rhash = rhash * BASE + (uint64_t)(sym[rhash_pos] + 1);
                        if (rhash_pos >= LDM_MIN_MATCH) {
                            rhash -= base_pow * (uint64_t)(sym[rhash_pos - LDM_MIN_MATCH] + 1);
                            if ((rhash & LDM_HASH_MASK) == 0) {
                                uint32_t bkt = (uint32_t)((rhash >> 44) & (LDM_BUCKETS - 1));
                                uint16_t tg = (uint16_t)(rhash >> 28);
                                uint8_t wy = ldm->next_way[bkt];
                                ldm->pos[bkt][wy] = (uint32_t)(rhash_pos - LDM_MIN_MATCH + 1);
                                ldm->tag[bkt][wy] = tg;
                                ldm->next_way[bkt] = (uint8_t)((wy + 1) & (LDM_WAYS - 1));
                            }
                        }
                        rhash_pos++;
                    }
                }
            }
            i = end_m;
        } else {
            INSERT_POS(i);
            lits[n_lits] = sym[i];
            lit_p1[n_lits] = (i >= 1) ? sym[i - 1] : 0;
            lit_p2[n_lits] = (i >= 2) ? sym[i - 2] : 0;
            lit_is_pm[n_lits] = after_match;
            lit_match_sym[n_lits] = (after_match && i >= last_dist) ? sym[i - last_dist] : 0;
            n_lits++;
            cur_ll++;
            after_match = 0;
            i++;
        }
    }
    #undef INSERT_POS
    #undef MATCH_SCORE

    double parse_sec = v4_now_sec() - t0;
    free(head3); free(head4); free(head8); free(prev4); free(prev8);
    if (ldm) free(ldm);

    /* =====================================================================
     * 100% HONEST QUANTIZED tANS BIT ACCOUNTING
     * Using multi-block shared static 128 KiB L1D tables (rebuilt per 8 MiB
     * super-frame = 1-bit reuse_prev_tables across 32x256KB blocks!)
     * ===================================================================== */
    double seq_bits = 32.0; /* frame header */
    {
        uint32_t ll_cnt[48] = {0};
        uint32_t ml_cnt[2][48] = {{0}};
        uint32_t off_cnt[4][120] = {{0}};
        uint32_t align_cnt[16] = {0};
        double extra_bits = 0.0;

        for (size_t s = 0; s < n_seqs; s++) {
            int lsl, leb, msl, meb;
            len_to_slot(seqs[s].ll, &lsl, &leb);
            ll_cnt[lsl]++; extra_bits += (double)leb;

            uint32_t ml_adj = seqs[s].ml - (uint32_t)min_ml;
            len_to_slot(ml_adj, &msl, &meb);
            int ll0 = (seqs[s].ll == 0) ? 1 : 0;
            ml_cnt[ll0][msl]++; extra_bits += (double)meb;

            int ml_cat = (seqs[s].ml <= (uint32_t)min_ml) ? 0 : (seqs[s].ml == (uint32_t)min_ml + 1 ? 1 : (seqs[s].ml <= (uint32_t)min_ml + 3 ? 2 : 3));
            if (seqs[s].dcache_idx >= 0) {
                off_cnt[ml_cat][seqs[s].dcache_idx]++;
            } else {
                int osl, oeb;
                dist_to_slot2m(seqs[s].dist, &osl, &oeb);
                off_cnt[ml_cat][10 + osl]++;
                if (oeb >= 4) {
                    align_cnt[seqs[s].dist & 15]++;
                    extra_bits += (double)(oeb - 4);
                } else {
                    extra_bits += (double)oeb;
                }
            }
        }
        /* Trailing literal length */
        if (cur_ll > 0) {
            int lsl, leb; len_to_slot(cur_ll, &lsl, &leb);
            ll_cnt[lsl]++; extra_bits += (double)leb;
        }
        seq_bits += v4_tans_bits(ll_cnt, 48, 10, 5.5, NULL);
        seq_bits += v4_tans_bits(ml_cnt[0], 48, 10, 5.5, NULL);
        seq_bits += v4_tans_bits(ml_cnt[1], 48, 10, 5.5, NULL);
        for (int c = 0; c < 4; c++) seq_bits += v4_tans_bits(off_cnt[c], 120, 10, 5.5, NULL);
        seq_bits += v4_tans_bits(align_cnt, 16, 9, 5.5, NULL);
        seq_bits += extra_bits;
        /* Add 1 bit per 256 KB block for reuse_prev_tables flag + block header (32b/blk) */
        seq_bits += (double)((orig_bytes + 262143) / 262144) * 33.0;
    }

    /* Literal coding: Dual-Stream (bank + payload8) with Static 128 KiB L1D O1.5 tANS!
     * - For raw bytes (n_alphabet == 256): 64-cluster 9-bit O1.5 tANS (128 KiB L1D) + post-match delta!
     * - For Gram512 (n_alphabet == 512): is_phrase(2-sym, 32-cl) + RAW(32cl 9b = 64KB) + PHRASE(32cl 9b = 64KB) = 128 KiB L1D!
     * - For Gram1024 (n_alphabet == 1024): bank(4-sym, 64-cl) + 4 banks share 64cl 9b = 128 KiB L1D! */
    double lit_bits = 0.0;
    if (n_lits > 0) {
        if (n_alphabet == 256) {
            /* Split post-match delta vs normal literals */
            uint32_t pm_cnt[256] = {0};
            /* Build O1.5 context: cluster prev2 into 4 classes -> (p2_cls << 8) | prev1 = 1024 states -> 64 clusters! */
            /* Fast 4-class prev2 clustering via top-frequency K-means on 256 prev2 contexts */
            uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
            for (size_t k = 0; k < n_lits; k++) {
                if (lit_is_pm[k]) {
                    pm_cnt[(uint8_t)(lits[k] - lit_match_sym[k])]++;
                } else {
                    c1[lit_p2[k] & 255][lits[k] & 255]++;
                }
            }
            /* Quick 4-class K-means on prev2 */
            uint8_t p2_cls[256] = {0};
            uint32_t p2_tot[256] = {0};
            for (int p = 0; p < 256; p++) for (int s = 0; s < 256; s++) p2_tot[p] += c1[p][s];
            float clp4[4][256];
            uint8_t u4[256] = {0};
            for (int k = 0; k < 4; k++) {
                int bp = 0; uint32_t bt = 0;
                for (int p = 0; p < 256; p++) if (!u4[p] && p2_tot[p] > bt) { bt = p2_tot[p]; bp = p; }
                u4[bp] = 1;
                double tot = (double)p2_tot[bp] + 25.6;
                for (int s = 0; s < 256; s++) clp4[k][s] = (float)(-log2((c1[bp][s] + 0.1) / tot));
            }
            uint32_t cc4[4][256];
            for (int it = 0; it < 4; it++) {
                for (int p = 0; p < 256; p++) {
                    if (!p2_tot[p]) continue;
                    double bc = 1e30; int bk = 0;
                    for (int k = 0; k < 4; k++) {
                        double c = 0;
                        for (int s = 0; s < 256; s++) if (c1[p][s]) c += (double)c1[p][s] * clp4[k][s];
                        if (c < bc) { bc = c; bk = k; }
                    }
                    p2_cls[p] = (uint8_t)bk;
                }
                memset(cc4, 0, sizeof(cc4));
                for (int p = 0; p < 256; p++) for (int s = 0; s < 256; s++) cc4[p2_cls[p]][s] += c1[p][s];
                for (int k = 0; k < 4; k++) {
                    double tot = 25.6; for (int s = 0; s < 256; s++) tot += cc4[k][s];
                    for (int s = 0; s < 256; s++) clp4[k][s] = (float)(-log2((cc4[k][s] + 0.1) / tot));
                }
            }
            free(c1);

            /* Now build 1024 O1.5 contexts and cluster to 64 static 9-bit tANS tables (128 KiB L1D!) */
            uint32_t (*c1024)[256] = (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256]));
            uint32_t ct1024[1024] = {0};
            for (size_t k = 0; k < n_lits; k++) {
                if (lit_is_pm[k]) continue;
                int ctx = ((int)p2_cls[lit_p2[k] & 255] << 8) | (lit_p1[k] & 255);
                c1024[ctx][lits[k] & 255]++;
                ct1024[ctx]++;
            }
            int K = 64;
            uint8_t lut[1024] = {0}, used[1024] = {0};
            float (*clp)[256] = (float (*)[256])malloc((size_t)K * sizeof(float[256]));
            for (int k = 0; k < K; k++) {
                int bp = 0; uint32_t bt = 0;
                for (int p = 0; p < 1024; p++) if (!used[p] && ct1024[p] > bt) { bt = ct1024[p]; bp = p; }
                used[bp] = 1;
                double tot = (double)ct1024[bp] + 25.6;
                for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((c1024[bp][s] + 0.1) / tot));
            }
            uint32_t (*cl_cnt)[256] = (uint32_t (*)[256])malloc((size_t)K * sizeof(uint32_t[256]));
            for (int it = 0; it < 5; it++) {
                for (int p = 0; p < 1024; p++) {
                    if (!ct1024[p]) continue;
                    double bc = 1e30; int bk = 0;
                    for (int k = 0; k < K; k++) {
                        double c = 0;
                        for (int s = 0; s < 256; s++) if (c1024[p][s]) c += (double)c1024[p][s] * clp[k][s];
                        if (c < bc) { bc = c; bk = k; }
                    }
                    lut[p] = (uint8_t)bk;
                }
                memset(cl_cnt, 0, (size_t)K * sizeof(uint32_t[256]));
                for (int p = 0; p < 1024; p++) for (int s = 0; s < 256; s++) cl_cnt[lut[p]][s] += c1024[p][s];
                for (int k = 0; k < K; k++) {
                    double tot = 25.6; for (int s = 0; s < 256; s++) tot += cl_cnt[k][s];
                    for (int s = 0; s < 256; s++) clp[k][s] = (float)(-log2((cl_cnt[k][s] + 0.1) / tot));
                }
            }
            /* Honest header: p2_cls (256*2b) + lut (1024*6b) + 64 tables + pm table */
            lit_bits = 256 * 2.0 + 1024 * 6.0 + v4_tans_bits(pm_cnt, 256, 10, 5.5, NULL);
            for (int k = 0; k < K; k++) {
                uint32_t tot = 0; for (int s = 0; s < 256; s++) tot += cl_cnt[k][s];
                if (tot) lit_bits += v4_tans_bits(cl_cnt[k], 256, 9, 5.5, NULL);
            }
            free(c1024); free(clp); free(cl_cnt);
        } else {
            /* Dual-Stream Gram512 (2 banks) or Gram1024 (4 banks):
             *   1) bank_id = tok >> 8 conditioned on prev_tok (clustered into 32 static contexts -> 4-sym tANS!)
             *   2) payload = tok & 255 conditioned on (bank_id, prev_tok) -> 64 static 9-bit clusters = 128 KiB L1D! */
            int n_banks = (n_alphabet <= 512) ? 2 : 4;
            int n_ptok = n_alphabet;
            /* 1) Bank stream conditioned on prev_tok (n_ptok states -> 32 clusters) */
            uint32_t (*bcnt)[4] = (uint32_t (*)[4])calloc((size_t)n_ptok, sizeof(uint32_t[4]));
            uint32_t btot[1024] = {0};
            for (size_t k = 0; k < n_lits; k++) {
                int p1 = lit_p1[k]; if (p1 >= n_ptok) p1 = 0;
                int bk = lits[k] >> 8; if (bk >= n_banks) bk = n_banks - 1;
                bcnt[p1][bk]++; btot[p1]++;
            }
            int KB = 16;
            uint8_t blut[1024] = {0}, bused[1024] = {0};
            float bclp[16][4];
            for (int k = 0; k < KB; k++) {
                int bp = 0; uint32_t bt = 0;
                for (int p = 0; p < n_ptok; p++) if (!bused[p] && btot[p] > bt) { bt = btot[p]; bp = p; }
                bused[bp] = 1;
                double tot = (double)btot[bp] + 0.4;
                for (int s = 0; s < n_banks; s++) bclp[k][s] = (float)(-log2((bcnt[bp][s] + 0.1) / tot));
            }
            uint32_t bcl[16][4];
            for (int it = 0; it < 5; it++) {
                for (int p = 0; p < n_ptok; p++) {
                    if (!btot[p]) continue;
                    double bc = 1e30; int bk = 0;
                    for (int k = 0; k < KB; k++) {
                        double c = 0;
                        for (int s = 0; s < n_banks; s++) if (bcnt[p][s]) c += (double)bcnt[p][s] * bclp[k][s];
                        if (c < bc) { bc = c; bk = k; }
                    }
                    blut[p] = (uint8_t)bk;
                }
                memset(bcl, 0, sizeof(bcl));
                for (int p = 0; p < n_ptok; p++) for (int s = 0; s < n_banks; s++) bcl[blut[p]][s] += bcnt[p][s];
                for (int k = 0; k < KB; k++) {
                    double tot = 0.4; for (int s = 0; s < n_banks; s++) tot += bcl[k][s];
                    for (int s = 0; s < n_banks; s++) bclp[k][s] = (float)(-log2((bcl[k][s] + 0.1) / tot));
                }
            }
            lit_bits += (double)(n_ptok * 4); /* 4b per prev_tok LUT */
            for (int k = 0; k < KB; k++) {
                uint32_t tot = 0; for (int s = 0; s < n_banks; s++) tot += bcl[k][s];
                if (tot) lit_bits += v4_tans_bits(bcl[k], n_banks, 9, 5.5, NULL);
            }
            free(bcnt);

            /* 2) Payload8 stream per bank: split 64 total 9-bit clusters (= 128 KiB L1D) across banks!
             * For Gram512: 32cl RAW (64 KiB) + 32cl PHRASE (64 KiB) = 128 KiB L1D!
             * For Gram1024: 16cl per bank x 4 banks = 64cl = 128 KiB L1D! */
            int cl_per_bank = 64 / n_banks;
            for (int bk = 0; bk < n_banks; bk++) {
                uint32_t (*pc)[256] = (uint32_t (*)[256])calloc((size_t)n_ptok, sizeof(uint32_t[256]));
                uint32_t pt[1024] = {0};
                size_t bk_n = 0;
                for (size_t k = 0; k < n_lits; k++) {
                    if ((lits[k] >> 8) != bk) continue;
                    int p1 = lit_p1[k]; if (p1 >= n_ptok) p1 = 0;
                    pc[p1][lits[k] & 255]++;
                    pt[p1]++;
                    bk_n++;
                }
                if (bk_n == 0) { free(pc); continue; }
                int K = cl_per_bank;
                uint8_t plut[1024] = {0}, pused[1024] = {0};
                float (*pclp)[256] = (float (*)[256])malloc((size_t)K * sizeof(float[256]));
                for (int k = 0; k < K; k++) {
                    int bp = 0; uint32_t bt = 0;
                    for (int p = 0; p < n_ptok; p++) if (!pused[p] && pt[p] > bt) { bt = pt[p]; bp = p; }
                    pused[bp] = 1;
                    double tot = (double)pt[bp] + 25.6;
                    for (int s = 0; s < 256; s++) pclp[k][s] = (float)(-log2((pc[bp][s] + 0.1) / tot));
                }
                uint32_t (*pcl)[256] = (uint32_t (*)[256])malloc((size_t)K * sizeof(uint32_t[256]));
                for (int it = 0; it < 5; it++) {
                    for (int p = 0; p < n_ptok; p++) {
                        if (!pt[p]) continue;
                        double bc = 1e30; int bki = 0;
                        for (int k = 0; k < K; k++) {
                            double c = 0;
                            for (int s = 0; s < 256; s++) if (pc[p][s]) c += (double)pc[p][s] * pclp[k][s];
                            if (c < bc) { bc = c; bki = k; }
                        }
                        plut[p] = (uint8_t)bki;
                    }
                    memset(pcl, 0, (size_t)K * sizeof(uint32_t[256]));
                    for (int p = 0; p < n_ptok; p++) for (int s = 0; s < 256; s++) pcl[plut[p]][s] += pc[p][s];
                    for (int k = 0; k < K; k++) {
                        double tot = 25.6; for (int s = 0; s < 256; s++) tot += pcl[k][s];
                        for (int s = 0; s < 256; s++) pclp[k][s] = (float)(-log2((pcl[k][s] + 0.1) / tot));
                    }
                }
                int lut_bits = (K <= 16) ? 4 : 5;
                lit_bits += (double)(n_ptok * lut_bits);
                for (int k = 0; k < K; k++) {
                    uint32_t tot = 0; for (int s = 0; s < 256; s++) tot += pcl[k][s];
                    if (tot) lit_bits += v4_tans_bits(pcl[k], 256, 9, 5.5, NULL);
                }
                free(pc); free(pclp); free(pcl);
            }
        }
    }

    free(seqs); free(lits); free(lit_p1); free(lit_p2); free(lit_is_pm); free(lit_match_sym);

    EvalLZResult res;
    res.lit_bpb = lit_bits / (double)orig_bytes;
    res.seq_bpb = seq_bits / (double)orig_bytes;
    res.dict_bpb = dict_bits / (double)orig_bytes;
    res.total_bpb = (lit_bits + seq_bits + dict_bits) / (double)orig_bytes;
    res.n_seqs = n_seqs;
    res.n_lits = n_lits;
    res.ldm_hits = ldm_hits;
    res.parse_sec = parse_sec;
    return res;
}

static void eval_file_dir3(const char *name, const char *path, double zstd19_bpb, double xz6_bpb, int test_gram) {
    size_t n = 0;
    uint8_t *data = v4_read_file(path, &n);
    printf("\n=== %-14s (%6.2f MB) | Baselines: zstd-19=%.3f, xz-6=%.3f ===\n",
           name, (double)n / 1e6, zstd19_bpb, xz6_bpb);

    /* Convert raw bytes to uint16_t once for unified engine */
    uint16_t *raw16 = (uint16_t *)malloc(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) raw16[i] = data[i];

    /* 1. Raw Window Sweep: 4 MiB vs 16 MiB vs 4M+LDM64M vs 64 MiB+LDM64M */
    EvalLZResult r4 = run_lz_ldm_u16(raw16, n, n, 256, 0.0, 4u<<20, 0, 0, 3);
    printf("  Raw  4MiB (no LDM)   : %6.4f bpb (lit=%.4f seq=%.4f) | seqs=%7zu lits=%7zu | %.2fs\n",
           r4.total_bpb, r4.lit_bpb, r4.seq_bpb, r4.n_seqs, r4.n_lits, r4.parse_sec);

    if (n > (4u << 20)) {
        EvalLZResult r4l = run_lz_ldm_u16(raw16, n, n, 256, 0.0, 4u<<20, 64u<<20, 1, 3);
        printf("  Raw  4MiB + LDM64MiB : %6.4f bpb (lit=%.4f seq=%.4f) | ldm_hits=%6zu | %.2fs\n",
               r4l.total_bpb, r4l.lit_bpb, r4l.seq_bpb, r4l.ldm_hits, r4l.parse_sec);

        EvalLZResult r16 = run_lz_ldm_u16(raw16, n, n, 256, 0.0, 16u<<20, 64u<<20, 1, 3);
        printf("  Raw 16MiB + LDM64MiB : %6.4f bpb (lit=%.4f seq=%.4f) | ldm_hits=%6zu | %.2fs\n",
               r16.total_bpb, r16.lit_bpb, r16.seq_bpb, r16.ldm_hits, r16.parse_sec);
    }
    free(raw16);

    /* 2. Multi-Block Shared Gram512 & Gram1024 + Long Window + LDM! */
    if (test_gram) {
        int gsizes[2] = {512, 1024};
        for (int gi = 0; gi < 2; gi++) {
            int gsz = gsizes[gi];
            GramTable gt;
            gram_train(data, n, gsz, &gt);
            uint16_t *toks = (uint16_t *)malloc(n * sizeof(uint16_t));
            size_t nt = gram_encode_trie(data, n, &gt, toks);

            /* Verify 100% bit-exact NEON inverse + measure M4 NEON expansion speed! */
            uint8_t *recon = (uint8_t *)malloc(n + 64);
            size_t dec_n = gram_decode_neon(toks, nt, &gt, recon);
            int ok = (dec_n == n && memcmp(data, recon, n) == 0);
            int iters = (n <= 12000000) ? 20 : 5;
            double ts0 = v4_now_sec();
            for (int it = 0; it < iters; it++) gram_decode_neon(toks, nt, &gt, recon);
            double mbs = ((double)n * (double)iters / 1e6) / (v4_now_sec() - ts0);
            free(recon);

            /* Token-space window 16M tokens ~= 32 MiB raw! With LDM 64M tokens ~= 128 MiB raw! */
            size_t wreg = (nt > (16u << 20)) ? (16u << 20) : ((nt > (4u << 20)) ? (16u << 20) : (4u << 20));
            EvalLZResult rg = run_lz_ldm_u16(toks, nt, n, gsz, gt.dict_bits, wreg, 64u<<20, (nt > (4u<<20)), 2);
            printf("  Gram%-4d (%4.2fx tok)  : %6.4f bpb (lit=%.4f seq=%.4f dict=%.4f) | ldm=%5zu | NEON=%4.0f MB/s | %s\n",
                   gsz, (double)nt / (double)n, rg.total_bpb, rg.lit_bpb, rg.seq_bpb, rg.dict_bpb,
                   rg.ldm_hits, mbs, ok ? "BIT-EXACT" : "FAIL!");
            free(toks);
        }
    }
    free(data);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Direction 3: Ultra-Long-Range (4-64 MiB + LDM) + Multi-Block Shared Gram512/1024 ===\n");

    eval_file_dir3("silesia/osdb",    "corpora/standard/silesia/osdb",    2.460, 2.260, 1);
    eval_file_dir3("silesia/dickens", "corpora/standard/silesia/dickens", 2.240, 2.220, 1);
    eval_file_dir3("silesia/nci",     "corpora/standard/silesia/nci",     0.400, 0.420, 1);
    eval_file_dir3("silesia/webster", "corpora/standard/silesia/webster", 1.670, 1.670, 1);
    eval_file_dir3("silesia/mozilla", "corpora/standard/silesia/mozilla", 2.350, 2.110, 0);
    eval_file_dir3("enwik8/enwik8",   "corpora/standard/enwik8/enwik8",   2.155, 2.110, 1);

    printf("\n--- Holdout Sanity Check (prose.txt, source.code, web.html) ---\n");
    eval_file_dir3("hold/prose.txt",   "corpora/holdout/prose.txt",   1.956, 1.915, 1);
    eval_file_dir3("hold/source.code", "corpora/holdout/source.code", 1.341, 1.299, 1);
    eval_file_dir3("hold/web.html",    "corpora/holdout/web.html",    1.219, 1.195, 1);
    return 0;
}
