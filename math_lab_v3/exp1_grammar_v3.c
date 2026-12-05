/*
 * Frontier Math 1: Hierarchical Multi-Pass Re-Pair / Dynamic Remapping /
 *                  Optimal DP Re-Tokenization / 9-bit 512-Token Grammar
 *
 * Tests on ALL 3 text/code/HTML domains (prose.txt, source.code, web.html) x (train + holdout):
 *   1. BPE168 Baseline (exact math_lab_v2 PACA v1-Static)
 *   2. BPE-RD (Adaptive rare-byte escape freeing up to 205 direct byte slots, sweep max_len=16 vs 32)
 *   3. BPE-RD + Optimal DP Re-Tokenization (Trie shortest-path / 2-pass EM token cost, ZERO decode change!)
 *   4. Word/Boundary-Aligned Re-Pair + DP Re-Tokenization (respects identifier/space/tag boundaries)
 *   5. 9-bit 512-Token Re-Pair (`uint16_t` token stream -> LZ on 16-bit tokens -> Dual-Stream & Direct-512 tANS!)
 *   6. Bit-exact verification (memcmp == 0) + real Apple M4 NEON inverse expansion MB/s!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp1_grammar_v3.c -o exp1_grammar_v3
 */
#include "paca_v3_core.h"

/* =========================================================================
 * Byte-stream BPE-RD (Adaptive Rare-Byte Escape + Optional Boundary-Aware + DP Re-Tokenize)
 * ========================================================================= */
typedef struct {
    int use_esc;
    uint8_t esc;
    int max_exp;
    int nr;
    uint8_t rs[240], ra[240], rb[240];
    uint8_t eb[256][32];
    uint8_t el[256];
    uint8_t is_esc_orig[256];
} BpeRD;

static void bpe_rd_build_flat(BpeRD *bt) {
    for (int s = 0; s < 256; s++) {
        bt->el[s] = 1;
        bt->eb[s][0] = (uint8_t)s;
    }
    for (int r = 0; r < bt->nr; r++) {
        uint8_t s = bt->rs[r], a = bt->ra[r], b = bt->rb[r];
        uint8_t la = bt->el[a], lb = bt->el[b];
        memcpy(bt->eb[s], bt->eb[a], la);
        memcpy(bt->eb[s] + la, bt->eb[b], lb);
        bt->el[s] = (uint8_t)(la + lb);
    }
}

static inline int char_class_b(uint8_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') return 1;
    if (c >= '0' && c <= '9') return 2;
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return 3;
    return 4; /* punctuation / tag */
}

/* Check if merging flat string A and B respects word/leading-space/tag alignment */
static inline int boundary_ok(const uint8_t *ea, int la, const uint8_t *eb, int lb) {
    uint8_t a_last = ea[la - 1];
    uint8_t b_first = eb[0];
    int ca = char_class_b(a_last);
    int cb = char_class_b(b_first);
    /* Always allow same-class merges (letters+letters, spaces+spaces, digits+digits, punct+punct) */
    if (ca == cb) return 1;
    /* Allow leading space/newline before a word or tag: " the", "\n    <div" */
    if (ca == 3 && (cb == 1 || cb == 4)) {
        /* Only if A is pure whitespace */
        for (int i = 0; i < la; i++) if (char_class_b(ea[i]) != 3) return 0;
        return 1;
    }
    /* Allow HTML/code tag boundaries like "<div", "</", "()", "->", "=\"", "\">" */
    if (ca == 4 && cb == 1) return 1;
    if (ca == 1 && cb == 4 && (b_first == '(' || b_first == '=' || b_first == '.' || b_first == ':' || b_first == ';' || b_first == ',' || b_first == '>' || b_first == ' ')) return 1;
    /* Allow trailing single space after a complete word ONLY if B is just " " */
    if (ca == 1 && lb == 1 && b_first == ' ') return 1;
    /* Disallow mid-word + space + next-word ("e t")! */
    return 0;
}

static uint8_t *bpe_rd_forward(const uint8_t *in, size_t n, size_t *out_len, BpeRD *bt,
                               double *dict_bits, int max_rules, int rare_thresh,
                               int max_exp, int boundary_mode) {
    memset(bt, 0, sizeof(*bt));
    bt->max_exp = max_exp;
    uint32_t freq[256] = {0};
    for (size_t i = 0; i < n; i++) freq[in[i]]++;

    uint8_t isf[256] = {0};
    int nz = 0;
    for (int s = 0; s < 256; s++) if (freq[s] == 0) { isf[s] = 1; nz++; }

    if (nz < 2) {
        uint8_t *c = (uint8_t *)malloc(n + 16);
        memcpy(c, in, n); *out_len = n; *dict_bits = 8.0;
        bpe_rd_build_flat(bt);
        return c;
    }

    uint8_t *cur = (uint8_t *)malloc(n * 2 + 32);
    size_t len = 0;

    int esc = -1;
    for (int s = 255; s >= 0; s--) if (freq[s] == 0) { esc = s; break; }

    /* Collect rare symbols sorted by frequency to escape up to rare_thresh */
    if (esc >= 0 && rare_thresh > 0) {
        size_t esc_cnt = 0;
        int extra_freed = 0;
        for (int s = 0; s < 256; s++) {
            if (freq[s] > 0 && freq[s] <= (uint32_t)rare_thresh) {
                bt->is_esc_orig[s] = 1;
                esc_cnt += freq[s];
                extra_freed++;
            }
        }
        if (extra_freed >= 4 && esc_cnt * 50 < n) {
            bt->use_esc = 1;
            bt->esc = (uint8_t)esc;
            isf[esc] = 0;
            for (int s = 0; s < 256; s++) if (bt->is_esc_orig[s]) isf[s] = 1;
            for (size_t i = 0; i < n; i++) {
                uint8_t b = in[i];
                if (bt->is_esc_orig[b]) { cur[len++] = (uint8_t)esc; cur[len++] = b; }
                else cur[len++] = b;
            }
        } else {
            memset(bt->is_esc_orig, 0, 256);
            memcpy(cur, in, n); len = n;
        }
    } else {
        memcpy(cur, in, n); len = n;
    }

    uint8_t fs[256]; int nf = 0;
    for (int s = 128; s < 256; s++) if (isf[s]) fs[nf++] = (uint8_t)s;
    for (int s = 0; s < 128; s++) if (isf[s]) fs[nf++] = (uint8_t)s;
    if (nf > max_rules) nf = max_rules;

    uint8_t *nxt = (uint8_t *)malloc(len + 32);
    uint8_t eb[256][32]; uint8_t el[256];
    for (int s = 0; s < 256; s++) { el[s] = 1; eb[s][0] = (uint8_t)s; }
    uint32_t *pc = (uint32_t *)malloc(65536 * sizeof(uint32_t));

    for (int r = 0; r < nf; r++) {
        memset(pc, 0, 65536 * sizeof(uint32_t));
        if (bt->use_esc) {
            uint8_t e = bt->esc;
            for (size_t i = 0; i + 1 < len;) {
                if (cur[i] == e) { i += 2; continue; }
                if (cur[i + 1] == e) { i++; continue; }
                uint8_t a = cur[i], b = cur[i + 1];
                if ((int)el[a] + (int)el[b] <= max_exp) pc[((uint32_t)a << 8) | b]++;
                i++;
            }
        } else {
            for (size_t i = 0; i + 1 < len; i++) {
                uint8_t a = cur[i], b = cur[i + 1];
                if ((int)el[a] + (int)el[b] <= max_exp) pc[((uint32_t)a << 8) | b]++;
            }
        }
        uint32_t bc = 0, bp = 0;
        if (boundary_mode) {
            for (uint32_t p = 0; p < 65536; p++) {
                if (pc[p] > bc) {
                    uint8_t a = (uint8_t)(p >> 8), b = (uint8_t)(p & 0xFF);
                    if (boundary_ok(eb[a], el[a], eb[b], el[b])) { bc = pc[p]; bp = p; }
                }
            }
        } else {
            for (uint32_t p = 0; p < 65536; p++) if (pc[p] > bc) { bc = pc[p]; bp = p; }
        }
        if (bc < 32) break;
        uint8_t a = (uint8_t)(bp >> 8), b = (uint8_t)(bp & 0xFF), ns = fs[r];
        bt->rs[bt->nr] = ns; bt->ra[bt->nr] = a; bt->rb[bt->nr] = b; bt->nr++;
        memcpy(eb[ns], eb[a], el[a]);
        memcpy(eb[ns] + el[a], eb[b], el[b]);
        el[ns] = (uint8_t)(el[a] + el[b]);

        size_t w = 0;
        if (bt->use_esc) {
            uint8_t e = bt->esc;
            for (size_t i = 0; i < len;) {
                if (cur[i] == e && i + 1 < len) { nxt[w++] = cur[i++]; nxt[w++] = cur[i++]; }
                else if (i + 1 < len && cur[i] == a && cur[i + 1] == b) { nxt[w++] = ns; i += 2; }
                else nxt[w++] = cur[i++];
            }
        } else {
            for (size_t i = 0; i < len;) {
                if (i + 1 < len && cur[i] == a && cur[i + 1] == b) { nxt[w++] = ns; i += 2; }
                else nxt[w++] = cur[i++];
            }
        }
        uint8_t *t = cur; cur = nxt; nxt = t; len = w;
    }
    free(pc); free(nxt);
    bpe_rd_build_flat(bt);
    *out_len = len;
    *dict_bits = 16.0 + 24.0 * bt->nr;
    return cur;
}

/* Optimal Viterbi DP Re-Tokenization against the learned flat phrase table!
 * Minimizes exact unigram token entropy (2 EM passes) with ZERO decoder change! */
typedef struct {
    int child[256];
    int sym; /* -1 if none, else 0..255 */
} TrieNode;

static uint8_t *bpe_rd_reparse_dp(const uint8_t *raw, size_t n, const BpeRD *bt, size_t *out_len) {
    /* Build Trie of all non-escaped 1-byte symbols and all BPE rule symbols */
    int max_nodes = 4096;
    TrieNode *tr = (TrieNode *)malloc((size_t)max_nodes * sizeof(TrieNode));
    memset(tr, -1, sizeof(TrieNode));
    int n_nodes = 1;

    uint8_t is_rule[256] = {0};
    for (int r = 0; r < bt->nr; r++) is_rule[bt->rs[r]] = 1;

    for (int s = 0; s < 256; s++) {
        if (bt->use_esc && s == bt->esc) continue;
        if (!is_rule[s]) continue; /* 1-byte literals handled directly */
        int cur = 0;
        for (int k = 0; k < bt->el[s]; k++) {
            uint8_t b = bt->eb[s][k];
            if (tr[cur].child[b] < 0) {
                if (n_nodes >= max_nodes) {
                    max_nodes *= 2;
                    tr = (TrieNode *)realloc(tr, (size_t)max_nodes * sizeof(TrieNode));
                }
                memset(&tr[n_nodes], -1, sizeof(TrieNode));
                tr[cur].child[b] = n_nodes++;
            }
            cur = tr[cur].child[b];
        }
        tr[cur].sym = s;
    }

    float tok_cost[256];
    for (int s = 0; s < 256; s++) tok_cost[s] = 7.0f;
    float esc_cost = 13.0f;

    float *dp = (float *)malloc((n + 1) * sizeof(float));
    int32_t *prev = (int32_t *)malloc((n + 1) * sizeof(int32_t));
    int16_t *sym_chosen = (int16_t *)malloc((n + 1) * sizeof(int16_t)); /* -1 = escaped raw byte */
    uint8_t *out = (uint8_t *)malloc(n * 2 + 32);
    size_t best_len = 0;

    for (int pass = 0; pass < 2; pass++) {
        for (size_t i = 0; i <= n; i++) dp[i] = 1e30f;
        dp[0] = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float base = dp[i];
            if (base >= 1e29f) continue;
            uint8_t b0 = raw[i];
            /* Single byte transition */
            int escaped = (bt->use_esc && (bt->is_esc_orig[b0] || b0 == bt->esc || is_rule[b0]));
            float c1 = base + (escaped ? esc_cost : tok_cost[b0]);
            if (c1 < dp[i + 1]) {
                dp[i + 1] = c1; prev[i + 1] = (int32_t)i;
                sym_chosen[i + 1] = escaped ? -1 : (int16_t)b0;
            }
            /* Multi-byte Trie transitions */
            int cur = 0;
            size_t max_k = n - i; if (max_k > (size_t)bt->max_exp) max_k = (size_t)bt->max_exp;
            for (size_t k = 0; k < max_k; k++) {
                int nx = tr[cur].child[raw[i + k]];
                if (nx < 0) break;
                cur = nx;
                if (tr[cur].sym >= 0) {
                    int s = tr[cur].sym;
                    float cs = base + tok_cost[s];
                    if (cs < dp[i + k + 1]) {
                        dp[i + k + 1] = cs;
                        prev[i + k + 1] = (int32_t)i;
                        sym_chosen[i + k + 1] = (int16_t)s;
                    }
                }
            }
        }
        /* Backtrack into reverse buffer, then reverse */
        size_t w = 0;
        size_t pos = n;
        while (pos > 0) {
            int16_t s = sym_chosen[pos];
            size_t p = (size_t)prev[pos];
            if (s < 0) {
                /* escaped raw[p]: store reversed as (raw[p], esc) so reversing yields (esc, raw[p]) */
                out[w++] = raw[p];
                out[w++] = bt->esc;
            } else {
                out[w++] = (uint8_t)s;
            }
            pos = p;
        }
        for (size_t a = 0, b = w - 1; a < b; a++, b--) { uint8_t t = out[a]; out[a] = out[b]; out[b] = t; }
        best_len = w;

        /* Update unigram token costs for pass 2 */
        uint32_t cnt[256] = {0}; uint32_t tot = 0;
        for (size_t i = 0; i < w; ) {
            if (bt->use_esc && out[i] == bt->esc && i + 1 < w) { cnt[bt->esc]++; tot++; i += 2; }
            else { cnt[out[i]]++; tot++; i++; }
        }
        for (int s = 0; s < 256; s++) {
            tok_cost[s] = (float)(-log2(((double)cnt[s] + 0.5) / ((double)tot + 128.0)));
        }
        esc_cost = tok_cost[bt->esc] + 7.5f;
    }

    free(tr); free(dp); free(prev); free(sym_chosen);
    *out_len = best_len;
    return out;
}

static size_t bpe_rd_inverse_neon16(const uint8_t *in, size_t in_len, uint8_t *out, const BpeRD *bt) {
    uint8_t *dst = out;
    const uint8_t (*eb)[32] = bt->eb;
    const uint8_t *el = bt->el;
    if (!bt->use_esc) {
        size_t i = 0;
        for (; i + 4 <= in_len; i += 4) {
            uint8_t s0 = in[i], s1 = in[i+1], s2 = in[i+2], s3 = in[i+3];
            vst1q_u8(dst, vld1q_u8(eb[s0])); dst += el[s0];
            vst1q_u8(dst, vld1q_u8(eb[s1])); dst += el[s1];
            vst1q_u8(dst, vld1q_u8(eb[s2])); dst += el[s2];
            vst1q_u8(dst, vld1q_u8(eb[s3])); dst += el[s3];
        }
        for (; i < in_len; i++) { uint8_t s = in[i]; vst1q_u8(dst, vld1q_u8(eb[s])); dst += el[s]; }
    } else {
        uint8_t esc = bt->esc;
        for (size_t i = 0; i < in_len; i++) {
            uint8_t s = in[i];
            if (__builtin_expect(s == esc, 0)) { *dst++ = in[++i]; }
            else { vst1q_u8(dst, vld1q_u8(eb[s])); dst += el[s]; }
        }
    }
    return (size_t)(dst - out);
}

static size_t bpe_rd_inverse_neon32(const uint8_t *in, size_t in_len, uint8_t *out, const BpeRD *bt) {
    uint8_t *dst = out;
    const uint8_t (*eb)[32] = bt->eb;
    const uint8_t *el = bt->el;
    if (!bt->use_esc) {
        for (size_t i = 0; i < in_len; i++) {
            uint8_t s = in[i];
            uint8_t l = el[s];
            vst1q_u8(dst, vld1q_u8(eb[s]));
            if (__builtin_expect(l > 16, 0)) vst1q_u8(dst + 16, vld1q_u8(eb[s] + 16));
            dst += l;
        }
    } else {
        uint8_t esc = bt->esc;
        for (size_t i = 0; i < in_len; i++) {
            uint8_t s = in[i];
            if (__builtin_expect(s == esc, 0)) { *dst++ = in[++i]; }
            else {
                uint8_t l = el[s];
                vst1q_u8(dst, vld1q_u8(eb[s]));
                if (__builtin_expect(l > 16, 0)) vst1q_u8(dst + 16, vld1q_u8(eb[s] + 16));
                dst += l;
            }
        }
    }
    return (size_t)(dst - out);
}

/* =========================================================================
 * 9-Bit 512-Token Re-Pair (`uint16_t` token stream [0..511]) + LZ on uint16_t
 * ========================================================================= */
typedef struct {
    int nr; /* up to 256 rules: tokens 256..(256+nr-1) */
    uint16_t ra[256], rb[256];
    uint8_t eb[512][16];
    uint8_t el[512];
} Gram512;

static uint16_t *gram512_forward(const uint8_t *in, size_t n, size_t *out_len,
                                 Gram512 *g, double *dict_bits, int max_rules) {
    memset(g, 0, sizeof(*g));
    for (int s = 0; s < 256; s++) { g->el[s] = 1; g->eb[s][0] = (uint8_t)s; }

    uint16_t *cur = (uint16_t *)malloc((n + 16) * sizeof(uint16_t));
    uint16_t *nxt = (uint16_t *)malloc((n + 16) * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) cur[i] = in[i];
    size_t len = n;

    uint32_t *pc = (uint32_t *)malloc(512 * 512 * sizeof(uint32_t));
    for (int r = 0; r < max_rules; r++) {
        memset(pc, 0, 512 * 512 * sizeof(uint32_t));
        for (size_t i = 0; i + 1 < len; i++) {
            uint16_t a = cur[i], b = cur[i + 1];
            if ((int)g->el[a] + (int)g->el[b] <= 16) pc[((uint32_t)a << 9) | b]++;
        }
        uint32_t bc = 0, bp = 0;
        for (uint32_t p = 0; p < 512 * 512; p++) if (pc[p] > bc) { bc = pc[p]; bp = p; }
        if (bc < 48) break;
        uint16_t a = (uint16_t)(bp >> 9), b = (uint16_t)(bp & 511);
        uint16_t ns = (uint16_t)(256 + g->nr);
        g->ra[g->nr] = a; g->rb[g->nr] = b; g->nr++;
        memcpy(g->eb[ns], g->eb[a], g->el[a]);
        memcpy(g->eb[ns] + g->el[a], g->eb[b], g->el[b]);
        g->el[ns] = (uint8_t)(g->el[a] + g->el[b]);

        size_t w = 0;
        for (size_t i = 0; i < len;) {
            if (i + 1 < len && cur[i] == a && cur[i + 1] == b) { nxt[w++] = ns; i += 2; }
            else nxt[w++] = cur[i++];
        }
        uint16_t *t = cur; cur = nxt; nxt = t; len = w;
    }
    free(pc); free(nxt);
    *out_len = len;
    *dict_bits = 16.0 + 18.0 * g->nr; /* 9 bits ra + 9 bits rb per rule */
    return cur;
}

static size_t gram512_inverse_neon(const uint16_t *in, size_t in_len, uint8_t *out, const Gram512 *g) {
    uint8_t *dst = out;
    const uint8_t (*eb)[16] = g->eb;
    const uint8_t *el = g->el;
    size_t i = 0;
    for (; i + 4 <= in_len; i += 4) {
        uint16_t s0 = in[i], s1 = in[i+1], s2 = in[i+2], s3 = in[i+3];
        vst1q_u8(dst, vld1q_u8(eb[s0])); dst += el[s0];
        vst1q_u8(dst, vld1q_u8(eb[s1])); dst += el[s1];
        vst1q_u8(dst, vld1q_u8(eb[s2])); dst += el[s2];
        vst1q_u8(dst, vld1q_u8(eb[s3])); dst += el[s3];
    }
    for (; i < in_len; i++) { uint16_t s = in[i]; vst1q_u8(dst, vld1q_u8(eb[s])); dst += el[s]; }
    return (size_t)(dst - out);
}

/* LZ + Dual-Stream (hi_bit + raw8 + phrase8) Evaluator on uint16_t [0..511] token stream! */
static inline uint16_t match_len_u16(const uint16_t *a, const uint16_t *b, size_t max_ml) {
    size_t ml = 0;
    while (ml < max_ml && a[ml] == b[ml]) ml++;
    return (uint16_t)ml;
}

static V3DeepPM *precompute_u16(const uint16_t *data, size_t n) {
    V3DeepPM *pm = (V3DeepPM *)calloc(n, sizeof(V3DeepPM));
    int32_t *head2 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev2 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head3 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev3 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(n * sizeof(int32_t));
    memset(head2, -1, PACA_HASH_SIZE * sizeof(int32_t));
    memset(head3, -1, PACA_HASH_SIZE * sizeof(int32_t));
    memset(head4, -1, PACA_HASH_SIZE * sizeof(int32_t));

    for (size_t i = 0; i < n; i++) {
        uint16_t best_len = 1; uint8_t cnt = 0;
        size_t max_ml = n - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
        if (i + 2 <= n) {
            uint32_t h2 = (((uint32_t)data[i] << 9) | data[i + 1]) * 2654435761u >> (32 - PACA_HASH_BITS);
            int32_t cur = head2[h2]; prev2[i] = cur; head2[h2] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 16 && best_len < max_ml) {
                if ((i - (size_t)cur) <= 65536 && data[cur] == data[i] && data[cur + 1] == data[i + 1]) {
                    uint16_t ml = (uint16_t)(2 + match_len_u16(data + cur + 2, data + i + 2, max_ml - 2));
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                        else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                        if (ml >= max_ml) break;
                    }
                }
                cur = prev2[cur]; st++;
            }
        }
        if (best_len < 2) best_len = 2;
        if (i + 3 <= n) {
            uint32_t h3 = ((((uint32_t)data[i] << 18) ^ ((uint32_t)data[i+1] << 9) ^ data[i+2]) * 2654435761u) >> (32 - PACA_HASH_BITS);
            int32_t cur = head3[h3]; prev3[i] = cur; head3[h3] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 96 && best_len < max_ml) {
                if (data[cur] == data[i] && data[cur+1] == data[i+1] && data[cur+2] == data[i+2]) {
                    uint16_t ml = (uint16_t)(3 + match_len_u16(data + cur + 3, data + i + 3, max_ml - 3));
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                        else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                        if (ml >= max_ml) break;
                    }
                }
                cur = prev3[cur]; st++;
            }
        }
        if (i + 4 <= n) {
            uint64_t v; memcpy(&v, data + i, 8);
            uint32_t h4 = (uint32_t)((v * 11400714819323198485ULL) >> (64 - PACA_HASH_BITS));
            int32_t cur = head4[h4]; prev4[i] = cur; head4[h4] = (int32_t)i;
            int st = 0;
            while (cur >= 0 && st < 384 && best_len < max_ml) {
                if (best_len < 4 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 8) == 0) {
                        uint16_t ml = (uint16_t)(4 + match_len_u16(data + cur + 4, data + i + 4, max_ml - 4));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                }
                cur = prev4[cur]; st++;
            }
        }
        pm[i].count = cnt;
    }
    free(head2); free(prev2); free(head3); free(prev3); free(head4); free(prev4);
    return pm;
}

typedef struct {
    float hi_cost[2][2]; /* P(is_phrase | prev_is_phrase) */
    uint8_t raw_lut[256], phr_lut[256];
    float raw_cost[32][256], phr_cost[32][256];
    int raw_cl, phr_cl;
    float ll_cost[48], ml_cost[2][48], off_cost[4][56], align_cost[16], seq_ov[2];
} Dual512CM;

static double eval_u16_dual512(const uint16_t *buf, size_t n, size_t orig_n) {
    V3DeepPM *pm = precompute_u16(buf, n);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    double total_bits = 0.0;

    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        Dual512CM cm; memset(&cm, 0, sizeof(cm));
        cm.raw_cl = 16; cm.phr_cl = 16;
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) cm.hi_cost[a][b] = 1.0f;
        for (int i = 0; i < 256; i++) { cm.raw_lut[i] = (uint8_t)(i >> 4); cm.phr_lut[i] = (uint8_t)(i >> 4); }
        for (int c = 0; c < 32; c++) for (int s = 0; s < 256; s++) { cm.raw_cost[c][s] = 6.0f; cm.phr_cost[c][s] = 7.0f; }
        for (int i = 0; i < 48; i++) { cm.ll_cost[i] = 3.0f+0.25f*i; cm.ml_cost[0][i] = 3.0f+0.25f*i; cm.ml_cost[1][i] = 3.0f+0.25f*i; }
        for (int m = 0; m < 4; m++) for (int i = 0; i < 56; i++) cm.off_cost[m][i] = (i<4)?(2.0f+0.8f*i):4.5f;
        for (int i = 0; i < 16; i++) cm.align_cost[i] = 4.0f;
        cm.seq_ov[0] = 2.0f; cm.seq_ov[1] = 1.5f;

        double best_b = 1e30;
        for (int it = 0; it < 3; it++) {
            V3DPNode4 *dp = (V3DPNode4 *)malloc((len + 1) * sizeof(V3DPNode4));
            for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
            dp[0].cost = 0; dp[0].prev_pos = 0; dp[0].pwm = 0;
            dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8; dp[0].rep[3] = 16;

            for (size_t i = 0; i < len; i++) {
                float base = dp[i].cost; if (base >= 1e29f) continue;
                size_t gpos = off + i; uint8_t pwm = dp[i].pwm;
                uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2], r3 = dp[i].rep[3];

                uint16_t tok = buf[gpos];
                uint16_t pt = gpos ? buf[gpos - 1] : 0;
                int p_hi = (pt >= 256) ? 1 : 0;
                int hi = (tok >= 256) ? 1 : 0;
                /* Context key for lo byte: low 8 bits of prev token XOR (p_hi << 7) */
                uint8_t pkey = (uint8_t)((pt & 255u) ^ (p_hi ? 0x80u : 0u));
                float lc = cm.hi_cost[p_hi][hi] + (hi ? cm.phr_cost[cm.phr_lut[pkey]][tok - 256] : cm.raw_cost[cm.raw_lut[pkey]][tok]);
                float nc = base + lc + (pwm ? 0.35f : 0.0f);
                if (nc < dp[i + 1].cost) {
                    dp[i + 1].cost = nc; dp[i + 1].prev_pos = (uint32_t)i; dp[i + 1].dist = r0;
                    dp[i + 1].rep_idx = -2; dp[i + 1].pwm = 0;
                    dp[i + 1].rep[0]=r0; dp[i + 1].rep[1]=r1; dp[i + 1].rep[2]=r2; dp[i + 1].rep[3]=r3;
                }
                float sov = cm.seq_ov[pwm];
                uint32_t reps[4] = {r0, r1, r2, r3};
                for (int r = 0; r < 4; r++) {
                    uint32_t d = reps[r]; if (d == 0 || d > gpos) continue;
                    size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
                    uint16_t max_l = match_len_u16(buf + gpos, buf + gpos - d, max_ml);
                    if (max_l < 2) continue;
                    for (uint16_t l = 2; l <= max_l; l++) {
                        if (l > 20 && l != max_l && (l & 15) != 0) continue;
                        int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                        float mc = base + sov + cm.off_cost[v3_ml_to_cat(l)][r] + cm.ml_cost[pwm][mb] + (float)ex;
                        if (mc < dp[i + l].cost) {
                            dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i;
                            dp[i + l].dist = d; dp[i + l].rep_idx = (int8_t)r; dp[i + l].pwm = 1;
                            if (r==0){dp[i+l].rep[0]=r0;dp[i+l].rep[1]=r1;dp[i+l].rep[2]=r2;dp[i+l].rep[3]=r3;}
                            else if (r==1){dp[i+l].rep[0]=r1;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r2;dp[i+l].rep[3]=r3;}
                            else if (r==2){dp[i+l].rep[0]=r2;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r1;dp[i+l].rep[3]=r3;}
                            else {dp[i+l].rep[0]=r3;dp[i+l].rep[1]=r0;dp[i+l].rep[2]=r1;dp[i+l].rep[3]=r2;}
                        }
                    }
                }
                const V3DeepPM *p = &pm[gpos];
                uint16_t prev_l = 1;
                for (int c = 0; c < p->count; c++) {
                    uint32_t d = p->cands[c].dist; uint16_t max_l = p->cands[c].len;
                    if (i + max_l > len) max_l = (uint16_t)(len - i);
                    if (max_l < 2) continue;
                    int rb = 0, ua = 0, asym = 0;
                    int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
                    int bin = 4 + slot; if (bin >= 56) bin = 55;
                    float base_oc = (float)rb + (ua ? cm.align_cost[asym] : 0.0f) + sov;
                    uint16_t sl = (prev_l + 1 > 2) ? (prev_l + 1) : 2;
                    for (uint16_t l = sl; l <= max_l; l++) {
                        if (l > 20 && l != max_l && (l & 15) != 0) continue;
                        int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                        float mc = base + base_oc + cm.off_cost[v3_ml_to_cat(l)][bin] + cm.ml_cost[pwm][mb] + (float)ex;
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
            for (size_t a=0, b=rc-1; a<b; a++, b--) { PacaToken t = toks[a]; toks[a]=toks[b]; toks[b]=t; }
            free(dp);

            /* M-step for Dual-512 */
            uint32_t hi_c[2][2] = {{0}};
            uint32_t (*rc_o1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
            uint32_t (*pc_o1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
            uint32_t r_o0[256] = {0}, p_o0[256] = {0};
            uint32_t ll_c[48]={0}, ml_c[2][48]={{0}}, off_c[4][56]={{0}}, al_c[16]={0};
            uint32_t ll_tot = 0, cur_ll = 0, r_tot = 0, p_tot = 0; double extra = 0.0;
            for (size_t t = 0; t < rc; t++) {
                uint32_t pos = toks[t].pos;
                if (toks[t].len == 0) {
                    uint16_t tok = buf[pos], pt = pos ? buf[pos - 1] : 0;
                    int p_hi = (pt >= 256) ? 1 : 0, hi = (tok >= 256) ? 1 : 0;
                    uint8_t pkey = (uint8_t)((pt & 255u) ^ (p_hi ? 0x80u : 0u));
                    hi_c[p_hi][hi]++;
                    if (hi) { p_o0[tok - 256]++; pc_o1[pkey][tok - 256]++; p_tot++; }
                    else { r_o0[tok]++; rc_o1[pkey][tok]++; r_tot++; }
                    cur_ll++;
                } else {
                    int ex = 0;
                    ll_c[paca_len_to_bin(cur_ll, &ex)]++; ll_tot++; extra += ex;
                    ml_c[cur_ll == 0 ? 1 : 0][paca_len_to_bin((uint32_t)(toks[t].len - 2), &ex)]++; extra += ex;
                    int mc = v3_ml_to_cat(toks[t].len);
                    if (toks[t].rep_idx >= 0) off_c[mc][toks[t].rep_idx]++;
                    else {
                        int rb = 0, ua = 0, asym = 0;
                        int slot = paca_dist_to_slot(toks[t].dist, &rb, &ua, &asym);
                        int bin = 4 + slot; if (bin >= 56) bin = 55;
                        off_c[mc][bin]++; extra += rb;
                        if (ua) al_c[asym]++;
                    }
                    cur_ll = 0;
                }
            }
            if (cur_ll > 0) { int ex = 0; ll_c[paca_len_to_bin(cur_ll, &ex)]++; ll_tot++; extra += ex; }

            double b = extra + 144.0;
            b += v3_tans_stream_bits(ll_c, 48, 10, 5.5, cm.ll_cost);
            b += v3_tans_stream_bits(ml_c[0], 48, 10, 5.5, cm.ml_cost[0]);
            b += v3_tans_stream_bits(ml_c[1], 48, 10, 5.5, cm.ml_cost[1]);
            for (int m = 0; m < 4; m++) b += v3_tans_stream_bits(off_c[m], 56, 10, 5.5, cm.off_cost[m]);
            b += v3_tans_stream_bits(al_c, 16, 8, 4.5, cm.align_cost);
            b += v3_tans_stream_bits(hi_c[0], 2, 10, 5.5, cm.hi_cost[0]);
            b += v3_tans_stream_bits(hi_c[1], 2, 10, 5.5, cm.hi_cost[1]);

            cm.seq_ov[1] = cm.ll_cost[0];
            cm.seq_ov[0] = (ll_tot > ll_c[0] && ll_tot > 0) ? (float)(-log2((double)(ll_tot - ll_c[0]) / (double)ll_tot)) + 1.2f : 2.0f;

            /* Cluster RAW_LIT (up to 16 cl) & PHRASE_LIT (up to 16 cl) */
            double br = v3_tans_stream_bits(r_o0, 256, 10, 5.5, NULL);
            int rbest = 0; uint8_t rlut[256] = {0}; uint32_t rcl[V3_MAX_CL][256];
            if (r_tot >= 512) {
                double b16 = v3_cluster_K(rc_o1, 256, 16, 10, rlut, rcl);
                if (b16 < br) { br = b16; rbest = 16; }
            }
            b += br;
            if (rbest == 0) {
                float tmp[256]; v3_tans_stream_bits(r_o0, 256, 10, 5.5, tmp);
                memset(cm.raw_lut, 0, 256);
                for (int k = 0; k < 16; k++) memcpy(cm.raw_cost[k], tmp, sizeof(tmp));
            } else {
                memcpy(cm.raw_lut, rlut, 256);
                for (int k = 0; k < 16; k++) v3_tans_stream_bits(rcl[k], 256, 10, 5.5, cm.raw_cost[k]);
            }

            double bp = v3_tans_stream_bits(p_o0, 256, 10, 5.5, NULL);
            int pbest = 0; uint8_t plut[256] = {0}; uint32_t pcl[V3_MAX_CL][256];
            if (p_tot >= 512) {
                double b16 = v3_cluster_K(pc_o1, 256, 16, 10, plut, pcl);
                if (b16 < bp) { bp = b16; pbest = 16; }
            }
            b += bp;
            if (pbest == 0) {
                float tmp[256]; v3_tans_stream_bits(p_o0, 256, 10, 5.5, tmp);
                memset(cm.phr_lut, 0, 256);
                for (int k = 0; k < 16; k++) memcpy(cm.phr_cost[k], tmp, sizeof(tmp));
            } else {
                memcpy(cm.phr_lut, plut, 256);
                for (int k = 0; k < 16; k++) v3_tans_stream_bits(pcl[k], 256, 10, 5.5, cm.phr_cost[k]);
            }

            free(rc_o1); free(pc_o1);
            if (b < best_b) best_b = b;
        }
        total_bits += best_b;
    }
    free(toks); free(pm);
    return total_bits / (double)orig_n;
}

/* Standard PACA v1-Static evaluator on byte-stream (with optional upgraded hash2 chain!) */
static double eval_static_v1(const uint8_t *buf, size_t n, size_t orig_n, int deep_h2) {
    V3DeepPM *pm;
    if (!deep_h2) {
        pm = v3_precompute_deep(buf, n, 1);
    } else {
        /* Upgraded match finder: hash2 chain depth 16 (dist <= 65536) + hash3(96) + hash4(512) + hash8(256) */
        pm = (V3DeepPM *)calloc(n, sizeof(V3DeepPM));
        int32_t *head2 = (int32_t *)malloc(65536 * sizeof(int32_t));
        int32_t *prev2 = (int32_t *)malloc(n * sizeof(int32_t));
        int32_t *head3 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
        int32_t *prev3 = (int32_t *)malloc(n * sizeof(int32_t));
        int32_t *head4 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
        int32_t *prev4 = (int32_t *)malloc(n * sizeof(int32_t));
        int32_t *head8 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
        int32_t *prev8 = (int32_t *)malloc(n * sizeof(int32_t));
        memset(head2, -1, 65536 * sizeof(int32_t));
        memset(head3, -1, PACA_HASH_SIZE * sizeof(int32_t));
        memset(head4, -1, PACA_HASH_SIZE * sizeof(int32_t));
        memset(head8, -1, PACA_HASH_SIZE * sizeof(int32_t));
        for (size_t i = 0; i < n; i++) {
            uint16_t best_len = 1; uint8_t cnt = 0;
            size_t max_ml = n - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
            if (i + 2 <= n) {
                uint16_t h2 = (uint16_t)buf[i] | ((uint16_t)buf[i + 1] << 8);
                int32_t cur = head2[h2]; prev2[i] = cur; head2[h2] = (int32_t)i;
                int st = 0;
                while (cur >= 0 && st < 16 && best_len < max_ml) {
                    if ((i - (size_t)cur) <= 65536) {
                        uint16_t ml = (uint16_t)(2 + paca_match_len(buf + cur + 2, buf + i + 2, max_ml - 2));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < 12) { pm[i].cands[cnt].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt - 1].dist = (uint32_t)(i - (size_t)cur); pm[i].cands[cnt - 1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                    cur = prev2[cur]; st++;
                }
            }
            if (best_len < 2) best_len = 2;
            if (i + 3 <= n) {
                uint32_t h3 = paca_hash3(buf + i); int32_t cur = head3[h3]; prev3[i] = cur; head3[h3] = (int32_t)i;
                int st = 0;
                while (cur >= 0 && st < 96 && best_len < max_ml) {
                    if (buf[cur]==buf[i] && buf[cur+1]==buf[i+1] && buf[cur+2]==buf[i+2]) {
                        uint16_t ml = (uint16_t)(3 + paca_match_len(buf + cur + 3, buf + i + 3, max_ml - 3));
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
                uint32_t h4 = paca_hash4(buf + i); int32_t cur = head4[h4]; prev4[i] = cur; head4[h4] = (int32_t)i;
                int st = 0;
                while (cur >= 0 && st < 512 && best_len < max_ml) {
                    if (best_len < 4 || buf[cur + best_len] == buf[i + best_len]) {
                        if (memcmp(buf + cur, buf + i, 4) == 0) {
                            uint16_t ml = (uint16_t)(4 + paca_match_len(buf + cur + 4, buf + i + 4, max_ml - 4));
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
                uint32_t h8 = v3_hash8(buf + i); int32_t cur = head8[h8]; prev8[i] = cur; head8[h8] = (int32_t)i;
                int st = 0;
                while (cur >= 0 && st < 256 && best_len < max_ml) {
                    if (best_len < 8 || buf[cur + best_len] == buf[i + best_len]) {
                        if (memcmp(buf + cur, buf + i, 8) == 0) {
                            uint16_t ml = (uint16_t)(8 + paca_match_len(buf + cur + 8, buf + i + 8, max_ml - 8));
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
        free(head2); free(prev2); free(head3); free(prev3); free(head4); free(prev4); free(head8); free(prev8);
    }

    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    double tot = 0.0;
    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        double best_b = 1e30;
        V3JointCM cm; v3_init_cm(&cm, 0);
        for (int it = 0; it < 3; it++) {
            size_t tc = v3_parse_block(buf, off, len, pm, &cm, 1, toks);
            double b = v3_joint_m_step(buf, toks, tc, &cm, 0, 32, NULL);
            if (b < best_b) best_b = b;
        }
        tot += best_b;
    }
    free(toks); free(pm);
    return tot / (double)orig_n;
}

typedef struct {
    int s, d;
    double b_base;
    double b_rd192_16;
    double b_rd205_16;
    double b_rd205_32;
    double b_rd205_dp;
    double b_rd205_dp_h2;
    double b_bound_dp;
    double b_gram512;
    double ratio_rd, ratio_dp, ratio_512;
    int rules_rd, rules_512;
    int verified;
} JobG1;

static void *worker_g1(void *arg) {
    JobG1 *j = (JobG1 *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", sp, PACA_DOMAINS[j->d]);
    size_t n = 0; uint8_t *raw = paca_read_file(path, &n);
    uint8_t *ver = (uint8_t *)malloc(n + 64);
    j->verified = 1;

    /* 1. Baseline BPE168 (rare<=16, max_exp=16) */
    {
        BpeRD bt; size_t bl = 0; double db = 0;
        uint8_t *bb = bpe_rd_forward(raw, n, &bl, &bt, &db, 168, 16, 16, 0);
        size_t vl = bpe_rd_inverse_neon16(bb, bl, ver, &bt);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->b_base = eval_static_v1(bb, bl, n, 0) + db / (double)n;
        free(bb);
    }

    /* 2. BPE-RD 192 rules (rare<=400, max_exp=16) */
    {
        BpeRD bt; size_t bl = 0; double db = 0;
        uint8_t *bb = bpe_rd_forward(raw, n, &bl, &bt, &db, 192, 400, 16, 0);
        size_t vl = bpe_rd_inverse_neon16(bb, bl, ver, &bt);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->b_rd192_16 = eval_static_v1(bb, bl, n, 0) + db / (double)n;
        free(bb);
    }

    /* 3. BPE-RD 205 rules (rare<=800, max_exp=16) + DP Re-Tokenization + Deep Hash2 */
    {
        BpeRD bt; size_t bl = 0; double db = 0;
        uint8_t *bb = bpe_rd_forward(raw, n, &bl, &bt, &db, 205, 800, 16, 0);
        size_t vl = bpe_rd_inverse_neon16(bb, bl, ver, &bt);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->rules_rd = bt.nr; j->ratio_rd = (double)bl / (double)n;
        j->b_rd205_16 = eval_static_v1(bb, bl, n, 0) + db / (double)n;
        free(bb);

        /* DP Re-Tokenize against the exact same table! */
        size_t dpl = 0;
        uint8_t *dpb = bpe_rd_reparse_dp(raw, n, &bt, &dpl);
        vl = bpe_rd_inverse_neon16(dpb, dpl, ver, &bt);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->ratio_dp = (double)dpl / (double)n;
        j->b_rd205_dp = eval_static_v1(dpb, dpl, n, 0) + db / (double)n;
        j->b_rd205_dp_h2 = eval_static_v1(dpb, dpl, n, 1) + db / (double)n;
        free(dpb);
    }

    /* 4. BPE-RD 205 rules (rare<=800, max_exp=32) */
    {
        BpeRD bt; size_t bl = 0; double db = 0;
        uint8_t *bb = bpe_rd_forward(raw, n, &bl, &bt, &db, 205, 800, 32, 0);
        size_t vl = bpe_rd_inverse_neon32(bb, bl, ver, &bt);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->b_rd205_32 = eval_static_v1(bb, bl, n, 0) + db / (double)n;
        free(bb);
    }

    /* 5. Boundary-Aligned Re-Pair (205 rules, max_exp=16) + DP Re-Tokenize */
    {
        BpeRD bt; size_t bl = 0; double db = 0;
        uint8_t *bb = bpe_rd_forward(raw, n, &bl, &bt, &db, 205, 800, 16, 1);
        free(bb);
        size_t dpl = 0;
        uint8_t *dpb = bpe_rd_reparse_dp(raw, n, &bt, &dpl);
        size_t vl = bpe_rd_inverse_neon16(dpb, dpl, ver, &bt);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->b_bound_dp = eval_static_v1(dpb, dpl, n, 1) + db / (double)n;
        free(dpb);
    }

    /* 6. 9-Bit 512-Token Re-Pair (`uint16_t` token stream + Dual-Stream LZ) */
    {
        Gram512 g; size_t gl = 0; double db = 0;
        uint16_t *gb = gram512_forward(raw, n, &gl, &g, &db, 256);
        size_t vl = gram512_inverse_neon(gb, gl, ver, &g);
        if (vl != n || memcmp(ver, raw, n) != 0) j->verified = 0;
        j->rules_512 = g.nr; j->ratio_512 = (double)gl / (double)n;
        j->b_gram512 = eval_u16_dual512(gb, gl, n) + db / (double)n;
        free(gb);
    }

    free(ver); free(raw);
    return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    const int doms[3] = {1, 2, 6}; /* prose.txt, source.code, web.html */
    JobG1 jobs[6]; pthread_t th[6];
    int k = 0;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 3; i++) {
            jobs[k].s = s; jobs[k].d = doms[i];
            pthread_create(&th[k], NULL, worker_g1, &jobs[k]);
            k++;
        }
    }
    for (int i = 0; i < 6; i++) pthread_join(th[i], NULL);

    printf("=== FRONTIER MATH 1: GRAMMAR / RE-PAIR / DP-RETOK / 512-TOKEN (PURE STATIC tANS!) ===\n\n");
    printf("%-20s | %7s %7s | %7s | %7s %7s %7s | %7s %7s | %7s | %7s | Ver\n",
           "Split/Domain", "Brot11", "XZ-6", "BPE168", "RD192", "RD205", "RD205_32", "RD+DP", "RD+DP+H2", "Bnd+DP", "Gram512");
    printf("----------------------------------------------------------------------------------------------------------------------------\n");
    for (int i = 0; i < 6; i++) {
        JobG1 *j = &jobs[i];
        const char *sp = (j->s == 0) ? "train" : "hold";
        char lbl[32]; snprintf(lbl, sizeof(lbl), "%s/%s", sp, PACA_DOMAINS[j->d]);
        printf("%-20s | %7.4f %7.4f | %7.4f | %7.4f %7.4f %7.4f | %7.4f %7.4f | %7.4f | %7.4f | %s\n",
               lbl, ARENA_BROTLI11[j->s][j->d], ARENA_XZ6[j->s][j->d],
               j->b_base, j->b_rd192_16, j->b_rd205_16, j->b_rd205_32,
               j->b_rd205_dp, j->b_rd205_dp_h2, j->b_bound_dp, j->b_gram512,
               j->verified ? "OK" : "FAIL");
        printf("   (ratios: RD205=%dr %.3fx, DP=%.3fx, Gram512=%dr %.3fx)\n",
               j->rules_rd, j->ratio_rd, j->ratio_dp, j->rules_512, j->ratio_512);
    }

    /* Real Apple M4 Single-Core NEON Inverse Expansion Speed Benchmark on holdout/prose.txt */
    printf("\n=== APPLE M4 SINGLE-CORE NEON INVERSE EXPANSION BENCHMARK (holdout/prose.txt) ===\n");
    size_t n = 0; uint8_t *raw = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/prose.txt", &n);
    uint8_t *out = (uint8_t *)malloc(n + 64);

    BpeRD bt16, bt32; size_t bl16 = 0, bl32 = 0; double db = 0;
    uint8_t *bb16 = bpe_rd_forward(raw, n, &bl16, &bt16, &db, 205, 800, 16, 0);
    uint8_t *bb32 = bpe_rd_forward(raw, n, &bl32, &bt32, &db, 205, 800, 32, 0);
    Gram512 g512; size_t gl = 0;
    uint16_t *gb = gram512_forward(raw, n, &gl, &g512, &db, 256);

    const int ITERS = 200;
    volatile uint8_t sink = 0;

    /* 1. BPE-RD 256-slot 16B NEON (with escape) */
    double ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { bpe_rd_inverse_neon16(bb16, bl16, out, &bt16); sink ^= out[it & 1023]; }
    double dt = paca_now_sec() - ts;
    printf("  BPE-RD205 (16B flat NEON, esc=%d, 4KB L1d):  %.1f MB/s output\n", bt16.use_esc, ((double)n * ITERS / 1e6) / dt);

    /* 2. BPE-RD 256-slot 16B NEON (no escape, 4x unrolled) */
    BpeRD bt_noesc; size_t bl_ne = 0;
    uint8_t *bb_ne = bpe_rd_forward(raw, n, &bl_ne, &bt_noesc, &db, 123, 0, 16, 0);
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { bpe_rd_inverse_neon16(bb_ne, bl_ne, out, &bt_noesc); sink ^= out[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  BPE-NoEsc (16B flat NEON, 4x unroll, 4KB):   %.1f MB/s output\n", ((double)n * ITERS / 1e6) / dt);

    /* 3. BPE-RD 256-slot 32B NEON */
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { bpe_rd_inverse_neon32(bb32, bl32, out, &bt32); sink ^= out[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  BPE-RD205 (32B flat NEON, 8KB L1d):          %.1f MB/s output\n", ((double)n * ITERS / 1e6) / dt);

    /* 4. Gram512 512-slot 16B NEON (4x unrolled) */
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { gram512_inverse_neon(gb, gl, out, &g512); sink ^= out[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  Gram512   (16B flat NEON, 4x unroll, 8KB):   %.1f MB/s output\n", ((double)n * ITERS / 1e6) / dt);

    free(bb16); free(bb32); free(bb_ne); free(gb); free(out); free(raw);
    printf("\nElapsed: %.2f s (sink=%u)\n", paca_now_sec() - t0, sink);
    return 0;
}
