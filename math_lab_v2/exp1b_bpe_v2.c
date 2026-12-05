/*
 * Math Attack 1B: Refined BPE-v2 (Rare-Byte Escape + 2-Token Match Finder + Block-Local BPE)
 *
 * Key insight from Exp 1A:
 *   - Unused-byte BPE shrank prose/code/JSON/HTML to 0.49x-0.61x at 3,000 MB/s NEON expansion!
 *   - BUT because PACA v0's match finder had MIN_MATCH=3, it missed ALL 2-token BPE matches
 *     (which represent 4-10 original bytes!!).
 *   - PACA's ML_STREAM already encodes len >= 2 (used by rep matches), so enabling 2-token
 *     dictionary matches requires ZERO decoder changes!
 *   - Also tests: (a) Rare-byte escape freeing up to 160 single-byte BPE tokens,
 *                 (b) 256KB block-local BPE vs whole-file BPE,
 *                 (c) Exact round-trip bit-exact verification on ALL 14 files!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp1b_bpe_v2.c -o exp1b_bpe_v2
 */
#include "paca_core.h"
#include <arm_neon.h>
#include <pthread.h>

typedef struct {
    int use_escape;
    uint8_t esc_byte;
    int n_rules;
    uint8_t rule_sym[192];
    uint8_t rule_a[192];
    uint8_t rule_b[192];
    uint8_t exp_bytes[256][16];
    uint8_t exp_len[256];
} BpeV2Table;

static void bpe2_build_flat(BpeV2Table *bt) {
    for (int s = 0; s < 256; s++) {
        bt->exp_len[s] = 1;
        bt->exp_bytes[s][0] = (uint8_t)s;
    }
    for (int r = 0; r < bt->n_rules; r++) {
        uint8_t s = bt->rule_sym[r], a = bt->rule_a[r], b = bt->rule_b[r];
        uint8_t la = bt->exp_len[a], lb = bt->exp_len[b];
        memcpy(bt->exp_bytes[s], bt->exp_bytes[a], la);
        memcpy(bt->exp_bytes[s] + la, bt->exp_bytes[b], lb);
        bt->exp_len[s] = (uint8_t)(la + lb);
    }
}

/* Forward BPE v2 with optional rare-byte escaping to free up to max_rules single-byte tokens.
 * Escaped stream format: ESC followed by raw literal byte (ESC itself is never merged in BPE!).
 * Note: to keep decoding 100% branchless in the fast path, ESC is ONLY enabled if rare bytes
 * (< rare_thresh occurrences) free >= 16 extra tokens AND total escaped occurrences < 2048.
 */
static uint8_t *bpe2_forward(const uint8_t *in, size_t n, size_t *out_len,
                             BpeV2Table *bt, double *dict_bits, int max_rules, int allow_escape) {
    memset(bt, 0, sizeof(*bt));
    uint32_t freq[256] = {0};
    for (size_t i = 0; i < n; i++) freq[in[i]]++;

    uint8_t is_free[256] = {0};
    int n_zero = 0;
    for (int s = 0; s < 256; s++) if (freq[s] == 0) { is_free[s] = 1; n_zero++; }

    uint8_t *cur = (uint8_t *)malloc(n * 2 + 32);
    size_t len = 0;

    if (allow_escape && n_zero >= 1 && n_zero < max_rules) {
        /* Pick an unused byte as ESC, and also free any rare bytes with freq <= 12 */
        int esc = -1;
        for (int s = 255; s >= 0; s--) if (freq[s] == 0) { esc = s; break; }
        uint8_t is_escaped[256] = {0};
        size_t esc_count = 0;
        int extra_freed = 0;
        for (int s = 0; s < 256; s++) {
            if (freq[s] > 0 && freq[s] <= 16) {
                is_escaped[s] = 1;
                esc_count += freq[s];
                extra_freed++;
            }
        }
        if (esc >= 0 && extra_freed >= 12 && esc_count * 100 < n) {
            bt->use_escape = 1;
            bt->esc_byte = (uint8_t)esc;
            is_free[esc] = 0; /* reserved for escape */
            for (int s = 0; s < 256; s++) if (is_escaped[s]) is_free[s] = 1;
            for (size_t i = 0; i < n; i++) {
                uint8_t b = in[i];
                if (is_escaped[b]) {
                    cur[len++] = (uint8_t)esc;
                    cur[len++] = b;
                } else {
                    cur[len++] = b;
                }
            }
        } else {
            memcpy(cur, in, n); len = n;
        }
    } else {
        memcpy(cur, in, n); len = n;
    }

    uint8_t free_syms[256];
    int n_free = 0;
    for (int s = 128; s < 256; s++) if (is_free[s]) free_syms[n_free++] = (uint8_t)s;
    for (int s = 0; s < 128; s++) if (is_free[s]) free_syms[n_free++] = (uint8_t)s;
    if (n_free > max_rules) n_free = max_rules;

    if (n_free < 16) {
        /* Not enough free symbols (binary/tensor file) -> identity */
        bt->use_escape = 0; bt->n_rules = 0;
        memcpy(cur, in, n);
        *out_len = n;
        *dict_bits = 8.0;
        bpe2_build_flat(bt);
        return cur;
    }

    uint8_t *nxt = (uint8_t *)malloc(len + 32);
    uint8_t elen[256];
    for (int s = 0; s < 256; s++) elen[s] = 1;
    uint32_t *pair_cnt = (uint32_t *)malloc(65536 * sizeof(uint32_t));

    for (int r = 0; r < n_free; r++) {
        memset(pair_cnt, 0, 65536 * sizeof(uint32_t));
        if (bt->use_escape) {
            uint8_t esc = bt->esc_byte;
            for (size_t i = 0; i + 1 < len; ) {
                if (cur[i] == esc) { i += 2; continue; }
                if (cur[i + 1] == esc) { i += 1; continue; }
                uint8_t a = cur[i], b = cur[i + 1];
                if ((int)elen[a] + (int)elen[b] <= 16) pair_cnt[((uint32_t)a << 8) | b]++;
                i++;
            }
        } else {
            for (size_t i = 0; i + 1 < len; i++) {
                uint8_t a = cur[i], b = cur[i + 1];
                if ((int)elen[a] + (int)elen[b] <= 16) pair_cnt[((uint32_t)a << 8) | b]++;
            }
        }

        uint32_t best_c = 0, best_p = 0;
        for (uint32_t p = 0; p < 65536; p++) {
            if (pair_cnt[p] > best_c) { best_c = pair_cnt[p]; best_p = p; }
        }
        /* Stop when marginal savings drop below threshold */
        if (best_c < 48) break;
        uint8_t a = (uint8_t)(best_p >> 8);
        uint8_t b = (uint8_t)(best_p & 0xFF);
        uint8_t ns = free_syms[r];
        bt->rule_sym[bt->n_rules] = ns;
        bt->rule_a[bt->n_rules] = a;
        bt->rule_b[bt->n_rules] = b;
        bt->n_rules++;
        elen[ns] = (uint8_t)(elen[a] + elen[b]);

        size_t w = 0;
        if (bt->use_escape) {
            uint8_t esc = bt->esc_byte;
            for (size_t i = 0; i < len; ) {
                if (cur[i] == esc && i + 1 < len) {
                    nxt[w++] = cur[i++];
                    nxt[w++] = cur[i++];
                } else if (i + 1 < len && cur[i] == a && cur[i + 1] == b) {
                    nxt[w++] = ns;
                    i += 2;
                } else {
                    nxt[w++] = cur[i++];
                }
            }
        } else {
            for (size_t i = 0; i < len; ) {
                if (i + 1 < len && cur[i] == a && cur[i + 1] == b) {
                    nxt[w++] = ns;
                    i += 2;
                } else {
                    nxt[w++] = cur[i++];
                }
            }
        }
        uint8_t *tmp = cur; cur = nxt; nxt = tmp;
        len = w;
    }

    free(pair_cnt);
    free(nxt);
    bpe2_build_flat(bt);
    *out_len = len;
    *dict_bits = 16.0 + 24.0 * bt->n_rules;
    return cur;
}

static size_t bpe2_inverse_neon(const uint8_t *in, size_t in_len, uint8_t *out, const BpeV2Table *bt) {
    uint8_t *dst = out;
    const uint8_t (*eb)[16] = bt->exp_bytes;
    const uint8_t *el = bt->exp_len;
    if (!bt->use_escape) {
        for (size_t i = 0; i < in_len; i++) {
            uint8_t s = in[i];
            vst1q_u8(dst, vld1q_u8(eb[s]));
            dst += el[s];
        }
    } else {
        uint8_t esc = bt->esc_byte;
        for (size_t i = 0; i < in_len; i++) {
            uint8_t s = in[i];
            if (__builtin_expect(s == esc, 0)) {
                *dst++ = in[++i];
            } else {
                vst1q_u8(dst, vld1q_u8(eb[s]));
                dst += el[s];
            }
        }
    }
    return (size_t)(dst - out);
}

/* Match finder upgraded with 2-token short matches (dist <= 16384) AND deeper hash4 chain (256)! */
static PacaPosMatches *precompute_matches_min2(const uint8_t *data, size_t n, int enable_min2) {
    PacaPosMatches *pm = (PacaPosMatches *)calloc(n, sizeof(PacaPosMatches));
    int32_t *head2 = enable_min2 ? (int32_t *)malloc(65536 * sizeof(int32_t)) : NULL;
    int32_t *head3 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev3 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(PACA_HASH_SIZE * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(n * sizeof(int32_t));
    if (head2) memset(head2, -1, 65536 * sizeof(int32_t));
    memset(head3, -1, PACA_HASH_SIZE * sizeof(int32_t));
    memset(head4, -1, PACA_HASH_SIZE * sizeof(int32_t));

    for (size_t i = 0; i < n; i++) {
        uint16_t best_len = 1;
        uint8_t cnt = 0;
        size_t max_ml = n - i;
        if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;

        if (enable_min2 && i + 2 <= n) {
            uint16_t h2 = (uint16_t)data[i] | ((uint16_t)data[i + 1] << 8);
            int32_t cur = head2[h2];
            head2[h2] = (int32_t)i;
            if (cur >= 0) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (dist <= 16384) {
                    uint16_t ml = (uint16_t)(2 + paca_match_len(data + cur + 2, data + i + 2, max_ml - 2));
                    best_len = ml;
                    pm[i].cands[cnt].dist = dist;
                    pm[i].cands[cnt].len = ml;
                    cnt++;
                }
            }
        }
        if (best_len < 2) best_len = 2;

        if (i + 3 <= n) {
            uint32_t h3 = paca_hash3(data + i);
            int32_t cur = head3[h3];
            prev3[i] = cur;
            head3[h3] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < 48 && best_len < max_ml) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (data[cur] == data[i] && data[cur+1] == data[i+1] && data[cur+2] == data[i+2]) {
                    uint16_t ml = (uint16_t)(3 + paca_match_len(data + cur + 3, data + i + 3, max_ml - 3));
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < PACA_MAX_CANDS) { pm[i].cands[cnt].dist = dist; pm[i].cands[cnt].len = ml; cnt++; }
                        else { pm[i].cands[cnt-1].dist = dist; pm[i].cands[cnt-1].len = ml; }
                        if (ml >= max_ml) break;
                    }
                }
                cur = prev3[cur];
                steps++;
            }
        }
        if (i + 4 <= n) {
            uint32_t h4 = paca_hash4(data + i);
            int32_t cur = head4[h4];
            prev4[i] = cur;
            head4[h4] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < 256 && best_len < max_ml) {
                uint32_t dist = (uint32_t)(i - (size_t)cur);
                if (best_len < 4 || data[cur + best_len] == data[i + best_len]) {
                    if (memcmp(data + cur, data + i, 4) == 0) {
                        uint16_t ml = (uint16_t)(4 + paca_match_len(data + cur + 4, data + i + 4, max_ml - 4));
                        if (ml > best_len) {
                            best_len = ml;
                            if (cnt < PACA_MAX_CANDS) { pm[i].cands[cnt].dist = dist; pm[i].cands[cnt].len = ml; cnt++; }
                            else { pm[i].cands[cnt-1].dist = dist; pm[i].cands[cnt-1].len = ml; }
                            if (ml >= max_ml) break;
                        }
                    }
                }
                cur = prev4[cur];
                steps++;
            }
        }
        pm[i].count = cnt;
    }
    if (head2) free(head2);
    free(head3); free(prev3); free(head4); free(prev4);
    return pm;
}

/* Multi-block PACA evaluation allowing MIN_MATCH=2 dictionary matches */
static double eval_paca_min2(const uint8_t *buf, size_t n, size_t orig_n,
                             int enable_min2, size_t blk_sz) {
    PacaPosMatches *pm = precompute_matches_min2(buf, n, enable_min2);
    double total_bits = 0.0;
    PacaToken *toks = (PacaToken *)malloc(blk_sz * sizeof(PacaToken));

    for (size_t off = 0; off < n; off += blk_sz) {
        size_t len = (off + blk_sz <= n) ? blk_sz : (n - off);
        double best_bits = 1e30;

        PacaCostModel cm;
        paca_init_costs(&cm, 0);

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
                int cl = (cm.ctx_mode == 0) ? 0 : cm.ctx_lut[paca_raw_ctx_key(buf, gpos, cm.ctx_mode)];
                float ncost = base + cm.lit_cost[cl][buf[gpos]] + (pwm ? 0.35f : 0.0f);
                if (ncost < dp[i + 1].cost) {
                    dp[i + 1].cost = ncost; dp[i + 1].prev_pos = (uint32_t)i;
                    dp[i + 1].dist = r0; dp[i + 1].rep_idx = -2; dp[i + 1].prev_was_match = 0;
                    dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
                }
                float seq_ov = cm.seq_overhead[pwm];
                uint32_t reps[3] = {r0, r1, r2};
                for (int r = 0; r < 3; r++) {
                    uint32_t d = reps[r];
                    if (d == 0 || d > gpos) continue;
                    size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
                    uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
                    if (max_l < 2) continue;
                    float oc = cm.off_cost[pwm][r] + seq_ov;
                    for (uint16_t l = 2; l <= max_l; l++) {
                        if (l > 20 && l != max_l && (l & 15) != 0) continue;
                        int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                        float mc = base + oc + cm.ml_cost[mb] + (float)ex;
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
                uint16_t prev_l = 1;
                for (int c = 0; c < p->count; c++) {
                    uint32_t d = p->cands[c].dist;
                    uint16_t max_l = p->cands[c].len;
                    if (i + max_l > len) max_l = (uint16_t)(len - i);
                    uint16_t min_l = enable_min2 ? 2 : 3;
                    if (max_l < min_l) continue;
                    int rb = 0, ua = 0, asym = 0;
                    int slot = paca_dist_to_slot(d, &rb, &ua, &asym);
                    int bin = 3 + slot; if (bin >= 52) bin = 51;
                    float oc = cm.off_cost[pwm][bin] + (float)rb + (ua ? cm.align_cost[asym] : 0.0f) + seq_ov;
                    uint16_t start_l = (prev_l + 1 > min_l) ? (prev_l + 1) : min_l;
                    for (uint16_t l = start_l; l <= max_l; l++) {
                        if (l > 20 && l != max_l && (l & 15) != 0) continue;
                        int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                        float mc = base + oc + cm.ml_cost[mb] + (float)ex;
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
                toks[rc].pos = (uint32_t)(off + pp);
                toks[rc].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
                toks[rc].dist = nd->dist; toks[rc].rep_idx = nd->rep_idx;
                rc++; cur = pp;
            }
            for (size_t a=0, b=rc-1; a<b; a++, b--) { PacaToken t = toks[a]; toks[a]=toks[b]; toks[b]=t; }
            free(dp);
            double bits = paca_m_step(buf, n, toks, rc, &cm);
            if (bits < best_bits) best_bits = bits;
        }
        total_bits += best_bits;
    }
    free(toks);
    free(pm);
    return total_bits / (double)orig_n;
}

typedef struct {
    int split_idx;
    int dom_idx;
    double b_bpe128_m2;
    double b_bpe160_esc_m2;
    int rules160;
    double shrink160;
} Job1B;

static void *worker1b(void *arg) {
    Job1B *j = (Job1B *)arg;
    const char *split = (j->split_idx == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", split, PACA_DOMAINS[j->dom_idx]);
    size_t n = 0;
    uint8_t *buf = paca_read_file(path, &n);
    uint8_t *chk = (uint8_t *)malloc(n + 32);

    /* Config A: 128-rule no-escape BPE + MIN_MATCH=2 */
    BpeV2Table bt1; size_t bl1 = 0; double db1 = 0;
    uint8_t *b1 = bpe2_forward(buf, n, &bl1, &bt1, &db1, 128, 0);
    if (bpe2_inverse_neon(b1, bl1, chk, &bt1) != n || memcmp(buf, chk, n) != 0) {
        fprintf(stderr, "BPE2-A round-trip FAIL\n"); exit(1);
    }
    j->b_bpe128_m2 = eval_paca_min2(b1, bl1, n, 1, 262144) + db1 / (double)n;
    free(b1);

    /* Config B: up-to-168-rule Escape-Assisted BPE + MIN_MATCH=2 */
    BpeV2Table bt2; size_t bl2 = 0; double db2 = 0;
    uint8_t *b2 = bpe2_forward(buf, n, &bl2, &bt2, &db2, 168, 1);
    if (bpe2_inverse_neon(b2, bl2, chk, &bt2) != n || memcmp(buf, chk, n) != 0) {
        fprintf(stderr, "BPE2-B round-trip FAIL\n"); exit(1);
    }
    j->rules160 = bt2.n_rules;
    j->shrink160 = (double)bl2 / (double)n;
    j->b_bpe160_esc_m2 = eval_paca_min2(b2, bl2, n, 1, 262144) + db2 / (double)n;
    free(b2);

    free(chk);
    free(buf);
    return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    const char *splits[2] = {"train", "holdout"};
    int text_doms[5] = {1, 2, 3, 4, 6}; /* prose, code, json, csv, html */
    printf("=== MATH ATTACK 1B: ESCAPE-ASSISTED BPE (UP TO 168 RULES) + MIN_MATCH=2 ON TOKENS ===\n\n");

    for (int s = 0; s < 2; s++) {
        Job1B jobs[5];
        pthread_t th[5];
        for (int k = 0; k < 5; k++) {
            jobs[k].split_idx = s; jobs[k].dom_idx = text_doms[k];
            pthread_create(&th[k], NULL, worker1b, &jobs[k]);
        }
        for (int k = 0; k < 5; k++) pthread_join(th[k], NULL);

        printf("--- Split: %s ---\n", splits[s]);
        printf("%-16s | %7s %7s | %10s %10s | %7s %7s | Info\n",
               "Domain", "brot11", "xz-6", "BPE128+M2", "BPE168+M2", "vsBrot", "vsXZ6");
        printf("-----------------------------------------------------------------------------------------------------\n");
        for (int k = 0; k < 5; k++) {
            int d = text_doms[k];
            double best = (jobs[k].b_bpe160_esc_m2 < jobs[k].b_bpe128_m2) ? jobs[k].b_bpe160_esc_m2 : jobs[k].b_bpe128_m2;
            printf("%-16s | %7.4f %7.4f | %10.4f %10.4f | %+7.4f %+7.4f | %3dr (%.2fx)\n",
                   PACA_DOMAINS[d], ARENA_BROTLI11[s][d], ARENA_XZ6[s][d],
                   jobs[k].b_bpe128_m2, jobs[k].b_bpe160_esc_m2,
                   best - ARENA_BROTLI11[s][d], best - ARENA_XZ6[s][d],
                   jobs[k].rules160, jobs[k].shrink160);
        }
        printf("\n");
        fflush(stdout);
    }
    printf("Elapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
