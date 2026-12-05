/*
 * Exp 0: Exact Bit-Budget Autopsy on the 4 Target Domains (train + holdout)
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp0_audit.c -o exp0_audit
 */
#include "paca_v3_core.h"

typedef struct { int use_esc; uint8_t esc; int nr; uint8_t rs[224], ra[224], rb[224]; } BpeTmp;
static uint8_t *bpe168_fwd(const uint8_t *in, size_t n, size_t *ol, BpeTmp *bt, double *db) {
    memset(bt, 0, sizeof(*bt));
    uint32_t f[256] = {0}; for (size_t i = 0; i < n; i++) f[in[i]]++;
    uint8_t isf[256] = {0}; int nz = 0; for (int s = 0; s < 256; s++) if (!f[s]) { isf[s] = 1; nz++; }
    if (nz < 16) { uint8_t *c = (uint8_t *)malloc(n + 16); memcpy(c, in, n); *ol = n; *db = 0; return c; }
    uint8_t *cur = (uint8_t *)malloc(n * 2 + 32); size_t len = 0;
    int esc = -1; for (int s = 255; s >= 0; s--) if (!f[s]) { esc = s; break; }
    uint8_t ise[256] = {0}; size_t ec = 0; int ef = 0;
    for (int s = 0; s < 256; s++) if (f[s] > 0 && f[s] <= 16) { ise[s] = 1; ec += f[s]; ef++; }
    if (esc >= 0 && ef >= 12 && ec * 100 < n) {
        bt->use_esc = 1; bt->esc = (uint8_t)esc; isf[esc] = 0;
        for (int s = 0; s < 256; s++) if (ise[s]) isf[s] = 1;
        for (size_t i = 0; i < n; i++) { if (ise[in[i]]) { cur[len++] = (uint8_t)esc; cur[len++] = in[i]; } else cur[len++] = in[i]; }
    } else { memcpy(cur, in, n); len = n; }
    uint8_t fs[256]; int nf = 0;
    for (int s = 128; s < 256; s++) if (isf[s]) fs[nf++] = (uint8_t)s;
    for (int s = 0; s < 128; s++) if (isf[s]) fs[nf++] = (uint8_t)s;
    if (nf > 168) nf = 168;
    uint8_t *nxt = (uint8_t *)malloc(len + 32), el[256]; for (int s = 0; s < 256; s++) el[s] = 1;
    uint32_t *pc = (uint32_t *)malloc(65536 * sizeof(uint32_t));
    for (int r = 0; r < nf; r++) {
        memset(pc, 0, 65536 * sizeof(uint32_t));
        if (bt->use_esc) {
            uint8_t e = bt->esc;
            for (size_t i = 0; i + 1 < len;) {
                if (cur[i] == e) { i += 2; continue; }
                if (cur[i + 1] == e) { i++; continue; }
                if ((int)el[cur[i]] + el[cur[i + 1]] <= 16) pc[((uint32_t)cur[i] << 8) | cur[i + 1]]++;
                i++;
            }
        } else {
            for (size_t i = 0; i + 1 < len; i++)
                if ((int)el[cur[i]] + el[cur[i + 1]] <= 16) pc[((uint32_t)cur[i] << 8) | cur[i + 1]]++;
        }
        uint32_t bc = 0, bp = 0;
        for (uint32_t p = 0; p < 65536; p++) if (pc[p] > bc) { bc = pc[p]; bp = p; }
        if (bc < 32) break;
        uint8_t a = (uint8_t)(bp >> 8), b = (uint8_t)(bp & 0xFF), ns = fs[r];
        bt->rs[bt->nr] = ns; bt->ra[bt->nr] = a; bt->rb[bt->nr] = b; bt->nr++;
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
    *ol = len; *db = 16.0 + 24.0 * bt->nr;
    return cur;
}

typedef struct {
    int s, d;
    char report[4096];
} AuditJob;

static void *audit_worker(void *arg) {
    AuditJob *j = (AuditJob *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", sp, PACA_DOMAINS[j->d]);
    size_t n = 0;
    uint8_t *raw = paca_read_file(path, &n);

    uint32_t freq[256] = {0};
    for (size_t i = 0; i < n; i++) freq[raw[i]]++;
    int n_used = 0, n_le16 = 0, n_le100 = 0, n_le1000 = 0;
    size_t c_le100 = 0, c_le1000 = 0;
    for (int s = 0; s < 256; s++) {
        if (freq[s]) n_used++;
        if (freq[s] > 0 && freq[s] <= 16) n_le16++;
        if (freq[s] > 0 && freq[s] <= 100) { n_le100++; c_le100 += freq[s]; }
        if (freq[s] > 0 && freq[s] <= 1000) { n_le1000++; c_le1000 += freq[s]; }
    }

    int is_bin = (j->d == 0);
    uint8_t *buf = NULL; size_t blen = n; double dbits = 8.0;
    if (is_bin) {
        buf = (uint8_t *)malloc(n + 16);
        v3_arm64_bcj_fwd_off(raw, buf, n, 0);
    } else {
        BpeTmp bt;
        buf = bpe168_fwd(raw, n, &blen, &bt, &dbits);
    }

    V3DeepPM *pm = v3_precompute_deep(buf, blen, !is_bin);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    V3BitBreakdown sum; memset(&sum, 0, sizeof(sum));
    char blk_info[2048] = "";
    int bpos = 0;

    for (size_t off = 0, bi = 0; off < blen; off += BLK, bi++) {
        size_t len = (off + BLK <= blen) ? BLK : (blen - off);
        double best_b = 1e30; V3BitBreakdown best_bd; memset(&best_bd, 0, sizeof(best_bd));
        int best_mode = 0, best_cl = 0;
        for (int dlt = 0; dlt <= (is_bin ? 1 : 0); dlt++) {
            V3JointCM cm; v3_init_cm(&cm, dlt);
            for (int it = 0; it < 3; it++) {
                size_t tc = v3_parse_block(buf, off, len, pm, &cm, !is_bin, toks);
                V3BitBreakdown bd;
                double b = v3_joint_m_step(buf, toks, tc, &cm, is_bin, 32, &bd);
                if (b < best_b) { best_b = b; best_bd = bd; best_mode = cm.ctx_mode; best_cl = cm.num_cl; }
            }
        }
        sum.bits_total += best_bd.bits_total;
        sum.bits_lit += best_bd.bits_lit;
        sum.bits_ll += best_bd.bits_ll;
        sum.bits_ml += best_bd.bits_ml;
        sum.bits_off += best_bd.bits_off;
        sum.bits_align += best_bd.bits_align;
        sum.bits_extra += best_bd.bits_extra;
        sum.bits_dlt += best_bd.bits_dlt;
        sum.n_lits += best_bd.n_lits;
        sum.n_matches += best_bd.n_matches;
        sum.n_dlt += best_bd.n_dlt;
        if (is_bin) {
            bpos += snprintf(blk_info + bpos, sizeof(blk_info) - (size_t)bpos,
                             "  blk%zu [0x%06zx..0x%06zx]: %.4f bpb (lit=%.3f off+ex=%.3f ml=%.3f ll=%.3f dlt=%.3f m=%d cl=%d)\n",
                             bi, off, off + len, best_bd.bits_total / (double)len,
                             best_bd.bits_lit / (double)len,
                             (best_bd.bits_off + best_bd.bits_extra + best_bd.bits_align) / (double)len,
                             best_bd.bits_ml / (double)len, best_bd.bits_ll / (double)len,
                             best_bd.bits_dlt / (double)len, best_mode, best_cl);
        }
    }
    double inv = 1.0 / (double)n;
    double tot_bpb = (sum.bits_total + dbits) * inv;
    snprintf(j->report, sizeof(j->report),
             "[%s/%s] raw=%zu -> pre=%zu (%.3fx) used=%d free=%d (<=16:%d, <=100:%d[%zu], <=1000:%d[%zu])\n"
             "  TOTAL=%.4f (v1St=%.4f Brot=%.4f XZ6=%.4f) | LIT=%.4f (%zu lits, %.2f b/lit) LL=%.4f ML=%.4f OFF=%.4f AL=%.4f EX=%.4f DLT=%.4f | matches=%zu\n%s",
             sp, PACA_DOMAINS[j->d], n, blen, (double)blen / (double)n,
             n_used, 256 - n_used, n_le16, n_le100, c_le100, n_le1000, c_le1000,
             tot_bpb, V1_STATIC[j->s][j->d], ARENA_BROTLI11[j->s][j->d], ARENA_XZ6[j->s][j->d],
             sum.bits_lit * inv, sum.n_lits, sum.n_lits ? sum.bits_lit / (double)sum.n_lits : 0.0,
             sum.bits_ll * inv, sum.bits_ml * inv, sum.bits_off * inv, sum.bits_align * inv,
             sum.bits_extra * inv, sum.bits_dlt * inv, sum.n_matches, blk_info);

    free(toks); free(pm); free(buf); free(raw);
    return NULL;
}

int main(void) {
    AuditJob jobs[8]; pthread_t th[8];
    int k = 0;
    for (int s = 0; s < 2; s++) {
        for (int ti = 0; ti < 4; ti++) {
            jobs[k].s = s; jobs[k].d = TARGET_DOMAINS[ti];
            pthread_create(&th[k], NULL, audit_worker, &jobs[k]);
            k++;
        }
    }
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); printf("%s\n", jobs[i].report); }
    return 0;
}
