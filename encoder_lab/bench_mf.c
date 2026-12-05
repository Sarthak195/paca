#include "paca_mf.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Standalone slot/length helpers (matching codec/paca_internal.h) */
static inline uint32_t b_read_le32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int b_ilog2_u32(uint32_t x) { return x ? (31 - __builtin_clz(x)) : 0; }

static inline uint8_t b_len_to_bin(uint32_t v, uint32_t *out_ev, int *out_ex) {
    if (v < 16u) { *out_ev = 0; *out_ex = 0; return (uint8_t)v; }
    uint32_t x = v - 16u;
    int b = b_ilog2_u32(x + 2u);
    uint32_t m = ((x + 2u) >> (b - 1)) & 1u;
    int ex = b - 1;
    uint32_t base = 16u + (((2u + m) << ex) - 2u);
    *out_ev = v - base; *out_ex = ex;
    int bin = 14 + 2 * b + (int)m;
    return (uint8_t)(bin < (int)PACA_MF_LEN_BINS ? bin : (int)PACA_MF_LEN_BINS - 1);
}

static inline uint8_t b_dist_to_slot(uint32_t dist, uint32_t *out_rv, int *out_rb,
                                     int *out_ua, uint8_t *out_asym) {
    uint32_t d = dist - 1u;
    if (d < 4u) { *out_rv = 0; *out_rb = 0; *out_ua = 0; *out_asym = 0; return (uint8_t)d; }
    int b = b_ilog2_u32(d);
    uint32_t m = (d >> (b - 1)) & 1u;
    int ex = b - 1;
    uint32_t base_d = (2u + m) << ex;
    uint32_t rem = d - base_d;
    if (ex >= 4) { *out_rv = rem >> 4; *out_rb = ex - 4; *out_ua = 1; *out_asym = (uint8_t)(rem & 15u); }
    else         { *out_rv = rem;      *out_rb = ex;     *out_ua = 0; *out_asym = 0; }
    return (uint8_t)(2 * b + (int)m);
}

/* ============================================================================
 * High-Resolution Timer (CLOCK_MONOTONIC)
 * ============================================================================ */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * File Loader
 * ============================================================================ */

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 16u);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nr != (size_t)sz) { free(buf); return NULL; }
    *out_len = (size_t)sz;
    return buf;
}

/* ============================================================================
 * 100% Exact Sequence & Match Validator
 * ============================================================================ */

static bool verify_block_matches(const uint8_t *win_base, size_t hist_len, size_t len,
                                 const paca_mf_block_matches_t *m, uint64_t *out_checked) {
    const uint8_t *data = win_base + hist_len;
    uint64_t cnt = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t beg = m->pos_off[i];
        uint32_t end = m->pos_off[i + 1];
        if (end < beg || end > m->total_matches) {
            fprintf(stderr, "FAIL: pos_off corrupted at i=%zu (%u..%u)\n", i, beg, end);
            return false;
        }
        uint16_t prev_l = 0;
        for (uint32_t p = beg; p < end; p++) {
            uint32_t d = m->pool[p].dist;
            uint16_t l = m->pool[p].len;
            if (d == 0 || d > hist_len + i || d > PACA_MF_MAX_WINDOW) {
                fprintf(stderr, "FAIL: invalid dist=%u at i=%zu (hist=%zu)\n", d, i, hist_len);
                return false;
            }
            if (l < 3 || l <= prev_l || i + l > len || l > PACA_MF_MAX_MATCH) {
                fprintf(stderr, "FAIL: invalid len=%u (prev=%u) at i=%zu (rem=%zu)\n", l, prev_l, i, len - i);
                return false;
            }
            for (uint16_t k = 0; k < l; k++) {
                if (data[i + k] != data[(ptrdiff_t)i - (ptrdiff_t)d + k]) {
                    fprintf(stderr, "FAIL: byte mismatch in match at i=%zu dist=%u len=%u k=%u\n", i, d, l, k);
                    return false;
                }
            }
            prev_l = l;
            cnt++;
        }
    }
    if (out_checked) *out_checked += cnt;
    return true;
}

static bool verify_sequences(const uint8_t *win_base, size_t hist_len, size_t len,
                             const paca_mf_seq_t *seqs, size_t nseq, uint32_t tail_ll) {
    const uint8_t *data = win_base + hist_len;
    uint8_t *recon = (uint8_t *)malloc(len + 1u);
    if (!recon) return false;

    uint32_t rep[3] = {1u, 4u, 8u};
    size_t pos = 0;
    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll;
        uint32_t ml = seqs[s].ml;
        uint32_t d  = seqs[s].dist;
        int8_t   r  = seqs[s].rep_idx;

        if (pos + ll + ml > len || ml < 2u) {
            fprintf(stderr, "FAIL: seq %zu bounds ll=%u ml=%u pos=%zu len=%zu\n", s, ll, ml, pos, len);
            free(recon);
            return false;
        }
        if (ll > 0) {
            memcpy(recon + pos, data + pos, ll);
            pos += ll;
        }

        uint32_t eff_d = 0;
        if (r == 0)      { eff_d = rep[0]; }
        else if (r == 1) { eff_d = rep[1]; rep[1] = rep[0]; rep[0] = eff_d; }
        else if (r == 2) { eff_d = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = eff_d; }
        else if (r == -1){ eff_d = d; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = eff_d; }
        else {
            fprintf(stderr, "FAIL: bad rep_idx=%d\n", (int)r);
            free(recon);
            return false;
        }
        if (eff_d != d || d == 0 || d > hist_len + pos || d > PACA_MF_MAX_WINDOW) {
            fprintf(stderr, "FAIL: dist mismatch eff_d=%u d=%u r=%d pos=%zu hist=%zu\n",
                    eff_d, d, (int)r, pos, hist_len);
            free(recon);
            return false;
        }
        for (uint32_t k = 0; k < ml; k++) {
            uint8_t b;
            if (pos + k >= d) {
                b = recon[pos + k - d];
            } else {
                b = win_base[hist_len + pos + k - d];
            }
            recon[pos + k] = b;
        }
        pos += ml;
    }
    if (pos + tail_ll != len) {
        fprintf(stderr, "FAIL: tail_ll mismatch pos=%zu tail_ll=%u len=%zu\n", pos, tail_ll, len);
        free(recon);
        return false;
    }
    if (tail_ll > 0) memcpy(recon + pos, data + pos, tail_ll);

    bool ok = (memcmp(recon, data, len) == 0);
    if (!ok) {
        for (size_t i = 0; i < len; i++) {
            if (recon[i] != data[i]) {
                fprintf(stderr, "FAIL: reconstruction mismatch at offset %zu (got %02x exp %02x)\n",
                        i, recon[i], data[i]);
                break;
            }
        }
    }
    free(recon);
    return ok;
}

/* ============================================================================
 * Standalone Exact PACA 6-Stream Entropy + Raw-Bits Size Evaluator
 * ============================================================================ */

static double stream_o0_bits(const uint32_t *cnt, uint32_t max_sym, uint32_t tot) {
    if (tot == 0) return 16.0;
    double bits = 48.0;
    double inv = 1.0 / (double)tot;
    uint32_t nz = 0;
    for (uint32_t s = 0; s < max_sym; s++) {
        if (cnt[s]) {
            nz++;
            bits -= (double)cnt[s] * log2((double)cnt[s] * inv);
        }
    }
    if (nz <= 1u) return 24.0;
    bits += (double)nz * 6.5 + 32.0;
    return bits;
}

static size_t eval_rans_block_bytes(const uint8_t *win_base, size_t hist_len, size_t len,
                                    int level, const paca_mf_seq_t *seqs, size_t nseq,
                                    uint32_t tail_ll, int use_post_dlt) {
    const uint8_t *data = win_base + hist_len;
    if (level >= 3 && level <= 5 && nseq >= 64u && !use_post_dlt) {
        uint32_t dcnt[256] = {0}, rcnt[256] = {0}, dtot = 0;
        size_t pos = 0; uint32_t rep0 = 1u;
        for (size_t s = 0; s < nseq; s++) {
            uint32_t ll = seqs[s].ll;
            if (s > 0 && ll > 0 && rep0 <= hist_len + pos) {
                dcnt[(uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0])]++;
                rcnt[data[pos]]++;
                dtot++;
            }
            pos += ll + seqs[s].ml;
            rep0 = seqs[s].dist;
        }
        if (tail_ll > 0 && rep0 <= hist_len + pos) {
            dcnt[(uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0])]++;
            rcnt[data[pos]]++;
            dtot++;
        }
        if (dtot >= 64u) {
            double hd = 0.0, hr = 0.0; uint32_t nzd = 0; double inv = 1.0 / (double)dtot;
            for (int c = 0; c < 256; c++) {
                if (dcnt[c]) { nzd++; hd -= (double)dcnt[c] * log2((double)dcnt[c] * inv); }
                if (rcnt[c]) { hr -= (double)rcnt[c] * log2((double)rcnt[c] * inv); }
            }
            if (hd + 640.0 + (double)nzd * 6.5 < hr) use_post_dlt = 1;
        }
    }

    uint32_t lit_o0[256] = {0}, post_cnt[256] = {0};
    uint32_t a4_cnt[4][256]; memset(a4_cnt, 0, sizeof(a4_cnt));
    uint32_t a4_tot[4] = {0};
    uint32_t (*o1_cnt)[256] = NULL;
    if (level >= 3) o1_cnt = (uint32_t (*)[256])calloc(256, sizeof(*o1_cnt));

    uint32_t ll_cnt[PACA_MF_LEN_BINS] = {0}, ml_cnt[PACA_MF_LEN_BINS] = {0};
    uint32_t off0_cnt[PACA_MF_OFF_BINS] = {0}, off1_cnt[PACA_MF_OFF_BINS] = {0};
    uint32_t align_cnt[PACA_MF_ALIGN_BINS] = {0};

    uint32_t n_lits = 0, n_post = 0, n_off0 = 0, n_off1 = 0, n_align = 0;
    uint64_t raw_bits = 0;
    size_t pos = 0; uint32_t rep0 = 1u; uint8_t prev_lit = 0;

    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll, ev = 0; int ex = 0;
        ll_cnt[b_len_to_bin(ll, &ev, &ex)]++;
        raw_bits += (uint64_t)ex;

        uint32_t ll_rem = ll;
        if (use_post_dlt && s > 0 && ll_rem > 0) {
            post_cnt[(uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0])]++;
            n_post++; pos++; ll_rem--;
        }
        for (uint32_t k = 0; k < ll_rem; k++) {
            uint8_t ch = data[pos];
            lit_o0[ch]++;
            if (o1_cnt) o1_cnt[prev_lit][ch]++;
            a4_cnt[pos & 3u][ch]++; a4_tot[pos & 3u]++;
            prev_lit = ch; n_lits++; pos++;
        }

        uint32_t ml = seqs[s].ml;
        ml_cnt[b_len_to_bin(ml - 2u, &ev, &ex)]++;
        raw_bits += (uint64_t)ex;

        uint8_t osym;
        if (seqs[s].rep_idx >= 0) {
            osym = (uint8_t)seqs[s].rep_idx;
        } else {
            uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
            uint8_t slot = b_dist_to_slot(seqs[s].dist, &rv, &rb, &ua, &asym);
            osym = (uint8_t)(3u + slot);
            raw_bits += (uint64_t)rb;
            if (ua) { align_cnt[asym]++; n_align++; }
        }
        if (ll == 0) { off1_cnt[osym]++; n_off1++; }
        else         { off0_cnt[osym]++; n_off0++; }
        rep0 = seqs[s].dist;
        pos += ml;
    }
    {
        uint32_t ll_rem = tail_ll;
        if (use_post_dlt && nseq > 0 && ll_rem > 0) {
            post_cnt[(uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0])]++;
            n_post++; pos++; ll_rem--;
        }
        for (uint32_t k = 0; k < ll_rem; k++) {
            uint8_t ch = data[pos];
            lit_o0[ch]++;
            if (o1_cnt) o1_cnt[prev_lit][ch]++;
            a4_cnt[pos & 3u][ch]++; a4_tot[pos & 3u]++;
            prev_lit = ch; n_lits++; pos++;
        }
    }

    double lit_bits = stream_o0_bits(lit_o0, 256, n_lits);
    if (level >= 3 && n_lits >= 512u) {
        double a4_b = 128.0;
        for (int a = 0; a < 4; a++) a4_b += stream_o0_bits(a4_cnt[a], 256, a4_tot[a]);
        if (a4_b < lit_bits) lit_bits = a4_b;

        if (o1_cnt) {
            double h1 = 1024.0 + 16.0 * 160.0;
            uint32_t active_pairs = 0;
            for (int p = 0; p < 256; p++) {
                uint32_t pt = 0;
                for (int s = 0; s < 256; s++) pt += o1_cnt[p][s];
                if (!pt) continue;
                double inv = 1.0 / (double)pt;
                for (int s = 0; s < 256; s++) {
                    if (o1_cnt[p][s]) {
                        active_pairs++;
                        h1 -= (double)o1_cnt[p][s] * log2((double)o1_cnt[p][s] * inv);
                    }
                }
            }
            double o1_est = h1 + (double)(active_pairs < 2048u ? active_pairs : 2048u) * 3.5;
            if (o1_est < lit_bits) lit_bits = o1_est;
        }
    }
    free(o1_cnt);

    double tot_bits = (1.0 + 28.0 + 4.0) * 8.0 + lit_bits + (double)raw_bits;
    if (use_post_dlt) tot_bits += stream_o0_bits(post_cnt, 256, n_post);
    if (nseq > 0) {
        tot_bits += stream_o0_bits(ll_cnt,    PACA_MF_LEN_BINS,   (uint32_t)nseq);
        tot_bits += stream_o0_bits(ml_cnt,    PACA_MF_LEN_BINS,   (uint32_t)nseq);
        tot_bits += stream_o0_bits(off0_cnt,  PACA_MF_OFF_BINS,   n_off0);
        tot_bits += stream_o0_bits(off1_cnt,  PACA_MF_OFF_BINS,   n_off1);
        tot_bits += stream_o0_bits(align_cnt, PACA_MF_ALIGN_BINS, n_align);
    }
    size_t tot_bytes = (size_t)((tot_bits + 7.0) / 8.0);
    if (tot_bytes > len + 1u) tot_bytes = len + 1u;
    return tot_bytes;
}

/* ============================================================================
 * Faithful PACA v0 Reference Parsers (verbatim from codec/paca_lz.c)
 * ============================================================================ */

static inline uint32_t v0_hash3(const uint8_t *p, int bits) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> (32 - bits);
}

static inline uint32_t v0_hash4(const uint8_t *p, int bits) {
    uint32_t v; memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32 - bits);
}

static size_t v0_parse_fast(const uint8_t *win_base, size_t hist_len, size_t len,
                            int level, paca_mf_seq_t *seqs, uint32_t *out_tail_ll) {
    enum { HBITS = 16, HSIZE = 1 << HBITS };
    int32_t *ht = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    memset(ht, -1, HSIZE * sizeof(int32_t));
    size_t total = hist_len + len;
    size_t max_seed = (level <= 1) ? 524288u : 1048576u;
    size_t seed_start = (hist_len > max_seed) ? (hist_len - max_seed) : 0;
    size_t step = (level <= 1) ? 2u : 1u;
    for (size_t p = seed_start; p < hist_len && p + 4 <= total; p += step) {
        ht[v0_hash4(win_base + p, HBITS)] = (int32_t)p;
    }
    size_t nseq = 0; uint32_t rep[3] = {1, 4, 8};
    size_t anchor = hist_len, i = hist_len;
    while (i + 4 <= total) {
        uint32_t h = v0_hash4(win_base + i, HBITS);
        int32_t cand = ht[h]; ht[h] = (int32_t)i;
        uint32_t best_ml = 0, best_dist = 0; int8_t best_rep = -1;
        if (rep[0] > 0 && rep[0] <= i &&
            win_base[i] == win_base[i - rep[0]] && win_base[i + 1] == win_base[i - rep[0] + 1]) {
            uint32_t ml = 2 + paca_mf_match_len_fast(win_base + i + 2, win_base + i - rep[0] + 2,
                                                     (uint32_t)(total - i - 2));
            if (ml >= 3 || (ml == 2 && i == anchor)) { best_ml = ml; best_dist = rep[0]; best_rep = 0; }
        }
        if (cand >= 0 && best_ml < 64) {
            uint32_t d = (uint32_t)(i - (size_t)cand);
            if (d > 0 && d <= PACA_MF_MAX_WINDOW &&
                b_read_le32(win_base + cand) == b_read_le32(win_base + i)) {
                uint32_t ml = 4 + paca_mf_match_len_fast(win_base + i + 4, win_base + cand + 4,
                                                         (uint32_t)(total - i - 4));
                if (ml > best_ml + (best_rep == 0 ? 1u : 0u)) { best_ml = ml; best_dist = d; best_rep = -1; }
            }
        }
        if (best_ml >= 2) {
            seqs[nseq].ll = (uint32_t)(i - anchor); seqs[nseq].ml = best_ml;
            seqs[nseq].dist = best_dist; seqs[nseq].rep_idx = best_rep; nseq++;
            if (best_rep < 0) { rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = best_dist; }
            if (i + 5 <= total) ht[v0_hash4(win_base + i + 1, HBITS)] = (int32_t)(i + 1);
            i += best_ml;
            if (i >= 2 && i + 2 <= total) ht[v0_hash4(win_base + i - 2, HBITS)] = (int32_t)(i - 2);
            anchor = i;
        } else { i++; }
    }
    free(ht);
    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

typedef struct { uint32_t ml, dist; int8_t rep_idx; int score; } v0_bm_t;

static inline v0_bm_t v0_find_lazy(const uint8_t *win_base, size_t total, size_t i,
                                   const uint32_t rep[3], const int32_t *head3,
                                   const int32_t *head4, const int32_t *prev4, int max_chain) {
    v0_bm_t best = {0, 0, -1, -1000};
    uint32_t max_ml = (uint32_t)(total - i); if (max_ml > 4096) max_ml = 4096;
    for (int r = 0; r < 3; r++) {
        uint32_t d = rep[r]; if (d == 0 || d > i) continue;
        if (max_ml >= 2 && win_base[i] == win_base[i - d] && win_base[i + 1] == win_base[i - d + 1]) {
            uint32_t ml = 2 + paca_mf_match_len_fast(win_base + i + 2, win_base + i - d + 2, max_ml - 2);
            if (ml >= 3 || (ml == 2 && r == 0)) {
                int sc = (int)ml * 8 + (6 - r * 2);
                if (sc > best.score) { best.ml = ml; best.dist = d; best.rep_idx = (int8_t)r; best.score = sc; }
            }
        }
    }
    if (best.ml >= 256) return best;
    if (i + 3 <= total) {
        int32_t c3 = head3[v0_hash3(win_base + i, 15)];
        if (c3 >= 0) {
            uint32_t d = (uint32_t)(i - (size_t)c3);
            if (d > 0 && d <= 65536 && win_base[c3] == win_base[i] &&
                win_base[c3 + 1] == win_base[i + 1] && win_base[c3 + 2] == win_base[i + 2]) {
                uint32_t ml = 3 + paca_mf_match_len_fast(win_base + i + 3, win_base + c3 + 3, max_ml - 3);
                int sc = (int)ml * 8 - (b_ilog2_u32(d) >> 1);
                if (sc > best.score) { best.ml = ml; best.dist = d; best.rep_idx = -1; best.score = sc; }
            }
        }
    }
    if (i + 4 <= total) {
        uint32_t v4 = b_read_le32(win_base + i);
        int32_t cur = head4[v0_hash4(win_base + i, 16)];
        int steps = 0;
        while (cur >= 0 && steps < max_chain) {
            uint32_t d = (uint32_t)(i - (size_t)cur); if (d > PACA_MF_MAX_WINDOW) break;
            if (d > 0 && (best.ml < 4 || win_base[cur + best.ml] == win_base[i + best.ml])) {
                if (b_read_le32(win_base + cur) == v4) {
                    uint32_t ml = 4 + paca_mf_match_len_fast(win_base + i + 4, win_base + cur + 4, max_ml - 4);
                    int sc = (int)ml * 8 - (b_ilog2_u32(d) >> 1);
                    if (sc > best.score) {
                        best.ml = ml; best.dist = d; best.rep_idx = -1; best.score = sc;
                        if (ml >= 256) break;
                    }
                }
            }
            cur = prev4[cur]; steps++;
        }
    }
    return best;
}

static size_t v0_parse_lazy(const uint8_t *win_base, size_t hist_len, size_t len, int level,
                            paca_mf_seq_t *seqs, uint32_t *out_tail_ll) {
    enum { H3BITS = 15, H4BITS = 16 };
    int max_chain = (level <= 3) ? 16 : ((level == 4) ? 28 : 48);
    size_t max_hist = (level <= 3) ? 1048576u : 2097152u;
    if (hist_len > max_hist) { win_base += (hist_len - max_hist); hist_len = max_hist; }
    size_t total = hist_len + len;
    int32_t *head3 = (int32_t *)malloc((1u << H3BITS) * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc((1u << H4BITS) * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(total * sizeof(int32_t));
    memset(head3, -1, (1u << H3BITS) * sizeof(int32_t));
    memset(head4, -1, (1u << H4BITS) * sizeof(int32_t));
    for (size_t p = 0; p < hist_len && p + 4 <= total; p++) {
        uint32_t h4 = v0_hash4(win_base + p, H4BITS); prev4[p] = head4[h4]; head4[h4] = (int32_t)p;
    }
    size_t h3_start = (hist_len > 65536u) ? (hist_len - 65536u) : 0;
    for (size_t p = h3_start; p < hist_len && p + 3 <= total; p++) {
        head3[v0_hash3(win_base + p, H3BITS)] = (int32_t)p;
    }
    size_t nseq = 0; uint32_t rep[3] = {1, 4, 8}; size_t anchor = hist_len, i = hist_len;
    while (i + 3 <= total) {
        v0_bm_t m0 = v0_find_lazy(win_base, total, i, rep, head3, head4, prev4, max_chain);
        head3[v0_hash3(win_base + i, H3BITS)] = (int32_t)i;
        if (i + 4 <= total) { uint32_t h4 = v0_hash4(win_base + i, H4BITS); prev4[i] = head4[h4]; head4[h4] = (int32_t)i; }
        if (m0.ml >= 2) {
            if (m0.ml < 128 && i + 4 <= total) {
                v0_bm_t m1 = v0_find_lazy(win_base, total, i + 1, rep, head3, head4, prev4, max_chain >> 1);
                if (m1.ml >= 2 && m1.score > m0.score + 8) { i++; continue; }
            }
            seqs[nseq].ll = (uint32_t)(i - anchor); seqs[nseq].ml = m0.ml;
            seqs[nseq].dist = m0.dist; seqs[nseq].rep_idx = m0.rep_idx; nseq++;
            if (m0.rep_idx == 1) { uint32_t t = rep[1]; rep[1] = rep[0]; rep[0] = t; }
            else if (m0.rep_idx == 2) { uint32_t t = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = t; }
            else if (m0.rep_idx < 0) { rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = m0.dist; }
            size_t end_m = i + m0.ml, ins_end = (m0.ml > 128) ? (i + 64) : end_m;
            for (size_t p = i + 1; p < ins_end && p + 3 <= total; p++) {
                head3[v0_hash3(win_base + p, H3BITS)] = (int32_t)p;
                if (p + 4 <= total) { uint32_t h4 = v0_hash4(win_base + p, H4BITS); prev4[p] = head4[h4]; head4[h4] = (int32_t)p; }
            }
            if (m0.ml > 128) {
                for (size_t p = end_m - 4; p < end_m && p + 3 <= total; p++) {
                    head3[v0_hash3(win_base + p, H3BITS)] = (int32_t)p;
                    if (p + 4 <= total) { uint32_t h4 = v0_hash4(win_base + p, H4BITS); prev4[p] = head4[h4]; head4[h4] = (int32_t)p; }
                }
            }
            i = end_m; anchor = i;
        } else { i++; }
    }
    free(head3); free(head4); free(prev4);
    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

typedef struct { uint32_t dist; uint16_t len; } v0_cand_t;
typedef struct { v0_cand_t cands[8]; uint8_t count; } v0_pm_t;
typedef struct { float cost; uint32_t prev_pos, dist; int8_t rep_idx; uint8_t pwm; uint32_t rep[3]; } v0_dp_t;

static size_t v0_parse_dp(const uint8_t *win_base, size_t hist_len, size_t n, int level,
                          paca_mf_seq_t *seqs, uint32_t *out_tail_ll, int *out_post_dlt,
                          double *t_mf_acc, double *t_dp_acc) {
    double t0 = now_sec();
    enum { HBITS = 18, HSIZE = 1 << HBITS };
    int max_chain3 = (level >= 9) ? 24 : 12;
    int max_chain4 = (level >= 9) ? 160 : ((level >= 7) ? 96 : 48);
    size_t total = hist_len + n;

    v0_pm_t *pm = (v0_pm_t *)calloc(n, sizeof(v0_pm_t));
    int32_t *head3 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    int32_t *prev3 = (int32_t *)malloc(total * sizeof(int32_t));
    int32_t *head4 = (int32_t *)malloc(HSIZE * sizeof(int32_t));
    int32_t *prev4 = (int32_t *)malloc(total * sizeof(int32_t));
    memset(head3, -1, HSIZE * sizeof(int32_t));
    memset(head4, -1, HSIZE * sizeof(int32_t));

    size_t h3_seed_start = (hist_len > 65536u) ? (hist_len - 65536u) : 0;
    for (size_t p = 0; p < hist_len; p++) {
        if (p >= h3_seed_start && p + 3 <= total) { uint32_t h3 = v0_hash3(win_base + p, HBITS); prev3[p] = head3[h3]; head3[h3] = (int32_t)p; }
        if (p + 4 <= total) { uint32_t h4 = v0_hash4(win_base + p, HBITS); prev4[p] = head4[h4]; head4[h4] = (int32_t)p; }
    }

    for (size_t idx = 0; idx < n; idx++) {
        size_t i = hist_len + idx;
        uint16_t best_len = 2; uint8_t cnt = 0;
        uint32_t max_ml = (uint32_t)(total - i); if (max_ml > 4096u) max_ml = 4096u;
        if (i >= 1 && max_ml >= 4 && win_base[i] == win_base[i - 1] &&
            win_base[i + 1] == win_base[i] && win_base[i + 2] == win_base[i] && win_base[i + 3] == win_base[i]) {
            uint32_t rle_ml = 4 + paca_mf_match_len_fast(win_base + i + 4, win_base + i + 3, max_ml - 4);
            if (rle_ml >= 64) {
                pm[idx].cands[0].dist = 1; pm[idx].cands[0].len = (uint16_t)rle_ml; pm[idx].count = 1;
                if (i + 3 <= total) { uint32_t h3 = v0_hash3(win_base + i, HBITS); prev3[i] = head3[h3]; head3[h3] = (int32_t)i; }
                if (i + 4 <= total) { uint32_t h4 = v0_hash4(win_base + i, HBITS); prev4[i] = head4[h4]; head4[h4] = (int32_t)i; }
                continue;
            }
        }
        if (i + 3 <= total) {
            uint32_t h3 = v0_hash3(win_base + i, HBITS); int32_t cur = head3[h3]; prev3[i] = cur; head3[h3] = (int32_t)i;
            int steps = 0;
            while (cur >= 0 && steps < max_chain3) {
                uint32_t dist = (uint32_t)(i - (size_t)cur); if (dist > 65536u) break;
                if (win_base[cur] == win_base[i] && win_base[cur + 1] == win_base[i + 1] && win_base[cur + 2] == win_base[i + 2]) {
                    uint32_t ml = 3 + paca_mf_match_len_fast(win_base + cur + 3, win_base + i + 3, max_ml - 3);
                    if (ml > best_len) {
                        best_len = (uint16_t)ml;
                        if (cnt < 8) { pm[idx].cands[cnt].dist = dist; pm[idx].cands[cnt].len = (uint16_t)ml; cnt++; }
                        else { pm[idx].cands[cnt - 1].dist = dist; pm[idx].cands[cnt - 1].len = (uint16_t)ml; }
                        if (ml >= 4096u) break;
                    }
                }
                cur = prev3[cur]; steps++;
            }
        }
        if (i + 4 <= total) {
            uint32_t h4 = v0_hash4(win_base + i, HBITS); int32_t cur = head4[h4]; prev4[i] = cur; head4[h4] = (int32_t)i;
            uint32_t v4 = b_read_le32(win_base + i); int steps = 0;
            while (cur >= 0 && steps < max_chain4 && best_len < 4096u) {
                uint32_t dist = (uint32_t)(i - (size_t)cur); if (dist > PACA_MF_MAX_WINDOW) break;
                if (best_len < 4 || win_base[cur + best_len] == win_base[i + best_len]) {
                    if (b_read_le32(win_base + cur) == v4) {
                        uint32_t ml = 4 + paca_mf_match_len_fast(win_base + cur + 4, win_base + i + 4, max_ml - 4);
                        if (ml > best_len) {
                            best_len = (uint16_t)ml;
                            if (cnt < 8) { pm[idx].cands[cnt].dist = dist; pm[idx].cands[cnt].len = (uint16_t)ml; cnt++; }
                            else { pm[idx].cands[cnt - 1].dist = dist; pm[idx].cands[cnt - 1].len = (uint16_t)ml; }
                            if (ml >= 4096u) break;
                        }
                    }
                }
                cur = prev4[cur]; steps++;
            }
        }
        pm[idx].count = cnt;
    }
    free(head3); free(prev3); free(head4); free(prev4);
    double t1 = now_sec();
    if (t_mf_acc) *t_mf_acc += (t1 - t0);

    v0_dp_t *dp = (v0_dp_t *)malloc((n + 1) * sizeof(v0_dp_t));
    paca_mf_tok_t *toks = (paca_mf_tok_t *)malloc((n + 1) * sizeof(paca_mf_tok_t));
    paca_mf_cost_model_t cm;
    paca_mf_init_default_costs(&cm);
    int em_iters = (level >= 9) ? 3 : 2;
    size_t tcnt = 0;
    const uint8_t *data = win_base + hist_len;

    for (int it = 0; it < em_iters; it++) {
        for (size_t i = 0; i <= n; i++) dp[i].cost = 1e30f;
        dp[0].cost = 0.0f; dp[0].prev_pos = 0; dp[0].pwm = 0;
        dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8;

        for (size_t i = 0; i < n; i++) {
            float base = dp[i].cost; if (base >= 1e29f) continue;
            uint8_t pwm = dp[i].pwm;
            uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2];
            float lc;
            if (cm.use_post_dlt && pwm && r0 > 0 && r0 <= hist_len + i)
                lc = cm.post_dlt_cost[(uint8_t)(data[i] - data[(ptrdiff_t)i - (ptrdiff_t)r0])];
            else if (cm.lit_mode == PACA_MF_LIT_ALIGN4_O0) lc = cm.align_lit_cost[i & 3u][data[i]];
            else if (cm.lit_mode == PACA_MF_LIT_O1_CLUST) lc = cm.lit_cost[cm.ctx_lut[(i > 0) ? data[i - 1] : 0]][data[i]];
            else lc = cm.lit_cost[0][data[i]];
            float ncost = base + lc + (pwm ? 0.35f : 0.0f);
            if (ncost < dp[i + 1].cost) {
                dp[i + 1].cost = ncost; dp[i + 1].prev_pos = (uint32_t)i; dp[i + 1].dist = r0;
                dp[i + 1].rep_idx = -2; dp[i + 1].pwm = 0;
                dp[i + 1].rep[0] = r0; dp[i + 1].rep[1] = r1; dp[i + 1].rep[2] = r2;
            }
            float seq_ov = cm.seq_overhead[pwm];
            uint32_t max_ml_rem = (uint32_t)(n - i); if (max_ml_rem > 4096u) max_ml_rem = 4096u;
            uint32_t reps[3] = {r0, r1, r2};
            for (int r = 0; r < 3; r++) {
                uint32_t d = reps[r]; if (d == 0 || d > hist_len + i || max_ml_rem < 2) continue;
                const uint8_t *ref = data + i - d;
                if (data[i] != ref[0] || data[i + 1] != ref[1]) continue;
                uint32_t max_l = 2 + paca_mf_match_len_fast(data + i + 2, ref + 2, max_ml_rem - 2);
                float oc = cm.off_cost[pwm][r] + seq_ov;
                for (uint32_t l = 2; l <= max_l; l++) {
                    if (l > 20 && l != max_l && (l & 15u) != 0) continue;
                    uint32_t ev = 0; int ex = 0; uint8_t mb = b_len_to_bin(l - 2u, &ev, &ex);
                    float mc = base + oc + cm.ml_cost[mb] + (float)ex;
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i; dp[i + l].dist = d;
                        dp[i + l].rep_idx = (int8_t)r; dp[i + l].pwm = 1;
                        if (r == 0) { dp[i + l].rep[0] = r0; dp[i + l].rep[1] = r1; dp[i + l].rep[2] = r2; }
                        else if (r == 1) { dp[i + l].rep[0] = r1; dp[i + l].rep[1] = r0; dp[i + l].rep[2] = r2; }
                        else { dp[i + l].rep[0] = r2; dp[i + l].rep[1] = r0; dp[i + l].rep[2] = r1; }
                    }
                }
            }
            const v0_pm_t *p = &pm[i]; uint32_t prev_l = 2;
            for (int c = 0; c < p->count; c++) {
                uint32_t d = p->cands[c].dist, max_l = p->cands[c].len;
                uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
                uint8_t slot = b_dist_to_slot(d, &rv, &rb, &ua, &asym);
                uint32_t bin = 3u + slot; if (bin >= PACA_MF_OFF_BINS) bin = PACA_MF_OFF_BINS - 1;
                float oc = cm.off_cost[pwm][bin] + (float)rb + (ua ? cm.align_cost[asym] : 0.0f) + seq_ov;
                uint32_t start_l = (prev_l + 1u > 3u) ? (prev_l + 1u) : 3u;
                for (uint32_t l = start_l; l <= max_l; l++) {
                    if (l > 20 && l != max_l && (l & 15u) != 0) continue;
                    uint32_t ev = 0; int ex = 0; uint8_t mb = b_len_to_bin(l - 2u, &ev, &ex);
                    float mc = base + oc + cm.ml_cost[mb] + (float)ex;
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc; dp[i + l].prev_pos = (uint32_t)i; dp[i + l].dist = d;
                        dp[i + l].rep_idx = -1; dp[i + l].pwm = 1;
                        dp[i + l].rep[0] = d; dp[i + l].rep[1] = r0; dp[i + l].rep[2] = r1;
                    }
                }
                prev_l = max_l;
            }
        }
        size_t rev = 0, cur = n;
        while (cur > 0) {
            v0_dp_t *nd = &dp[cur]; uint32_t pp = nd->prev_pos;
            toks[rev].pos = pp; toks[rev].len = (nd->rep_idx == -2) ? 0 : (uint16_t)(cur - pp);
            toks[rev].dist = nd->dist; toks[rev].rep_idx = nd->rep_idx; rev++; cur = pp;
        }
        for (size_t a = 0, b = rev - 1; a < b; a++, b--) { paca_mf_tok_t tmp = toks[a]; toks[a] = toks[b]; toks[b] = tmp; }
        tcnt = rev;
        if (it + 1 < em_iters) {
            paca_mf_em_mstep(win_base, hist_len, n, toks, tcnt, &cm, it == 0, true);
        }
    }
    double t2 = now_sec();
    if (t_dp_acc) *t_dp_acc += (t2 - t1);

    *out_post_dlt = cm.use_post_dlt;
    size_t nseq = paca_mf_tokens_to_seqs(toks, tcnt, seqs, out_tail_ll);
    free(pm); free(dp); free(toks);
    return nseq;
}

/* ============================================================================
 * Synthetic Edge-Case & >4 MiB Wraparound Stress Tests
 * ============================================================================ */

static bool run_edge_tests(void) {
    printf("=== Running Edge-Case & >4 MiB Sliding Window Stress Tests ===\n");
    int levels[4] = {1, 3, 6, 9};
    size_t small_lens[] = {1, 2, 3, 4, 5, 7, 15, 16, 63, 64, 255, 1024};
    paca_mf_seq_t *seqs = (paca_mf_seq_t *)malloc(262144u * sizeof(paca_mf_seq_t));

    for (int li = 0; li < 4; li++) {
        int lvl = levels[li];
        paca_mf_ctx_t *ctx = paca_mf_create(lvl, 262144u);
        for (size_t si = 0; si < sizeof(small_lens) / sizeof(small_lens[0]); si++) {
            size_t n = small_lens[si];
            uint8_t buf[1024];
            for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)((i * 37u + (i >> 3)) & 0xFFu);
            uint32_t tll = 0; int pd = 0;
            size_t ns = paca_mf_parse_block(ctx, buf, 0, n, lvl, seqs, &tll, &pd);
            if (!verify_sequences(buf, 0, n, seqs, ns, tll)) {
                fprintf(stderr, "EDGE FAIL small len=%zu level=%d\n", n, lvl);
                return false;
            }
        }

        /* 5.5 MiB synthetic stream (exceeds 4 MiB sliding window!) */
        size_t big_n = 5u * 1024u * 1024u + 512u * 1024u;
        uint8_t *big = (uint8_t *)malloc(big_n);
        uint32_t rng = 0x12345678u;
        for (size_t i = 0; i < big_n; i++) {
            if ((i & 4095u) < 512u) {
                big[i] = (uint8_t)('A' + ((i >> 9) & 15u)); /* RLE bursts */
            } else if (i >= 4194300u && (i & 1023u) < 256u) {
                big[i] = big[i - 4194200u]; /* near-4MiB distant matches */
            } else if (i >= 1000u && (i & 63u) < 32u) {
                big[i] = big[i - 997u];
            } else {
                rng = rng * 1664525u + 1013904223u;
                big[i] = (uint8_t)(rng >> 24);
            }
        }
        paca_mf_reset(ctx);
        for (size_t off = 0; off < big_n; off += 262144u) {
            size_t blen = (off + 262144u <= big_n) ? 262144u : (big_n - off);
            size_t hlen = (off > PACA_MF_MAX_WINDOW) ? PACA_MF_MAX_WINDOW : off;
            uint32_t tll = 0; int pd = 0;
            size_t ns = paca_mf_parse_block(ctx, big + off - hlen, hlen, blen, lvl, seqs, &tll, &pd);
            if (!verify_sequences(big + off - hlen, hlen, blen, seqs, ns, tll)) {
                fprintf(stderr, "EDGE FAIL >4MiB stream off=%zu level=%d\n", off, lvl);
                free(big); return false;
            }
        }
        free(big);
        paca_mf_destroy(ctx);
    }
    free(seqs);
    printf("PASS: All edge cases & 5.5 MiB >4MiB-window wraparound tests 100%% bit-exact!\n\n");
    return true;
}

/* ============================================================================
 * Corpus Benchmark Driver
 * ============================================================================ */

static const char *kFiles[7] = {
    "binary.macho", "prose.txt", "source.code", "structured.json",
    "tabular.csv", "tensors.bin", "web.html"
};

typedef struct {
    double mf_sec;
    double dp_sec;
    double total_sec;
    size_t comp_bytes;
    size_t raw_bytes;
    uint64_t matches_checked;
    uint64_t total_nseq;
} bench_agg_t;

static void run_split_benchmark(const char *split_name, const char *dir, bool run_v0) {
    printf("==========================================================================================\n");
    printf(" SPLIT: %s (%s)\n", split_name, dir);
    printf("==========================================================================================\n");

    uint8_t *bufs[7];
    size_t lens[7];
    size_t total_raw = 0;
    for (int f = 0; f < 7; f++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", dir, kFiles[f]);
        bufs[f] = load_file(path, &lens[f]);
        if (!bufs[f]) {
            fprintf(stderr, "ERROR: cannot load %s\n", path);
            exit(1);
        }
        total_raw += lens[f];
    }

    int tiers[4] = {1, 3, 6, 9};
    paca_mf_seq_t *seqs = (paca_mf_seq_t *)malloc(262144u * sizeof(paca_mf_seq_t));
    paca_mf_tok_t *toks = (paca_mf_tok_t *)malloc(262145u * sizeof(paca_mf_tok_t));

    printf("\n%-8s | %-10s | %9s %9s %9s | %8s | %9s %8s | %7s %8s\n",
           "Tier", "Engine", "MF MB/s", "DP MB/s", "Tot MB/s", "Speedup",
           "bpb", "d_bpb", "Matches", "Valid");
    printf("---------+------------+-------------------------------+----------+--------------------+-----------------\n");

    for (int ti = 0; ti < 4; ti++) {
        int lvl = tiers[ti];
        bench_agg_t v0 = {0}, mf = {0};

        /* 1. Benchmark v0 reference (if requested) */
        if (run_v0) {
            for (int f = 0; f < 7; f++) {
                const uint8_t *src = bufs[f];
                size_t n = lens[f];
                for (size_t off = 0; off < n; off += 262144u) {
                    size_t blen = (off + 262144u <= n) ? 262144u : (n - off);
                    size_t hlen = (off > PACA_MF_MAX_WINDOW) ? PACA_MF_MAX_WINDOW : off;
                    const uint8_t *wb = src + off - hlen;
                    uint32_t tll = 0; int pd = 0;
                    double t0 = now_sec();
                    size_t ns;
                    if (lvl <= 2) {
                        ns = v0_parse_fast(wb, hlen, blen, lvl, seqs, &tll);
                    } else if (lvl <= 5) {
                        ns = v0_parse_lazy(wb, hlen, blen, lvl, seqs, &tll);
                    } else {
                        ns = v0_parse_dp(wb, hlen, blen, lvl, seqs, &tll, &pd, &v0.mf_sec, &v0.dp_sec);
                    }
                    double t1 = now_sec();
                    v0.total_sec += (t1 - t0);
                    v0.total_nseq += ns;
                    v0.raw_bytes += blen;
                    v0.comp_bytes += eval_rans_block_bytes(wb, hlen, blen, lvl, seqs, ns, tll, pd);
                }
            }
        }

        /* 2. Benchmark paca_mf (with 100% validation on pass 1, then clean timing) */
        paca_mf_ctx_t *ctx = paca_mf_create(lvl, 262144u);
        int reps = (lvl <= 1) ? 5 : ((lvl <= 3) ? 3 : ((lvl <= 6) ? 2 : 1));
        bool all_valid = true;

        /* Validation + bpb pass */
        for (int f = 0; f < 7; f++) {
            const uint8_t *src = bufs[f];
            size_t n = lens[f];
            paca_mf_reset(ctx);
            for (size_t off = 0; off < n; off += 262144u) {
                size_t blen = (off + 262144u <= n) ? 262144u : (n - off);
                size_t hlen = (off > PACA_MF_MAX_WINDOW) ? PACA_MF_MAX_WINDOW : off;
                const uint8_t *wb = src + off - hlen;
                uint32_t tll = 0; int pd = 0;
                size_t ns;
                if (lvl >= 7) {
                    paca_mf_block_matches_t bm;
                    paca_mf_bt_find_block(ctx, wb, hlen, blen, lvl, &bm);
                    if (!verify_block_matches(wb, hlen, blen, &bm, &mf.matches_checked)) all_valid = false;
                    paca_mf_cost_model_t cm;
                    paca_mf_init_default_costs(&cm);
                    paca_mf_seed_lit_costs_o0(wb + hlen, blen, &cm);
                    bool fast_dp = (lvl < 9);
                    bool use_o1  = (lvl >= 9);
                    size_t tcnt = paca_mf_viterbi_parse(ctx, wb, hlen, blen, &bm, &cm, true, toks);
                    paca_mf_em_mstep(wb, hlen, blen, toks, tcnt, &cm, true, use_o1);
                    if (lvl >= 9 && (cm.use_post_dlt || cm.lit_mode != PACA_MF_LIT_O0)) {
                        tcnt = paca_mf_viterbi_parse(ctx, wb, hlen, blen, &bm, &cm, true, toks);
                        paca_mf_em_mstep(wb, hlen, blen, toks, tcnt, &cm, false, true);
                    }
                    tcnt = paca_mf_viterbi_parse(ctx, wb, hlen, blen, &bm, &cm, fast_dp, toks);
                    pd = cm.use_post_dlt;
                    ns = paca_mf_tokens_to_seqs(toks, tcnt, seqs, &tll);
                } else {
                    ns = paca_mf_parse_block(ctx, wb, hlen, blen, lvl, seqs, &tll, &pd);
                }
                if (!verify_sequences(wb, hlen, blen, seqs, ns, tll)) all_valid = false;
                mf.total_nseq += ns;
                mf.raw_bytes += blen;
                mf.comp_bytes += eval_rans_block_bytes(wb, hlen, blen, lvl, seqs, ns, tll, pd);
            }
        }

        /* Clean timing pass(es) */
        double t_dp_pass0 = 0.0, t_mstep = 0.0, t_dp_pass1 = 0.0;
        for (int r = 0; r < reps; r++) {
            for (int f = 0; f < 7; f++) {
                const uint8_t *src = bufs[f];
                size_t n = lens[f];
                paca_mf_reset(ctx);
                for (size_t off = 0; off < n; off += 262144u) {
                    size_t blen = (off + 262144u <= n) ? 262144u : (n - off);
                    size_t hlen = (off > PACA_MF_MAX_WINDOW) ? PACA_MF_MAX_WINDOW : off;
                    const uint8_t *wb = src + off - hlen;
                    uint32_t tll = 0; int pd = 0;
                    double t0 = now_sec();
                    if (lvl >= 7) {
                        paca_mf_block_matches_t bm;
                        paca_mf_bt_find_block(ctx, wb, hlen, blen, lvl, &bm);
                        double t1 = now_sec();
                        paca_mf_cost_model_t cm;
                        paca_mf_init_default_costs(&cm);
                        paca_mf_seed_lit_costs_o0(wb + hlen, blen, &cm);
                        bool fast_dp = (lvl < 9);
                        bool use_o1  = (lvl >= 9);
                        size_t tcnt = paca_mf_viterbi_parse(ctx, wb, hlen, blen, &bm, &cm, true, toks);
                        double t_p0 = now_sec();
                        paca_mf_em_mstep(wb, hlen, blen, toks, tcnt, &cm, true, use_o1);
                        double t_ms0 = now_sec();
                        t_dp_pass0 += (t_p0 - t1);
                        t_mstep    += (t_ms0 - t_p0);
                        double t_ms = t_ms0;
                        if (lvl >= 9 && (cm.use_post_dlt || cm.lit_mode != PACA_MF_LIT_O0)) {
                            tcnt = paca_mf_viterbi_parse(ctx, wb, hlen, blen, &bm, &cm, true, toks);
                            double t_p1f = now_sec();
                            paca_mf_em_mstep(wb, hlen, blen, toks, tcnt, &cm, false, true);
                            double t_ms1 = now_sec();
                            t_dp_pass0 += (t_p1f - t_ms0);
                            t_mstep    += (t_ms1 - t_p1f);
                            t_ms = t_ms1;
                        }
                        tcnt = paca_mf_viterbi_parse(ctx, wb, hlen, blen, &bm, &cm, fast_dp, toks);
                        paca_mf_tokens_to_seqs(toks, tcnt, seqs, &tll);
                        double t2 = now_sec();
                        mf.mf_sec += (t1 - t0);
                        mf.dp_sec += (t2 - t1);
                        mf.total_sec += (t2 - t0);
                        t_dp_pass1 += (t2 - t_ms);
                    } else {
                        paca_mf_parse_block(ctx, wb, hlen, blen, lvl, seqs, &tll, &pd);
                        double t1 = now_sec();
                        mf.mf_sec += (t1 - t0);
                        mf.total_sec += (t1 - t0);
                    }
                }
            }
        }
        if (lvl >= 7) {
            printf("   [-%d DP breakdown: pass0=%.3fs (%.1f MB/s), mstep=%.3fs (%.1f MB/s), pass1=%.3fs (%.1f MB/s)]\n",
                   lvl, t_dp_pass0, (total_raw * reps / 1e6) / t_dp_pass0,
                   t_mstep, (total_raw * reps / 1e6) / t_mstep,
                   t_dp_pass1, (total_raw * reps / 1e6) / t_dp_pass1);
        }
        paca_mf_destroy(ctx);

        double mb = (double)total_raw / 1e6;
        double mf_mb_tot = (mb * reps) / mf.total_sec;
        double mf_mb_mf  = (mf.mf_sec > 0) ? ((mb * reps) / mf.mf_sec) : 0.0;
        double mf_mb_dp  = (mf.dp_sec > 0) ? ((mb * reps) / mf.dp_sec) : 0.0;
        double mf_bpb    = 8.0 * (double)mf.comp_bytes / (double)mf.raw_bytes;

        if (run_v0) {
            double v0_mb_tot = mb / v0.total_sec;
            double v0_mb_mf  = (v0.mf_sec > 0) ? (mb / v0.mf_sec) : v0_mb_tot;
            double v0_mb_dp  = (v0.dp_sec > 0) ? (mb / v0.dp_sec) : 0.0;
            double v0_bpb    = 8.0 * (double)v0.comp_bytes / (double)v0.raw_bytes;
            printf("Level -%d | v0 ref     | %9.1f %9.1f %9.1f | %7.2fx | %9.4f %+8.4f | %7s %8s\n",
                   lvl, v0_mb_mf, v0_mb_dp, v0_mb_tot, 1.0, v0_bpb, 0.0, "-", "ref");
            printf("Level -%d | paca_mf    | %9.1f %9.1f %9.1f | %7.2fx | %9.4f %+8.4f | %6.2fM %8s\n",
                   lvl, mf_mb_mf, mf_mb_dp, mf_mb_tot, mf_mb_tot / v0_mb_tot,
                   mf_bpb, mf_bpb - v0_bpb, (double)mf.matches_checked / 1e6,
                   all_valid ? "100% OK" : "FAIL!");
        } else {
            printf("Level -%d | paca_mf    | %9.1f %9.1f %9.1f | %8s | %9.4f %8s | %6.2fM %8s\n",
                   lvl, mf_mb_mf, mf_mb_dp, mf_mb_tot, "-",
                   mf_bpb, "-", (double)mf.matches_checked / 1e6,
                   all_valid ? "100% OK" : "FAIL!");
        }
        printf("---------+------------+-------------------------------+----------+--------------------+-----------------\n");
        fflush(stdout);
    }

    /* Per-file breakdown at -1, -3, -6, -9 */
    printf("\nPer-file paca_mf Parse MB/s & bpb (%s):\n", split_name);
    printf("%-16s | %15s | %15s | %15s | %15s\n",
           "File", "-1 (MB/s / bpb)", "-3 (MB/s / bpb)", "-6 (MB/s / bpb)", "-9 (MB/s / bpb)");
    printf("-----------------+-----------------+-----------------+-----------------+-----------------\n");
    for (int f = 0; f < 7; f++) {
        double sp[4], bp[4];
        for (int ti = 0; ti < 4; ti++) {
            int lvl = tiers[ti];
            paca_mf_ctx_t *ctx = paca_mf_create(lvl, 262144u);
            const uint8_t *src = bufs[f];
            size_t n = lens[f];
            size_t cbytes = 0;
            double t0 = now_sec();
            for (size_t off = 0; off < n; off += 262144u) {
                size_t blen = (off + 262144u <= n) ? 262144u : (n - off);
                size_t hlen = (off > PACA_MF_MAX_WINDOW) ? PACA_MF_MAX_WINDOW : off;
                const uint8_t *wb = src + off - hlen;
                uint32_t tll = 0; int pd = 0;
                size_t ns = paca_mf_parse_block(ctx, wb, hlen, blen, lvl, seqs, &tll, &pd);
                double tp = now_sec();
                cbytes += eval_rans_block_bytes(wb, hlen, blen, lvl, seqs, ns, tll, pd);
                t0 += (now_sec() - tp); /* exclude rANS eval time */
            }
            double elapsed = now_sec() - t0;
            sp[ti] = ((double)n / 1e6) / elapsed;
            bp[ti] = 8.0 * (double)cbytes / (double)n;
            paca_mf_destroy(ctx);
        }
        printf("%-16s | %7.1f / %5.3f | %7.1f / %5.3f | %7.1f / %5.3f | %7.1f / %5.3f\n",
               kFiles[f], sp[0], bp[0], sp[1], bp[1], sp[2], bp[2], sp[3], bp[3]);
    }
    printf("\n");

    for (int f = 0; f < 7; f++) free(bufs[f]);
    free(seqs); free(toks);
}

int main(int argc, char **argv) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    bool run_v0 = true;
    bool holdout = true;
    const char *corpora_dir = getenv("PACA_CORPORA_DIR");
    if (!corpora_dir || !corpora_dir[0]) corpora_dir = "../corpora";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-v0") == 0) run_v0 = false;
        else if (strcmp(argv[i], "--train-only") == 0) holdout = false;
        else if (strcmp(argv[i], "--corpora") == 0 && i + 1 < argc) corpora_dir = argv[++i];
    }

    char train_dir[1024], holdout_dir[1024];
    snprintf(train_dir, sizeof(train_dir), "%s/train", corpora_dir);
    snprintf(holdout_dir, sizeof(holdout_dir), "%s/holdout", corpora_dir);

    if (!run_edge_tests()) return 1;
    run_split_benchmark("train",   train_dir,   run_v0);
    if (holdout) run_split_benchmark("holdout", holdout_dir, run_v0);
    return 0;
}
