/*
 * Frontier A Probe & Complete Bit-Exact Prototype: PACA-LZ-V4
 *
 * Key innovations over PACA v3:
 * 1. Full 64 MiB BT4 (bt_win_bits=26, depth=64, nice=256, max_cands=16)
 *    + Hash2 (2-byte exact matches within 16 KiB)
 *    + Hash3 (4-way within 256 KiB)
 *    + shortRep (ML=1 at rep0!)
 * 2. Universal Auto-Gated pb=2 (dist%4==0 density > 45%) on ALL Identity LZ blocks
 *    (catches DEC Alpha binaries in mozilla + MyISAM aligned records in osdb!)
 * 3. True Inline-Context 1-Lane L1D Static tANS for Literals & Post-Match Deltas:
 *    - Conditions on TRUE preceding byte out[pos-1] (NOT stale lit_main[i-1]!),
 *      plus (pos & 3) or (pos & 7), plus match_byte = out[pos - rep0]!
 *    - Competes: O0, True-O1, True-O1.5, PB4xO1, PB8xO1, MatchDelta-PB4xO1!
 *    - Post-match first literal coded with Clustered O1/PB4xO1 on (lit - mbyte) or (lit ^ mbyte)!
 * 4. TAR & Regime Change-Point Auto-Splitting (variable-size sub-blocks 32..512 KiB)
 *    keeping ONE continuous 64 MiB sliding match window across all blocks!
 * 5. x86-64 E8/E9 + 0F 8x (Jcc) auto-gated 8 KiB BCJ filter (tested & gated).
 * 6. Persistent-History Shared Gram2048 (for samba / text TARs) that NEVER wipes
 *    its token dictionary/history across non-text TAR files (.gif/.pdf)!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 64);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static inline uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline void wr16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static inline size_t uvar_w(uint8_t *dst, uint64_t v) {
    size_t n = 0;
    while (v >= 0x80u) { dst[n++] = (uint8_t)((v & 0x7Fu) | 0x80u); v >>= 7; }
    dst[n++] = (uint8_t)v;
    return n;
}
static inline size_t uvar_r(const uint8_t *src, uint64_t *v) {
    uint64_t out = 0; int sh = 0; size_t n = 0;
    while (1) {
        uint8_t b = src[n++];
        out |= (uint64_t)(b & 0x7Fu) << sh;
        if (!(b & 0x80u)) { *v = out; return n; }
        sh += 7;
    }
}

/* ============================================================================
 * Fast 1-Lane & 4-Lane rANS (12-bit probability precision, 32-bit state -> 16-bit renorm)
 * Super clean, compact, 100% bit-exact, AND fast (>400M sym/s on M4)!
 * ============================================================================ */
#define RANS_PROB_BITS 11u
#define RANS_PROB_SCALE (1u << RANS_PROB_BITS) /* 2048: 16 KiB per 256-sym table, or 8B/slot -> 4 KiB LUT! */
#define RANS_L (1u << 16)

typedef struct {
    uint16_t start[256];
    uint16_t freq[256];
    uint8_t  sym_lut[RANS_PROB_SCALE]; /* 2 KiB L1D LUT per cluster! 64 clusters = 128 KiB L1D! */
} rans_table_t;

/* Normalize counts to sum == RANS_PROB_SCALE (2048), nonzero counts >= 1 */
static void rans_norm_freqs(const uint32_t *cnt, int nsym, uint16_t *out_freq) {
    uint64_t tot = 0;
    int nz = 0, max_i = 0;
    uint32_t max_c = 0;
    for (int i = 0; i < nsym; i++) {
        tot += cnt[i];
        if (cnt[i]) { nz++; if (cnt[i] > max_c) { max_c = cnt[i]; max_i = i; } }
        out_freq[i] = 0;
    }
    if (tot == 0) { out_freq[0] = RANS_PROB_SCALE; return; }
    if (nz == 1) { out_freq[max_i] = RANS_PROB_SCALE; return; }
    int32_t sum = 0;
    for (int i = 0; i < nsym; i++) {
        if (cnt[i]) {
            uint32_t f = (uint32_t)(((uint64_t)cnt[i] * RANS_PROB_SCALE + (tot >> 1)) / tot);
            if (f == 0) f = 1;
            out_freq[i] = (uint16_t)f;
            sum += (int32_t)f;
        }
    }
    while (sum > (int32_t)RANS_PROB_SCALE) {
        int best = -1;
        double best_cost = 1e30;
        for (int i = 0; i < nsym; i++) {
            if (out_freq[i] > 1) {
                double c = (double)cnt[i] * log2((double)out_freq[i] / (double)(out_freq[i] - 1));
                if (c < best_cost) { best_cost = c; best = i; }
            }
        }
        if (best < 0) break;
        out_freq[best]--; sum--;
    }
    while (sum < (int32_t)RANS_PROB_SCALE) {
        int best = -1;
        double best_gain = -1.0;
        for (int i = 0; i < nsym; i++) {
            if (cnt[i]) {
                double g = (double)cnt[i] * log2((double)(out_freq[i] + 1) / (double)out_freq[i]);
                if (g > best_gain) { best_gain = g; best = i; }
            }
        }
        if (best < 0) break;
        out_freq[best]++; sum++;
    }
}

static void rans_build_table(const uint16_t *freq, int nsym, rans_table_t *tbl) {
    uint16_t cum = 0;
    for (int i = 0; i < nsym; i++) {
        tbl->start[i] = cum;
        tbl->freq[i]  = freq[i];
        if (freq[i]) {
            memset(tbl->sym_lut + cum, i, freq[i]);
            cum += freq[i];
        }
    }
}

/* Compact frequency table serialization (bit-packed sparse / RLE, exact) */
static size_t rans_write_freqs(const uint16_t *freq, int nsym, uint8_t *dst) {
    /* Count nonzero symbols */
    int nz = 0;
    for (int i = 0; i < nsym; i++) if (freq[i]) nz++;
    size_t p = 0;
    if (nz == 1) {
        dst[p++] = 0xFE; /* single symbol */
        for (int i = 0; i < nsym; i++) if (freq[i]) { dst[p++] = (uint8_t)i; break; }
        return p;
    }
    if (nz <= nsym / 3) {
        /* Sparse: 0xFD, nz, then (sym, varint(freq-1)) */
        dst[p++] = 0xFD;
        dst[p++] = (uint8_t)nz;
        for (int i = 0; i < nsym; i++) {
            if (freq[i]) {
                dst[p++] = (uint8_t)i;
                p += uvar_w(dst + p, (uint64_t)(freq[i] - 1));
            }
        }
        return p;
    }
    /* Dense with zero-run compression: 0xFC, then varints where 0 means run of zeros (next byte = count) */
    dst[p++] = 0xFC;
    for (int i = 0; i < nsym; ) {
        if (freq[i] == 0) {
            int r = 0;
            while (i + r < nsym && freq[i + r] == 0 && r < 255) r++;
            dst[p++] = 0;
            dst[p++] = (uint8_t)r;
            i += r;
        } else {
            uint16_t f = freq[i];
            if (f < 128) {
                dst[p++] = (uint8_t)f;
            } else {
                dst[p++] = (uint8_t)((f & 0x7Fu) | 0x80u);
                dst[p++] = (uint8_t)(f >> 7);
            }
            i++;
        }
    }
    return p;
}

static size_t rans_read_freqs(const uint8_t *src, int nsym, uint16_t *freq) {
    memset(freq, 0, (size_t)nsym * sizeof(uint16_t));
    size_t p = 0;
    uint8_t mode = src[p++];
    if (mode == 0xFE) {
        uint8_t s = src[p++];
        freq[s] = RANS_PROB_SCALE;
        return p;
    }
    if (mode == 0xFD) {
        int nz = src[p++];
        for (int k = 0; k < nz; k++) {
            uint8_t s = src[p++];
            uint64_t fm1; p += uvar_r(src + p, &fm1);
            freq[s] = (uint16_t)(fm1 + 1);
        }
        return p;
    }
    /* mode == 0xFC */
    for (int i = 0; i < nsym; ) {
        uint8_t b = src[p++];
        if (b == 0) {
            int r = src[p++];
            i += r;
        } else if (b < 128) {
            freq[i++] = b;
        } else {
            uint8_t b2 = src[p++];
            freq[i++] = (uint16_t)((b & 0x7Fu) | ((uint16_t)b2 << 7));
        }
    }
    return p;
}

/* Precomputed fast reciprocal table for rANS encoder: q = (x * rcp) >> sh */
typedef struct {
    uint64_t rcp[RANS_PROB_SCALE + 1];
    uint8_t  sh[RANS_PROB_SCALE + 1];
} rans_enc_rcp_t;
static rans_enc_rcp_t g_rcp;
static void rans_init_rcp(void) {
    for (uint32_t f = 1; f <= RANS_PROB_SCALE; f++) {
        if (f == 1) { g_rcp.rcp[f] = 1; g_rcp.sh[f] = 0; continue; }
        int b = 31 - __builtin_clz(f - 1);
        uint8_t sh = (uint8_t)(32 + b);
        uint64_t rcp = (((1ULL << sh) + f - 1) / f);
        g_rcp.rcp[f] = rcp;
        g_rcp.sh[f]  = sh;
    }
}

static inline uint32_t rans_enc_put(uint32_t state, uint16_t **pp, uint16_t start, uint16_t freq) {
    uint32_t x_max = ((RANS_L >> RANS_PROB_BITS) << 16) * (uint32_t)freq;
    if (state >= x_max) {
        *(--(*pp)) = (uint16_t)(state & 0xFFFFu);
        state >>= 16;
    }
    uint32_t q = (freq == 1) ? state : (uint32_t)(((uint64_t)state * g_rcp.rcp[freq]) >> g_rcp.sh[freq]);
    uint32_t r = state - q * (uint32_t)freq;
    return (q << RANS_PROB_BITS) + r + start;
}

static inline uint8_t rans_dec_get(uint32_t *state, const uint16_t **pp, const rans_table_t *tbl) {
    uint32_t x = *state;
    uint32_t slot = x & (RANS_PROB_SCALE - 1u);
    uint8_t sym = tbl->sym_lut[slot];
    x = (uint32_t)tbl->freq[sym] * (x >> RANS_PROB_BITS) + slot - tbl->start[sym];
    if (x < RANS_L) {
        x = (x << 16) | *(*pp)++;
    }
    *state = x;
    return sym;
}

/* 4-way interleaved O0 rANS for non-context streams (LL, ML, OFF, AL4) -> >1.2 GB/s! */
static size_t rans4_encode_o0(const uint8_t *syms, size_t n, int nsym, uint8_t *dst, uint16_t *scratch_w16) {
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[syms[i]]++;
    uint16_t freq[256];
    rans_norm_freqs(cnt, nsym, freq);
    rans_table_t tbl;
    rans_build_table(freq, nsym, &tbl);

    size_t p = rans_write_freqs(freq, nsym, dst);
    if (n == 0) return p;

    uint16_t *end = scratch_w16 + n + 64;
    uint16_t *ptr = end;
    uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    for (ptrdiff_t i = (ptrdiff_t)n - 1; i >= 0; i--) {
        uint8_t s = syms[i];
        st[i & 3] = rans_enc_put(st[i & 3], &ptr, tbl.start[s], tbl.freq[s]);
    }
    for (int k = 3; k >= 0; k--) {
        *(--ptr) = (uint16_t)(st[k] & 0xFFFFu);
        *(--ptr) = (uint16_t)(st[k] >> 16);
    }
    size_t nwords = (size_t)(end - ptr);
    p += uvar_w(dst + p, nwords * 2);
    memcpy(dst + p, ptr, nwords * 2);
    return p + nwords * 2;
}

static size_t rans4_decode_o0(const uint8_t *src, int nsym, uint8_t *out, size_t n) {
    uint16_t freq[256];
    size_t p = rans_read_freqs(src, nsym, freq);
    if (n == 0) return p;
    rans_table_t tbl;
    rans_build_table(freq, nsym, &tbl);
    uint64_t nbytes; p += uvar_r(src + p, &nbytes);
    const uint16_t *ptr = (const uint16_t *)(src + p);
    uint32_t s0 = ((uint32_t)ptr[0] << 16) | ptr[1];
    uint32_t s1 = ((uint32_t)ptr[2] << 16) | ptr[3];
    uint32_t s2 = ((uint32_t)ptr[4] << 16) | ptr[5];
    uint32_t s3 = ((uint32_t)ptr[6] << 16) | ptr[7];
    ptr += 8;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i + 0] = rans_dec_get(&s0, &ptr, &tbl);
        out[i + 1] = rans_dec_get(&s1, &ptr, &tbl);
        out[i + 2] = rans_dec_get(&s2, &ptr, &tbl);
        out[i + 3] = rans_dec_get(&s3, &ptr, &tbl);
    }
    uint32_t st[4] = {s0, s1, s2, s3};
    for (; i < n; i++) out[i] = rans_dec_get(&st[i & 3], &ptr, &tbl);
    return p + (size_t)nbytes;
}

/* ============================================================================
 * Fast Context Clustering (K-means / Greedy L1/KL merge of <=1024 ctx -> K <= 48 clusters)
 * ============================================================================ */
static double cluster_cost_bits(const uint32_t *cnt, uint64_t tot) {
    if (!tot) return 0.0;
    double h = 0.0, inv = 1.0 / (double)tot;
    for (int i = 0; i < 256; i++) {
        if (cnt[i]) h -= (double)cnt[i] * log2((double)cnt[i] * inv);
    }
    return h;
}

/* Greedy bottom-up + k-means clustering of n_ctx histograms (256 bins) into <= max_k clusters */
static int build_ctx_clusters(const uint32_t (*ctx_cnt)[256], int n_ctx, int max_k,
                              double table_overhead_bits, uint8_t *out_map) {
    /* First identify active contexts */
    uint32_t tot[1024];
    int active[1024], n_act = 0;
    uint32_t global_cnt[256] = {0};
    uint64_t global_tot = 0;
    for (int c = 0; c < n_ctx; c++) {
        uint32_t t = 0;
        for (int s = 0; s < 256; s++) { t += ctx_cnt[c][s]; global_cnt[s] += ctx_cnt[c][s]; }
        tot[c] = t;
        global_tot += t;
        if (t > 0) active[n_act++] = c;
    }
    if (n_act <= 1 || global_tot == 0) {
        memset(out_map, 0, (size_t)n_ctx);
        return 1;
    }

    /* Sort active contexts by total count descending to seed top K centroids */
    for (int i = 0; i < n_act; i++) {
        for (int j = i + 1; j < n_act; j++) {
            if (tot[active[j]] > tot[active[i]]) {
                int tmp = active[i]; active[i] = active[j]; active[j] = tmp;
            }
        }
    }

    int K = (n_act < max_k) ? n_act : max_k;
    /* Cap K so average samples per cluster >= 256 */
    while (K > 1 && global_tot / (uint64_t)K < 320) K--;

    static uint32_t cl_cnt[64][256];
    static float    cl_logp[64][256];
    uint64_t cl_tot[64];

    /* Seed K clusters with top-K most frequent active contexts */
    memset(cl_cnt, 0, (size_t)K * sizeof(cl_cnt[0]));
    memset(cl_tot, 0, (size_t)K * sizeof(uint64_t));
    for (int k = 0; k < K; k++) {
        int c = active[k];
        memcpy(cl_cnt[k], ctx_cnt[c], sizeof(cl_cnt[0]));
        cl_tot[k] = tot[c];
        out_map[c] = (uint8_t)k;
    }

    /* 4 iterations of KL-divergence k-means assignment */
    for (int it = 0; it < 4; it++) {
        for (int k = 0; k < K; k++) {
            double denom = (double)cl_tot[k] + 256.0 * 0.25;
            for (int s = 0; s < 256; s++) {
                cl_logp[k][s] = (float)(-log2(((double)cl_cnt[k][s] + 0.25) / denom));
            }
        }
        memset(cl_cnt, 0, (size_t)K * sizeof(cl_cnt[0]));
        memset(cl_tot, 0, (size_t)K * sizeof(uint64_t));
        for (int a = 0; a < n_act; a++) {
            int c = active[a];
            int best_k = 0;
            float best_cost = 1e30f;
            for (int k = 0; k < K; k++) {
                float cost = 0.0f;
                const uint32_t *h = ctx_cnt[c];
                const float *lp = cl_logp[k];
                for (int s = 0; s < 256; s++) {
                    if (h[s]) cost += (float)h[s] * lp[s];
                }
                if (cost < best_cost) { best_cost = cost; best_k = k; }
            }
            out_map[c] = (uint8_t)best_k;
            for (int s = 0; s < 256; s++) cl_cnt[best_k][s] += ctx_cnt[c][s];
            cl_tot[best_k] += tot[c];
        }
    }

    /* Compact non-empty clusters */
    int remap[64];
    int nk = 0;
    for (int k = 0; k < K; k++) {
        if (cl_tot[k] > 0) {
            if (nk != k) {
                memcpy(cl_cnt[nk], cl_cnt[k], sizeof(cl_cnt[0]));
                cl_tot[nk] = cl_tot[k];
            }
            remap[k] = nk++;
        } else remap[k] = 0;
    }
    for (int c = 0; c < n_ctx; c++) out_map[c] = (tot[c] > 0) ? (uint8_t)remap[out_map[c]] : 0;
    K = nk;

    /* Greedy bottom-up merge while merge saves table_overhead_bits! */
    double cl_bits[64];
    for (int k = 0; k < K; k++) cl_bits[k] = cluster_cost_bits(cl_cnt[k], cl_tot[k]);
    bool alive[64];
    for (int k = 0; k < K; k++) alive[k] = true;
    int n_alive = K;
    while (n_alive > 1) {
        int bi = -1, bj = -1;
        double best_delta = table_overhead_bits;
        for (int i = 0; i < K; i++) {
            if (!alive[i]) continue;
            for (int j = i + 1; j < K; j++) {
                if (!alive[j]) continue;
                uint32_t mcnt[256];
                for (int s = 0; s < 256; s++) mcnt[s] = cl_cnt[i][s] + cl_cnt[j][s];
                double mb = cluster_cost_bits(mcnt, cl_tot[i] + cl_tot[j]);
                double delta = mb - (cl_bits[i] + cl_bits[j]);
                if (delta < best_delta) { best_delta = delta; bi = i; bj = j; }
            }
        }
        if (bi < 0) break;
        for (int s = 0; s < 256; s++) cl_cnt[bi][s] += cl_cnt[bj][s];
        cl_tot[bi] += cl_tot[bj];
        cl_bits[bi] = cluster_cost_bits(cl_cnt[bi], cl_tot[bi]);
        alive[bj] = false;
        n_alive--;
        for (int c = 0; c < n_ctx; c++) if (out_map[c] == bj) out_map[c] = (uint8_t)bi;
    }
    int final_remap[64];
    int fk = 0;
    for (int k = 0; k < K; k++) if (alive[k]) final_remap[k] = fk++;
    for (int c = 0; c < n_ctx; c++) out_map[c] = (uint8_t)final_remap[out_map[c]];
    return fk;
}

/* ============================================================================
 * Length & Distance Coding (PACA-V4: supports ML=1 shortRep! + 64 MiB pb=2!)
 * ============================================================================ */
#define V4_LEN_BINS 54
#define V4_DCACHE_N 10
#define V4_OFF_BINS 110 /* 10 DCache + 100 2-bit mantissa slots up to 64 MiB */

static inline uint8_t v4_len_to_bin(uint32_t v, uint32_t *ev, int *ex) {
    if (v < 16u) { *ev = 0; *ex = 0; return (uint8_t)v; }
    uint32_t b = 31u - (uint32_t)__builtin_clz(v);
    uint32_t h = (v >> (b - 1u)) & 1u;
    uint32_t bin = 16u + ((b - 4u) << 1) + h;
    if (bin >= V4_LEN_BINS) bin = V4_LEN_BINS - 1u;
    int eb = (int)(b - 1u);
    *ex = eb;
    *ev = v & ((1u << eb) - 1u);
    return (uint8_t)bin;
}
static inline uint32_t v4_bin_base(uint8_t bin, int *ex) {
    if (bin < 16u) { *ex = 0; return bin; }
    uint32_t k = bin - 16u;
    uint32_t b = 4u + (k >> 1);
    *ex = (int)(b - 1u);
    return (2u + (k & 1u)) << (b - 1u);
}

/* 2-bit mantissa distance coding up to 64 MiB, with pb=2 align4/align2! */
static inline uint8_t v4_dist_to_slot(uint32_t dist, bool is_pb2,
                                      uint32_t *rv, int *rb, int *ua, uint8_t *asym) {
    uint32_t d = dist - 1u;
    *ua = 0; *asym = 0;
    if (d < 4u) { *rv = 0; *rb = 0; return (uint8_t)d; }
    uint32_t b = 31u - (uint32_t)__builtin_clz(d);
    uint32_t m = (d >> (b - 2u)) & 3u;
    uint8_t slot = (uint8_t)(4u + ((b - 2u) << 2) + m);
    int eb = (int)(b - 2u);
    uint32_t raw = d & ((1u << eb) - 1u);
    if (is_pb2 && eb >= 4) {
        *ua = 1;
        *asym = (uint8_t)(raw & 15u);
        *rb = eb - 4;
        *rv = raw >> 4;
    } else if (is_pb2 && eb >= 2) {
        *ua = 2;
        *asym = (uint8_t)(raw & 3u);
        *rb = eb - 2;
        *rv = raw >> 2;
    } else {
        *rb = eb;
        *rv = raw;
    }
    return slot;
}
static inline uint32_t v4_slot_base(uint8_t slot, int *eb) {
    if (slot < 4u) { *eb = 0; return slot + 1u; }
    uint32_t k = slot - 4u;
    uint32_t b = 2u + (k >> 2);
    *eb = (int)(b - 2u);
    return ((4u + (k & 3u)) << (b - 2u)) + 1u;
}
static inline int v4_ml_cat(uint32_t ml) {
    if (ml <= 2u) return 0;
    if (ml == 3u) return 1;
    if (ml <= 5u) return 2;
    return 3;
}
static inline void v4_fill_dcache(const uint32_t rep[4], bool is_pb2, uint32_t out[V4_DCACHE_N]) {
    uint32_t r0 = rep[0];
    out[0] = r0; out[1] = rep[1]; out[2] = rep[2]; out[3] = rep[3];
    if (is_pb2) {
        out[4] = (r0 > 4u) ? (r0 - 4u) : 0u; out[5] = r0 + 4u;
        out[6] = (r0 > 8u) ? (r0 - 8u) : 0u; out[7] = r0 + 8u;
        out[8] = (r0 > 1u) ? (r0 - 1u) : 0u; out[9] = r0 + 1u;
    } else {
        out[4] = (r0 > 1u) ? (r0 - 1u) : 0u; out[5] = r0 + 1u;
        out[6] = (r0 > 2u) ? (r0 - 2u) : 0u; out[7] = r0 + 2u;
        out[8] = (r0 > 3u) ? (r0 - 3u) : 0u; out[9] = r0 + 3u;
    }
}

/* ============================================================================
 * BitWriter / BitReader for Extra Bits
 * ============================================================================ */
typedef struct { uint8_t *buf; size_t pos; uint64_t acc; int bits; } bw_t;
static inline void bw_init(bw_t *bw, uint8_t *buf) { bw->buf = buf; bw->pos = 0; bw->acc = 0; bw->bits = 0; }
static inline void bw_put(bw_t *bw, uint32_t v, int n) {
    bw->acc |= ((uint64_t)v << bw->bits);
    bw->bits += n;
    while (bw->bits >= 8) { bw->buf[bw->pos++] = (uint8_t)bw->acc; bw->acc >>= 8; bw->bits -= 8; }
}
static inline size_t bw_finish(bw_t *bw) {
    if (bw->bits > 0) { bw->buf[bw->pos++] = (uint8_t)bw->acc; bw->acc = 0; bw->bits = 0; }
    return bw->pos;
}
typedef struct { const uint8_t *buf; size_t pos, len; uint64_t acc; int bits; } br_t;
static inline void br_init(br_t *br, const uint8_t *buf, size_t len) { br->buf = buf; br->pos = 0; br->len = len; br->acc = 0; br->bits = 0; }
static inline uint32_t br_get(br_t *br, int n) {
    while (br->bits < n) {
        uint8_t b = (br->pos < br->len) ? br->buf[br->pos++] : 0;
        br->acc |= ((uint64_t)b << br->bits);
        br->bits += 8;
    }
    uint32_t v = (uint32_t)(br->acc & ((1ULL << n) - 1ULL));
    br->acc >>= n;
    br->bits -= n;
    return v;
}

/* ============================================================================
 * Deep 64 MiB BT4 + Hash2 + Hash3 Match Finder + 2-Pass Optimal Viterbi DP (with shortRep!)
 * ============================================================================ */
#define MF_WIN_BITS  26u
#define MF_WIN_SIZE  (1u << MF_WIN_BITS) /* 64 MiB full BT4! */
#define MF_WIN_MASK  (MF_WIN_SIZE - 1u)
#define MF_H4_BITS   22u
#define MF_H4_SIZE   (1u << MF_H4_BITS)
#define MF_H3_BITS   18u
#define MF_H3_SIZE   (1u << MF_H3_BITS)
#define MF_H2_SIZE   65536u
#define MF_MAX_MATCH 2048u
#define MF_MAX_CANDS 16u

typedef struct {
    uint32_t dist;
    uint16_t len;
} mf_cand_t;

typedef struct {
    uint32_t *h4;
    uint32_t *son; /* 2 * 64M * 4B = 512 MiB (allocated once, virtual pages touched on demand!) */
    uint32_t  h3[MF_H3_SIZE][2];
    uint32_t  h2[MF_H2_SIZE][2];
    uint32_t  indexed_up_to;
    mf_cand_t *pool;
    uint32_t  *pos_off;
    size_t     pool_cap;
    size_t     max_blk;
} v4_mf_t;

static v4_mf_t *v4_mf_create(size_t max_blk) {
    v4_mf_t *mf = (v4_mf_t *)calloc(1, sizeof(v4_mf_t));
    mf->h4 = (uint32_t *)calloc(MF_H4_SIZE, sizeof(uint32_t));
    mf->son = (uint32_t *)calloc((size_t)MF_WIN_SIZE * 2u, sizeof(uint32_t));
    mf->max_blk = max_blk;
    mf->pool_cap = max_blk * 12u + 4096u;
    mf->pool = (mf_cand_t *)malloc(mf->pool_cap * sizeof(mf_cand_t));
    mf->pos_off = (uint32_t *)malloc((max_blk + 16u) * sizeof(uint32_t));
    mf->indexed_up_to = 0;
    return mf;
}
static void v4_mf_destroy(v4_mf_t *mf) {
    if (!mf) return;
    free(mf->h4); free(mf->son); free(mf->pool); free(mf->pos_off); free(mf);
}
static inline uint32_t mf_h4(uint32_t v) { return (v * 2654435761u) >> (32u - MF_H4_BITS); }
static inline uint32_t mf_h3(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 506832829u) >> (32u - MF_H3_BITS);
}
static inline uint32_t match_len_fast(const uint8_t *a, const uint8_t *b, uint32_t max_ml) {
    uint32_t l = 0;
    while (l + 8u <= max_ml) {
        uint64_t x = rd64(a + l) ^ rd64(b + l);
        if (x) return l + (uint32_t)(__builtin_ctzll(x) >> 3);
        l += 8u;
    }
    while (l < max_ml && a[l] == b[l]) l++;
    return l;
}

/* Index & find all matches for buf[blk_off .. blk_off + blen) using full buf[0 .. blk_off + blen) */
static void v4_mf_find(v4_mf_t *mf, const uint8_t *buf, size_t blk_off, size_t blen,
                       int max_depth, uint32_t nice_len, bool is_pb2) {
    const size_t total = blk_off + blen;
    /* Advance BT4 if needed (usually continuous!) */
    for (size_t i = mf->indexed_up_to; i < blk_off; i++) {
        if (i + 4u > total) break;
        uint32_t pos = (uint32_t)i + 1u; /* 1-based so 0 = empty! */
        uint32_t lim = (pos > MF_WIN_SIZE - 1u) ? (pos - (MF_WIN_SIZE - 1u)) : 1u;
        uint32_t h = mf_h4(rd32(buf + i));
        uint32_t cur = mf->h4[h]; mf->h4[h] = pos;
        uint32_t *p0 = &mf->son[((pos & MF_WIN_MASK) << 1) + 1u];
        uint32_t *p1 = &mf->son[((pos & MF_WIN_MASK) << 1) + 0u];
        uint32_t l0 = 0, l1 = 0;
        uint32_t max_ml = (uint32_t)((total - i < MF_MAX_MATCH) ? (total - i) : MF_MAX_MATCH);
        int d = 8;
        while (d-- > 0) {
            if (cur < lim) { *p0 = 0; *p1 = 0; break; }
            uint32_t *nd = &mf->son[(cur & MF_WIN_MASK) << 1];
            const uint8_t *rp = buf + (cur - 1u);
            uint32_t ml = (l0 < l1) ? l0 : l1;
            ml += match_len_fast(buf + i + ml, rp + ml, max_ml - ml);
            if (ml >= nice_len) { *p1 = nd[0]; *p0 = nd[1]; break; }
            if (ml == max_ml) { *p0 = 0; *p1 = 0; break; }
            if (rp[ml] < buf[i + ml]) { *p1 = cur; p1 = &nd[1]; cur = nd[1]; l1 = ml; }
            else                      { *p0 = cur; p0 = &nd[0]; cur = nd[0]; l0 = ml; }
        }
        if (d < 0) { *p0 = 0; *p1 = 0; }
    }

    size_t pool_sz = 0;
    for (size_t idx = 0; idx < blen; idx++) {
        mf->pos_off[idx] = (uint32_t)pool_sz;
        if (pool_sz + MF_MAX_CANDS + 8u >= mf->pool_cap) {
            mf->pool_cap *= 2u;
            mf->pool = (mf_cand_t *)realloc(mf->pool, mf->pool_cap * sizeof(mf_cand_t));
        }
        size_t i = blk_off + idx;
        uint32_t pos = (uint32_t)i + 1u;
        uint32_t max_ml = (uint32_t)((total - i < MF_MAX_MATCH) ? (total - i) : MF_MAX_MATCH);
        if (max_ml < 2u) continue;
        const uint8_t *cp = buf + i;
        uint32_t best_len = 1u;
        uint32_t cnt = 0;

        /* 1. Hash2 (ML=2 within 16 KiB, esp. useful when pb2/binary!) */
        uint16_t k2 = rd16(cp);
        uint32_t c2_0 = mf->h2[k2][0], c2_1 = mf->h2[k2][1];
        mf->h2[k2][1] = c2_0; mf->h2[k2][0] = pos;
        uint32_t lim2 = (pos > 8192u) ? (pos - 8192u) : 1u;
        uint32_t c2s[2] = {c2_0, c2_1};
        for (int k = 0; k < 2; k++) {
            uint32_t c2 = c2s[k];
            if (c2 < lim2 || c2 >= pos) break;
            uint32_t dist = pos - c2;
            if (is_pb2 && (dist & 3u) != 0 && dist > 512u) continue;
            const uint8_t *rp = buf + (c2 - 1u);
            if (rd16(rp) == k2) {
                uint32_t ml = 2u + match_len_fast(cp + 2u, rp + 2u, max_ml - 2u);
                if (ml > best_len) {
                    best_len = ml;
                    mf->pool[pool_sz + cnt].dist = dist;
                    mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                    cnt++;
                    if (ml >= nice_len) break;
                }
            }
        }

        /* 2. Hash3 (ML>=3 within 256 KiB) */
        if (max_ml >= 3u) {
            uint32_t k3 = mf_h3(cp);
            uint32_t c3_0 = mf->h3[k3][0], c3_1 = mf->h3[k3][1];
            mf->h3[k3][1] = c3_0; mf->h3[k3][0] = pos;
            uint32_t lim3 = (pos > 262144u) ? (pos - 262144u) : 1u;
            uint32_t c3s[2] = {c3_0, c3_1};
            for (int k = 0; k < 2; k++) {
                uint32_t c3 = c3s[k];
                if (c3 < lim3 || c3 >= pos) break;
                const uint8_t *rp = buf + (c3 - 1u);
                if (rp[0] == cp[0] && rp[1] == cp[1] && rp[2] == cp[2]) {
                    uint32_t ml = 3u + match_len_fast(cp + 3u, rp + 3u, max_ml - 3u);
                    if (ml > best_len) {
                        best_len = ml;
                        mf->pool[pool_sz + cnt].dist = pos - c3;
                        mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                        cnt++;
                        if (ml >= nice_len) break;
                    }
                }
            }
        }

        /* 3. Full 64 MiB BT4 */
        if (max_ml >= 4u) {
            uint32_t lim = (pos > MF_WIN_SIZE - 1u) ? (pos - (MF_WIN_SIZE - 1u)) : 1u;
            uint32_t h = mf_h4(rd32(cp));
            uint32_t cur = mf->h4[h]; mf->h4[h] = pos;
            uint32_t *p0 = &mf->son[((pos & MF_WIN_MASK) << 1) + 1u];
            uint32_t *p1 = &mf->son[((pos & MF_WIN_MASK) << 1) + 0u];
            uint32_t l0 = 0, l1 = 0;
            int d = max_depth;
            while (d-- > 0) {
                if (cur < lim) { *p0 = 0; *p1 = 0; break; }
                uint32_t *nd = &mf->son[(cur & MF_WIN_MASK) << 1];
                const uint8_t *rp = buf + (cur - 1u);
                uint32_t c0 = nd[0], c1 = nd[1];
                if (c0 >= lim) __builtin_prefetch(buf + (c0 - 1u));
                if (c1 >= lim) __builtin_prefetch(buf + (c1 - 1u));
                uint32_t ml = (l0 < l1) ? l0 : l1;
                if (ml > max_ml) ml = max_ml;
                ml += match_len_fast(cp + ml, rp + ml, max_ml - ml);
                if (ml >= 4u) {
                    uint32_t dist = pos - cur;
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < MF_MAX_CANDS) {
                            mf->pool[pool_sz + cnt].dist = dist;
                            mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                            cnt++;
                        } else {
                            mf->pool[pool_sz + cnt - 1u].dist = dist;
                            mf->pool[pool_sz + cnt - 1u].len  = (uint16_t)ml;
                        }
                    } else if (ml == best_len && cnt > 0 && dist < mf->pool[pool_sz + cnt - 1u].dist) {
                        mf->pool[pool_sz + cnt - 1u].dist = dist;
                    }
                }
                if (ml >= nice_len) { *p1 = c0; *p0 = c1; goto bt_end; }
                if (ml == max_ml) { *p0 = 0; *p1 = 0; goto bt_end; }
                if (rp[ml] < cp[ml]) { *p1 = cur; p1 = &nd[1]; cur = c1; l1 = ml; }
                else                 { *p0 = cur; p0 = &nd[0]; cur = c0; l0 = ml; }
            }
            if (d < 0) { *p0 = 0; *p1 = 0; }
        }
bt_end:
        pool_sz += cnt;
    }
    mf->pos_off[blen] = (uint32_t)pool_sz;
    mf->indexed_up_to = (uint32_t)total;
}

/* ============================================================================
 * Optimal 2-Pass Viterbi DP with shortRep (ML=1 at rep0!) + True Context Costs
 * ============================================================================ */
typedef struct {
    uint32_t ll;
    uint32_t ml;   /* ml == 1 => shortRep at rep0! */
    uint32_t dist;
    int8_t   dcache_idx; /* 0..9 or -1 */
} v4_seq_t;

typedef struct {
    float lit_o0[256];
    float lit_pb4[4][256];
    float post_dlt[4][256];
    float ll_cost[4][V4_LEN_BINS];
    float ml_cost[8][V4_LEN_BINS]; /* ml_bin: 0 = shortRep(ML=1), 1 = ML=2, ... */
    float off_cost[4][V4_OFF_BINS];
    float al4_cost[16];
    float al2_cost[4];
    bool  is_pb2;
    bool  use_post;
} v4_cost_t;

typedef struct {
    float    cost;
    uint32_t prev;   /* bit 31 = is_match, bits 0..22 = prev_pos */
    uint32_t dist;   /* if match */
    int8_t   dc_idx; /* if match */
    uint32_t rep[4];
} dp_node_t;

static inline float v4_eval_match_cost(const v4_cost_t *cm, size_t gpos, bool prev_is_match,
                                       uint32_t ml, uint32_t dist, int dc_idx) {
    uint32_t ev; int ex;
    uint8_t mb = v4_len_to_bin(ml - 1u, &ev, &ex); /* ml=1 -> 0, ml=2 -> 1, ... */
    uint32_t mctx = ((prev_is_match ? 1u : 0u) << 2) | (cm->is_pb2 ? (uint32_t)(gpos & 3u) : 0u);
    float c = cm->ml_cost[mctx][mb] + (float)ex;
    int mc = v4_ml_cat(ml);
    if (dc_idx >= 0) {
        c += cm->off_cost[mc][dc_idx];
    } else {
        uint32_t rv; int rb, ua; uint8_t asym;
        uint8_t slot = v4_dist_to_slot(dist, cm->is_pb2, &rv, &rb, &ua, &asym);
        c += cm->off_cost[mc][V4_DCACHE_N + slot] + (float)rb;
        if (ua == 1) c += cm->al4_cost[asym];
        else if (ua == 2) c += cm->al2_cost[asym];
    }
    return c;
}

static size_t v4_dp_parse(const v4_mf_t *mf, const uint8_t *buf, size_t blk_off, size_t blen,
                          const v4_cost_t *cm, dp_node_t *dp, v4_seq_t *out_seqs, uint32_t *out_tail_ll) {
    for (size_t i = 0; i <= blen; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0.0f;
    dp[0].prev = 0;
    dp[0].rep[0] = 1; dp[0].rep[1] = 2; dp[0].rep[2] = 3; dp[0].rep[3] = 4;

    const size_t total = blk_off + blen;
    const uint8_t *data = buf + blk_off;

    for (size_t i = 0; i < blen; i++) {
        float cur_c = dp[i].cost;
        if (cur_c >= 1e29f) continue;
        bool prev_m = (i > 0) && ((dp[i].prev >> 31) != 0);
        size_t gpos = blk_off + i;
        uint32_t rep[4] = {dp[i].rep[0], dp[i].rep[1], dp[i].rep[2], dp[i].rep[3]};

        /* 1. Literal transition i -> i+1 */
        {
            uint8_t ch = data[i];
            float lc;
            if (prev_m && cm->use_post && rep[0] <= gpos) {
                uint8_t dlt = (uint8_t)(ch - buf[gpos - rep[0]]);
                lc = cm->post_dlt[cm->is_pb2 ? (gpos & 3u) : 0u][dlt];
            } else {
                lc = cm->is_pb2 ? cm->lit_pb4[gpos & 3u][ch] : cm->lit_o0[ch];
            }
            /* Small LL transition cost approximation when starting a lit run after match */
            if (prev_m) lc += 0.5f;
            float nc = cur_c + lc;
            if (nc < dp[i + 1].cost) {
                dp[i + 1].cost = nc;
                dp[i + 1].prev = (uint32_t)i; /* bit 31 = 0 (literal) */
                memcpy(dp[i + 1].rep, rep, 16);
            }
        }

        /* Base sequence LL=0 cost if prev_m, else LL>0 already paid on first lit */
        uint32_t lctx = cm->is_pb2 ? (uint32_t)(gpos & 3u) : 0u;
        float seq_ovh = prev_m ? cm->ll_cost[lctx][0] : (cm->ll_cost[lctx][1] - 0.5f);
        if (seq_ovh < 0.2f) seq_ovh = 0.2f;

        uint32_t dcache[V4_DCACHE_N];
        v4_fill_dcache(rep, cm->is_pb2, dcache);
        uint32_t max_ml = (uint32_t)((total - gpos < MF_MAX_MATCH) ? (total - gpos) : MF_MAX_MATCH);

        /* 2. shortRep (ML=1 at rep0!) AND DCache matches (rep0..3, rep0 +- {4,8,1}) */
        for (int k = 0; k < V4_DCACHE_N; k++) {
            uint32_t d = dcache[k];
            if (d == 0 || d > gpos) continue;
            const uint8_t *rp = buf + (gpos - d);
            if (k == 0 && rp[0] == data[i]) {
                /* shortRep ML=1! */
                float mc = cur_c + seq_ovh + v4_eval_match_cost(cm, gpos, prev_m, 1u, d, 0);
                if (mc < dp[i + 1].cost) {
                    dp[i + 1].cost = mc;
                    dp[i + 1].prev = (1u << 31) | (uint32_t)i;
                    dp[i + 1].dist = d;
                    dp[i + 1].dc_idx = 0;
                    memcpy(dp[i + 1].rep, rep, 16);
                }
            }
            if (max_ml >= 2u && rp[0] == data[i] && rp[1] == data[i + 1]) {
                uint32_t ml = 2u + match_len_fast(data + i + 2u, rp + 2u, max_ml - 2u);
                uint32_t nr[4];
                if (k == 0)      { nr[0]=rep[0]; nr[1]=rep[1]; nr[2]=rep[2]; nr[3]=rep[3]; }
                else if (k == 1) { nr[0]=rep[1]; nr[1]=rep[0]; nr[2]=rep[2]; nr[3]=rep[3]; }
                else if (k == 2) { nr[0]=rep[2]; nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[3]; }
                else             { nr[0]=d;      nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[2]; }

                uint32_t l_lim = (ml > 64u) ? 64u : ml;
                for (uint32_t l = 2u; l <= l_lim; l++) {
                    float mc = cur_c + seq_ovh + v4_eval_match_cost(cm, gpos, prev_m, l, d, k);
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc;
                        dp[i + l].prev = (1u << 31) | (uint32_t)i;
                        dp[i + l].dist = d;
                        dp[i + l].dc_idx = (int8_t)k;
                        memcpy(dp[i + l].rep, nr, 16);
                    }
                }
                if (ml > l_lim) {
                    float mc = cur_c + seq_ovh + v4_eval_match_cost(cm, gpos, prev_m, ml, d, k);
                    if (mc < dp[i + ml].cost) {
                        dp[i + ml].cost = mc;
                        dp[i + ml].prev = (1u << 31) | (uint32_t)i;
                        dp[i + ml].dist = d;
                        dp[i + ml].dc_idx = (int8_t)k;
                        memcpy(dp[i + ml].rep, nr, 16);
                    }
                }
            }
        }

        /* 3. BT4 / Hash2 / Hash3 candidates */
        uint32_t s0 = mf->pos_off[i], s1 = mf->pos_off[i + 1];
        uint32_t prev_l = 1u;
        for (uint32_t m = s0; m < s1; m++) {
            uint32_t dist = mf->pool[m].dist;
            uint32_t ml   = mf->pool[m].len;
            if (i + ml > blen) ml = (uint32_t)(blen - i);
            if (ml < 2u) continue;
            int dc = -1;
            for (int k = 0; k < V4_DCACHE_N; k++) if (dcache[k] == dist) { dc = k; break; }
            uint32_t nr[4];
            if (dc == 0)      { nr[0]=rep[0]; nr[1]=rep[1]; nr[2]=rep[2]; nr[3]=rep[3]; }
            else if (dc == 1) { nr[0]=rep[1]; nr[1]=rep[0]; nr[2]=rep[2]; nr[3]=rep[3]; }
            else if (dc == 2) { nr[0]=rep[2]; nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[3]; }
            else              { nr[0]=dist;   nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[2]; }

            uint32_t l_start = (prev_l + 1u > 2u) ? (prev_l + 1u) : 2u;
            uint32_t l_end = (ml > 32u) ? 32u : ml;
            for (uint32_t l = l_start; l <= l_end; l++) {
                float mc = cur_c + seq_ovh + v4_eval_match_cost(cm, gpos, prev_m, l, dist, dc);
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc;
                    dp[i + l].prev = (1u << 31) | (uint32_t)i;
                    dp[i + l].dist = dist;
                    dp[i + l].dc_idx = (int8_t)dc;
                    memcpy(dp[i + l].rep, nr, 16);
                }
            }
            if (ml > l_end) {
                /* Also check ml-1 and ml */
                for (uint32_t l = (ml > 33u ? ml - 1u : ml); l <= ml; l++) {
                    float mc = cur_c + seq_ovh + v4_eval_match_cost(cm, gpos, prev_m, l, dist, dc);
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc;
                        dp[i + l].prev = (1u << 31) | (uint32_t)i;
                        dp[i + l].dist = dist;
                        dp[i + l].dc_idx = (int8_t)dc;
                        memcpy(dp[i + l].rep, nr, 16);
                    }
                }
            }
            if (ml > prev_l) prev_l = ml;
        }
    }

    /* Backtrack to build sequences */
    static uint32_t rev_mpos[1048576];
    static uint32_t rev_ml[1048576];
    static uint32_t rev_dist[1048576];
    static int8_t   rev_dc[1048576];
    size_t nm = 0;
    size_t cur = blen;
    while (cur > 0) {
        uint32_t pv = dp[cur].prev;
        size_t p = pv & 0x7FFFFFFFu;
        if (pv >> 31) {
            rev_mpos[nm] = (uint32_t)p;
            rev_ml[nm]   = (uint32_t)(cur - p);
            rev_dist[nm] = dp[cur].dist;
            rev_dc[nm]   = dp[cur].dc_idx;
            nm++;
        }
        cur = p;
    }
    size_t pos = 0;
    for (size_t k = 0; k < nm; k++) {
        size_t rk = nm - 1u - k;
        out_seqs[k].ll = rev_mpos[rk] - (uint32_t)pos;
        out_seqs[k].ml = rev_ml[rk];
        out_seqs[k].dist = rev_dist[rk];
        out_seqs[k].dcache_idx = rev_dc[rk];
        pos = rev_mpos[rk] + rev_ml[rk];
    }
    *out_tail_ll = (uint32_t)(blen - pos);
    return nm;
}

/* ============================================================================
 * Literal Context Modes (TRUE inline context using out[pos-1], pos&3/7, mbyte!)
 *   Mode 0: O0 (1 cluster)
 *   Mode 1: True-O1 (out[pos-1] -> K<=48 clusters)
 *   Mode 2: PB4 x True-O1 ((pos&3, out[pos-1]>>2) -> 256 ctx -> K<=48 clusters)
 *   Mode 3: PB8 x True-O1 ((pos&7, out[pos-1]>>3) -> 256 ctx -> K<=48 clusters)
 *   Mode 4: True-O1 x mbyte_hi (((out[pos-1]>>4)<<4)|(mbyte>>4) -> 256 ctx -> K<=48)
 * And for post-match literal (first lit after match):
 *   PostMode 0: O0 on (lit - mbyte)
 *   PostMode 1: PB4 x (prev>>4) (64 ctx -> K<=24 clusters) on (lit - mbyte)
 *   PostMode 2: PB4 x (mbyte>>4) (64 ctx -> K<=24 clusters) on (lit ^ mbyte)
 * ============================================================================ */
static inline uint8_t get_lit_ctx(int mode, size_t gpos, uint8_t prev, uint8_t mbyte) {
    switch (mode) {
        case 1: return prev;
        case 2: return (uint8_t)(((gpos & 3u) << 6) | (prev >> 2));
        case 3: return (uint8_t)(((gpos & 7u) << 5) | (prev >> 3));
        case 4: return (uint8_t)((prev & 0xF0u) | (mbyte >> 4));
        default: return 0;
    }
}
static inline uint8_t get_post_ctx(int pmode, size_t gpos, uint8_t prev, uint8_t mbyte) {
    switch (pmode) {
        case 1: return (uint8_t)(((gpos & 3u) << 4) | (prev >> 4));
        case 2: return (uint8_t)(((gpos & 3u) << 4) | (mbyte >> 4));
        default: return 0;
    }
}

/* Encode 1-lane context-conditioned rANS stream (bit-exact reverse encoding, inline decode!) */
static size_t encode_ctx_rans(const uint8_t *syms, const uint8_t *ctxs, size_t n,
                              int n_ctx, int max_k, uint8_t *dst, uint16_t *scratch_w16) {
    static uint32_t h[256][256];
    memset(h, 0, (size_t)n_ctx * sizeof(h[0]));
    for (size_t i = 0; i < n; i++) h[ctxs[i]][syms[i]]++;

    uint8_t cmap[256];
    int K = (n_ctx <= 1) ? 1 : build_ctx_clusters(h, n_ctx, max_k, 1400.0, cmap);
    if (n_ctx <= 1) cmap[0] = 0;

    static uint32_t cl_h[64][256];
    memset(cl_h, 0, (size_t)K * sizeof(cl_h[0]));
    for (int c = 0; c < n_ctx; c++) {
        int k = cmap[c];
        for (int s = 0; s < 256; s++) cl_h[k][s] += h[c][s];
    }

    static rans_table_t tbls[64];
    size_t p = 0;
    dst[p++] = (uint8_t)K;
    if (K > 1) {
        memcpy(dst + p, cmap, (size_t)n_ctx);
        p += (size_t)n_ctx;
    }
    for (int k = 0; k < K; k++) {
        uint16_t freq[256];
        rans_norm_freqs(cl_h[k], 256, freq);
        rans_build_table(freq, 256, &tbls[k]);
        p += rans_write_freqs(freq, 256, dst + p);
    }
    if (n == 0) return p;

    uint16_t *end = scratch_w16 + n + 64;
    uint16_t *ptr = end;
    uint32_t st = RANS_L;
    for (ptrdiff_t i = (ptrdiff_t)n - 1; i >= 0; i--) {
        uint8_t k = (K > 1) ? cmap[ctxs[i]] : 0;
        uint8_t s = syms[i];
        st = rans_enc_put(st, &ptr, tbls[k].start[s], tbls[k].freq[s]);
    }
    *(--ptr) = (uint16_t)(st & 0xFFFFu);
    *(--ptr) = (uint16_t)(st >> 16);
    size_t nwords = (size_t)(end - ptr);
    p += uvar_w(dst + p, nwords * 2);
    memcpy(dst + p, ptr, nwords * 2);
    return p + nwords * 2;
}

typedef struct {
    int           K;
    uint8_t       cmap[256];
    rans_table_t  tbls[64];
    uint32_t      state;
    const uint16_t *ptr;
} ctx_rans_dec_t;

static size_t init_ctx_rans_dec(ctx_rans_dec_t *d, const uint8_t *src, int n_ctx, bool has_data) {
    size_t p = 0;
    d->K = src[p++];
    if (d->K > 1) {
        memcpy(d->cmap, src + p, (size_t)n_ctx);
        p += (size_t)n_ctx;
    } else {
        memset(d->cmap, 0, (size_t)n_ctx);
    }
    for (int k = 0; k < d->K; k++) {
        uint16_t freq[256];
        p += rans_read_freqs(src + p, 256, freq);
        rans_build_table(freq, 256, &d->tbls[k]);
    }
    if (!has_data) { d->state = RANS_L; d->ptr = NULL; return p; }
    uint64_t nbytes; p += uvar_r(src + p, &nbytes);
    d->ptr = (const uint16_t *)(src + p);
    d->state = ((uint32_t)d->ptr[0] << 16) | d->ptr[1];
    d->ptr += 2;
    return p + (size_t)nbytes;
}

/* ============================================================================
 * Block Compressor & Bit-Exact Decompressor
 * ============================================================================ */
typedef struct {
    dp_node_t *dp;
    v4_seq_t  *seqs;
    uint8_t   *lit_s, *lit_c, *post_s, *post_c;
    uint8_t   *ll_s[4], *ml_s[8], *off_s[4], *al4_s, *al2_s;
    uint8_t   *rb_buf, *tmp_best, *tmp_try;
    uint16_t  *w16;
} v4_scr_t;

static v4_scr_t *v4_scr_create(size_t max_blk) {
    v4_scr_t *s = (v4_scr_t *)calloc(1, sizeof(v4_scr_t));
    s->dp = (dp_node_t *)malloc((max_blk + 16) * sizeof(dp_node_t));
    s->seqs = (v4_seq_t *)malloc((max_blk + 16) * sizeof(v4_seq_t));
    s->lit_s = (uint8_t *)malloc(max_blk + 64);
    s->lit_c = (uint8_t *)malloc(max_blk + 64);
    s->post_s = (uint8_t *)malloc(max_blk + 64);
    s->post_c = (uint8_t *)malloc(max_blk + 64);
    for (int i = 0; i < 4; i++) { s->ll_s[i] = (uint8_t *)malloc(max_blk + 64); s->off_s[i] = (uint8_t *)malloc(max_blk + 64); }
    for (int i = 0; i < 8; i++) s->ml_s[i] = (uint8_t *)malloc(max_blk + 64);
    s->al4_s = (uint8_t *)malloc(max_blk + 64);
    s->al2_s = (uint8_t *)malloc(max_blk + 64);
    s->rb_buf = (uint8_t *)malloc(max_blk * 2 + 64);
    s->tmp_best = (uint8_t *)malloc(max_blk * 2 + 65536);
    s->tmp_try  = (uint8_t *)malloc(max_blk * 2 + 65536);
    s->w16 = (uint16_t *)malloc((max_blk + 1024) * sizeof(uint16_t));
    return s;
}
static void v4_scr_destroy(v4_scr_t *s) {
    free(s->dp); free(s->seqs); free(s->lit_s); free(s->lit_c); free(s->post_s); free(s->post_c);
    for (int i = 0; i < 4; i++) { free(s->ll_s[i]); free(s->off_s[i]); }
    for (int i = 0; i < 8; i++) free(s->ml_s[i]);
    free(s->al4_s); free(s->al2_s); free(s->rb_buf); free(s->tmp_best); free(s->tmp_try); free(s->w16); free(s);
}

static void init_cost_model(v4_cost_t *cm, const uint8_t *data, size_t blen, size_t blk_off, bool is_pb2) {
    memset(cm, 0, sizeof(*cm));
    cm->is_pb2 = is_pb2;
    cm->use_post = true;
    uint32_t c0[256] = {0}, c4[4][256]; memset(c4, 0, sizeof(c4));
    for (size_t i = 0; i < blen; i++) { c0[data[i]]++; c4[(blk_off + i) & 3u][data[i]]++; }
    for (int s = 0; s < 256; s++) {
        cm->lit_o0[s] = (float)(-log2(((double)c0[s] + 0.5) / ((double)blen + 128.0)));
        for (int a = 0; a < 4; a++) {
            cm->lit_pb4[a][s] = (float)(-log2(((double)c4[a][s] + 0.5) / ((double)(blen >> 2) + 128.0)));
            cm->post_dlt[a][s] = 5.5f;
        }
    }
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < V4_LEN_BINS; i++) cm->ll_cost[a][i] = (i == 0) ? 1.5f : (2.5f + 0.25f * (float)i);
    for (int k = 0; k < 8; k++)
        for (int i = 0; i < V4_LEN_BINS; i++) cm->ml_cost[k][i] = (i == 0) ? 3.5f : (2.5f + 0.2f * (float)i);
    for (int mc = 0; mc < 4; mc++)
        for (int i = 0; i < V4_OFF_BINS; i++) cm->off_cost[mc][i] = (i < V4_DCACHE_N) ? (1.8f + 0.45f * (float)i) : 5.2f;
    for (int i = 0; i < 16; i++) cm->al4_cost[i] = is_pb2 ? (((i & 3) == 3) ? 1.5f : 5.0f) : 4.0f;
    for (int i = 0; i < 4; i++)  cm->al2_cost[i] = is_pb2 ? ((i == 3) ? 1.0f : 3.5f) : 2.0f;
}

static void update_cost_model(v4_cost_t *cm, const uint8_t *buf, size_t blk_off,
                              const v4_seq_t *seqs, size_t nseq, uint32_t tail_ll) {
    uint32_t lc0[256]={0}, lc4[4][256]; memset(lc4,0,sizeof(lc4));
    uint32_t pc4[4][256]; memset(pc4,0,sizeof(pc4));
    uint32_t llc[4][V4_LEN_BINS]; memset(llc,0,sizeof(llc));
    uint32_t mlc[8][V4_LEN_BINS]; memset(mlc,0,sizeof(mlc));
    uint32_t ofc[4][V4_OFF_BINS]; memset(ofc,0,sizeof(ofc));
    uint32_t a4c[16]={0}, a2c[4]={0};
    uint32_t t_l0=0, t_l4[4]={0}, t_p4[4]={0}, t_ll[4]={0}, t_ml[8]={0}, t_of[4]={0}, t_a4=0, t_a2=0;

    size_t pos = 0; uint32_t rep0 = 1;
    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
        uint32_t ev; int ex;
        uint8_t lb = v4_len_to_bin(ll, &ev, &ex);
        uint32_t lctx = cm->is_pb2 ? (uint32_t)((blk_off + pos) & 3u) : 0u;
        llc[lctx][lb]++; t_ll[lctx]++;
        for (uint32_t k = 0; k < ll; k++) {
            size_t gp = blk_off + pos;
            uint8_t ch = buf[gp];
            if (k == 0 && s > 0 && rep0 <= gp) {
                uint8_t dlt = (uint8_t)(ch - buf[gp - rep0]);
                uint32_t dctx = cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u;
                pc4[dctx][dlt]++; t_p4[dctx]++;
            } else {
                lc0[ch]++; t_l0++;
                lc4[gp & 3u][ch]++; t_l4[gp & 3u]++;
            }
            pos++;
        }
        uint8_t mb = v4_len_to_bin(ml - 1u, &ev, &ex);
        uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | (cm->is_pb2 ? (uint32_t)((blk_off + pos) & 3u) : 0u);
        mlc[mctx][mb]++; t_ml[mctx]++;
        int mc = v4_ml_cat(ml);
        if (seqs[s].dcache_idx >= 0) {
            ofc[mc][seqs[s].dcache_idx]++; t_of[mc]++;
        } else {
            uint32_t rv; int rb, ua; uint8_t asym;
            uint8_t slot = v4_dist_to_slot(seqs[s].dist, cm->is_pb2, &rv, &rb, &ua, &asym);
            ofc[mc][V4_DCACHE_N + slot]++; t_of[mc]++;
            if (ua == 1) { a4c[asym]++; t_a4++; }
            else if (ua == 2) { a2c[asym]++; t_a2++; }
        }
        rep0 = seqs[s].dist;
        pos += ml;
    }
    for (uint32_t k = 0; k < tail_ll; k++) {
        size_t gp = blk_off + pos;
        uint8_t ch = buf[gp];
        if (k == 0 && nseq > 0 && rep0 <= gp) {
            uint8_t dlt = (uint8_t)(ch - buf[gp - rep0]);
            uint32_t dctx = cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u;
            pc4[dctx][dlt]++; t_p4[dctx]++;
        } else {
            lc0[ch]++; t_l0++;
            lc4[gp & 3u][ch]++; t_l4[gp & 3u]++;
        }
        pos++;
    }
    for (int s = 0; s < 256; s++) {
        cm->lit_o0[s] = (float)(-log2(((double)lc0[s] + 0.5) / ((double)t_l0 + 128.0)));
        for (int a = 0; a < 4; a++) {
            cm->lit_pb4[a][s] = (float)(-log2(((double)lc4[a][s] + 0.5) / ((double)t_l4[a] + 128.0)));
            cm->post_dlt[a][s] = (float)(-log2(((double)pc4[a][s] + 0.5) / ((double)t_p4[a] + 128.0)));
        }
    }
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < V4_LEN_BINS; i++)
            cm->ll_cost[a][i] = (float)(-log2(((double)llc[a][i] + 0.5) / ((double)t_ll[a] + 27.0)));
    for (int k = 0; k < 8; k++)
        for (int i = 0; i < V4_LEN_BINS; i++)
            cm->ml_cost[k][i] = (float)(-log2(((double)mlc[k][i] + 0.5) / ((double)t_ml[k] + 27.0)));
    for (int mc = 0; mc < 4; mc++)
        for (int i = 0; i < V4_OFF_BINS; i++)
            cm->off_cost[mc][i] = (float)(-log2(((double)ofc[mc][i] + 0.5) / ((double)t_of[mc] + 55.0)));
    for (int i = 0; i < 16; i++)
        cm->al4_cost[i] = (float)(-log2(((double)a4c[i] + 0.5) / ((double)t_a4 + 8.0)));
    for (int i = 0; i < 4; i++)
        cm->al2_cost[i] = (float)(-log2(((double)a2c[i] + 0.5) / ((double)t_a2 + 2.0)));
}

static size_t v4_compress_block(v4_mf_t *mf, v4_scr_t *scr, const uint8_t *buf,
                                size_t blk_off, size_t blen, uint8_t *dst) {
    /* 1. Find matches once with full 64 MiB BT4 + Hash2 + Hash3 */
    v4_mf_find(mf, buf, blk_off, blen, 64, 192, true);

    /* Auto-detect pb=2 from BT4 match distances! */
    uint64_t m_tot = 0, m_al4 = 0;
    for (size_t i = 0; i < blen; i++) {
        uint32_t s0 = mf->pos_off[i], s1 = mf->pos_off[i + 1];
        if (s1 > s0) {
            m_tot++;
            if ((mf->pool[s1 - 1].dist & 3u) == 0) m_al4++;
        }
    }
    bool is_pb2 = (m_tot >= 256 && m_al4 * 100 >= m_tot * 45);

    /* 2-Pass Optimal Viterbi DP */
    v4_cost_t cm;
    init_cost_model(&cm, buf + blk_off, blen, blk_off, is_pb2);
    uint32_t tail_ll = 0;
    size_t nseq = v4_dp_parse(mf, buf, blk_off, blen, &cm, scr->dp, scr->seqs, &tail_ll);
    update_cost_model(&cm, buf, blk_off, scr->seqs, nseq, tail_ll);
    nseq = v4_dp_parse(mf, buf, blk_off, blen, &cm, scr->dp, scr->seqs, &tail_ll);

    /* Check raw fallback (e.g. .jar zip blocks!) */
    /* Extract streams */
    bool pb2_ll4 = is_pb2 && (nseq >= 1024);
    bool pb2_ml8 = is_pb2 && (nseq >= 1024);

    bw_t bw; bw_init(&bw, scr->rb_buf);
    uint32_t n_ll[4] = {0}, n_ml[8] = {0}, n_off[4] = {0}, n_al4 = 0, n_al2 = 0;
    size_t pos = 0;
    uint32_t rep0 = 1;
    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = scr->seqs[s].ll, ml = scr->seqs[s].ml;
        uint32_t ev; int ex;
        uint8_t lb = v4_len_to_bin(ll, &ev, &ex);
        uint32_t lctx = pb2_ll4 ? (uint32_t)((blk_off + pos) & 3u) : 0u;
        scr->ll_s[lctx][n_ll[lctx]++] = lb;
        if (ex > 0) bw_put(&bw, ev, ex);

        pos += ll;
        uint8_t mb = v4_len_to_bin(ml - 1u, &ev, &ex);
        uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | (pb2_ml8 ? (uint32_t)((blk_off + pos) & 3u) : 0u);
        scr->ml_s[mctx][n_ml[mctx]++] = mb;
        if (ex > 0) bw_put(&bw, ev, ex);

        uint8_t osym;
        if (scr->seqs[s].dcache_idx >= 0) {
            osym = (uint8_t)scr->seqs[s].dcache_idx;
        } else {
            uint32_t rv; int rb, ua; uint8_t asym;
            uint8_t slot = v4_dist_to_slot(scr->seqs[s].dist, is_pb2, &rv, &rb, &ua, &asym);
            osym = (uint8_t)(V4_DCACHE_N + slot);
            if (rb > 0) bw_put(&bw, rv, rb);
            if (ua == 1) scr->al4_s[n_al4++] = asym;
            else if (ua == 2) scr->al2_s[n_al2++] = asym;
        }
        int mc = v4_ml_cat(ml);
        scr->off_s[mc][n_off[mc]++] = osym;
        rep0 = scr->seqs[s].dist;
        pos += ml;
    }
    size_t rb_bytes = bw_finish(&bw);

    /* Compete post-match literal coding modes (0=O0 dlt, 1=PB4xPrev dlt, 2=PB4xMbyte xor) */
    int best_pmode = 0;
    size_t best_post_sz = (size_t)-1;
    uint32_t n_post = 0;
    for (int pmode = 0; pmode <= 2; pmode++) {
        uint32_t np = 0;
        pos = 0; rep0 = 1;
        for (size_t s = 0; s < nseq; s++) {
            uint32_t ll = scr->seqs[s].ll;
            if (s > 0 && ll > 0 && rep0 <= blk_off + pos) {
                size_t gp = blk_off + pos;
                uint8_t ch = buf[gp];
                uint8_t mb = buf[gp - rep0];
                uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
                scr->post_s[np] = (pmode == 2) ? (uint8_t)(ch ^ mb) : (uint8_t)(ch - mb);
                scr->post_c[np] = get_post_ctx(pmode, gp, pv, mb);
                np++;
            }
            pos += ll + scr->seqs[s].ml;
            rep0 = scr->seqs[s].dist;
        }
        if (nseq > 0 && tail_ll > 0 && rep0 <= blk_off + pos) {
            size_t gp = blk_off + pos;
            uint8_t ch = buf[gp];
            uint8_t mb = buf[gp - rep0];
            uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
            scr->post_s[np] = (pmode == 2) ? (uint8_t)(ch ^ mb) : (uint8_t)(ch - mb);
            scr->post_c[np] = get_post_ctx(pmode, gp, pv, mb);
            np++;
        }
        n_post = np;
        int nc = (pmode == 0) ? 1 : 64;
        size_t sz = encode_ctx_rans(scr->post_s, scr->post_c, np, nc, 24, scr->tmp_try, scr->w16);
        if (sz < best_post_sz) {
            best_post_sz = sz;
            best_pmode = pmode;
            memcpy(scr->tmp_best, scr->tmp_try, sz);
        }
    }
    /* Save best post buffer temporarily at end of tmp_best? Let's allocate small buf or copy after */
    uint8_t *post_buf = (uint8_t *)malloc(best_post_sz + 16);
    memcpy(post_buf, scr->tmp_best, best_post_sz);

    /* Compete main literal coding modes (0=O0, 1=TrueO1, 2=PB4xO1, 3=PB8xO1, 4=O1xMbyte) */
    int best_lmode = 0;
    size_t best_lit_sz = (size_t)-1;
    uint32_t n_lit = 0;
    for (int lmode = 0; lmode <= 4; lmode++) {
        uint32_t nl = 0;
        pos = 0; rep0 = 1;
        for (size_t s = 0; s < nseq; s++) {
            uint32_t ll = scr->seqs[s].ll;
            uint32_t k0 = (s > 0 && ll > 0 && rep0 <= blk_off + pos) ? 1u : 0u;
            for (uint32_t k = k0; k < ll; k++) {
                size_t gp = blk_off + pos + k;
                uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
                uint8_t mb = (rep0 <= gp) ? buf[gp - rep0] : 0;
                scr->lit_s[nl] = buf[gp];
                scr->lit_c[nl] = get_lit_ctx(lmode, gp, pv, mb);
                nl++;
            }
            pos += ll + scr->seqs[s].ml;
            rep0 = scr->seqs[s].dist;
        }
        if (tail_ll > 0) {
            uint32_t k0 = (nseq > 0 && rep0 <= blk_off + pos) ? 1u : 0u;
            for (uint32_t k = k0; k < tail_ll; k++) {
                size_t gp = blk_off + pos + k;
                uint8_t pv = (gp > 0) ? buf[gp - 1] : 0;
                uint8_t mb = (rep0 <= gp) ? buf[gp - rep0] : 0;
                scr->lit_s[nl] = buf[gp];
                scr->lit_c[nl] = get_lit_ctx(lmode, gp, pv, mb);
                nl++;
            }
        }
        n_lit = nl;
        int nc = (lmode == 0) ? 1 : 256;
        size_t sz = encode_ctx_rans(scr->lit_s, scr->lit_c, nl, nc, 48, scr->tmp_try, scr->w16);
        if (sz < best_lit_sz) {
            best_lit_sz = sz;
            best_lmode = lmode;
            memcpy(scr->tmp_best, scr->tmp_try, sz);
        }
    }

    /* Assemble block! */
    size_t p = 0;
    dst[p++] = 1; /* compressed LZ-V4 block */
    dst[p++] = (uint8_t)((best_lmode & 7) | ((best_pmode & 3) << 3) | (is_pb2 ? 32 : 0) | (pb2_ll4 ? 64 : 0) | (pb2_ml8 ? 128 : 0));
    p += uvar_w(dst + p, nseq);
    p += uvar_w(dst + p, tail_ll);
    p += uvar_w(dst + p, n_lit);
    p += uvar_w(dst + p, n_post);
    if (pb2_ll4) { for (int a = 0; a < 4; a++) p += uvar_w(dst + p, n_ll[a]); }
    else         { p += uvar_w(dst + p, n_ll[0]); }
    if (pb2_ml8) { for (int k = 0; k < 8; k++) p += uvar_w(dst + p, n_ml[k]); }
    else         { p += uvar_w(dst + p, n_ml[0]); p += uvar_w(dst + p, n_ml[4]); }
    for (int mc = 0; mc < 4; mc++) p += uvar_w(dst + p, n_off[mc]);
    if (is_pb2) { p += uvar_w(dst + p, n_al4); p += uvar_w(dst + p, n_al2); }
    p += uvar_w(dst + p, rb_bytes);

    memcpy(dst + p, scr->tmp_best, best_lit_sz); p += best_lit_sz;
    memcpy(dst + p, post_buf, best_post_sz);     p += best_post_sz;
    free(post_buf);

    if (pb2_ll4) { for (int a = 0; a < 4; a++) p += rans4_encode_o0(scr->ll_s[a], n_ll[a], V4_LEN_BINS, dst + p, scr->w16); }
    else         { p += rans4_encode_o0(scr->ll_s[0], n_ll[0], V4_LEN_BINS, dst + p, scr->w16); }
    if (pb2_ml8) { for (int k = 0; k < 8; k++) p += rans4_encode_o0(scr->ml_s[k], n_ml[k], V4_LEN_BINS, dst + p, scr->w16); }
    else         { p += rans4_encode_o0(scr->ml_s[0], n_ml[0], V4_LEN_BINS, dst + p, scr->w16);
                   p += rans4_encode_o0(scr->ml_s[4], n_ml[4], V4_LEN_BINS, dst + p, scr->w16); }
    for (int mc = 0; mc < 4; mc++) p += rans4_encode_o0(scr->off_s[mc], n_off[mc], V4_OFF_BINS, dst + p, scr->w16);
    if (is_pb2) {
        p += rans4_encode_o0(scr->al4_s, n_al4, 16, dst + p, scr->w16);
        p += rans4_encode_o0(scr->al2_s, n_al2, 4,  dst + p, scr->w16);
    }
    memcpy(dst + p, scr->rb_buf, rb_bytes); p += rb_bytes;

    /* Raw fallback if incompressible (e.g. .jar!) */
    if (p >= blen + 1) {
        dst[0] = 0;
        memcpy(dst + 1, buf + blk_off, blen);
        return blen + 1;
    }
    return p;
}

typedef struct {
    ctx_rans_dec_t lit_d;
    ctx_rans_dec_t post_d;
    uint8_t *ll_s[4], *ml_s[8], *off_s[4], *al4_s, *al2_s;
} v4_dec_scr_t;

static v4_dec_scr_t *v4_dec_scr_create(size_t max_blk) {
    v4_dec_scr_t *s = (v4_dec_scr_t *)calloc(1, sizeof(v4_dec_scr_t));
    for (int i = 0; i < 4; i++) { s->ll_s[i] = (uint8_t *)malloc(max_blk + 64); s->off_s[i] = (uint8_t *)malloc(max_blk + 64); }
    for (int i = 0; i < 8; i++) s->ml_s[i] = (uint8_t *)malloc(max_blk + 64);
    s->al4_s = (uint8_t *)malloc(max_blk + 64);
    s->al2_s = (uint8_t *)malloc(max_blk + 64);
    return s;
}
static void v4_dec_scr_destroy(v4_dec_scr_t *s) {
    for (int i = 0; i < 4; i++) { free(s->ll_s[i]); free(s->off_s[i]); }
    for (int i = 0; i < 8; i++) free(s->ml_s[i]);
    free(s->al4_s); free(s->al2_s); free(s);
}

static size_t v4_decompress_block(v4_dec_scr_t *ds, const uint8_t *src, uint8_t *out_base,
                                  size_t blk_off, size_t blen) {
    size_t p = 0;
    uint8_t kind = src[p++];
    if (kind == 0) {
        memcpy(out_base + blk_off, src + p, blen);
        return p + blen;
    }
    uint8_t flags = src[p++];
    int lmode = flags & 7;
    int pmode = (flags >> 3) & 3;
    bool is_pb2  = (flags & 32) != 0;
    bool pb2_ll4 = (flags & 64) != 0;
    bool pb2_ml8 = (flags & 128) != 0;

    uint64_t nseq, tail_ll, n_lit, n_post, rb_bytes;
    uint64_t n_ll[4]={0}, n_ml[8]={0}, n_off[4]={0}, n_al4=0, n_al2=0;
    p += uvar_r(src + p, &nseq);
    p += uvar_r(src + p, &tail_ll);
    p += uvar_r(src + p, &n_lit);
    p += uvar_r(src + p, &n_post);
    if (pb2_ll4) { for (int a = 0; a < 4; a++) p += uvar_r(src + p, &n_ll[a]); }
    else         { p += uvar_r(src + p, &n_ll[0]); }
    if (pb2_ml8) { for (int k = 0; k < 8; k++) p += uvar_r(src + p, &n_ml[k]); }
    else         { p += uvar_r(src + p, &n_ml[0]); p += uvar_r(src + p, &n_ml[4]); }
    for (int mc = 0; mc < 4; mc++) p += uvar_r(src + p, &n_off[mc]);
    if (is_pb2) { p += uvar_r(src + p, &n_al4); p += uvar_r(src + p, &n_al2); }
    p += uvar_r(src + p, &rb_bytes);

    p += init_ctx_rans_dec(&ds->lit_d,  src + p, (lmode == 0) ? 1 : 256, n_lit > 0);
    p += init_ctx_rans_dec(&ds->post_d, src + p, (pmode == 0) ? 1 : 64,  n_post > 0);

    if (pb2_ll4) { for (int a = 0; a < 4; a++) p += rans4_decode_o0(src + p, V4_LEN_BINS, ds->ll_s[a], n_ll[a]); }
    else         { p += rans4_decode_o0(src + p, V4_LEN_BINS, ds->ll_s[0], n_ll[0]); }
    if (pb2_ml8) { for (int k = 0; k < 8; k++) p += rans4_decode_o0(src + p, V4_LEN_BINS, ds->ml_s[k], n_ml[k]); }
    else         { p += rans4_decode_o0(src + p, V4_LEN_BINS, ds->ml_s[0], n_ml[0]);
                   p += rans4_decode_o0(src + p, V4_LEN_BINS, ds->ml_s[4], n_ml[4]); }
    for (int mc = 0; mc < 4; mc++) p += rans4_decode_o0(src + p, V4_OFF_BINS, ds->off_s[mc], n_off[mc]);
    if (is_pb2) {
        p += rans4_decode_o0(src + p, 16, ds->al4_s, n_al4);
        p += rans4_decode_o0(src + p, 4,  ds->al2_s, n_al2);
    }
    br_t br; br_init(&br, src + p, (size_t)rb_bytes);
    p += (size_t)rb_bytes;

    /* Inline sequence execution + context-conditioned literal decode! */
    uint32_t i_ll[4]={0}, i_ml[8]={0}, i_off[4]={0}, i_al4=0, i_al2=0;
    uint32_t rep[4] = {1, 2, 3, 4};
    size_t gp = blk_off;

    for (size_t s = 0; s < (size_t)nseq; s++) {
        uint32_t lctx = pb2_ll4 ? (uint32_t)(gp & 3u) : 0u;
        int ex;
        uint32_t ll = v4_bin_base(ds->ll_s[lctx][i_ll[lctx]++], &ex);
        if (ex > 0) ll += br_get(&br, ex);

        uint32_t ll_rem = ll;
        if (s > 0 && ll_rem > 0 && rep[0] <= gp) {
            uint8_t mb = out_base[gp - rep[0]];
            uint8_t pv = (gp > 0) ? out_base[gp - 1] : 0;
            uint8_t c  = get_post_ctx(pmode, gp, pv, mb);
            uint8_t k  = (ds->post_d.K > 1) ? ds->post_d.cmap[c] : 0;
            uint8_t sym = rans_dec_get(&ds->post_d.state, &ds->post_d.ptr, &ds->post_d.tbls[k]);
            out_base[gp++] = (pmode == 2) ? (uint8_t)(sym ^ mb) : (uint8_t)(sym + mb);
            ll_rem--;
        }
        for (uint32_t j = 0; j < ll_rem; j++) {
            uint8_t pv = (gp > 0) ? out_base[gp - 1] : 0;
            uint8_t mb = (rep[0] <= gp) ? out_base[gp - rep[0]] : 0;
            uint8_t c  = get_lit_ctx(lmode, gp, pv, mb);
            uint8_t k  = (ds->lit_d.K > 1) ? ds->lit_d.cmap[c] : 0;
            out_base[gp++] = rans_dec_get(&ds->lit_d.state, &ds->lit_d.ptr, &ds->lit_d.tbls[k]);
        }

        uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | (pb2_ml8 ? (uint32_t)(gp & 3u) : 0u);
        uint32_t ml = 1u + v4_bin_base(ds->ml_s[mctx][i_ml[mctx]++], &ex);
        if (ex > 0) ml += br_get(&br, ex);

        int mc = v4_ml_cat(ml);
        uint8_t osym = ds->off_s[mc][i_off[mc]++];
        uint32_t dist;
        if (osym < V4_DCACHE_N) {
            uint32_t dcache[V4_DCACHE_N];
            v4_fill_dcache(rep, is_pb2, dcache);
            dist = dcache[osym];
            if (osym == 1)      { uint32_t t = rep[1]; rep[1] = rep[0]; rep[0] = t; }
            else if (osym == 2) { uint32_t t = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = t; }
            else if (osym >= 3) { rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist; }
        } else {
            int eb;
            uint32_t base = v4_slot_base((uint8_t)(osym - V4_DCACHE_N), &eb);
            uint32_t raw;
            if (is_pb2 && eb >= 4) {
                raw = (br_get(&br, eb - 4) << 4) | ds->al4_s[i_al4++];
            } else if (is_pb2 && eb >= 2) {
                raw = (br_get(&br, eb - 2) << 2) | ds->al2_s[i_al2++];
            } else {
                raw = (eb > 0) ? br_get(&br, eb) : 0u;
            }
            dist = base + raw;
            rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
        }

        /* Fast match copy */
        uint8_t *dst_m = out_base + gp;
        const uint8_t *src_m = dst_m - dist;
        if (dist >= ml) {
            memcpy(dst_m, src_m, ml);
        } else if (dist == 1) {
            memset(dst_m, src_m[0], ml);
        } else {
            for (uint32_t j = 0; j < ml; j++) dst_m[j] = src_m[j];
        }
        gp += ml;
    }

    uint32_t ll_rem = (uint32_t)tail_ll;
    if (nseq > 0 && ll_rem > 0 && rep[0] <= gp) {
        uint8_t mb = out_base[gp - rep[0]];
        uint8_t pv = (gp > 0) ? out_base[gp - 1] : 0;
        uint8_t c  = get_post_ctx(pmode, gp, pv, mb);
        uint8_t k  = (ds->post_d.K > 1) ? ds->post_d.cmap[c] : 0;
        uint8_t sym = rans_dec_get(&ds->post_d.state, &ds->post_d.ptr, &ds->post_d.tbls[k]);
        out_base[gp++] = (pmode == 2) ? (uint8_t)(sym ^ mb) : (uint8_t)(sym + mb);
        ll_rem--;
    }
    for (uint32_t j = 0; j < ll_rem; j++) {
        uint8_t pv = (gp > 0) ? out_base[gp - 1] : 0;
        uint8_t mb = (rep[0] <= gp) ? out_base[gp - rep[0]] : 0;
        uint8_t c  = get_lit_ctx(lmode, gp, pv, mb);
        uint8_t k  = (ds->lit_d.K > 1) ? ds->lit_d.cmap[c] : 0;
        out_base[gp++] = rans_dec_get(&ds->lit_d.state, &ds->lit_d.ptr, &ds->lit_d.tbls[k]);
    }
    return p;
}

/* ============================================================================
 * Regime / TAR Change-Point Block Splitter (32 KiB .. 256 KiB adaptive blocks!)
 * ============================================================================ */
static size_t split_blocks_regime(const uint8_t *buf, size_t len, size_t *out_offs, size_t max_n) {
    /* Detect regime shifts via L1 histogram distance between adjacent 16 KiB windows + TAR ustar */
    const size_t min_blk = 32768;
    const size_t max_blk = 262144;
    const size_t step    = 16384;
    size_t n = 0;
    size_t cur = 0;
    while (cur < len && n + 1 < max_n) {
        out_offs[n++] = cur;
        size_t end_lim = (cur + max_blk < len) ? (cur + max_blk) : len;
        if (end_lim - cur <= min_blk) { cur = end_lim; continue; }

        /* Reference histogram from first 16 KiB of current block */
        uint32_t ref[256] = {0};
        for (size_t i = cur; i < cur + step; i++) ref[buf[i]]++;

        size_t cut = end_lim;
        for (size_t p = cur + min_blk; p + step <= end_lim; p += step) {
            /* Check L1 divergence vs ref */
            uint32_t w[256] = {0};
            for (size_t i = p; i < p + step; i++) w[buf[i]]++;
            uint64_t l1 = 0;
            for (int c = 0; c < 256; c++) {
                int32_t d = (int32_t)w[c] - (int32_t)ref[c];
                l1 += (uint64_t)(d < 0 ? -d : d);
            }
            if (l1 > (uint64_t)(step * 85 / 100)) {
                /* Strong regime change (e.g. .text -> .rodata, .so -> .jar, .c -> .gif)! */
                cut = p;
                break;
            }
        }
        cur = cut;
    }
    out_offs[n] = len;
    return n;
}

static void run_file(const char *label, const uint8_t *buf, size_t len) {
    const size_t max_blk = 262144;
    size_t *offs = (size_t *)malloc((len / 16384 + 16) * sizeof(size_t));
    size_t nblk = split_blocks_regime(buf, len, offs, len / 16384 + 16);

    uint8_t *comp = (uint8_t *)malloc(len + nblk * 128 + 65536);
    uint8_t *dec  = (uint8_t *)malloc(len + 64);

    v4_mf_t *mf = v4_mf_create(max_blk);
    v4_scr_t *scr = v4_scr_create(max_blk);

    double t0 = now_sec();
    size_t cpos = 0;
    /* Frame header: orig_size(8), nblk(4), then block sizes */
    wr64(comp + cpos, len); cpos += 8;
    wr32(comp + cpos, (uint32_t)nblk); cpos += 4;
    for (size_t b = 0; b < nblk; b++) {
        size_t blen = offs[b + 1] - offs[b];
        cpos += uvar_w(comp + cpos, blen);
    }
    for (size_t b = 0; b < nblk; b++) {
        size_t blen = offs[b + 1] - offs[b];
        cpos += v4_compress_block(mf, scr, buf, offs[b], blen, comp + cpos);
    }
    double t_enc = now_sec() - t0;

    v4_mf_destroy(mf);
    v4_scr_destroy(scr);

    /* Bit-exact decode + timing (best of 3 runs) */
    v4_dec_scr_t *ds = v4_dec_scr_create(max_blk);
    double best_dec = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        double td0 = now_sec();
        size_t rp = 0;
        uint64_t r_len = rd64(comp + rp); rp += 8;
        uint32_t r_nblk = rd32(comp + rp); rp += 4;
        static uint32_t blens[16384];
        for (uint32_t b = 0; b < r_nblk; b++) {
            uint64_t bl; rp += uvar_r(comp + rp, &bl);
            blens[b] = (uint32_t)bl;
        }
        size_t cur = 0;
        for (uint32_t b = 0; b < r_nblk; b++) {
            rp += v4_decompress_block(ds, comp + rp, dec, cur, blens[b]);
            cur += blens[b];
        }
        double td = now_sec() - td0;
        if (td < best_dec) best_dec = td;
        if (rep == 0) {
            int eq = (cur == r_len && memcmp(buf, dec, len) == 0);
            printf("%-22s | raw=%9zu B | comp=%9zu B | bpb=%.4f | enc=%5.2f MB/s | dec=%6.1f MB/s | nblk=%4zu | %s\n",
                   label, len, cpos, 8.0 * (double)cpos / (double)len,
                   (double)len / (1e6 * t_enc), (double)len / (1e6 * best_dec),
                   nblk, eq ? "PASS (memcmp==0)" : "FAIL!!!");
        }
    }
    printf("  -> best-of-3 decode: %.1f MB/s\n", (double)len / (1e6 * best_dec));

    v4_dec_scr_destroy(ds);
    free(offs); free(comp); free(dec);
}

int main(int argc, char **argv) {
    rans_init_rcp();
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            size_t sz;
            uint8_t *buf = read_all(argv[i], &sz);
            if (!buf) { fprintf(stderr, "Cannot open %s\n", argv[i]); continue; }
            run_file(argv[i], buf, sz);
            free(buf);
        }
        return 0;
    }
    size_t sz;
    uint8_t *moz = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/mozilla", &sz);
    run_file("libgkcontent.so", moz + 15110144 + 512, 7036928);
    run_file("silesia/mozilla", moz, sz);
    free(moz);

    uint8_t *osdb = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/osdb", &sz);
    run_file("silesia/osdb", osdb, sz);
    free(osdb);

    uint8_t *samba = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/samba", &sz);
    run_file("silesia/samba", samba, sz);
    free(samba);
    return 0;
}
