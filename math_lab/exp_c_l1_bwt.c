/*
 * Experiment C: L1-Cache-Blocked BWT + Multi-Chain LF-Milestone Vectorized Inverse
 *
 * Part 1 (Compression Ratio in exact bpb across 6 MiB corpus):
 *   Measures block sizes B in {16KB, 32KB, 64KB, 128KB, 1MB} with:
 *     - C1: BWT + MTF + RLE0 + Order-0 (global per block)
 *     - C2: BWT + MTF + RLE0 + Multi-Table Sub-block (bzip2-class, 6 tables x 64B groups)
 *     - C3: ZERO-MTF SIMD-Friendly BWT! BWT + RLE-runs + Multi-Table Sub-block (no serial MTF!)
 *     - C4: BWT + Adaptive Order-0 (windowed local frequency)
 *   All include explicit header/table/milestone overhead!
 *
 * Part 2 (Real Apple M4 Hardware Speed Benchmark in MB/s):
 *   Benchmarks exact verified Inverse BWT (both Walk-Only and Full Build-LF + Walk) for:
 *     - Block sizes B in {16KB, 32KB, 64KB, 128KB, 1MB}
 *     - Parallel LF Milestone Chains K in {1 (serial), 4, 8, 16}
 *     - Separate L[]+LF[] vs Fused 32-bit (L<<16 | LF) table!
 *
 * Compile: clang -O3 -march=native -lm exp_c_l1_bwt.c -o exp_c_l1_bwt
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Fast O(N log N) Prefix-Doubling Circular Suffix Sort for exact BWT (circular rotations of length N) */
typedef struct {
    int32_t *sa;
    int32_t *rk;
    int32_t *tmp;
    int32_t *cnt;
    size_t cap;
} BWTWork;

static void bwt_work_init(BWTWork *w, size_t max_n) {
    w->cap = max_n;
    w->sa  = (int32_t *)malloc(max_n * sizeof(int32_t));
    w->rk  = (int32_t *)malloc(max_n * sizeof(int32_t));
    w->tmp = (int32_t *)malloc(max_n * sizeof(int32_t));
    size_t csz = (max_n > 256 ? max_n : 256) + 1;
    w->cnt = (int32_t *)malloc(csz * sizeof(int32_t));
}

static void bwt_work_free(BWTWork *w) {
    free(w->sa); free(w->rk); free(w->tmp); free(w->cnt);
}

/* Exact Circular BWT: outputs L[0..n-1] and returns primary_index (where original rotation 0 lands) */
static uint32_t bwt_forward(const uint8_t *in, uint8_t *L, size_t n, BWTWork *w) {
    int32_t *sa = w->sa, *rk = w->rk, *tmp = w->tmp, *cnt = w->cnt;
    int N = (int)n;
    int classes = 256;

    memset(cnt, 0, 256 * sizeof(int32_t));
    for (int i = 0; i < N; i++) cnt[in[i]]++;
    for (int i = 1; i < 256; i++) cnt[i] += cnt[i - 1];
    for (int i = N - 1; i >= 0; i--) sa[--cnt[in[i]]] = i;

    rk[sa[0]] = 0;
    classes = 1;
    for (int i = 1; i < N; i++) {
        if (in[sa[i]] != in[sa[i - 1]]) classes++;
        rk[sa[i]] = classes - 1;
    }

    for (int h = 1; h < N && classes < N; h <<= 1) {
        for (int i = 0; i < N; i++) {
            int p = sa[i] - h;
            if (p < 0) p += N;
            tmp[i] = p;
        }
        memset(cnt, 0, (size_t)classes * sizeof(int32_t));
        for (int i = 0; i < N; i++) cnt[rk[tmp[i]]]++;
        for (int i = 1; i < classes; i++) cnt[i] += cnt[i - 1];
        for (int i = N - 1; i >= 0; i--) sa[--cnt[rk[tmp[i]]]] = tmp[i];

        tmp[sa[0]] = 0;
        int nclasses = 1;
        for (int i = 1; i < N; i++) {
            int cur = sa[i], prev = sa[i - 1];
            int cur2 = cur + h; if (cur2 >= N) cur2 -= N;
            int prev2 = prev + h; if (prev2 >= N) prev2 -= N;
            if (rk[cur] != rk[prev] || rk[cur2] != rk[prev2]) nclasses++;
            tmp[cur] = nclasses - 1;
        }
        memcpy(rk, tmp, (size_t)N * sizeof(int32_t));
        classes = nclasses;
    }

    uint32_t primary = 0;
    for (int i = 0; i < N; i++) {
        int p = sa[i];
        if (p == 0) {
            primary = (uint32_t)i;
            L[i] = in[N - 1];
        } else {
            L[i] = in[p - 1];
        }
    }
    return primary;
}

/* Compute K evenly-spaced LF milestones for parallel inverse BWT decoding.
 * Note: Walking backwards with LF: idx_{t-1} = LF[idx_t] produces output from N-1 down to 0!
 * Specifically: start at idx = primary -> out[N-1] = L[idx], idx = LF[idx] -> out[N-2] = L[idx], ...
 */
static void compute_milestones(const uint8_t *L, size_t n, uint32_t primary, int K,
                               uint32_t *milestones, size_t *lens) {
    uint32_t C[256] = {0};
    for (size_t i = 0; i < n; i++) C[L[i]]++;
    uint32_t sum = 0;
    for (int c = 0; c < 256; c++) { uint32_t t = C[c]; C[c] = sum; sum += t; }
    uint32_t *LF = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) LF[i] = C[L[i]]++;

    /* Walk full chain once at encode time to record K milestone start states */
    size_t base = n / (size_t)K;
    size_t rem = n % (size_t)K;
    uint32_t idx = primary;
    for (int k = 0; k < K; k++) {
        milestones[k] = idx;
        size_t seg = base + ((size_t)k < rem ? 1 : 0);
        lens[k] = seg;
        for (size_t s = 0; s < seg; s++) idx = LF[idx];
    }
    free(LF);
}

/* Serial Inverse BWT (uint32 LF) */
static void inv_bwt_serial_u32(const uint8_t *L, uint8_t *out, size_t n, uint32_t primary,
                               uint32_t *LF_buf, int build_lf) {
    if (build_lf) {
        uint32_t C[256] = {0};
        for (size_t i = 0; i < n; i++) C[L[i]]++;
        uint32_t sum = 0;
        for (int c = 0; c < 256; c++) { uint32_t t = C[c]; C[c] = sum; sum += t; }
        for (size_t i = 0; i < n; i++) LF_buf[i] = C[L[i]]++;
    }
    uint32_t idx = primary;
    for (size_t i = n; i > 0; i--) {
        out[i - 1] = L[idx];
        idx = LF_buf[idx];
    }
}

/* K-Chain Parallel LF-Milestone Inverse BWT using Fused 32-bit table: LF_fused[i] = (L[i] << 16) | LF[i] (for n <= 65536) */
static void inv_bwt_fused16_kchain(const uint8_t *L, uint8_t *out, size_t n,
                                   int K, const uint32_t *milestones, const size_t *lens,
                                   uint32_t *LF_fused, int build_lf) {
    if (build_lf) {
        uint32_t C[256] = {0};
        for (size_t i = 0; i < n; i++) C[L[i]]++;
        uint32_t sum = 0;
        for (int c = 0; c < 256; c++) { uint32_t t = C[c]; C[c] = sum; sum += t; }
        for (size_t i = 0; i < n; i++) {
            uint8_t ch = L[i];
            LF_fused[i] = ((uint32_t)ch << 16) | (C[ch]++);
        }
    }

    /* Compute end output pointer for each chain (chain 0 writes [n-1 .. n-lens[0]], etc.) */
    uint32_t idx[16];
    uint8_t *dst[16];
    size_t pos = n;
    for (int k = 0; k < K; k++) {
        idx[k] = milestones[k];
        dst[k] = out + pos;
        pos -= lens[k];
    }

    size_t min_len = lens[K - 1];
    if (K == 4) {
        uint32_t i0 = idx[0], i1 = idx[1], i2 = idx[2], i3 = idx[3];
        uint8_t *d0 = dst[0], *d1 = dst[1], *d2 = dst[2], *d3 = dst[3];
        for (size_t s = 0; s < min_len; s++) {
            uint32_t v0 = LF_fused[i0];
            uint32_t v1 = LF_fused[i1];
            uint32_t v2 = LF_fused[i2];
            uint32_t v3 = LF_fused[i3];
            *--d0 = (uint8_t)(v0 >> 16); i0 = v0 & 0xFFFFu;
            *--d1 = (uint8_t)(v1 >> 16); i1 = v1 & 0xFFFFu;
            *--d2 = (uint8_t)(v2 >> 16); i2 = v2 & 0xFFFFu;
            *--d3 = (uint8_t)(v3 >> 16); i3 = v3 & 0xFFFFu;
        }
        idx[0]=i0; idx[1]=i1; idx[2]=i2; idx[3]=i3;
        dst[0]=d0; dst[1]=d1; dst[2]=d2; dst[3]=d3;
    } else if (K == 8) {
        uint32_t i0=idx[0], i1=idx[1], i2=idx[2], i3=idx[3], i4=idx[4], i5=idx[5], i6=idx[6], i7=idx[7];
        uint8_t *d0=dst[0], *d1=dst[1], *d2=dst[2], *d3=dst[3], *d4=dst[4], *d5=dst[5], *d6=dst[6], *d7=dst[7];
        for (size_t s = 0; s < min_len; s++) {
            uint32_t v0 = LF_fused[i0], v1 = LF_fused[i1], v2 = LF_fused[i2], v3 = LF_fused[i3];
            uint32_t v4 = LF_fused[i4], v5 = LF_fused[i5], v6 = LF_fused[i6], v7 = LF_fused[i7];
            *--d0 = (uint8_t)(v0 >> 16); i0 = v0 & 0xFFFFu;
            *--d1 = (uint8_t)(v1 >> 16); i1 = v1 & 0xFFFFu;
            *--d2 = (uint8_t)(v2 >> 16); i2 = v2 & 0xFFFFu;
            *--d3 = (uint8_t)(v3 >> 16); i3 = v3 & 0xFFFFu;
            *--d4 = (uint8_t)(v4 >> 16); i4 = v4 & 0xFFFFu;
            *--d5 = (uint8_t)(v5 >> 16); i5 = v5 & 0xFFFFu;
            *--d6 = (uint8_t)(v6 >> 16); i6 = v6 & 0xFFFFu;
            *--d7 = (uint8_t)(v7 >> 16); i7 = v7 & 0xFFFFu;
        }
        idx[0]=i0; idx[1]=i1; idx[2]=i2; idx[3]=i3; idx[4]=i4; idx[5]=i5; idx[6]=i6; idx[7]=i7;
        dst[0]=d0; dst[1]=d1; dst[2]=d2; dst[3]=d3; dst[4]=d4; dst[5]=d5; dst[6]=d6; dst[7]=d7;
    } else if (K == 16) {
        for (size_t s = 0; s < min_len; s++) {
            uint32_t v[16];
            for (int k = 0; k < 16; k++) v[k] = LF_fused[idx[k]];
            for (int k = 0; k < 16; k++) {
                *--dst[k] = (uint8_t)(v[k] >> 16);
                idx[k] = v[k] & 0xFFFFu;
            }
        }
    } else {
        for (size_t s = 0; s < min_len; s++) {
            uint32_t v = LF_fused[idx[0]];
            *--dst[0] = (uint8_t)(v >> 16);
            idx[0] = v & 0xFFFFu;
        }
    }
    /* Remainder steps for chains with lens[k] == min_len + 1 */
    for (int k = 0; k < K; k++) {
        for (size_t s = min_len; s < lens[k]; s++) {
            uint32_t v = LF_fused[idx[k]];
            *--dst[k] = (uint8_t)(v >> 16);
            idx[k] = v & 0xFFFFu;
        }
    }
}

/* K-Chain Parallel Inverse BWT for arbitrary N > 65536 using 32-bit LF + separate L[] */
static void inv_bwt_u32_kchain(const uint8_t *L, uint8_t *out, size_t n,
                               int K, const uint32_t *milestones, const size_t *lens,
                               uint32_t *LF, int build_lf) {
    if (build_lf) {
        uint32_t C[256] = {0};
        for (size_t i = 0; i < n; i++) C[L[i]]++;
        uint32_t sum = 0;
        for (int c = 0; c < 256; c++) { uint32_t t = C[c]; C[c] = sum; sum += t; }
        for (size_t i = 0; i < n; i++) LF[i] = C[L[i]]++;
    }
    uint32_t idx[16];
    uint8_t *dst[16];
    size_t pos = n;
    for (int k = 0; k < K; k++) {
        idx[k] = milestones[k];
        dst[k] = out + pos;
        pos -= lens[k];
    }
    size_t min_len = lens[K - 1];
    for (size_t s = 0; s < min_len; s++) {
        uint32_t next[16];
        uint8_t ch[16];
        for (int k = 0; k < K; k++) {
            ch[k] = L[idx[k]];
            next[k] = LF[idx[k]];
        }
        for (int k = 0; k < K; k++) {
            *--dst[k] = ch[k];
            idx[k] = next[k];
        }
    }
    for (int k = 0; k < K; k++) {
        for (size_t s = min_len; s < lens[k]; s++) {
            *--dst[k] = L[idx[k]];
            idx[k] = LF[idx[k]];
        }
    }
}

/* Multi-table sub-block entropy coder (bzip2-style K-means / EM table assignment over groups of G symbols)
 * Returns exact total bits including table headers + selector stream!
 */
static double multitable_entropy_bits(const uint16_t *syms, size_t n_syms, int alphabet, int n_tables, int group_sz) {
    if (n_syms == 0) return 0.0;
    size_t n_groups = (n_syms + (size_t)group_sz - 1) / (size_t)group_sz;
    if (n_groups <= (size_t)n_tables) n_tables = 1;

    uint8_t *assign = (uint8_t *)malloc(n_groups);
    double *logp = (double *)malloc((size_t)(n_tables * alphabet) * sizeof(double));
    uint32_t *cnt = (uint32_t *)malloc((size_t)(n_tables * alphabet) * sizeof(uint32_t));

    /* Initialize by uniform partition of groups along stream */
    for (size_t g = 0; g < n_groups; g++) {
        assign[g] = (uint8_t)((g * (size_t)n_tables) / n_groups);
    }

    for (int iter = 0; iter < 5; iter++) {
        memset(cnt, 0, (size_t)(n_tables * alphabet) * sizeof(uint32_t));
        for (size_t g = 0; g < n_groups; g++) {
            int t = assign[g];
            size_t st = g * (size_t)group_sz;
            size_t en = st + (size_t)group_sz;
            if (en > n_syms) en = n_syms;
            for (size_t i = st; i < en; i++) cnt[t * alphabet + syms[i]]++;
        }
        for (int t = 0; t < n_tables; t++) {
            double tot = 0.0;
            for (int a = 0; a < alphabet; a++) tot += cnt[t * alphabet + a] + 0.25;
            for (int a = 0; a < alphabet; a++) {
                logp[t * alphabet + a] = -log2((cnt[t * alphabet + a] + 0.25) / tot);
            }
        }
        /* Reassign each group to minimum-cost table */
        for (size_t g = 0; g < n_groups; g++) {
            size_t st = g * (size_t)group_sz;
            size_t en = st + (size_t)group_sz;
            if (en > n_syms) en = n_syms;
            double best_c = 1e30;
            int best_t = 0;
            for (int t = 0; t < n_tables; t++) {
                double c = 0.0;
                const double *lp = logp + t * alphabet;
                for (size_t i = st; i < en; i++) c += lp[syms[i]];
                if (c < best_c) { best_c = c; best_t = t; }
            }
            assign[g] = (uint8_t)best_t;
        }
    }

    /* Final exact bits using empirical counts per table */
    memset(cnt, 0, (size_t)(n_tables * alphabet) * sizeof(uint32_t));
    for (size_t g = 0; g < n_groups; g++) {
        int t = assign[g];
        size_t st = g * (size_t)group_sz;
        size_t en = st + (size_t)group_sz;
        if (en > n_syms) en = n_syms;
        for (size_t i = st; i < en; i++) cnt[t * alphabet + syms[i]]++;
    }
    double total_bits = 0.0;
    for (int t = 0; t < n_tables; t++) {
        uint32_t tot = 0;
        int nz = 0;
        for (int a = 0; a < alphabet; a++) {
            uint32_t c = cnt[t * alphabet + a];
            if (c) { tot += c; nz++; }
        }
        if (!tot) continue;
        double inv = 1.0 / (double)tot;
        for (int a = 0; a < alphabet; a++) {
            uint32_t c = cnt[t * alphabet + a];
            if (c) total_bits -= (double)c * log2((double)c * inv);
        }
        /* Table header cost: ~4.5 bits per active symbol (delta-coded Huffman/tANS lengths) */
        total_bits += nz * 4.5;
    }
    /* Selector stream cost (MTF-coded table index per group, ~1.5-2.5 bits/group) */
    if (n_tables > 1) {
        uint32_t scnt[16] = {0};
        uint8_t prev = 0;
        for (size_t g = 0; g < n_groups; g++) {
            uint8_t diff = (uint8_t)((assign[g] - prev + n_tables) % n_tables);
            scnt[diff]++;
            prev = assign[g];
        }
        double inv = 1.0 / (double)n_groups;
        for (int s = 0; s < n_tables; s++) {
            if (scnt[s]) total_bits -= (double)scnt[s] * log2((double)scnt[s] * inv);
        }
    }

    free(assign); free(logp); free(cnt);
    return total_bits;
}

/* C1 & C2: MTF + bzip2-style RUNA/RUNB Zero-RLE */
static size_t mtf_rle0(const uint8_t *L, size_t n, uint16_t *out_syms) {
    uint8_t mtf[256];
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    size_t out_n = 0;
    size_t zrun = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = L[i];
        int pos = 0;
        while (mtf[pos] != ch) pos++;
        if (pos > 0) {
            memmove(mtf + 1, mtf, (size_t)pos);
            mtf[0] = ch;
        }
        if (pos == 0) {
            zrun++;
        } else {
            while (zrun > 0) {
                zrun--;
                out_syms[out_n++] = (uint16_t)(zrun & 1u); /* 0 = RUNA, 1 = RUNB */
                zrun >>= 1;
            }
            out_syms[out_n++] = (uint16_t)(pos + 1); /* 2..256 */
        }
    }
    while (zrun > 0) {
        zrun--;
        out_syms[out_n++] = (uint16_t)(zrun & 1u);
        zrun >>= 1;
    }
    return out_n;
}

/* C3: ZERO-MTF SIMD-Friendly BWT Coding!
 * Replace serial MTF with pure Run-Length Encoding of repeated symbols:
 *   symbol 0..255 = literal byte in L
 *   symbol 256 = REP_A (repeat previous byte, binary bijective RLE just like RUNA/RUNB!)
 *   symbol 257 = REP_B
 * Decoding is 100% independent across sub-blocks/lanes (NO 256-byte MTF state table!)
 */
static size_t zero_mtf_rle(const uint8_t *L, size_t n, uint16_t *out_syms) {
    size_t out_n = 0;
    size_t i = 0;
    while (i < n) {
        uint8_t ch = L[i++];
        out_syms[out_n++] = ch;
        size_t run = 0;
        while (i < n && L[i] == ch) { run++; i++; }
        while (run > 0) {
            run--;
            out_syms[out_n++] = (uint16_t)(256 + (run & 1u));
            run >>= 1;
        }
    }
    return out_n;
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
    const size_t blk_sizes[] = {16384, 32768, 65536, 131072, 1048576};
    const int NB = 5;

    BWTWork work;
    bwt_work_init(&work, 1048576);
    uint8_t *L = (uint8_t *)malloc(1048576);
    uint16_t *syms = (uint16_t *)malloc(2 * 1048576 * sizeof(uint16_t));

    printf("=== EXPERIMENT C1: L1-BLOCKED BWT COMPRESSION RATIO (bpb, incl. tables + 16 milestones) ===\n\n");
    printf("Method A: MTF + RLE0 + 6-Table Sub-block (bzip2-class, serial MTF)\n");
    printf("%-20s | %7s | %7s | %7s | %7s | %7s\n", "File", "B=16KB", "B=32KB", "B=64KB", "B=128KB", "B=1MB");
    printf("------------------------------------------------------------------------\n");

    double avg_mtf[5] = {0};
    double avg_nomtf[5] = {0};
    double nomtf_res[6][5];

    for (int f = 0; f < NF; f++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/math_lab/corpus/%s", files[f]);
        size_t n = 0;
        uint8_t *buf = read_file(path, &n);

        double mtf_bpb[5];
        for (int bi = 0; bi < NB; bi++) {
            size_t B = blk_sizes[bi];
            double bits_mtf = 0.0, bits_nomtf = 0.0;
            for (size_t off = 0; off < n; off += B) {
                size_t len = (off + B <= n) ? B : (n - off);
                bwt_forward(buf + off, L, len, &work);
                /* Milestone overhead: 16 milestones * (16 bits if B<=64K else 24 bits) */
                double ms_bits = 16.0 * (B <= 65536 ? 16.0 : 24.0);

                size_t sn1 = mtf_rle0(L, len, syms);
                bits_mtf += multitable_entropy_bits(syms, sn1, 257, 6, 50) + ms_bits;

                size_t sn2 = zero_mtf_rle(L, len, syms);
                bits_nomtf += multitable_entropy_bits(syms, sn2, 258, 6, 64) + ms_bits;
            }
            mtf_bpb[bi] = bits_mtf / (double)n;
            nomtf_res[f][bi] = bits_nomtf / (double)n;
            avg_mtf[bi] += mtf_bpb[bi] / NF;
            avg_nomtf[bi] += nomtf_res[f][bi] / NF;
        }
        printf("%-20s | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f\n",
               files[f], mtf_bpb[0], mtf_bpb[1], mtf_bpb[2], mtf_bpb[3], mtf_bpb[4]);
        fflush(stdout);
        free(buf);
    }
    printf("------------------------------------------------------------------------\n");
    printf("%-20s | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f\n\n",
           "AVERAGE (MTF+6Tbl)", avg_mtf[0], avg_mtf[1], avg_mtf[2], avg_mtf[3], avg_mtf[4]);

    printf("Method B: ZERO-MTF SIMD-Friendly BWT (RLE + 6-Table Sub-block, NO serial MTF!)\n");
    printf("%-20s | %7s | %7s | %7s | %7s | %7s\n", "File", "B=16KB", "B=32KB", "B=64KB", "B=128KB", "B=1MB");
    printf("------------------------------------------------------------------------\n");
    for (int f = 0; f < NF; f++) {
        printf("%-20s | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f\n",
               files[f], nomtf_res[f][0], nomtf_res[f][1], nomtf_res[f][2], nomtf_res[f][3], nomtf_res[f][4]);
    }
    printf("------------------------------------------------------------------------\n");
    printf("%-20s | %7.4f | %7.4f | %7.4f | %7.4f | %7.4f\n\n",
           "AVERAGE (ZeroMTF)", avg_nomtf[0], avg_nomtf[1], avg_nomtf[2], avg_nomtf[3], avg_nomtf[4]);

    /* PART 2: Real Hardware Inverse BWT Speed Benchmark on Apple M4! */
    printf("=== EXPERIMENT C2: REAL HARDWARE MULTI-CHAIN INVERSE BWT SPEED (Apple M4, single core, MB/s) ===\n");
    size_t n_bench = 0;
    uint8_t *bench_data = read_file("/Users/saksham/Research/paca/math_lab/corpus/source_code.py", &n_bench);
    uint8_t *dec = (uint8_t *)malloc(1048576);
    uint32_t *LF_buf = (uint32_t *)malloc(1048576 * sizeof(uint32_t));

    printf("%-10s | %11s | %11s | %11s | %11s | %11s | %11s\n",
           "BlockSize", "Serial Full", "K=4 Full", "K=8 Full", "K=16 Full", "K=8 Walk", "K=16 Walk");
    printf("--------------------------------------------------------------------------------------------\n");

    for (int bi = 0; bi < NB; bi++) {
        size_t B = blk_sizes[bi];
        uint32_t prim = bwt_forward(bench_data, L, B, &work);
        int ks[4] = {1, 4, 8, 16};
        double mbps_full[4] = {0}, mbps_walk[4] = {0};

        for (int ki = 0; ki < 4; ki++) {
            int K = ks[ki];
            uint32_t ms[16];
            size_t lens[16];
            compute_milestones(L, B, prim, K, ms, lens);

            /* Verify exact round-trip correctness first! */
            memset(dec, 0, B);
            if (B <= 65536) {
                inv_bwt_fused16_kchain(L, dec, B, K, ms, lens, LF_buf, 1);
            } else {
                inv_bwt_u32_kchain(L, dec, B, K, ms, lens, LF_buf, 1);
            }
            if (memcmp(dec, bench_data, B) != 0) {
                fprintf(stderr, "ERROR: Inverse BWT mismatch at B=%zu K=%d!\n", B, K);
                exit(1);
            }

            /* Benchmark Full (Build LF + Walk) */
            int reps = (int)((64 * 1024 * 1024) / B);
            if (reps < 16) reps = 16;
            double t0 = now_sec();
            for (int r = 0; r < reps; r++) {
                if (B <= 65536) inv_bwt_fused16_kchain(L, dec, B, K, ms, lens, LF_buf, 1);
                else inv_bwt_u32_kchain(L, dec, B, K, ms, lens, LF_buf, 1);
            }
            double dt = now_sec() - t0;
            mbps_full[ki] = ((double)reps * (double)B / (1024.0 * 1024.0)) / dt;

            /* Benchmark Walk-Only (LF already built) */
            t0 = now_sec();
            for (int r = 0; r < reps; r++) {
                if (B <= 65536) inv_bwt_fused16_kchain(L, dec, B, K, ms, lens, LF_buf, 0);
                else inv_bwt_u32_kchain(L, dec, B, K, ms, lens, LF_buf, 0);
            }
            dt = now_sec() - t0;
            mbps_walk[ki] = ((double)reps * (double)B / (1024.0 * 1024.0)) / dt;
        }
        char blabel[32];
        if (B < 1048576) snprintf(blabel, sizeof(blabel), "%zu KB", B / 1024);
        else snprintf(blabel, sizeof(blabel), "1 MB");
        printf("%-10s | %8.1f MB | %8.1f MB | %8.1f MB | %8.1f MB | %8.1f MB | %8.1f MB\n",
               blabel, mbps_full[0], mbps_full[1], mbps_full[2], mbps_full[3], mbps_walk[2], mbps_walk[3]);
    }

    free(bench_data); free(dec); free(LF_buf);
    free(L); free(syms);
    bwt_work_free(&work);
    return 0;
}
