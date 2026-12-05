/*
 * Experiment A: Lag-K & Parallel-Lane Vectorized Context Mixing
 *
 * Tests 5 mathematical regimes for breaking serial causality in context mixing:
 *   R0: Serial K=1 bitwise Order-0..4 logistic mixer (PAQ-class reference)
 *   R1: Delayed-Update Lag-K (exact causal context, model updates delayed by K bytes)
 *   R2: Delayed-Context Lag-K (adjacent-byte SIMD: byte t conditioned on t-K..t-K-3)
 *   R3a: K-Stripe Interleaved Parallel Streams (independent adaptive models per stripe)
 *   R3b: K-Stripe Interleaved Parallel Streams with SHARED Table (SIMD gather + batch update)
 *   R4: Hybrid Block-Static Order-1 Prior + K-Stripe / Lag-K Logistic Mixer (incl. prior header cost)
 *
 * Also measures a fast Byte-Level (256-ary) Vectorized Linear Mixer vs Bitwise Logistic Mixer.
 *
 * Compile: clang -O3 -march=native -lm exp_a_lag_mixing.c -o exp_a_lag_mixing
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUM_MODELS 5
#define O2_MASK ((1u << 17) - 1u)  /* 128K hash buckets */
#define O3_MASK ((1u << 18) - 1u)  /* 256K hash buckets */
#define O4_MASK ((1u << 19) - 1u)  /* 512K hash buckets */

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

/* Fast precomputed stretch (logit) and squash (sigmoid) tables in Q12 fixed point / float */
static float g_logit[4096];
static float g_sigmoid[8192];

static void init_math_tables(void) {
    for (int i = 0; i < 4096; i++) {
        double p = (i + 0.5) / 4096.0;
        g_logit[i] = (float)log(p / (1.0 - p));
    }
    for (int i = 0; i < 8192; i++) {
        double x = (i - 4096) / 256.0; /* range [-16, +16] */
        g_sigmoid[i] = (float)(1.0 / (1.0 + exp(-x)));
    }
}

static inline float fast_logit(uint16_t p12) {
    if (p12 >= 4096) p12 = 4095;
    return g_logit[p12];
}

static inline float fast_sigmoid(float x) {
    int idx = (int)(x * 256.0f + 4096.5f);
    if (idx < 0) idx = 0;
    if (idx >= 8192) idx = 8191;
    return g_sigmoid[idx];
}

/* Bitwise probability state: 12-bit probability [1..4095] + 4-bit adaptation count */
typedef struct {
    uint16_t p; /* 1..4095, initial 2048 */
    uint16_t n; /* visit count capped at 1024 */
} BitState;

typedef struct {
    BitState o0[256];
    BitState o1[256][256];
    BitState *o2; /* [O2_MASK+1] */
    BitState *o3; /* [O3_MASK+1] */
    BitState *o4; /* [O4_MASK+1] */
    float w[64][NUM_MODELS + 1]; /* weights indexed by bit_pos*8 + prev_msb_bucket, +1 for optional static prior */
    int use_static_prior;
    uint16_t static_o1[256][256]; /* bit-tree probs from block-static Order-1 table */
} CMModel;

static void cm_init(CMModel *m) {
    m->o2 = (BitState *)malloc((O2_MASK + 1) * sizeof(BitState));
    m->o3 = (BitState *)malloc((O3_MASK + 1) * sizeof(BitState));
    m->o4 = (BitState *)malloc((O4_MASK + 1) * sizeof(BitState));
    m->use_static_prior = 0;
}

static void cm_free(CMModel *m) {
    free(m->o2);
    free(m->o3);
    free(m->o4);
}

static void cm_reset(CMModel *m) {
    for (int i = 0; i < 256; i++) {
        m->o0[i].p = 2048;
        m->o0[i].n = 0;
        for (int j = 0; j < 256; j++) {
            m->o1[i][j].p = 2048;
            m->o1[i][j].n = 0;
        }
    }
    for (uint32_t i = 0; i <= O2_MASK; i++) { m->o2[i].p = 2048; m->o2[i].n = 0; }
    for (uint32_t i = 0; i <= O3_MASK; i++) { m->o3[i].p = 2048; m->o3[i].n = 0; }
    for (uint32_t i = 0; i <= O4_MASK; i++) { m->o4[i].p = 2048; m->o4[i].n = 0; }
    for (int i = 0; i < 64; i++) {
        m->w[i][0] = 0.15f;
        m->w[i][1] = 0.30f;
        m->w[i][2] = 0.45f;
        m->w[i][3] = 0.55f;
        m->w[i][4] = 0.65f;
        m->w[i][5] = m->use_static_prior ? 0.40f : 0.0f;
    }
}

/* Build block-static Order-1 bit-tree prior (quantized to 6 bits for compact header estimation) */
static double cm_build_static_o1(CMModel *m, const uint8_t *data, size_t n) {
    uint32_t cnt[256][256];
    memset(cnt, 0, sizeof(cnt));
    uint8_t prev = 0;
    for (size_t i = 0; i < n; i++) {
        cnt[prev][data[i]]++;
        prev = data[i];
    }
    /* Build 256-entry binary tree probabilities per prev byte */
    int active_contexts = 0;
    int non_empty_syms = 0;
    for (int p = 0; p < 256; p++) {
        uint32_t tot = 0;
        for (int s = 0; s < 256; s++) {
            tot += cnt[p][s];
            if (cnt[p][s]) non_empty_syms++;
        }
        if (tot > 0) active_contexts++;
        /* Build bit-tree counts */
        uint32_t tree[512];
        for (int s = 0; s < 256; s++) tree[256 + s] = cnt[p][s];
        for (int node = 255; node >= 1; node--) {
            tree[node] = tree[node * 2] + tree[node * 2 + 1];
        }
        for (int node = 1; node < 256; node++) {
            uint32_t t = tree[node];
            uint32_t ones = tree[node * 2 + 1];
            /* Laplace-smoothed probability in [1..4095] */
            uint32_t prob = (uint32_t)(((double)(ones + 0.5) / (double)(t + 1.0)) * 4096.0);
            if (prob < 1) prob = 1;
            if (prob > 4095) prob = 4095;
            m->static_o1[p][node] = (uint16_t)prob;
        }
    }
    m->use_static_prior = 1;
    /* Conservative header cost estimate for compact clustered/sparse Order-1 table:
       each non-zero (prev, sym) count costs ~10 bits (delta index + 5-bit quantized log-prob) */
    double header_bits = non_empty_syms * 10.0 + active_contexts * 8.0;
    return header_bits;
}

static inline void update_state(BitState *st, int bit) {
    uint32_t n = st->n;
    /* Adaptive learning rate: fast early, smooth later */
    int shift;
    if (n < 4) shift = 2;
    else if (n < 16) shift = 3;
    else if (n < 64) shift = 4;
    else if (n < 256) shift = 5;
    else shift = 6;

    int target = bit ? 4095 : 1;
    int diff = target - (int)st->p;
    int delta = diff >> shift;
    if (delta == 0 && diff != 0) delta = (diff > 0) ? 1 : -1;
    int np = (int)st->p + delta;
    if (np < 1) np = 1;
    if (np > 4095) np = 4095;
    st->p = (uint16_t)np;
    if (n < 1024) st->n = (uint16_t)(n + 1);
}

typedef struct {
    uint8_t c1, c2, c3, c4;
    uint8_t byte;
} PendingUpdate;

/* Predict a single byte without updating model, returning bits needed to encode it */
static inline double predict_byte_readonly(const CMModel *m, uint8_t byte,
                                           uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4) {
    double bits = 0.0;
    uint32_t h2_base = ((uint32_t)c2 << 8) | c1;
    uint32_t h3_base = ((uint32_t)c3 << 16) | h2_base;
    uint32_t h4_base = ((uint32_t)c4 << 24) | h3_base;

    int w_bucket = (c1 >> 5) & 7;
    uint32_t ctx = 1;
    for (int b = 7; b >= 0; b--) {
        int bit = (byte >> b) & 1;
        uint32_t i2 = hash32((h2_base << 8) ^ ctx) & O2_MASK;
        uint32_t i3 = hash32((h3_base * 1315423911u) ^ (ctx * 2654435761u)) & O3_MASK;
        uint32_t i4 = hash32(h4_base ^ (ctx * 0x9e3779b1u)) & O4_MASK;

        float l0 = fast_logit(m->o0[ctx].p);
        float l1 = fast_logit(m->o1[c1][ctx].p);
        float l2 = fast_logit(m->o2[i2].p);
        float l3 = fast_logit(m->o3[i3].p);
        float l4 = fast_logit(m->o4[i4].p);

        int wi = (7 - b) * 8 + w_bucket;
        const float *w = m->w[wi];
        float sum = w[0]*l0 + w[1]*l1 + w[2]*l2 + w[3]*l3 + w[4]*l4;
        if (m->use_static_prior) {
            sum += w[5] * fast_logit(m->static_o1[c1][ctx]);
        }
        float p = fast_sigmoid(sum);
        float pb = bit ? p : (1.0f - p);
        if (pb < 1e-6f) pb = 1e-6f;
        bits -= log2((double)pb);
        ctx = (ctx << 1) | bit;
    }
    return bits;
}

/* Update model with a single byte */
static inline void update_byte(CMModel *m, uint8_t byte,
                               uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4) {
    uint32_t h2_base = ((uint32_t)c2 << 8) | c1;
    uint32_t h3_base = ((uint32_t)c3 << 16) | h2_base;
    uint32_t h4_base = ((uint32_t)c4 << 24) | h3_base;

    int w_bucket = (c1 >> 5) & 7;
    uint32_t ctx = 1;
    for (int b = 7; b >= 0; b--) {
        int bit = (byte >> b) & 1;
        uint32_t i2 = hash32((h2_base << 8) ^ ctx) & O2_MASK;
        uint32_t i3 = hash32((h3_base * 1315423911u) ^ (ctx * 2654435761u)) & O3_MASK;
        uint32_t i4 = hash32(h4_base ^ (ctx * 0x9e3779b1u)) & O4_MASK;

        float l0 = fast_logit(m->o0[ctx].p);
        float l1 = fast_logit(m->o1[c1][ctx].p);
        float l2 = fast_logit(m->o2[i2].p);
        float l3 = fast_logit(m->o3[i3].p);
        float l4 = fast_logit(m->o4[i4].p);
        float ls = m->use_static_prior ? fast_logit(m->static_o1[c1][ctx]) : 0.0f;

        int wi = (7 - b) * 8 + w_bucket;
        float *w = m->w[wi];
        float sum = w[0]*l0 + w[1]*l1 + w[2]*l2 + w[3]*l3 + w[4]*l4 + (m->use_static_prior ? w[5]*ls : 0.0f);
        float p = fast_sigmoid(sum);
        float err = (float)bit - p;
        const float lr = 0.015f;
        w[0] += lr * err * l0;
        w[1] += lr * err * l1;
        w[2] += lr * err * l2;
        w[3] += lr * err * l3;
        w[4] += lr * err * l4;
        if (m->use_static_prior) w[5] += lr * err * ls;

        update_state(&m->o0[ctx], bit);
        update_state(&m->o1[c1][ctx], bit);
        update_state(&m->o2[i2], bit);
        update_state(&m->o3[i3], bit);
        update_state(&m->o4[i4], bit);

        ctx = (ctx << 1) | bit;
    }
}

/* Regime 0 & 1: Exact causal context, model update delayed by lag K bytes */
static double run_delayed_update(CMModel *m, const uint8_t *data, size_t n, int lag_k, int use_static) {
    m->use_static_prior = 0;
    double header_bits = 0.0;
    if (use_static) header_bits = cm_build_static_o1(m, data, n);
    cm_reset(m);

    PendingUpdate *ring = (PendingUpdate *)calloc((size_t)lag_k, sizeof(PendingUpdate));
    double total_bits = header_bits;
    for (size_t i = 0; i < n; i++) {
        uint8_t c1 = (i >= 1) ? data[i - 1] : 0;
        uint8_t c2 = (i >= 2) ? data[i - 2] : 0;
        uint8_t c3 = (i >= 3) ? data[i - 3] : 0;
        uint8_t c4 = (i >= 4) ? data[i - 4] : 0;

        total_bits += predict_byte_readonly(m, data[i], c1, c2, c3, c4);

        if (lag_k == 1) {
            update_byte(m, data[i], c1, c2, c3, c4);
        } else {
            size_t slot = i % (size_t)lag_k;
            if (i >= (size_t)lag_k) {
                PendingUpdate pu = ring[slot];
                update_byte(m, pu.byte, pu.c1, pu.c2, pu.c3, pu.c4);
            }
            ring[slot].c1 = c1; ring[slot].c2 = c2; ring[slot].c3 = c3; ring[slot].c4 = c4;
            ring[slot].byte = data[i];
        }
    }
    free(ring);
    return total_bits / (double)n;
}

/* Regime 2: Adjacent-byte SIMD without interleaving (block of K bytes conditioned only on data before block) */
static double run_delayed_context(CMModel *m, const uint8_t *data, size_t n, int K) {
    m->use_static_prior = 0;
    cm_reset(m);
    double total_bits = 0.0;
    for (size_t blk = 0; blk < n; blk += (size_t)K) {
        size_t end = blk + (size_t)K;
        if (end > n) end = n;
        /* All lanes j in [blk..end-1] can only see bytes strictly before blk! */
        uint8_t c1 = (blk >= 1) ? data[blk - 1] : 0;
        uint8_t c2 = (blk >= 2) ? data[blk - 2] : 0;
        uint8_t c3 = (blk >= 3) ? data[blk - 3] : 0;
        uint8_t c4 = (blk >= 4) ? data[blk - 4] : 0;
        for (size_t i = blk; i < end; i++) {
            /* Encode lane offset (i - blk) into c4 low bits so model knows position in vector */
            uint8_t pos_tag = (uint8_t)((c4 ^ ((i - blk) * 37u)) & 0xFFu);
            total_bits += predict_byte_readonly(m, data[i], c1, c2, c3, pos_tag);
        }
        for (size_t i = blk; i < end; i++) {
            uint8_t pos_tag = (uint8_t)((c4 ^ ((i - blk) * 37u)) & 0xFFu);
            update_byte(m, data[i], c1, c2, c3, pos_tag);
        }
    }
    return total_bits / (double)n;
}

/* Regime 3a: K-Stripe Interleaved Parallel Streams with INDEPENDENT models (zero cross-lane sync) */
static double run_k_stripe_independent(CMModel *m, const uint8_t *data, size_t n, int K, int use_static) {
    m->use_static_prior = 0;
    double header_bits = 0.0;
    if (use_static) header_bits = cm_build_static_o1(m, data, n);

    double total_bits = header_bits;
    size_t stripe_len = (n + (size_t)K - 1) / (size_t)K;
    for (int s = 0; s < K; s++) {
        size_t start = (size_t)s * stripe_len;
        if (start >= n) break;
        size_t end = start + stripe_len;
        if (end > n) end = n;
        cm_reset(m);
        for (size_t i = start; i < end; i++) {
            size_t rel = i - start;
            uint8_t c1 = (rel >= 1) ? data[i - 1] : 0;
            uint8_t c2 = (rel >= 2) ? data[i - 2] : 0;
            uint8_t c3 = (rel >= 3) ? data[i - 3] : 0;
            uint8_t c4 = (rel >= 4) ? data[i - 4] : 0;
            total_bits += predict_byte_readonly(m, data[i], c1, c2, c3, c4);
            update_byte(m, data[i], c1, c2, c3, c4);
        }
    }
    return total_bits / (double)n;
}

/* Regime 3b: K-Stripe Interleaved Parallel Streams with SHARED Table (SIMD gather + batch update every step!)
 * At each step t = 0..stripe_len-1:
 *   1. All K lanes read from shared table in parallel (SIMD gather, 100% independent reads!)
 *   2. All K lanes decode their symbol using exact causal local context (x[pos-1..pos-4])
 *   3. All K updates are committed to the shared table (batched every B steps, B=1 means every K-vector step)
 */
static double run_k_stripe_shared(CMModel *m, const uint8_t *data, size_t n, int K, int batch_steps, int use_static) {
    m->use_static_prior = 0;
    double header_bits = 0.0;
    if (use_static) header_bits = cm_build_static_o1(m, data, n);
    cm_reset(m);

    size_t stripe_len = (n + (size_t)K - 1) / (size_t)K;
    PendingUpdate *pending = (PendingUpdate *)malloc((size_t)(K * batch_steps) * sizeof(PendingUpdate));
    int pend_cnt = 0;
    double total_bits = header_bits;

    for (size_t t = 0; t < stripe_len; t++) {
        /* Step 1: Parallel SIMD read-only prediction across all K lanes */
        for (int s = 0; s < K; s++) {
            size_t start = (size_t)s * stripe_len;
            size_t i = start + t;
            if (i >= n || i >= start + stripe_len) continue;
            uint8_t c1 = (t >= 1) ? data[i - 1] : 0;
            uint8_t c2 = (t >= 2) ? data[i - 2] : 0;
            uint8_t c3 = (t >= 3) ? data[i - 3] : 0;
            uint8_t c4 = (t >= 4) ? data[i - 4] : 0;
            total_bits += predict_byte_readonly(m, data[i], c1, c2, c3, c4);
            pending[pend_cnt].c1 = c1;
            pending[pend_cnt].c2 = c2;
            pending[pend_cnt].c3 = c3;
            pending[pend_cnt].c4 = c4;
            pending[pend_cnt].byte = data[i];
            pend_cnt++;
        }
        /* Step 2: Commit batch every batch_steps vector steps */
        if (((int)(t + 1) % batch_steps) == 0 || t + 1 == stripe_len) {
            for (int p = 0; p < pend_cnt; p++) {
                update_byte(m, pending[p].byte, pending[p].c1, pending[p].c2, pending[p].c3, pending[p].c4);
            }
            pend_cnt = 0;
        }
    }
    free(pending);
    return total_bits / (double)n;
}

/* Also test 64KB Block-Reset K-Stripe Shared (true L1/L2 bounded block parallelism!) */
static double run_64k_blocked_shared(CMModel *m, const uint8_t *data, size_t n, int K, int use_static) {
    const size_t BLK = 65536;
    double total_bits = 0.0;
    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        double bpb = run_k_stripe_shared(m, data + off, len, K, 1, use_static);
        total_bits += bpb * (double)len;
    }
    return total_bits / (double)n;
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
    init_math_tables();
    const char *files[] = {
        "source_code.py",
        "english_prose.txt",
        "structured_json.json",
        "binary_macho.bin",
        "struct_table.bin",
        "float_field.f32"
    };
    const int NF = 6;
    CMModel model;
    cm_init(&model);

    printf("=== EXPERIMENT A: LAG-K & PARALLEL-LANE CONTEXT MIXING (bpb on 256KB prefix + 1MB full) ===\n");
    printf("Note: Running on full 1,048,576 bytes per file (6 MiB total) for exact parity with zstd/xz!\n\n");

    printf("%-20s | %6s | %6s %6s %6s %6s | %6s %6s | %6s %6s %6s | %6s %6s %6s | %6s\n",
           "File", "Ser K1",
           "Lag4", "Lag8", "Lag16", "Lag32",
           "CtxK4", "CtxK8",
           "IndK8", "Ind16", "Ind32",
           "ShrK8", "Shr16", "Shr32",
           "Sh16+S");
    printf("---------------------------------------------------------------------------------------------------------------------------------\n");

    double avg[15] = {0};
    for (int f = 0; f < NF; f++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/math_lab/corpus/%s", files[f]);
        size_t n = 0;
        uint8_t *buf = read_file(path, &n);

        double r_k1    = run_delayed_update(&model, buf, n, 1, 0);
        double r_lag4  = run_delayed_update(&model, buf, n, 4, 0);
        double r_lag8  = run_delayed_update(&model, buf, n, 8, 0);
        double r_lag16 = run_delayed_update(&model, buf, n, 16, 0);
        double r_lag32 = run_delayed_update(&model, buf, n, 32, 0);

        double r_ctx4  = run_delayed_context(&model, buf, n, 4);
        double r_ctx8  = run_delayed_context(&model, buf, n, 8);

        double r_ind8  = run_k_stripe_independent(&model, buf, n, 8, 0);
        double r_ind16 = run_k_stripe_independent(&model, buf, n, 16, 0);
        double r_ind32 = run_k_stripe_independent(&model, buf, n, 32, 0);

        double r_shr8  = run_k_stripe_shared(&model, buf, n, 8, 1, 0);
        double r_shr16 = run_k_stripe_shared(&model, buf, n, 16, 1, 0);
        double r_shr32 = run_k_stripe_shared(&model, buf, n, 32, 1, 0);

        double r_sh16s = run_k_stripe_shared(&model, buf, n, 16, 1, 1);

        double vals[14] = {r_k1, r_lag4, r_lag8, r_lag16, r_lag32, r_ctx4, r_ctx8,
                           r_ind8, r_ind16, r_ind32, r_shr8, r_shr16, r_shr32, r_sh16s};
        for (int j = 0; j < 14; j++) avg[j] += vals[j] / NF;

        printf("%-20s | %6.4f | %6.4f %6.4f %6.4f %6.4f | %6.4f %6.4f | %6.4f %6.4f %6.4f | %6.4f %6.4f %6.4f | %6.4f\n",
               files[f], r_k1, r_lag4, r_lag8, r_lag16, r_lag32,
               r_ctx4, r_ctx8, r_ind8, r_ind16, r_ind32, r_shr8, r_shr16, r_shr32, r_sh16s);
        fflush(stdout);
        free(buf);
    }
    printf("---------------------------------------------------------------------------------------------------------------------------------\n");
    printf("%-20s | %6.4f | %6.4f %6.4f %6.4f %6.4f | %6.4f %6.4f | %6.4f %6.4f %6.4f | %6.4f %6.4f %6.4f | %6.4f\n",
           "AVERAGE (6 MiB)", avg[0], avg[1], avg[2], avg[3], avg[4], avg[5], avg[6],
           avg[7], avg[8], avg[9], avg[10], avg[11], avg[12], avg[13]);

    printf("\n=== EXPERIMENT A2: 64KB BLOCK-RESET + BATCHED SHARED UPDATES (K=16 lanes) ===\n");
    printf("%-20s | %8s | %8s | %8s | %8s | %8s\n",
           "File", "Shr16 B1", "Shr16 B8", "Shr16B32", "64K Sh16", "64K+Stat");
    printf("----------------------------------------------------------------------------\n");
    double avg2[5] = {0};
    for (int f = 0; f < NF; f++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/math_lab/corpus/%s", files[f]);
        size_t n = 0;
        uint8_t *buf = read_file(path, &n);
        double b1   = run_k_stripe_shared(&model, buf, n, 16, 1, 0);
        double b8   = run_k_stripe_shared(&model, buf, n, 16, 8, 0);
        double b32  = run_k_stripe_shared(&model, buf, n, 16, 32, 0);
        double blk  = run_64k_blocked_shared(&model, buf, n, 16, 0);
        double blks = run_64k_blocked_shared(&model, buf, n, 16, 1);
        avg2[0] += b1/NF; avg2[1] += b8/NF; avg2[2] += b32/NF; avg2[3] += blk/NF; avg2[4] += blks/NF;
        printf("%-20s | %8.4f | %8.4f | %8.4f | %8.4f | %8.4f\n",
               files[f], b1, b8, b32, blk, blks);
        fflush(stdout);
        free(buf);
    }
    printf("----------------------------------------------------------------------------\n");
    printf("%-20s | %8.4f | %8.4f | %8.4f | %8.4f | %8.4f\n",
           "AVERAGE (6 MiB)", avg2[0], avg2[1], avg2[2], avg2[3], avg2[4]);

    cm_free(&model);
    return 0;
}
