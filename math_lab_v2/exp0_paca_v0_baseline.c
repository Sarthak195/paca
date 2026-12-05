/*
 * Exp 0: PACA v0 Baseline on Full 14-File Corpus (train + holdout)
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp0_paca_v0_baseline.c -o exp0_paca_v0_baseline
 */
#include "paca_core.h"
#include <pthread.h>

typedef struct {
    int split_idx;
    int dom_idx;
    size_t raw_bytes;
    double b_lz;
    double b_alg;
    double b_v0;
    char cfg[64];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    const char *split = (j->split_idx == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", split, PACA_DOMAINS[j->dom_idx]);
    size_t n = 0;
    uint8_t *buf = paca_read_file(path, &n);
    j->raw_bytes = n;

    PacaEvalResult r_lz = paca_v0_eval_buf(buf, n, n, 1, 3);
    j->b_lz = r_lz.bpb;
    double best = r_lz.bpb;
    int win_cm = r_lz.ctx_mode, win_dlt = r_lz.use_dlt;
    const char *win_pre = "";

    /* Direction B ColAlg */
    uint8_t *alg = (uint8_t *)malloc(n);
    int activated = 0;
    double meta_bits = paca_v0_colalg_forward(buf, alg, n, &activated);
    j->b_alg = best;
    if (activated) {
        PacaEvalResult r_alg = paca_v0_eval_buf(alg, n, n, 1, 3);
        double v = r_alg.bpb + meta_bits / (double)n;
        if (v < best) {
            best = v; j->b_alg = v; win_cm = r_alg.ctx_mode; win_dlt = r_alg.use_dlt; win_pre = "ColAlg+";
        }
    }
    free(alg);

    /* ARM64 BCJ (general auto-detect: check if 4-byte aligned ARM64 BL density > 1%) */
    j->b_v0 = best;
    size_t bl_cnt = 0;
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn; memcpy(&insn, buf + i, 4);
        if ((insn & 0xFC000000u) == 0x94000000u) bl_cnt++;
    }
    if (bl_cnt * 100 >= (n / 4)) {
        uint8_t *bcj = (uint8_t *)malloc(n);
        uint8_t *chk = (uint8_t *)malloc(n);
        paca_arm64_bcj_forward(buf, bcj, n);
        paca_arm64_bcj_inverse(bcj, chk, n);
        if (memcmp(buf, chk, n) != 0) { fprintf(stderr, "BCJ round-trip FAIL!\n"); exit(1); }
        PacaEvalResult r_bcj = paca_v0_eval_buf(bcj, n, n, 1, 3);
        double v = r_bcj.bpb + 8.0 / (double)n;
        if (v < best) {
            best = v; j->b_v0 = v; win_cm = r_bcj.ctx_mode; win_dlt = r_bcj.use_dlt; win_pre = "BCJ+";
        }
        free(bcj); free(chk);
    }

    const char *cnames[] = {"O0", "16Cl-O1", "16Cl-2D"};
    snprintf(j->cfg, sizeof(j->cfg), "%s%s%s", win_pre, cnames[win_cm], win_dlt ? "+PostDlt" : "");
    free(buf);
    return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    const char *splits[2] = {"train", "holdout"};
    printf("=== EXP 0: PACA v0 BASELINE ON FULL 14-FILE CORPUS (10-bit Quantized tANS + Headers) ===\n\n");

    for (int s = 0; s < 2; s++) {
        Job jobs[7];
        pthread_t th[7];
        for (int d = 0; d < 7; d++) {
            jobs[d].split_idx = s;
            jobs[d].dom_idx = d;
            pthread_create(&th[d], NULL, worker, &jobs[d]);
        }
        for (int d = 0; d < 7; d++) pthread_join(th[d], NULL);

        printf("--- Split: %s ---\n", splits[s]);
        printf("%-16s | %7s %7s %7s | %8s %8s %8s | %7s %7s | %s\n",
               "Domain", "zstd-19", "brot11", "xz-6", "v0-LZ", "v0-Alg", "PACA-v0", "vsBrot", "vsXZ6", "Winning Config");
        printf("-------------------------------------------------------------------------------------------------------------\n");

        double tot_bytes = 0, w_z=0, w_b=0, w_x=0, w_lz=0, w_alg=0, w_v0=0;
        for (int d = 0; d < 7; d++) {
            double nb = (double)jobs[d].raw_bytes;
            tot_bytes += nb;
            w_z += ARENA_ZSTD19[s][d] * nb;
            w_b += ARENA_BROTLI11[s][d] * nb;
            w_x += ARENA_XZ6[s][d] * nb;
            w_lz += jobs[d].b_lz * nb;
            w_alg += jobs[d].b_alg * nb;
            w_v0 += jobs[d].b_v0 * nb;
            printf("%-16s | %7.4f %7.4f %7.4f | %8.4f %8.4f %8.4f | %+7.4f %+7.4f | %s\n",
                   PACA_DOMAINS[d], ARENA_ZSTD19[s][d], ARENA_BROTLI11[s][d], ARENA_XZ6[s][d],
                   jobs[d].b_lz, jobs[d].b_alg, jobs[d].b_v0,
                   jobs[d].b_v0 - ARENA_BROTLI11[s][d], jobs[d].b_v0 - ARENA_XZ6[s][d],
                   jobs[d].cfg);
        }
        printf("-------------------------------------------------------------------------------------------------------------\n");
        printf("%-16s | %7.4f %7.4f %7.4f | %8.4f %8.4f %8.4f | %+7.4f %+7.4f |\n\n",
               "WEIGHTED TOTAL", w_z/tot_bytes, w_b/tot_bytes, w_x/tot_bytes,
               w_lz/tot_bytes, w_alg/tot_bytes, w_v0/tot_bytes,
               (w_v0 - w_b)/tot_bytes, (w_v0 - w_x)/tot_bytes);
    }
    printf("Elapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
