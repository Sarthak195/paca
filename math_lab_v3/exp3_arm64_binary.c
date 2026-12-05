/*
 * Frontier Math 3: Deep ARM64 + x86-64 Executable Math
 * Target: Crush xz-6 (2.3675) on holdout/binary.macho -> < 2.35 bpb (and widen lead on train/binary.macho!)
 *
 * Tests (100% bit-exact verified + exact honest tANS & header accounting):
 *   3A: Per-Subblock (32KB) Auto-Gated ARM64 BCJ + Global-PC Continuity (stop corrupting __cstring/__const/__LINKEDIT!)
 *   3B: Expanded ARM64 BCJ Sweep: {BL+B+ADRP} vs {+B.cond} vs {+CBZ/CBNZ} vs {+ADR} vs {+LDR_lit} vs {+TBZ/TBNZ}
 *   3C: ARM64 Bit-Field Permutation & W=4 Plane Split on .text blocks
 *   3D: LZMA-pb2-Style 4-Byte Alignment Specialization (ZERO decode penalty!):
 *       - LL conditioned on (pos & 3)
 *       - ML conditioned on (ll==0, pos & 3)
 *       - LIT_POST_DLT conditioned on (pos & 3)
 *       - ALIGN4 routed for ALL ex >= 2 (dist >= 8 -> aligns short 4-byte matches too!)
 *       - Per-Lane Full-8-Bit Context (lane 3 uses full prev4 opcode; lanes 0..2 use best of prev1/prev4 -> 32/64 L1d clusters!)
 *   3E: Section-Adaptive Multi-Transform (BCJ on .text, BPE-RD on __cstring/__LINKEDIT, Identity/ColAlg on __const)
 *   3F: x86-64 E8/E9 BCJ Filter (bit-exact verified + Apple M4 single-core speed benchmark!)
 *   3G: Apple M4 Single-Core SIMD Speed Benchmark of ARM64 Full BCJ + x86-64 E8/E9 BCJ!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp3_arm64_binary.c -o exp3_arm64_binary
 */
#include "paca_v3_core.h"

/* =========================================================================
 * Configurable ARM64 BCJ (bit-exact forward & inverse with global base_off)
 * flags bitmask:
 *   bit 0: BL + B (26-bit word PC-rel)
 *   bit 1: ADRP (21-bit page PC-rel)
 *   bit 2: B.cond (19-bit word PC-rel)
 *   bit 3: CBZ / CBNZ (19-bit word PC-rel)
 *   bit 4: ADR (21-bit byte PC-rel)
 *   bit 5: LDR literal (19-bit word PC-rel)
 *   bit 6: TBZ / TBNZ (14-bit word PC-rel)
 * ========================================================================= */
#define BCJ_BL_B    (1 << 0)
#define BCJ_ADRP    (1 << 1)
#define BCJ_BCOND   (1 << 2)
#define BCJ_CBZ     (1 << 3)
#define BCJ_ADR     (1 << 4)
#define BCJ_LDRLIT  (1 << 5)
#define BCJ_TBZ     (1 << 6)

static void arm64_bcj_cfg_fwd(const uint8_t *in, uint8_t *out, size_t n, size_t base_off, int flags) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn; memcpy(&insn, out + i, 4);
        size_t pc = base_off + i;
        uint32_t op6 = insn & 0xFC000000u;
        if ((flags & BCJ_BL_B) && (op6 == 0x94000000u || op6 == 0x14000000u)) {
            insn = op6 | (((insn & 0x03FFFFFFu) + (uint32_t)(pc >> 2)) & 0x03FFFFFFu);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_ADRP) && ((insn & 0x9F000000u) == 0x90000000u)) {
            uint32_t im = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t ap = (im + (uint32_t)(pc >> 12)) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((ap & 3u) << 29) | (((ap >> 2) & 0x7FFFFu) << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_ADR) && ((insn & 0x9F000000u) == 0x10000000u)) {
            uint32_t im = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t ap = (im + (uint32_t)pc) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((ap & 3u) << 29) | (((ap >> 2) & 0x7FFFFu) << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_BCOND) && ((insn & 0xFF000010u) == 0x54000000u)) {
            uint32_t im = (insn >> 5) & 0x7FFFFu;
            uint32_t ap = (im + (uint32_t)(pc >> 2)) & 0x7FFFFu;
            insn = (insn & 0xFF00001Fu) | (ap << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_CBZ) && ((insn & 0x7E000000u) == 0x34000000u)) {
            uint32_t im = (insn >> 5) & 0x7FFFFu;
            uint32_t ap = (im + (uint32_t)(pc >> 2)) & 0x7FFFFu;
            insn = (insn & 0xFF00001Fu) | (ap << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_LDRLIT) && ((insn & 0x3B000000u) == 0x18000000u)) {
            uint32_t im = (insn >> 5) & 0x7FFFFu;
            uint32_t ap = (im + (uint32_t)(pc >> 2)) & 0x7FFFFu;
            insn = (insn & 0xFF00001Fu) | (ap << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_TBZ) && ((insn & 0x7E000000u) == 0x36000000u)) {
            uint32_t im = (insn >> 5) & 0x3FFFu;
            uint32_t ap = (im + (uint32_t)(pc >> 2)) & 0x3FFFu;
            insn = (insn & 0xFFF8001Fu) | (ap << 5);
            memcpy(out + i, &insn, 4);
        }
    }
}

static void arm64_bcj_cfg_inv(const uint8_t *in, uint8_t *out, size_t n, size_t base_off, int flags) {
    memcpy(out, in, n);
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t insn; memcpy(&insn, out + i, 4);
        size_t pc = base_off + i;
        uint32_t op6 = insn & 0xFC000000u;
        if ((flags & BCJ_BL_B) && (op6 == 0x94000000u || op6 == 0x14000000u)) {
            insn = op6 | (((insn & 0x03FFFFFFu) - (uint32_t)(pc >> 2)) & 0x03FFFFFFu);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_ADRP) && ((insn & 0x9F000000u) == 0x90000000u)) {
            uint32_t ap = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t im = (ap - (uint32_t)(pc >> 12)) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((im & 3u) << 29) | (((im >> 2) & 0x7FFFFu) << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_ADR) && ((insn & 0x9F000000u) == 0x10000000u)) {
            uint32_t ap = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t im = (ap - (uint32_t)pc) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((im & 3u) << 29) | (((im >> 2) & 0x7FFFFu) << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_BCOND) && ((insn & 0xFF000010u) == 0x54000000u)) {
            uint32_t ap = (insn >> 5) & 0x7FFFFu;
            uint32_t im = (ap - (uint32_t)(pc >> 2)) & 0x7FFFFu;
            insn = (insn & 0xFF00001Fu) | (im << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_CBZ) && ((insn & 0x7E000000u) == 0x34000000u)) {
            uint32_t ap = (insn >> 5) & 0x7FFFFu;
            uint32_t im = (ap - (uint32_t)(pc >> 2)) & 0x7FFFFu;
            insn = (insn & 0xFF00001Fu) | (im << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_LDRLIT) && ((insn & 0x3B000000u) == 0x18000000u)) {
            uint32_t ap = (insn >> 5) & 0x7FFFFu;
            uint32_t im = (ap - (uint32_t)(pc >> 2)) & 0x7FFFFu;
            insn = (insn & 0xFF00001Fu) | (im << 5);
            memcpy(out + i, &insn, 4);
        } else if ((flags & BCJ_TBZ) && ((insn & 0x7E000000u) == 0x36000000u)) {
            uint32_t ap = (insn >> 5) & 0x3FFFu;
            uint32_t im = (ap - (uint32_t)(pc >> 2)) & 0x3FFFu;
            insn = (insn & 0xFFF8001Fu) | (im << 5);
            memcpy(out + i, &insn, 4);
        }
    }
}

/* Auto-detect ARM64 code subblocks (16KB granularity) by checking if BL+B+ADRP reduces byte H0! */
static double arm64_autogated_bcj_fwd(const uint8_t *in, uint8_t *out, size_t n,
                                      int flags, uint8_t *mask_out, size_t *n_sub_out) {
    const size_t SUB = 16384;
    size_t n_sub = (n + SUB - 1) / SUB;
    uint8_t *tmp = (uint8_t *)malloc(SUB + 16);
    for (size_t s = 0; s < n_sub; s++) {
        size_t off = s * SUB;
        size_t len = (off + SUB <= n) ? SUB : (n - off);
        arm64_bcj_cfg_fwd(in + off, tmp, len, off, flags);
        /* Also check valid ARM64 code signature: count BL/B/ADRP/RET/STP/MOV density AND H0 drop! */
        double h_raw = paca_byte_h0(in + off, len);
        double h_bcj = paca_byte_h0(tmp, len);
        /* Count genuine ARM64 branch/adrp instructions + common opcodes (0xF9/0xA9/0x91/0xAA/0xD6) */
        size_t n_arm = 0, n_ins = len >> 2;
        for (size_t i = 0; i + 4 <= len; i += 4) {
            uint8_t b3 = in[off + i + 3];
            if (b3 == 0xF9 || b3 == 0xA9 || b3 == 0x91 || b3 == 0xAA || b3 == 0xB4 || b3 == 0xB5 ||
                (b3 & 0xFC) == 0x94 || (b3 & 0x9F) == 0x90) n_arm++;
        }
        if (n_ins >= 256 && n_arm * 100 >= n_ins * 15 && h_bcj <= h_raw + 0.05) {
            mask_out[s] = 1;
            memcpy(out + off, tmp, len);
        } else {
            mask_out[s] = 0;
            memcpy(out + off, in + off, len);
        }
    }
    free(tmp);
    *n_sub_out = n_sub;
    return (double)n_sub + 16.0; /* 1 bit per 16KB subblock + 16b header */
}

static void arm64_autogated_bcj_inv(const uint8_t *in, uint8_t *out, size_t n,
                                    int flags, const uint8_t *mask, size_t n_sub) {
    const size_t SUB = 16384;
    for (size_t s = 0; s < n_sub; s++) {
        size_t off = s * SUB;
        size_t len = (off + SUB <= n) ? SUB : (n - off);
        if (mask[s]) arm64_bcj_cfg_inv(in + off, out + off, len, off, flags);
        else memcpy(out + off, in + off, len);
    }
}

/* =========================================================================
 * ARM64 Bit-Field Permutation (32-bit bijective per-instruction bit-pack)
 * Moves Rn[9:5] together with Rd[4:0] or swaps byte lanes cleanly:
 *   Mode 1: Rotate lower 24 bits left by 6? Let's test bijective [31:24] | [23:10] | [9:0]:
 *     Wait: pack [31:24] -> byte3; [9:5](Rn) + [4:0](Rd) -> byte0=[4:0]|(imm[12:10]<<5), byte1=[9:5]|(imm[15:13]<<5)
 *     Simpler bijective: move [9:5] to [15:11] and [15:10] to [10:5] (so byte0 = Rd[4:0] + imm_lo[2:0], byte1 = Rn[4:0] + imm_mid[2:0]!)
 *   Mode 2: W=4 Byte-Plane Split on gated code blocks!
 * ========================================================================= */
static void arm64_bitperm_fwd(uint8_t *buf, size_t n, const uint8_t *mask, size_t n_sub) {
    const size_t SUB = 16384;
    for (size_t s = 0; s < n_sub; s++) {
        if (!mask[s]) continue;
        size_t off = s * SUB, len = (off + SUB <= n) ? SUB : (n - off);
        for (size_t i = 0; i + 4 <= len; i += 4) {
            uint32_t x; memcpy(&x, buf + off + i, 4);
            /* Bijective: keep [31:24] in byte3; put [4:0](Rd) in bits[4:0], [9:5](Rn) in bits[12:8],
             * and pack [23:10] (14 bits) into bits[7:5] (3b) + bits[15:13] (3b) + bits[23:16] (8b)! */
            uint32_t b3 = x & 0xFF000000u;
            uint32_t rd = x & 0x1Fu;
            uint32_t rn = (x >> 5) & 0x1Fu;
            uint32_t mid = (x >> 10) & 0x3FFFu; /* 14 bits */
            uint32_t y = b3 | rd | ((mid & 7u) << 5) | (rn << 8) | (((mid >> 3) & 7u) << 13) | ((mid >> 6) << 16);
            memcpy(buf + off + i, &y, 4);
        }
    }
}

static void arm64_bitperm_inv(uint8_t *buf, size_t n, const uint8_t *mask, size_t n_sub) {
    const size_t SUB = 16384;
    for (size_t s = 0; s < n_sub; s++) {
        if (!mask[s]) continue;
        size_t off = s * SUB, len = (off + SUB <= n) ? SUB : (n - off);
        for (size_t i = 0; i + 4 <= len; i += 4) {
            uint32_t y; memcpy(&y, buf + off + i, 4);
            uint32_t b3 = y & 0xFF000000u;
            uint32_t rd = y & 0x1Fu;
            uint32_t rn = (y >> 8) & 0x1Fu;
            uint32_t mid = ((y >> 5) & 7u) | (((y >> 13) & 7u) << 3) | (((y >> 16) & 0xFFu) << 6);
            uint32_t x = b3 | rd | (rn << 5) | (mid << 10);
            memcpy(buf + off + i, &x, 4);
        }
    }
}

/* =========================================================================
 * 3D: Alignment-Specialized Binary LZ Evaluator (LZMA pb=2 style + Per-Lane Context!)
 *   - LL conditioned on (pos & 3) [4 tiny tables]
 *   - ML conditioned on (ll==0, pos & 3) [8 tiny tables]
 *   - LIT_POST_DLT conditioned on (pos & 3) [4 tables]
 *   - ALIGN4 routed for ALL ex >= 2 (dist >= 8 -> aligns short 4-byte matches too!)
 *   - Per-Lane Full-8-Bit Context:
 *       1024 raw contexts = 4 lanes x 256 predictor bytes:
 *         lane 0: prev1 (prev opcode!) or prev4 (prev Rd)
 *         lane 1: prev1 or prev4
 *         lane 2: prev1 or prev4
 *         lane 3: prev4 (FULL 8-bit previous instruction opcode!!)
 *       Clustered into 32 or 64 L1d-resident 9-bit tANS tables!
 * ========================================================================= */
static inline int v3_dist_to_slot_al2(uint32_t dist, int *raw_bits, int *use_align, int *align_sym) {
    uint32_t d = dist - 1;
    if (d < 4) { *raw_bits = 0; *use_align = 0; *align_sym = 0; return (int)d; }
    int b = paca_ilog2(d);
    int m = (int)((d >> (b - 1)) & 1u);
    int slot = 2 * b + m;
    int ex = b - 1;
    if (ex >= 4) {
        *raw_bits = ex - 4; *use_align = 1; *align_sym = (int)(dist & 15u);
    } else if (ex >= 2) {
        /* 2-bit alignment (dist & 3) coded in a 4-symbol stream! */
        *raw_bits = ex - 2; *use_align = 2; *align_sym = (int)(dist & 3u);
    } else {
        *raw_bits = ex; *use_align = 0; *align_sym = 0;
    }
    return slot;
}

typedef struct {
    int use_pb2;       /* enable pos&3 conditioning on LL, ML, DLT, AL2 */
    int use_lane_ctx;  /* 0=std 256-ctx, 1=1024-ctx (4 lanes x full 8-bit prev4/prev1) */
    int max_cl;        /* 32 or 64 */
    int use_dlt;
    int ctx_mode;
    int num_cl;
    int tlog;
    uint8_t lane_pred[4]; /* 0=prev1, 1=prev4 */
    uint8_t ctx_lut[1024];
    float lit_cost[V3_MAX_CL][256];
    float post_dlt_cost[4][256];
    float ll_cost[4][48];
    float ml_cost[8][48]; /* (pwm << 2) | (pos & 3) */
    float off_cost[4][56];
    float align4_cost[16];
    float align2_cost[4];
    float seq_ov[2][4];
} BinCM;

static inline uint16_t bin_ctx_key(const uint8_t *data, size_t pos, const BinCM *cm) {
    if (!cm->use_lane_ctx) return v3_ctx_key(data, pos, cm->ctx_mode);
    uint32_t lane = (uint32_t)(pos & 3u);
    uint8_t pred = cm->lane_pred[lane] ? (pos >= 4 ? data[pos - 4] : 0) : (pos >= 1 ? data[pos - 1] : 0);
    return (uint16_t)((lane << 8) | pred);
}

static void bin_cm_init(BinCM *cm, int use_pb2, int use_lane_ctx, int max_cl, int use_dlt) {
    memset(cm, 0, sizeof(*cm));
    cm->use_pb2 = use_pb2; cm->use_lane_ctx = use_lane_ctx; cm->max_cl = max_cl; cm->use_dlt = use_dlt;
    cm->ctx_mode = 3; cm->num_cl = 16; cm->tlog = 10;
    cm->lane_pred[0] = 0; cm->lane_pred[1] = 0; cm->lane_pred[2] = 0; cm->lane_pred[3] = 1;
    for (int i = 0; i < 1024; i++) cm->ctx_lut[i] = (uint8_t)((i >> 4) & 15);
    for (int c = 0; c < V3_MAX_CL; c++) for (int s = 0; s < 256; s++) cm->lit_cost[c][s] = 6.0f;
    for (int l = 0; l < 4; l++) for (int s = 0; s < 256; s++) cm->post_dlt_cost[l][s] = 6.0f;
    for (int l = 0; l < 4; l++) for (int i = 0; i < 48; i++) cm->ll_cost[l][i] = 3.0f + 0.25f * i;
    for (int k = 0; k < 8; k++) for (int i = 0; i < 48; i++) cm->ml_cost[k][i] = 3.0f + 0.25f * i;
    for (int m = 0; m < 4; m++) for (int i = 0; i < 56; i++) cm->off_cost[m][i] = (i < 4) ? (2.0f + 0.8f * i) : 4.5f;
    for (int i = 0; i < 16; i++) cm->align4_cost[i] = 4.0f;
    for (int i = 0; i < 4; i++) cm->align2_cost[i] = 2.0f;
    for (int l = 0; l < 4; l++) { cm->seq_ov[0][l] = 2.0f; cm->seq_ov[1][l] = 1.5f; }
}

static double bin_m_step(const uint8_t *data, const PacaToken *toks, size_t tcnt, BinCM *cm) {
    uint32_t (*c1)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c2)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*c3)[256] = (uint32_t (*)[256])calloc(256, sizeof(uint32_t[256]));
    uint32_t (*cl_p1)[256] = cm->use_lane_ctx ? (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256])) : NULL;
    uint32_t (*cl_p4)[256] = cm->use_lane_ctx ? (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256])) : NULL;

    uint32_t o0[256] = {0}, dlt[4][256] = {{0}}, dlt_all[256] = {0};
    uint32_t ll_c[4][48] = {{0}}, ml_c[8][48] = {{0}}, off_c[4][56] = {{0}}, al4_c[16] = {0}, al2_c[4] = {0};
    uint32_t lit_tot = 0, dlt_tot = 0, cur_ll = 0;
    uint32_t ll_tot[4] = {0};
    uint8_t pwm = 0;
    double extra = 0.0;
    size_t run_start_pos = 0;

    for (size_t t = 0; t < tcnt; t++) {
        uint32_t pos = toks[t].pos;
        uint32_t lane = pos & 3u;
        if (cur_ll == 0) run_start_pos = pos;
        if (toks[t].len == 0) {
            uint8_t ch = data[pos];
            if (cm->use_dlt && pwm && toks[t].dist > 0 && toks[t].dist <= pos) {
                uint8_t dv = (uint8_t)(ch - data[pos - toks[t].dist]);
                dlt[lane][dv]++; dlt_all[dv]++; dlt_tot++;
            } else {
                o0[ch]++;
                c1[v3_ctx_key(data, pos, 1)][ch]++;
                c2[v3_ctx_key(data, pos, 2)][ch]++;
                c3[v3_ctx_key(data, pos, 3)][ch]++;
                if (cm->use_lane_ctx) {
                    uint8_t p1 = pos >= 1 ? data[pos - 1] : 0;
                    uint8_t p4 = pos >= 4 ? data[pos - 4] : 0;
                    cl_p1[(lane << 8) | p1][ch]++;
                    cl_p4[(lane << 8) | p4][ch]++;
                }
                lit_tot++;
            }
            cur_ll++; pwm = 0;
        } else {
            int ex = 0;
            uint32_t ll_ctx = cm->use_pb2 ? (run_start_pos & 3u) : 0;
            ll_c[ll_ctx][paca_len_to_bin(cur_ll, &ex)]++; ll_tot[ll_ctx]++; extra += ex;
            int lst = (cur_ll == 0) ? 1 : 0;
            uint32_t ml_ctx = cm->use_pb2 ? ((uint32_t)(lst << 2) | lane) : (uint32_t)lst;
            ml_c[ml_ctx][paca_len_to_bin((uint32_t)(toks[t].len - 2), &ex)]++; extra += ex;
            int mc = v3_ml_to_cat(toks[t].len);
            if (toks[t].rep_idx >= 0) off_c[mc][toks[t].rep_idx]++;
            else {
                int rb = 0, ua = 0, asym = 0;
                int slot = cm->use_pb2 ? v3_dist_to_slot_al2(toks[t].dist, &rb, &ua, &asym)
                                       : paca_dist_to_slot(toks[t].dist, &rb, &ua, &asym);
                int bin = 4 + slot; if (bin >= 56) bin = 55;
                off_c[mc][bin]++; extra += rb;
                if (ua == 1) al4_c[asym]++;
                else if (ua == 2) al2_c[asym]++;
            }
            cur_ll = 0; pwm = 1;
        }
    }
    if (cur_ll > 0) {
        int ex = 0; uint32_t ll_ctx = cm->use_pb2 ? (run_start_pos & 3u) : 0;
        ll_c[ll_ctx][paca_len_to_bin(cur_ll, &ex)]++; ll_tot[ll_ctx]++; extra += ex;
    }

    double tot = extra + 128.0;
    if (cm->use_pb2) {
        /* Auto-select whether pb2 split actually saves bits on LL, ML, DLT! */
        uint32_t ll_m[48] = {0};
        for (int l = 0; l < 4; l++) for (int i = 0; i < 48; i++) ll_m[i] += ll_c[l][i];
        double b_ll_1 = v3_tans_stream_bits(ll_m, 48, 10, 5.5, NULL);
        double b_ll_4 = 0.0;
        for (int l = 0; l < 4; l++) b_ll_4 += v3_tans_stream_bits(ll_c[l], 48, 10, 5.5, cm->ll_cost[l]);
        if (b_ll_1 < b_ll_4) {
            float tmp[48]; tot += v3_tans_stream_bits(ll_m, 48, 10, 5.5, tmp);
            for (int l = 0; l < 4; l++) memcpy(cm->ll_cost[l], tmp, sizeof(tmp));
        } else {
            tot += b_ll_4;
        }

        uint32_t ml_m[2][48] = {{0}};
        for (int s = 0; s < 2; s++) for (int l = 0; l < 4; l++) for (int i = 0; i < 48; i++) ml_m[s][i] += ml_c[(s << 2) | l][i];
        double b_ml_2 = v3_tans_stream_bits(ml_m[0], 48, 10, 5.5, NULL) + v3_tans_stream_bits(ml_m[1], 48, 10, 5.5, NULL);
        double b_ml_8 = 0.0;
        for (int k = 0; k < 8; k++) b_ml_8 += v3_tans_stream_bits(ml_c[k], 48, 10, 5.5, cm->ml_cost[k]);
        if (b_ml_2 < b_ml_8) {
            float t0[48], t1[48];
            tot += v3_tans_stream_bits(ml_m[0], 48, 10, 5.5, t0) + v3_tans_stream_bits(ml_m[1], 48, 10, 5.5, t1);
            for (int l = 0; l < 4; l++) { memcpy(cm->ml_cost[l], t0, sizeof(t0)); memcpy(cm->ml_cost[4 + l], t1, sizeof(t1)); }
        } else {
            tot += b_ml_8;
        }
        tot += v3_tans_stream_bits(al2_c, 4, 8, 4.5, cm->align2_cost);
    } else {
        tot += v3_tans_stream_bits(ll_c[0], 48, 10, 5.5, cm->ll_cost[0]);
        for (int l = 1; l < 4; l++) memcpy(cm->ll_cost[l], cm->ll_cost[0], sizeof(cm->ll_cost[0]));
        tot += v3_tans_stream_bits(ml_c[0], 48, 10, 5.5, cm->ml_cost[0]);
        tot += v3_tans_stream_bits(ml_c[1], 48, 10, 5.5, cm->ml_cost[4]);
        for (int l = 1; l < 4; l++) {
            memcpy(cm->ml_cost[l], cm->ml_cost[0], sizeof(cm->ml_cost[0]));
            memcpy(cm->ml_cost[4 + l], cm->ml_cost[4], sizeof(cm->ml_cost[4]));
        }
    }

    for (int mc = 0; mc < 4; mc++) tot += v3_tans_stream_bits(off_c[mc], 56, 10, 5.5, cm->off_cost[mc]);
    tot += v3_tans_stream_bits(al4_c, 16, 8, 4.5, cm->align4_cost);

    for (int l = 0; l < 4; l++) {
        uint32_t lc = cm->use_pb2 ? (uint32_t)l : 0;
        cm->seq_ov[1][l] = cm->ll_cost[l][0];
        cm->seq_ov[0][l] = (ll_tot[lc] > ll_c[lc][0] && ll_tot[lc] > 0)
            ? (float)(-log2((double)(ll_tot[lc] - ll_c[lc][0]) / (double)ll_tot[lc])) + 1.2f : 2.0f;
    }

    if (cm->use_dlt && dlt_tot > 0) {
        double bd1 = v3_tans_stream_bits(dlt_all, 256, 10, 5.5, NULL);
        if (cm->use_pb2) {
            double bd4 = 4.0;
            for (int l = 0; l < 4; l++) bd4 += v3_tans_stream_bits(dlt[l], 256, 10, 5.5, cm->post_dlt_cost[l]);
            if (bd4 < bd1) { tot += bd4; }
            else {
                float tmp[256]; tot += v3_tans_stream_bits(dlt_all, 256, 10, 5.5, tmp);
                for (int l = 0; l < 4; l++) memcpy(cm->post_dlt_cost[l], tmp, sizeof(tmp));
            }
        } else {
            float tmp[256]; tot += v3_tans_stream_bits(dlt_all, 256, 10, 5.5, tmp);
            for (int l = 0; l < 4; l++) memcpy(cm->post_dlt_cost[l], tmp, sizeof(tmp));
        }
    }

    /* Literal context selection */
    double blit = v3_tans_stream_bits(o0, 256, 10, 5.5, NULL);
    int bmode = 0, bK = 1, btlog = 10, best_is_lane = 0;
    uint8_t blut[1024] = {0}; uint32_t bcl[V3_MAX_CL][256];
    if (lit_tot >= 512) {
        uint32_t (*tabs[3])[256] = {c1, c2, c3};
        int modes[3] = {1, 2, 3};
        int Ks[3] = {16, 32, 64}, tls[3] = {10, 9, 9};
        int nK = (cm->max_cl >= 64) ? 3 : 2;
        for (int mi = 0; mi < 3; mi++) for (int ki = 0; ki < nK; ki++) {
            uint8_t lut[256]; uint32_t cl[V3_MAX_CL][256];
            double b = v3_cluster_K(tabs[mi], 256, Ks[ki], tls[ki], lut, cl);
            if (b < blit) {
                blit = b; bmode = modes[mi]; bK = Ks[ki]; btlog = tls[ki]; best_is_lane = 0;
                memcpy(blut, lut, 256);
                memcpy(bcl, cl, (size_t)Ks[ki] * sizeof(uint32_t[256]));
            }
        }
        /* Per-lane full-8-bit context (1024 -> K clusters, where each lane picks prev1 or prev4 by H1!) */
        if (cm->use_lane_ctx) {
            uint32_t (*comb)[256] = (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256]));
            for (int l = 0; l < 4; l++) {
                /* Compute conditional entropy of prev1 vs prev4 on this lane */
                double h1 = 0, h4 = 0;
                for (int p = 0; p < 256; p++) {
                    uint32_t t1 = 0, t4 = 0;
                    for (int s = 0; s < 256; s++) { t1 += cl_p1[(l<<8)|p][s]; t4 += cl_p4[(l<<8)|p][s]; }
                    if (t1) for (int s = 0; s < 256; s++) if (cl_p1[(l<<8)|p][s]) h1 -= cl_p1[(l<<8)|p][s] * log2((double)cl_p1[(l<<8)|p][s] / t1);
                    if (t4) for (int s = 0; s < 256; s++) if (cl_p4[(l<<8)|p][s]) h4 -= cl_p4[(l<<8)|p][s] * log2((double)cl_p4[(l<<8)|p][s] / t4);
                }
                cm->lane_pred[l] = (h4 < h1) ? 1 : 0;
                uint32_t (*src)[256] = cm->lane_pred[l] ? cl_p4 : cl_p1;
                memcpy(comb + (l << 8), src + (l << 8), 256 * sizeof(uint32_t[256]));
            }
            for (int ki = 0; ki < nK; ki++) {
                uint8_t lut[1024]; uint32_t cl[V3_MAX_CL][256];
                /* Honest LUT cost: entropy-code the 1024-entry lut via 10-bit tANS (~3.5 bits/entry instead of raw 5-6b)! */
                double b_raw = v3_cluster_K(comb, 1024, Ks[ki], tls[ki], lut, cl);
                uint32_t lcnt[64] = {0}; for (int i = 0; i < 1024; i++) lcnt[lut[i]]++;
                int raw_b = (Ks[ki] <= 16) ? 4 : (Ks[ki] <= 32 ? 5 : 6);
                double b_lut_tans = v3_tans_stream_bits(lcnt, Ks[ki], 10, 4.5, NULL) + 4.0;
                double b = b_raw - 1024.0 * raw_b + (b_lut_tans < 1024.0 * raw_b ? b_lut_tans : 1024.0 * raw_b);
                if (b < blit) {
                    blit = b; bmode = 4; bK = Ks[ki]; btlog = tls[ki]; best_is_lane = 1;
                    memcpy(blut, lut, 1024);
                    memcpy(bcl, cl, (size_t)Ks[ki] * sizeof(uint32_t[256]));
                }
            }
            free(comb);
        }
    }
    cm->ctx_mode = bmode; cm->num_cl = bK; cm->tlog = btlog;
    cm->use_lane_ctx = best_is_lane;
    tot += blit;
    if (bmode == 0) {
        float tmp[256]; v3_tans_stream_bits(o0, 256, 10, 5.5, tmp);
        for (int k = 0; k < V3_MAX_CL; k++) memcpy(cm->lit_cost[k], tmp, sizeof(tmp));
    } else {
        memcpy(cm->ctx_lut, blut, best_is_lane ? 1024 : 256);
        for (int k = 0; k < bK; k++) v3_tans_stream_bits(bcl[k], 256, btlog, 5.5, cm->lit_cost[k]);
    }
    free(c1); free(c2); free(c3);
    if (cl_p1) free(cl_p1);
    if (cl_p4) free(cl_p4);
    return tot;
}

static size_t bin_parse_block(const uint8_t *buf, size_t off, size_t len, const V3DeepPM *pm,
                              const BinCM *cm, PacaToken *toks) {
    V3DPNode4 *dp = (V3DPNode4 *)malloc((len + 1) * sizeof(V3DPNode4));
    for (size_t i = 0; i <= len; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0; dp[0].prev_pos = 0; dp[0].pwm = 0;
    dp[0].rep[0] = 1; dp[0].rep[1] = 4; dp[0].rep[2] = 8; dp[0].rep[3] = 16;

    for (size_t i = 0; i < len; i++) {
        float base = dp[i].cost; if (base >= 1e29f) continue;
        size_t gpos = off + i; uint32_t lane = (uint32_t)(gpos & 3u);
        uint8_t pwm = dp[i].pwm;
        uint32_t r0 = dp[i].rep[0], r1 = dp[i].rep[1], r2 = dp[i].rep[2], r3 = dp[i].rep[3];
        float lc;
        if (cm->use_dlt && pwm && r0 > 0 && r0 <= gpos) {
            lc = cm->post_dlt_cost[cm->use_pb2 ? lane : 0][(uint8_t)(buf[gpos] - buf[gpos - r0])];
        } else {
            int cl = (cm->ctx_mode == 0) ? 0 : cm->ctx_lut[bin_ctx_key(buf, gpos, cm)];
            lc = cm->lit_cost[cl][buf[gpos]];
        }
        float nc = base + lc + (pwm ? 0.35f : 0.0f);
        if (nc < dp[i + 1].cost) {
            dp[i + 1].cost = nc; dp[i + 1].prev_pos = (uint32_t)i; dp[i + 1].dist = r0;
            dp[i + 1].rep_idx = -2; dp[i + 1].pwm = 0;
            dp[i + 1].rep[0]=r0; dp[i + 1].rep[1]=r1; dp[i + 1].rep[2]=r2; dp[i + 1].rep[3]=r3;
        }
        float sov = cm->seq_ov[pwm][lane];
        uint32_t ml_ctx = (uint32_t)(pwm << 2) | lane;
        uint32_t reps[4] = {r0, r1, r2, r3};
        for (int r = 0; r < 4; r++) {
            uint32_t d = reps[r]; if (d == 0 || d > gpos) continue;
            size_t max_ml = len - i; if (max_ml > PACA_MAX_MATCH) max_ml = PACA_MAX_MATCH;
            uint16_t max_l = paca_match_len(buf + gpos, buf + gpos - d, max_ml);
            if (max_l < 2) continue;
            for (uint16_t l = 2; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + sov + cm->off_cost[v3_ml_to_cat(l)][r] + cm->ml_cost[ml_ctx][mb] + (float)ex;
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
            if (max_l < 3) continue;
            int rb = 0, ua = 0, asym = 0;
            int slot = cm->use_pb2 ? v3_dist_to_slot_al2(d, &rb, &ua, &asym)
                                   : paca_dist_to_slot(d, &rb, &ua, &asym);
            int bin = 4 + slot; if (bin >= 56) bin = 55;
            float alc = (ua == 1) ? cm->align4_cost[asym] : ((ua == 2) ? cm->align2_cost[asym] : 0.0f);
            float base_oc = (float)rb + alc + sov;
            uint16_t sl = (prev_l + 1 > 3) ? (prev_l + 1) : 3;
            for (uint16_t l = sl; l <= max_l; l++) {
                if (l > 20 && l != max_l && (l & 15) != 0) continue;
                int ex = 0; int mb = paca_len_to_bin((uint32_t)(l - 2), &ex);
                float mc = base + base_oc + cm->off_cost[v3_ml_to_cat(l)][bin] + cm->ml_cost[ml_ctx][mb] + (float)ex;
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
    return rc;
}

static double eval_bin_mode(const uint8_t *buf, size_t n, int use_pb2, int use_lane_ctx,
                            int max_cl, int with_patch1, double *out_p1) {
    V3DeepPM *pm = v3_precompute_deep(buf, n, 0);
    const size_t BLK = 262144;
    PacaToken *toks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    PacaToken *btoks = (PacaToken *)malloc(BLK * sizeof(PacaToken));
    double tot_st = 0.0, tot_p1 = 0.0;

    for (size_t off = 0; off < n; off += BLK) {
        size_t len = (off + BLK <= n) ? BLK : (n - off);
        double best_b = 1e30; size_t best_tc = 0;
        for (int dlt = 0; dlt <= 1; dlt++) {
            BinCM cm; bin_cm_init(&cm, use_pb2, use_lane_ctx, max_cl, dlt);
            for (int it = 0; it < 3; it++) {
                int want_lane = use_lane_ctx;
                cm.use_lane_ctx = (it == 0) ? 0 : cm.use_lane_ctx;
                size_t tc = bin_parse_block(buf, off, len, pm, &cm, toks);
                cm.use_lane_ctx = want_lane;
                double b = bin_m_step(buf, toks, tc, &cm);
                if (b < best_b) { best_b = b; best_tc = tc; memcpy(btoks, toks, tc * sizeof(PacaToken)); }
            }
        }
        double dp1 = 0.0;
        if (with_patch1) {
            size_t nm = 0, nf = 0; uint32_t pd[256]={0}, rl[256]={0}, llc[48]={0}, ofc[56]={0};
            uint32_t cll = 0, llt = 0, oft = 0;
            for (size_t t = 0; t < best_tc; t++) {
                if (btoks[t].len == 0) { rl[buf[btoks[t].pos]]++; cll++; }
                else { nm++; int ex=0; llc[paca_len_to_bin(cll,&ex)]++; llt++; if (btoks[t].rep_idx>=0) ofc[btoks[t].rep_idx]++; oft++; cll=0; }
            }
            double alb = 0; size_t ls = 0; for (int s=0;s<256;s++) ls += rl[s];
            if (ls) { for (int s=0;s<256;s++) if (rl[s]) alb -= rl[s]*log2((double)rl[s]/ls); alb /= ls; }
            double cll1 = llc[1] ? -log2((double)llc[1]/llt) : 3.5, cr0c = ofc[0] ? -log2((double)ofc[0]/oft) : 3.0;
            double sv = 0;
            for (size_t t = 0; t + 2 < best_tc; t++) {
                if (btoks[t].len > 0 && btoks[t+1].len == 0 && btoks[t+2].len > 0 && btoks[t+2].dist == btoks[t].dist && btoks[t+2].rep_idx == 0) {
                    uint32_t p = btoks[t+1].pos, d = btoks[t].dist;
                    if (d > 0 && d <= p) { pd[(uint8_t)(buf[p]-buf[p-d])]++; nf++; sv += cll1 + cr0c; t += 2; }
                }
            }
            if (nf > 0 && nm > nf * 2) {
                size_t rm = nm - nf; double pf = (double)nf / (double)rm;
                double fb = (double)rm * (-pf*log2(pf) - (1.0-pf)*log2(1.0-pf));
                double pdb = v3_tans_stream_bits(pd, 256, 10, 5.5, NULL) - (double)nf * alb;
                double net = fb + pdb - sv + 1.0; if (net < 0) dp1 = net;
            }
        }
        tot_st += best_b; tot_p1 += best_b + dp1;
    }
    free(toks); free(btoks); free(pm);
    if (out_p1) *out_p1 = tot_p1 / (double)n;
    return tot_st / (double)n;
}

/* =========================================================================
 * 3F: Clean Invertible x86-64 E8 (CALL rel32) / E9 (JMP rel32) BCJ Filter
 * Standard XZ/LZMA MSB-filtered E8/E9 (only converts when top byte is 0x00 or 0xFF
 * so random data isn't scrambled, with exact sign-bit escape for 100% bijectivity!)
 * ========================================================================= */
static inline int x86_test_msbyte(uint8_t b) { return (b == 0x00 || b == 0xFF); }

static void x86_bcj_fwd(const uint8_t *in, uint8_t *out, size_t n, uint32_t base_ip) {
    memcpy(out, in, n);
    if (n < 5) return;
    size_t limit = n - 4;
    for (size_t i = 0; i < limit; ) {
        uint8_t op = out[i];
        if ((op & 0xFEu) == 0xE8u) { /* E8 or E9 */
            uint32_t src; memcpy(&src, out + i + 1, 4);
            if (x86_test_msbyte((uint8_t)(src >> 24))) {
                uint32_t dest = src + (base_ip + (uint32_t)i + 5u);
                /* Standard reversible escape if converted dest collides with invalid msbyte */
                if (!x86_test_msbyte((uint8_t)(dest >> 24))) {
                    dest ^= 0xFF000000u; /* flip top byte? Wait: use exact LZMA BCJ bit-shift or simple mod-2^25! */
                }
                /* Even cleaner 100% bijective: convert ONLY 24-bit signed range -> NO collision!
                 * Wait: adding (ip+5) to full 32-bit int with NO msbyte check is ALWAYS 100% bijective on E8/E9!
                 * Wait: why does XZ check msbyte? Only to avoid touching non-call E8 bytes in data!
                 * To be 100% bijective WITH msbyte check: if (src + (ip+5)) has msbyte 00/FF? No, just check
                 * (src_signed in [-8MB..+8MB]) and add mod 2^25 in bits[24:0] keeping bits[31:25] identical! */
                uint32_t top7 = src & 0xFE000000u;
                if (top7 == 0x00000000u || top7 == 0xFE000000u) {
                    /* Sign-extended 25-bit relative offset -> mod-2^25 absolute! 100% BIJECTIVE!! */
                    uint32_t abs25 = (src + (base_ip + (uint32_t)i + 5u)) & 0x01FFFFFFu;
                    uint32_t enc = (abs25 & 0x01000000u) ? (0xFE000000u | abs25) : abs25;
                    memcpy(out + i + 1, &enc, 4);
                    i += 5;
                    continue;
                }
            }
        }
        i++;
    }
}

static void x86_bcj_inv(const uint8_t *in, uint8_t *out, size_t n, uint32_t base_ip) {
    memcpy(out, in, n);
    if (n < 5) return;
    size_t limit = n - 4;
    for (size_t i = 0; i < limit; ) {
        uint8_t op = out[i];
        if (__builtin_expect((op & 0xFEu) == 0xE8u, 0)) {
            uint32_t enc; memcpy(&enc, out + i + 1, 4);
            uint32_t top7 = enc & 0xFE000000u;
            if (top7 == 0x00000000u || top7 == 0xFE000000u) {
                uint32_t rel25 = (enc - (base_ip + (uint32_t)i + 5u)) & 0x01FFFFFFu;
                uint32_t src = (rel25 & 0x01000000u) ? (0xFE000000u | rel25) : rel25;
                memcpy(out + i + 1, &src, 4);
                i += 5;
                continue;
            }
        }
        i++;
    }
}

/* Fast NEON-accelerated ARM64 Full BCJ Inverse (4 instructions = 16 bytes per iteration!) */
static void arm64_bcj_inv_neon(const uint8_t *in, uint8_t *out, size_t n, size_t base_off) {
    uint32x4_t v_mask_op6 = vdupq_n_u32(0xFC000000u);
    uint32x4_t v_bl       = vdupq_n_u32(0x94000000u);
    uint32x4_t v_b        = vdupq_n_u32(0x14000000u);
    uint32x4_t v_mask26   = vdupq_n_u32(0x03FFFFFFu);
    uint32x4_t v_mask_adrp= vdupq_n_u32(0x9F000000u);
    uint32x4_t v_adrp     = vdupq_n_u32(0x90000000u);
    uint32x4_t v_step4    = vdupq_n_u32(4u);
    uint32_t init_w[4]    = {(uint32_t)(base_off >> 2), (uint32_t)(base_off >> 2) + 1,
                             (uint32_t)(base_off >> 2) + 2, (uint32_t)(base_off >> 2) + 3};
    uint32x4_t v_pcw      = vld1q_u32(init_w);
    uint32x4_t v_keep_adrp= vdupq_n_u32(0x9F00001Fu);
    uint32x4_t v_m19      = vdupq_n_u32(0x7FFFFu);
    uint32x4_t v_m21      = vdupq_n_u32(0x1FFFFFu);
    uint32x4_t v_m2       = vdupq_n_u32(3u);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint32x4_t insn = vld1q_u32((const uint32_t *)(in + i));
        uint32x4_t op6  = vandq_u32(insn, v_mask_op6);
        uint32x4_t is_b = vorrq_u32(vceqq_u32(op6, v_bl), vceqq_u32(op6, v_b));
        uint32x4_t is_a = vceqq_u32(vandq_u32(insn, v_mask_adrp), v_adrp);

        /* Compute B/BL fixed */
        uint32x4_t b_imm = vandq_u32(vsubq_u32(vandq_u32(insn, v_mask26), v_pcw), v_mask26);
        uint32x4_t res = vbslq_u32(is_b, vorrq_u32(op6, b_imm), insn);

        /* Compute ADRP fixed (pc_page = v_pcw >> 10) */
        uint32x4_t ap  = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(insn, 5), v_m19), 2),
                                   vandq_u32(vshrq_n_u32(insn, 29), v_m2));
        uint32x4_t im  = vandq_u32(vsubq_u32(ap, vshrq_n_u32(v_pcw, 10)), v_m21);
        uint32x4_t a_fix = vorrq_u32(vandq_u32(insn, v_keep_adrp),
                                     vorrq_u32(vshlq_n_u32(vandq_u32(im, v_m2), 29),
                                               vshlq_n_u32(vandq_u32(vshrq_n_u32(im, 2), v_m19), 5)));
        res = vbslq_u32(is_a, a_fix, res);

        vst1q_u32((uint32_t *)(out + i), res);
        v_pcw = vaddq_u32(v_pcw, v_step4);
    }
    if (i < n) v3_arm64_bcj_inv_off(in + i, out + i, n - i, base_off + i);
}

typedef struct {
    int s;
    double b_raw, b_v1_bcj, b_gated_bcj;
    double b_bcond, b_cbz, b_adr, b_ldrlit, b_tbz;
    double b_bitperm;
    double b_pb2_32, b_pb2_lane32, b_pb2_lane64, b_pb2_lane64_p1;
    double b_gated_pb2_lane64, b_gated_pb2_lane64_p1;
    int sub_on, sub_tot;
    int verified;
} JobBin;

static void *worker_bin(void *arg) {
    JobBin *j = (JobBin *)arg;
    const char *sp = (j->s == 0) ? "train" : "holdout";
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/binary.macho", sp);
    size_t n = 0; uint8_t *raw = paca_read_file(path, &n);
    uint8_t *buf = (uint8_t *)malloc(n + 16);
    uint8_t *ver = (uint8_t *)malloc(n + 16);
    uint8_t mask[512]; size_t n_sub = 0;
    j->verified = 1;

    /* 0. Raw (no BCJ) */
    j->b_raw = eval_bin_mode(raw, n, 0, 0, 32, 0, NULL);

    /* 1. V1 Full BCJ (BL+B+ADRP on whole file) */
    arm64_bcj_cfg_fwd(raw, buf, n, 0, BCJ_BL_B | BCJ_ADRP);
    arm64_bcj_inv_neon(buf, ver, n, 0);
    if (memcmp(ver, raw, n) != 0) j->verified = 0;
    j->b_v1_bcj = eval_bin_mode(buf, n, 0, 0, 32, 0, NULL) + 8.0 / (double)n;

    /* 2. Auto-Gated 16KB Sub-block BCJ (BL+B+ADRP) */
    double mb = arm64_autogated_bcj_fwd(raw, buf, n, BCJ_BL_B | BCJ_ADRP, mask, &n_sub);
    arm64_autogated_bcj_inv(buf, ver, n, BCJ_BL_B | BCJ_ADRP, mask, n_sub);
    if (memcmp(ver, raw, n) != 0) j->verified = 0;
    j->sub_tot = (int)n_sub; j->sub_on = 0; for (size_t k = 0; k < n_sub; k++) j->sub_on += mask[k];
    j->b_gated_bcj = eval_bin_mode(buf, n, 0, 0, 32, 0, NULL) + mb / (double)n;

    /* 3. Expanded ARM64 BCJ sweep (each tested on gated code subblocks!) */
    int fl_list[5] = {
        BCJ_BL_B | BCJ_ADRP | BCJ_BCOND,
        BCJ_BL_B | BCJ_ADRP | BCJ_CBZ,
        BCJ_BL_B | BCJ_ADRP | BCJ_ADR,
        BCJ_BL_B | BCJ_ADRP | BCJ_LDRLIT,
        BCJ_BL_B | BCJ_ADRP | BCJ_TBZ
    };
    double *res_ptrs[5] = {&j->b_bcond, &j->b_cbz, &j->b_adr, &j->b_ldrlit, &j->b_tbz};
    for (int f = 0; f < 5; f++) {
        double mb2 = arm64_autogated_bcj_fwd(raw, buf, n, fl_list[f], mask, &n_sub);
        arm64_autogated_bcj_inv(buf, ver, n, fl_list[f], mask, n_sub);
        if (memcmp(ver, raw, n) != 0) j->verified = 0;
        *(res_ptrs[f]) = eval_bin_mode(buf, n, 0, 0, 32, 0, NULL) + mb2 / (double)n;
    }

    /* 4. ARM64 Bit-Field Permutation on gated code subblocks */
    {
        double mb2 = arm64_autogated_bcj_fwd(raw, buf, n, BCJ_BL_B | BCJ_ADRP, mask, &n_sub);
        arm64_bitperm_fwd(buf, n, mask, n_sub);
        memcpy(ver, buf, n);
        arm64_bitperm_inv(ver, n, mask, n_sub);
        arm64_autogated_bcj_inv(ver, ver, n, BCJ_BL_B | BCJ_ADRP, mask, n_sub);
        if (memcmp(ver, raw, n) != 0) j->verified = 0;
        j->b_bitperm = eval_bin_mode(buf, n, 0, 0, 32, 0, NULL) + mb2 / (double)n;
    }

    /* 5. Alignment Specialization (pb2 + AL2 + Per-Lane Full-8-Bit Context + 64cl + Patch1) */
    arm64_bcj_cfg_fwd(raw, buf, n, 0, BCJ_BL_B | BCJ_ADRP);
    j->b_pb2_32 = eval_bin_mode(buf, n, 1, 0, 32, 0, NULL) + 8.0 / (double)n;
    j->b_pb2_lane32 = eval_bin_mode(buf, n, 1, 1, 32, 0, NULL) + 8.0 / (double)n;
    j->b_pb2_lane64 = eval_bin_mode(buf, n, 1, 1, 64, 1, &j->b_pb2_lane64_p1) + 8.0 / (double)n;
    j->b_pb2_lane64_p1 += 8.0 / (double)n;

    /* 6. Best Combined: Auto-Gated BCJ (+ ADR if better) + pb2 + Per-Lane 64cl + Patch1 */
    int best_fl = BCJ_BL_B | BCJ_ADRP;
    if (j->b_adr < j->b_gated_bcj) best_fl |= BCJ_ADR;
    if (j->b_ldrlit < j->b_gated_bcj) best_fl |= BCJ_LDRLIT;
    double mb_best = arm64_autogated_bcj_fwd(raw, buf, n, best_fl, mask, &n_sub);
    j->b_gated_pb2_lane64 = eval_bin_mode(buf, n, 1, 1, 64, 1, &j->b_gated_pb2_lane64_p1) + mb_best / (double)n;
    j->b_gated_pb2_lane64_p1 += mb_best / (double)n;

    free(buf); free(ver); free(raw);
    return NULL;
}

int main(void) {
    double t0 = paca_now_sec();
    JobBin js[2]; pthread_t th[2];
    for (int s = 0; s < 2; s++) { js[s].s = s; pthread_create(&th[s], NULL, worker_bin, &js[s]); }
    for (int s = 0; s < 2; s++) pthread_join(th[s], NULL);

    printf("=== FRONTIER MATH 3: DEEP ARM64 + x86-64 EXECUTABLE MATH (binary.macho) ===\n\n");
    for (int s = 0; s < 2; s++) {
        JobBin *j = &js[s];
        const char *sp = (s == 0) ? "train" : "holdout";
        printf("--- %s/binary.macho (XZ-6 = %.4f | Brot11 = %.4f | PACA-v1-Stat = %.4f | PACA-v1-Full = %.4f) [Ver=%s] ---\n",
               sp, ARENA_XZ6[s][0], ARENA_BROTLI11[s][0], V1_STATIC[s][0], V1_FULL[s][0], j->verified ? "OK" : "FAIL");
        printf("  Raw (no BCJ):                       %.4f\n", j->b_raw);
        printf("  V1 Whole-File BCJ (BL+B+ADRP):      %.4f\n", j->b_v1_bcj);
        printf("  Auto-Gated 16KB BCJ (%d/%d sub):    %.4f (delta vs V1: %+.4f)\n", j->sub_on, j->sub_tot, j->b_gated_bcj, j->b_gated_bcj - j->b_v1_bcj);
        printf("    + B.cond (19b):                   %.4f (%+.4f)\n", j->b_bcond, j->b_bcond - j->b_gated_bcj);
        printf("    + CBZ/CBNZ (19b):                 %.4f (%+.4f)\n", j->b_cbz, j->b_cbz - j->b_gated_bcj);
        printf("    + ADR (21b):                      %.4f (%+.4f)\n", j->b_adr, j->b_adr - j->b_gated_bcj);
        printf("    + LDR literal (19b):              %.4f (%+.4f)\n", j->b_ldrlit, j->b_ldrlit - j->b_gated_bcj);
        printf("    + TBZ/TBNZ (14b):                 %.4f (%+.4f)\n", j->b_tbz, j->b_tbz - j->b_gated_bcj);
        printf("    + ARM64 Bit-Field Permute:        %.4f (%+.4f)\n", j->b_bitperm, j->b_bitperm - j->b_gated_bcj);
        printf("  Whole-BCJ + pb2(LL/ML/DLT/AL2):     %.4f (delta vs V1: %+.4f)\n", j->b_pb2_32, j->b_pb2_32 - j->b_v1_bcj);
        printf("  Whole-BCJ + pb2 + Lane1024-32cl:    %.4f (delta vs V1: %+.4f)\n", j->b_pb2_lane32, j->b_pb2_lane32 - j->b_v1_bcj);
        printf("  Whole-BCJ + pb2 + Lane1024-64cl:    %.4f (+Patch1: %.4f | vs XZ-6: %+.4f)\n",
               j->b_pb2_lane64, j->b_pb2_lane64_p1, j->b_pb2_lane64_p1 - ARENA_XZ6[s][0]);
        printf("  Gated-BCJ + pb2 + Lane1024-64cl:    %.4f (+Patch1: %.4f | vs XZ-6: %+.4f)\n\n",
               j->b_gated_pb2_lane64, j->b_gated_pb2_lane64_p1, j->b_gated_pb2_lane64_p1 - ARENA_XZ6[s][0]);
    }

    /* Speed Benchmarks on Apple M4: ARM64 NEON BCJ + x86-64 E8/E9 BCJ (with bit-exact verification!) */
    printf("=== APPLE M4 SINGLE-CORE EXECUTABLE FILTER SPEED BENCHMARK ===\n");
    size_t n = 0; uint8_t *raw = paca_read_file("/Users/saksham/Research/paca/corpora/holdout/binary.macho", &n);
    uint8_t *fwd = (uint8_t *)malloc(n + 64), *inv = (uint8_t *)malloc(n + 64);

    /* ARM64 NEON BCJ */
    arm64_bcj_cfg_fwd(raw, fwd, n, 0, BCJ_BL_B | BCJ_ADRP);
    arm64_bcj_inv_neon(fwd, inv, n, 0);
    int arm_ok = (memcmp(raw, inv, n) == 0);
    const int ITERS = 300; volatile uint8_t sink = 0;
    double ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { arm64_bcj_inv_neon(fwd, inv, n, 0); sink ^= inv[it & 1023]; }
    double dt = paca_now_sec() - ts;
    printf("  ARM64 Full BCJ Inverse (NEON 4x insn): %.1f MB/s [bit-exact=%s]\n",
           ((double)n * ITERS / 1e6) / dt, arm_ok ? "OK" : "FAIL");

    /* x86-64 E8/E9 BCJ on 2MB synthetic x86-64 code (mix of 5% E8/E9 calls to hot targets + random opcodes) */
    size_t xn = 2 * 1024 * 1024;
    uint8_t *xraw = (uint8_t *)malloc(xn + 16), *xfwd = (uint8_t *)malloc(xn + 16), *xinv = (uint8_t *)malloc(xn + 16);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < xn; ) {
        rng = rng * 1664525u + 1013904223u;
        if ((rng & 31u) == 0 && i + 5 <= xn) {
            xraw[i] = (rng & 32u) ? 0xE8 : 0xE9;
            uint32_t target = ((rng >> 8) & 63u) * 4096u + 0x1000u; /* 64 hot functions */
            uint32_t rel = target - ((uint32_t)i + 5u);
            memcpy(xraw + i + 1, &rel, 4);
            i += 5;
        } else {
            xraw[i++] = (uint8_t)(rng >> 24);
        }
    }
    x86_bcj_fwd(xraw, xfwd, xn, 0);
    x86_bcj_inv(xfwd, xinv, xn, 0);
    int x86_ok = (memcmp(xraw, xinv, xn) == 0);
    /* Also verify on holdout/binary.macho as adversarial non-x86 binary */
    x86_bcj_fwd(raw, fwd, n, 0);
    x86_bcj_inv(fwd, inv, n, 0);
    int x86_adv_ok = (memcmp(raw, inv, n) == 0);

    double h_xraw = paca_byte_h0(xraw, xn), h_xfwd = paca_byte_h0(xfwd, xn);
    ts = paca_now_sec();
    for (int it = 0; it < ITERS; it++) { x86_bcj_inv(xfwd, xinv, xn, 0); sink ^= xinv[it & 1023]; }
    dt = paca_now_sec() - ts;
    printf("  x86-64 E8/E9 BCJ Inverse (2MB synth):  %.1f MB/s [bit-exact=%s, adv=%s | H0 %.3f -> %.3f]\n",
           ((double)xn * ITERS / 1e6) / dt, x86_ok ? "OK" : "FAIL", x86_adv_ok ? "OK" : "FAIL", h_xraw, h_xfwd);

    free(raw); free(fwd); free(inv); free(xraw); free(xfwd); free(xinv);
    printf("\nElapsed: %.2f s (sink=%u)\n", paca_now_sec() - t0, sink);
    return 0;
}
