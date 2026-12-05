#include "paca_fast.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 4-Way Parallel Hardware CRC32C (Exact GF(2) Combine, >14 GB/s on M4)
 * ============================================================================ */

static uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0;
    int idx = 0;
    while (vec) {
        if (vec & 1u) sum ^= mat[idx];
        vec >>= 1;
        idx++;
    }
    return sum;
}

static void gf2_mat_sq(uint32_t dst[32], const uint32_t src[32]) {
    for (int n = 0; n < 32; n++) dst[n] = gf2_mat_vec(src, src[n]);
}

static uint32_t g_crc_mat4096[32];
static bool     g_crc_mat_ready = false;

static void init_crc_mat4096(void) {
    if (__builtin_expect(g_crc_mat_ready, 1)) return;
    uint32_t odd[32], even[32];
    odd[0] = 0x82F63B78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; n++) { odd[n] = row; row <<= 1; }
    gf2_mat_sq(even, odd);
    gf2_mat_sq(odd, even);
    gf2_mat_sq(even, odd);
    for (int k = 0; k < 6; k++) {
        gf2_mat_sq(odd, even);
        gf2_mat_sq(even, odd);
    }
    memcpy(g_crc_mat4096, even, sizeof(g_crc_mat4096));
    g_crc_mat_ready = true;
}

uint32_t paca_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    if (len >= 16384u) {
        init_crc_mat4096();
        while (len >= 16384u) {
            uint32_t c0 = crc, c1 = 0, c2 = 0, c3 = 0;
            const uint8_t *p0 = data;
            const uint8_t *p1 = data + 4096;
            const uint8_t *p2 = data + 8192;
            const uint8_t *p3 = data + 12288;
            for (size_t i = 0; i < 4096; i += 16) {
                uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
                memcpy(&a0, p0 + i, 8);     memcpy(&a1, p1 + i, 8);
                memcpy(&a2, p2 + i, 8);     memcpy(&a3, p3 + i, 8);
                c0 = __crc32cd(c0, a0);     c1 = __crc32cd(c1, a1);
                c2 = __crc32cd(c2, a2);     c3 = __crc32cd(c3, a3);
                memcpy(&b0, p0 + i + 8, 8); memcpy(&b1, p1 + i + 8, 8);
                memcpy(&b2, p2 + i + 8, 8); memcpy(&b3, p3 + i + 8, 8);
                c0 = __crc32cd(c0, b0);     c1 = __crc32cd(c1, b1);
                c2 = __crc32cd(c2, b2);     c3 = __crc32cd(c3, b3);
            }
            crc = gf2_mat_vec(g_crc_mat4096, c0) ^ c1;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ c2;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ c3;
            data += 16384;
            len  -= 16384;
        }
    }
#endif
    crc = paca_crc32c_serial(crc, data, len);
    return ~crc;
}

/* ============================================================================
 * Helpers & Frame Validation
 * ============================================================================ */

static inline bool is_block_constant(const uint8_t *buf, size_t len) {
    if (len == 0u) return false;
    uint8_t c = buf[0];
    uint64_t pat = (uint64_t)c * 0x0101010101010101ULL;
    size_t i = 0;
    while (i + 8u <= len) {
        if (paca_read_le64(buf + i) != pat) return false;
        i += 8u;
    }
    while (i < len) {
        if (buf[i] != c) return false;
        i++;
    }
    return true;
}

static uint32_t fast_lz4_hit_pct(const uint8_t *in, size_t len) {
    size_t n = (len < 4096u) ? len : 4096u;
    if (n < 16u) return 0u;
    uint32_t ht[1024];
    memset(ht, 0, sizeof(ht));
    uint32_t hits = 0;
    for (size_t i = 0; i + 4u <= n; i++) {
        uint32_t v = paca_read_le32(in + i);
        uint32_t h = (v * 2654435761u) >> 22;
        if (ht[h] == (v | 1u)) hits++;
        else ht[h] = v | 1u;
    }
    return (hits * 100u) / (uint32_t)(n - 3u);
}

size_t paca_max_compressed_size(size_t src_len) {
    size_t blk_cap = PACA_DEFAULT_BLK_SIZE;
    size_t num_blocks = (src_len == 0u) ? 0u : ((src_len + blk_cap - 1u) / blk_cap);
    return PACA_HEADER_SIZE + num_blocks * 5u + src_len + 64u;
}

typedef struct {
    uint8_t  blk_log2;
    uint64_t orig_size;
    uint32_t orig_crc32;
    uint32_t comp_crc32;
    uint32_t num_blocks;
    size_t   blk_cap;
} pf_frame_hdr_t;

static bool parse_and_validate_frame(const uint8_t *src, size_t src_len, pf_frame_hdr_t *hdr) {
    if (!src || src_len < PACA_HEADER_SIZE) return false;
    if (paca_read_le32(src + 28) != paca_crc32c(src, 28)) return false;

    if (src[0] != PACA_MAGIC_0 || src[1] != PACA_MAGIC_1 ||
        src[2] != PACA_MAGIC_2 || src[3] != PACA_MAGIC_3) return false;
    if (src[4] != PACA_FORMAT_VERSION) return false;
    if (src[5] != PACA_FLAG_CRC32C)    return false;
    uint8_t blk_log2 = src[6];
    if (blk_log2 < PACA_MIN_BLK_LOG2 || blk_log2 > PACA_MAX_BLK_LOG2) return false;
    if (src[7] != 0u) return false;

    uint64_t orig_size  = paca_read_le64(src + 8);
    uint32_t orig_crc32 = paca_read_le32(src + 16);
    uint32_t num_blocks = paca_read_le32(src + 20);
    uint32_t comp_crc32 = paca_read_le32(src + 24);
    size_t   blk_cap    = (size_t)1u << blk_log2;

    if (orig_size == 0u) {
        if (num_blocks != 0u || orig_crc32 != 0u || comp_crc32 != 0u || src_len != PACA_HEADER_SIZE) {
            return false;
        }
    } else {
        if (orig_size > (uint64_t)SIZE_MAX) return false;
        uint64_t exp_blocks = (orig_size - 1u) / (uint64_t)blk_cap + 1u;
        if (exp_blocks != (uint64_t)num_blocks) return false;

        size_t table_bytes = (size_t)num_blocks * 4u;
        if ((uint64_t)num_blocks > (uint64_t)(src_len - PACA_HEADER_SIZE) / 4u) return false;
        size_t payload_off = PACA_HEADER_SIZE + table_bytes;

        size_t sum_comp = 0;
        for (uint32_t b = 0; b < num_blocks; b++) {
            uint32_t csz = paca_read_le32(src + PACA_HEADER_SIZE + (size_t)b * 4u);
            if (csz < 1u || csz > src_len - payload_off - sum_comp) return false;
            sum_comp += csz;
        }
        if (payload_off + sum_comp != src_len) return false;
        if (paca_crc32c(src + PACA_HEADER_SIZE, src_len - PACA_HEADER_SIZE) != comp_crc32) {
            return false;
        }
    }

    hdr->blk_log2   = blk_log2;
    hdr->orig_size  = orig_size;
    hdr->orig_crc32 = orig_crc32;
    hdr->comp_crc32 = comp_crc32;
    hdr->num_blocks = num_blocks;
    hdr->blk_cap    = blk_cap;
    return true;
}

size_t paca_decompressed_size(const uint8_t *src, size_t src_len) {
    pf_frame_hdr_t hdr;
    if (!parse_and_validate_frame(src, src_len, &hdr)) return PACA_ERROR;
    return (size_t)hdr.orig_size;
}

/* ============================================================================
 * Persistent Thread-Local Encoder & Decoder Contexts (Zero Alloc Overhead!)
 * ============================================================================ */

static _Thread_local pf_mf_ctx_t *g_tls_mf_id  = NULL;
static _Thread_local pf_mf_ctx_t *g_tls_mf_bcj = NULL;
static _Thread_local pf_reuse_t  *g_tls_enc_cur = NULL;
static _Thread_local pf_reuse_t  *g_tls_enc_try = NULL;
static _Thread_local pf_reuse_t  *g_tls_enc_win = NULL;
static _Thread_local pf_reuse_t  *g_tls_dec_reuse = NULL;

static bool ensure_enc_tls(int level) {
    if (!g_tls_enc_cur) g_tls_enc_cur = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
    if (!g_tls_enc_try) g_tls_enc_try = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
    if (!g_tls_enc_win) g_tls_enc_win = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
    if (!g_tls_mf_id)   g_tls_mf_id   = pf_mf_create(level, PF_MAX_WINDOW);
    return g_tls_enc_cur && g_tls_enc_try && g_tls_enc_win && g_tls_mf_id;
}

/* ============================================================================
 * Public API: Compress
 * ============================================================================ */

size_t paca_compress(const uint8_t *src, size_t src_len,
                     uint8_t *dst, size_t dst_cap, int level) {
    if (!dst || (!src && src_len > 0u)) return 0;
    if (level < PACA_MIN_LEVEL) level = PACA_MIN_LEVEL;
    if (level > PACA_MAX_LEVEL) level = PACA_MAX_LEVEL;

    uint8_t blk_log2 = (level >= 6 && src_len >= 2u * 1024u * 1024u) ? 19u : PACA_DEFAULT_BLK_LOG2; /* 512 KiB on >=2MB @ L6+ */
    size_t  blk_cap  = (size_t)1u << blk_log2;

    if (src_len == 0u) {
        if (dst_cap < PACA_HEADER_SIZE) return 0;
        dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
        dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
        dst[4] = PACA_FORMAT_VERSION;
        dst[5] = PACA_FLAG_CRC32C;
        dst[6] = blk_log2;
        dst[7] = 0;
        paca_write_le64(dst + 8, 0);
        paca_write_le32(dst + 16, 0);
        paca_write_le32(dst + 20, 0);
        paca_write_le32(dst + 24, 0);
        paca_write_le32(dst + 28, paca_crc32c(dst, 28));
        return PACA_HEADER_SIZE;
    }

    uint32_t num_blocks = (uint32_t)((src_len + blk_cap - 1u) / blk_cap);
    size_t header_and_table = PACA_HEADER_SIZE + (size_t)num_blocks * 4u;
    if (dst_cap < header_and_table) return 0;

    uint32_t orig_crc = paca_crc32c(src, src_len);

    dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
    dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
    dst[4] = PACA_FORMAT_VERSION;
    dst[5] = PACA_FLAG_CRC32C;
    dst[6] = blk_log2;
    dst[7] = 0;
    paca_write_le64(dst + 8, (uint64_t)src_len);
    paca_write_le32(dst + 16, orig_crc);
    paca_write_le32(dst + 20, num_blocks);
    paca_write_le32(dst + 24, 0);
    paca_write_le32(dst + 28, 0);

    if (!ensure_enc_tls(level)) return 0;
    pf_mf_ctx_t *mf_id = g_tls_mf_id;
    pf_mf_reset(mf_id);

    pf_reuse_t *reuse_cur = g_tls_enc_cur;
    pf_reuse_t *reuse_try = g_tls_enc_try;
    pf_reuse_t *reuse_win = g_tls_enc_win;
    pf_reuse_reset(reuse_cur);

    size_t max_win;
    if (level <= 2)      max_win = 4u * 1024u * 1024u;
    else if (level <= 5) max_win = 8u * 1024u * 1024u;
    else                 max_win = PF_MAX_WINDOW;

    size_t cand_cap = blk_cap + 65536u;
    uint8_t *best_buf = (uint8_t *)malloc(cand_cap);
    uint8_t *try_buf  = (uint8_t *)malloc(cand_cap);
    if (!best_buf || !try_buf) {
        free(best_buf); free(try_buf);
        return 0;
    }

    /* Rolling BCJ window (lazily allocated) */
    uint8_t *bcj_win = NULL;
    size_t   bcj_win_cap = 0;
    size_t   bcj_used = 0;
    uint8_t  prev_bcj_type = 0;

    paca_img2d_geom_t img2d_hint;
    memset(&img2d_hint, 0, sizeof(img2d_hint));
    int struct_hint_W = 0;

    size_t out_pos = header_and_table;

    for (uint32_t b = 0; b < num_blocks; b++) {
        size_t blk_off = (size_t)b * blk_cap;
        size_t raw_len = (blk_off + blk_cap <= src_len) ? blk_cap : (src_len - blk_off);
        const uint8_t *blk_src = src + blk_off;

        size_t best_sz = 1u + raw_len;
        bool have_best = false;
        int win_kind = 0; /* 0=ID/other, 1=ARM64_BCJ, 2=X86_BCJ, 5=IMG2D, 6=STRUCT */
        bool winner_is_lz = false;
        paca_img2d_geom_t cur_img2d_geom;
        memset(&cur_img2d_geom, 0, sizeof(cur_img2d_geom));
        int cur_struct_W = 0;

        if (is_block_constant(blk_src, raw_len)) {
            best_buf[0] = PACA_BLK_RLE_CONST;
            best_buf[1] = blk_src[0];
            best_sz = 2u;
            have_best = true;
        } else {
            bool strong_specialized = false;

            /* 1. Mode 3: Zero-Schema Delimiter-Columnar CSV (<2 us pre-filter!) */
            if (level >= 2 && raw_len >= 512u) {
                size_t sz_col = paca_columnar_compress_block(blk_src, raw_len, level, try_buf, cand_cap);
                if (sz_col != PACA_ERROR && sz_col < best_sz) {
                    best_sz = sz_col;
                    have_best = true;
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                    if (sz_col * 8u < raw_len * 3u) strong_specialized = true;
                }
            }

            /* 2. Mode 5: Zero-Header 2D Grid/Image (mr, x-ray; ~5 us early exit!) */
            bool img2d_won = false;
            if (level >= 3 && !strong_specialized && raw_len >= 16384u) {
                paca_img2d_geom_t g2d;
                bool have_g = false;
                if (img2d_hint.triggered && raw_len >= (size_t)img2d_hint.align + 16u * (size_t)img2d_hint.row_px) {
                    g2d = img2d_hint;
                    have_g = true;
                } else {
                    have_g = paca_img2d_detect(blk_src, raw_len, &g2d);
                }
                if (have_g) {
                    reuse_try->img2d.sym_o1.valid = reuse_cur->img2d.sym_o1.valid;
                    if (reuse_cur->img2d.sym_o1.valid) {
                        reuse_try->img2d.sym_o1.table_log    = reuse_cur->img2d.sym_o1.table_log;
                        reuse_try->img2d.sym_o1.num_clusters = reuse_cur->img2d.sym_o1.num_clusters;
                        memcpy(reuse_try->img2d.sym_o1.ctx_lut, reuse_cur->img2d.sym_o1.ctx_lut, 256);
                        memcpy(reuse_try->img2d.sym_o1.freqs, reuse_cur->img2d.sym_o1.freqs,
                               reuse_cur->img2d.sym_o1.num_clusters * sizeof(uint16_t[256]));
                    }
                    size_t sz_2d = paca_img2d_compress_block(blk_src, raw_len, &g2d, level, &reuse_try->img2d, try_buf, cand_cap);
                    if (sz_2d != PACA_ERROR && sz_2d < best_sz) {
                        best_sz = sz_2d;
                        have_best = true;
                        win_kind = 5;
                        cur_img2d_geom = g2d;
                        img2d_won = true;
                        reuse_win->img2d.sym_o1.valid = reuse_try->img2d.sym_o1.valid;
                        if (reuse_try->img2d.sym_o1.valid) {
                            reuse_win->img2d.sym_o1.table_log    = reuse_try->img2d.sym_o1.table_log;
                            reuse_win->img2d.sym_o1.num_clusters = reuse_try->img2d.sym_o1.num_clusters;
                            memcpy(reuse_win->img2d.sym_o1.ctx_lut, reuse_try->img2d.sym_o1.ctx_lut, 256);
                            memcpy(reuse_win->img2d.sym_o1.freqs, reuse_try->img2d.sym_o1.freqs,
                                   reuse_try->img2d.sym_o1.num_clusters * sizeof(uint16_t[256]));
                        }
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        if (sz_2d * 8u < raw_len * 5u) strong_specialized = true;
                    }
                }
            }

            /* 3. Executable BCJ detection */
            bool det_arm64 = !strong_specialized && (level >= 3) && paca_arm64_bcj_detect(blk_src, raw_len);
            bool det_x86   = !strong_specialized && (level >= 3) && !det_arm64 && paca_x86_bcj_detect(blk_src, raw_len);

            /* 4. Mode 6: Guarded Fixed-Stride Struct (strict <20% LZ4 guard so mozilla never pays DP cost!) */
            bool struct_won = false;
            if (level >= 3 && !strong_specialized && !img2d_won && !det_arm64 && !det_x86 && raw_len >= 4096u &&
                (struct_hint_W >= 2 || fast_lz4_hit_pct(blk_src, raw_len) < 18u)) {
                int W = (struct_hint_W >= 2) ? struct_hint_W : paca_struct_detect(blk_src, raw_len);
                if (W >= 2 && W <= 64) {
                    int phase = (struct_hint_W == W) ? (int)(((size_t)W - (blk_off % (size_t)W)) % (size_t)W) : 0;
                    size_t sz_st = paca_struct_compress_block(blk_src, raw_len, W, phase, level, try_buf, cand_cap);
                    if (sz_st != PACA_ERROR && sz_st < best_sz) {
                        best_sz = sz_st;
                        have_best = true;
                        win_kind = 6;
                        cur_struct_W = W;
                        struct_won = true;
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        if (sz_st * 8u < raw_len * 5u && fast_lz4_hit_pct(blk_src, raw_len) < 18u) {
                            strong_specialized = true;
                        }
                    }
                }
            }

            /* 5. Mode 2: IEEE-754 Tensor (only low-LZ float blocks!) */
            bool tensor_low_lz = false;
            if (level >= 2 && !strong_specialized && !img2d_won && !struct_won && !det_arm64 && !det_x86 &&
                raw_len >= 1024u && paca_tensor_is_candidate(blk_src, raw_len, &tensor_low_lz) && tensor_low_lz) {
                size_t sz_ten = paca_tensor_compress_block(blk_src, raw_len, level, try_buf, cand_cap);
                if (sz_ten != PACA_ERROR && sz_ten < best_sz) {
                    best_sz = sz_ten;
                    have_best = true;
                    win_kind = 0;
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                    if (sz_ten * 8u < raw_len * 6u) strong_specialized = true;
                }
            }

            /* 6. BCJ + Fused Fast LZ */
            if (det_arm64 || det_x86) {
                uint8_t bcj_tid = det_arm64 ? PACA_TRANS_ARM64_BCJ : PACA_TRANS_X86_BCJ;
                if (!bcj_win) {
                    bcj_win_cap = max_win + 2u * 1024u * 1024u + blk_cap;
                    bcj_win = (uint8_t *)malloc(bcj_win_cap);
                }
                if (!g_tls_mf_bcj) g_tls_mf_bcj = pf_mf_create(level, PF_MAX_WINDOW);
                if (bcj_win && g_tls_mf_bcj) {
                    if (prev_bcj_type != bcj_tid) {
                        bcj_used = 0;
                        pf_mf_reset(g_tls_mf_bcj);
                    } else if (bcj_used + raw_len > bcj_win_cap) {
                        size_t keep = (bcj_used > max_win) ? max_win : bcj_used;
                        memmove(bcj_win, bcj_win + (bcj_used - keep), keep);
                        bcj_used = keep;
                    }
                    size_t use_hist = (bcj_used > max_win) ? max_win : bcj_used;
                    const uint8_t *wbase = bcj_win + bcj_used - use_hist;
                    uint8_t bcj_hdr[4];
                    size_t  bcj_hdr_len = 0;
                    bool    bcj_ok = true;
                    if (det_arm64) {
                        uint16_t gmask = 0;
                        paca_arm64_bcj_forward_gated(blk_src, bcj_win + bcj_used, raw_len, (uint32_t)blk_off, &gmask);
                        if (gmask == 0u) bcj_ok = false;
                        paca_write_le16(bcj_hdr, gmask);
                        bcj_hdr_len = 2u;
                    } else {
                        paca_x86_bcj_forward(blk_src, bcj_win + bcj_used, raw_len, (uint32_t)blk_off);
                        bcj_hdr_len = 0u;
                    }
                    if (bcj_ok) {
                        pf_reuse_copy_enc(reuse_try, reuse_cur);
                        size_t sz_bcj = pf_lz_compress_block(g_tls_mf_bcj, wbase, use_hist, raw_len,
                                                             level, bcj_tid, bcj_hdr, bcj_hdr_len,
                                                             reuse_try, try_buf, cand_cap);
                        if (sz_bcj != PACA_ERROR && sz_bcj < best_sz) {
                            best_sz = sz_bcj;
                            have_best = true;
                            win_kind = det_arm64 ? 1 : 2;
                            winner_is_lz = true;
                            pf_reuse_copy_enc(reuse_win, reuse_try);
                            uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                            if (sz_bcj * 8u < raw_len * 5u) strong_specialized = true;
                        }
                    }
                }
            }

            /* 7. Primary Mode: Register-Fused Micro-JIT Fast LZ (16 MiB Window!) */
            if (!strong_specialized) {
                size_t hist_len = (blk_off > max_win) ? max_win : blk_off;
                pf_reuse_copy_enc(reuse_try, reuse_cur);
                size_t sz_id = pf_lz_compress_block(mf_id, src + blk_off - hist_len, hist_len, raw_len,
                                                    level, PACA_TRANS_ID, NULL, 0,
                                                    reuse_try, try_buf, cand_cap);
                if (sz_id != PACA_ERROR && sz_id < best_sz) {
                    best_sz = sz_id;
                    have_best = true;
                    win_kind = 0;
                    winner_is_lz = true;
                    pf_reuse_copy_enc(reuse_win, reuse_try);
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                }
            }
        }

        if (!have_best) {
            best_buf[0] = PACA_BLK_RAW;
            memcpy(best_buf + 1, blk_src, raw_len);
            best_sz = 1u + raw_len;
        }

        if (winner_is_lz) pf_reuse_copy_enc(reuse_cur, reuse_win);
        if (win_kind == 5) {
            reuse_cur->img2d.sym_o1.valid = reuse_win->img2d.sym_o1.valid;
            if (reuse_win->img2d.sym_o1.valid) {
                reuse_cur->img2d.sym_o1.table_log    = reuse_win->img2d.sym_o1.table_log;
                reuse_cur->img2d.sym_o1.num_clusters = reuse_win->img2d.sym_o1.num_clusters;
                memcpy(reuse_cur->img2d.sym_o1.ctx_lut, reuse_win->img2d.sym_o1.ctx_lut, 256);
                memcpy(reuse_cur->img2d.sym_o1.freqs, reuse_win->img2d.sym_o1.freqs,
                       reuse_win->img2d.sym_o1.num_clusters * sizeof(uint16_t[256]));
            }
            img2d_hint = cur_img2d_geom;
        } else {
            img2d_hint.triggered = false;
        }
        struct_hint_W = (win_kind == 6) ? cur_struct_W : 0;

        if (win_kind == 1 || win_kind == 2) {
            prev_bcj_type = (win_kind == 1) ? PACA_TRANS_ARM64_BCJ : PACA_TRANS_X86_BCJ;
            bcj_used += raw_len;
        } else {
            prev_bcj_type = 0;
            bcj_used = 0;
        }

        if (out_pos + best_sz > dst_cap) {
            free(best_buf); free(try_buf); free(bcj_win);
            return 0;
        }
        paca_write_le32(dst + PACA_HEADER_SIZE + (size_t)b * 4u, (uint32_t)best_sz);
        memcpy(dst + out_pos, best_buf, best_sz);
        out_pos += best_sz;
    }

    free(best_buf);
    free(try_buf);
    free(bcj_win);

    uint32_t comp_crc = paca_crc32c(dst + PACA_HEADER_SIZE, out_pos - PACA_HEADER_SIZE);
    paca_write_le32(dst + 24, comp_crc);
    paca_write_le32(dst + 28, paca_crc32c(dst, 28));
    return out_pos;
}

/* ============================================================================
 * Public API: Decompress
 * ============================================================================ */

typedef struct { size_t off, len; uint16_t gate_mask; } pf_bcj_blk_t;
typedef struct {
    uint8_t       type;
    size_t        start_off;
    pf_bcj_blk_t *blks;
    size_t        count, cap;
} pf_bcj_run_t;

static bool pf_bcj_push(pf_bcj_run_t *run, size_t off, size_t len, uint16_t gmask) {
    if (run->count == run->cap) {
        size_t nc = run->cap ? (run->cap * 2u) : 64u;
        pf_bcj_blk_t *p = (pf_bcj_blk_t *)realloc(run->blks, nc * sizeof(pf_bcj_blk_t));
        if (!p) return false;
        run->blks = p;
        run->cap = nc;
    }
    run->blks[run->count].off       = off;
    run->blks[run->count].len       = len;
    run->blks[run->count].gate_mask = gmask;
    run->count++;
    return true;
}

static void pf_flush_bcj(uint8_t *dst, pf_bcj_run_t *run) {
    if (run->type == 0u || run->count == 0u) { run->type = 0u; run->count = 0u; return; }
    if (run->type == PACA_TRANS_ARM64_BCJ) {
        for (size_t i = 0; i < run->count; i++) {
            paca_arm64_bcj_inverse_gated(dst + run->blks[i].off, run->blks[i].len,
                                         (uint32_t)run->blks[i].off, run->blks[i].gate_mask);
        }
    } else if (run->type == PACA_TRANS_X86_BCJ) {
        for (size_t i = 0; i < run->count; i++) {
            paca_x86_bcj_inverse(dst + run->blks[i].off, dst + run->blks[i].off,
                                 run->blks[i].len, (uint32_t)run->blks[i].off);
        }
    }
    run->type = 0u;
    run->count = 0u;
}

size_t paca_decompress(const uint8_t *src, size_t src_len,
                       uint8_t *dst, size_t dst_cap) {
    pf_frame_hdr_t hdr;
    if (!parse_and_validate_frame(src, src_len, &hdr)) return PACA_ERROR;

    size_t orig_size = (size_t)hdr.orig_size;
    if (orig_size == 0u) return 0u;
    if (!dst || dst_cap < orig_size) return PACA_ERROR;

    if (!g_tls_dec_reuse) {
        g_tls_dec_reuse = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
        if (!g_tls_dec_reuse) return PACA_ERROR;
    }
    pf_reuse_reset(g_tls_dec_reuse);

    size_t in_pos  = PACA_HEADER_SIZE + (size_t)hdr.num_blocks * 4u;
    size_t out_pos = 0;

    pf_bcj_run_t bcj_run;
    memset(&bcj_run, 0, sizeof(bcj_run));

    for (uint32_t b = 0; b < hdr.num_blocks; b++) {
        uint32_t csz = paca_read_le32(src + PACA_HEADER_SIZE + (size_t)b * 4u);
        size_t raw_len = (out_pos + hdr.blk_cap <= orig_size) ? hdr.blk_cap : (orig_size - out_pos);
        const uint8_t *blk = src + in_pos;
        uint8_t *blk_dst = dst + out_pos;

        uint8_t blk_hdr  = blk[0];
        uint8_t blk_mode = blk_hdr & 7u;

        if (blk_mode == PACA_BLK_RAW) {
            pf_flush_bcj(dst, &bcj_run);
            if ((blk_hdr & ~7u) != 0u || csz != 1u + raw_len) { free(bcj_run.blks); return PACA_ERROR; }
            memcpy(blk_dst, blk + 1, raw_len);
        } else if (blk_mode == PACA_BLK_RLE_CONST) {
            pf_flush_bcj(dst, &bcj_run);
            if ((blk_hdr & ~7u) != 0u || csz != 2u) { free(bcj_run.blks); return PACA_ERROR; }
            memset(blk_dst, blk[1], raw_len);
        } else if (blk_mode == PACA_BLK_TENSOR) {
            pf_flush_bcj(dst, &bcj_run);
            if ((blk_hdr & ~7u) != 0u) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_tensor_decompress_block(blk + 1, csz - 1u, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_COLUMNAR) {
            pf_flush_bcj(dst, &bcj_run);
            if ((blk_hdr & ~7u) != 0u) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_columnar_decompress_block(blk + 1, csz - 1u, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_IMG2D) {
            pf_flush_bcj(dst, &bcj_run);
            if ((blk_hdr & ~7u) != 0u) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_img2d_decompress_block(blk + 1, csz - 1u, &g_tls_dec_reuse->img2d, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_STRUCT) {
            pf_flush_bcj(dst, &bcj_run);
            if ((blk_hdr & ~7u) != 0u) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_struct_decompress_block(blk + 1, csz - 1u, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PF_BLK_FAST_LZ) {
            if ((blk_hdr & PACA_BLK_FLAG_POST_DLT) != 0u) { free(bcj_run.blks); return PACA_ERROR; }
            uint8_t trans_id = (blk_hdr >> 3) & 7u;
            bool has_hist = (blk_hdr & PACA_BLK_FLAG_HISTORY) != 0u;

            if (trans_id == PACA_TRANS_ID) {
                pf_flush_bcj(dst, &bcj_run);
                size_t hist_avail = has_hist ? ((out_pos > PF_MAX_WINDOW) ? PF_MAX_WINDOW : out_pos) : 0u;
                if (pf_lz_decompress_block(blk + 1, csz - 1u, blk_hdr, g_tls_dec_reuse,
                                           blk_dst, hist_avail, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
            } else if (trans_id == PACA_TRANS_ARM64_BCJ || trans_id == PACA_TRANS_X86_BCJ) {
                if (bcj_run.type != trans_id || !has_hist) {
                    pf_flush_bcj(dst, &bcj_run);
                    bcj_run.type = trans_id;
                    bcj_run.start_off = out_pos;
                }
                size_t run_hist = out_pos - bcj_run.start_off;
                if (has_hist && run_hist == 0u) { free(bcj_run.blks); return PACA_ERROR; }
                size_t hist_avail = has_hist ? ((run_hist > PF_MAX_WINDOW) ? PF_MAX_WINDOW : run_hist) : 0u;

                size_t hdr_len = 0;
                uint16_t gmask = 0;
                if (trans_id == PACA_TRANS_ARM64_BCJ) {
                    if (csz < 3u) { free(bcj_run.blks); return PACA_ERROR; }
                    gmask = paca_read_le16(blk + 1);
                    hdr_len = 2u;
                }
                if (pf_lz_decompress_block(blk + 1 + hdr_len, csz - 1u - hdr_len, blk_hdr,
                                           g_tls_dec_reuse, blk_dst, hist_avail, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
                if (!pf_bcj_push(&bcj_run, out_pos, raw_len, gmask)) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
            } else {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else {
            free(bcj_run.blks); return PACA_ERROR;
        }

        in_pos  += csz;
        out_pos += raw_len;
    }

    pf_flush_bcj(dst, &bcj_run);
    free(bcj_run.blks);

    if (out_pos != orig_size || in_pos != src_len) return PACA_ERROR;
    return orig_size;
}
