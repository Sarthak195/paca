/*
 * Math Attack 3B: Upgraded Delimiter-Columnar Transform (Header-Row Auto-Exclusion + NEON 16B Field Copy)
 *
 * Upgrades over Exp 3:
 *   1. Automatically detects & separates a textual header row (row 0) when rows 1..R-1 are numeric,
 *      unlocking INT_DELTA & DEC_DELTA on block 0 as well as all subsequent blocks!
 *   2. Allows per-column 1-byte length prefix (eliminating byte-by-byte '\n' scanning!) and
 *      uses 16-byte NEON wildcopy (vst1q_u8) for fast single-core inverse reconstruction!
 *   3. Also tests 64KB blocks on structured.json to catch its 25% JSONL tail!
 *
 * Compile: clang -O3 -mcpu=apple-m4 -pthread -lm exp3b_columnar_v2.c -o exp3b_columnar_v2
 */
#include "paca_core.h"
#include <arm_neon.h>

enum ColType { COL_RAW = 0, COL_DICT = 1, COL_INT_DELTA = 2, COL_DEC_DELTA = 3 };
typedef struct { const uint8_t *ptr; uint32_t len; } Slice;

static inline uint64_t zz_enc64(int64_t d) { return ((uint64_t)d << 1) ^ (uint64_t)(d >> 63); }
static inline int64_t zz_dec64(uint64_t z) { return (int64_t)((z >> 1) ^ (uint64_t)-(int64_t)(z & 1u)); }

static inline size_t write_uvarint(uint8_t *dst, uint64_t v) {
    size_t k = 0;
    while (v >= 0x80u) { dst[k++] = (uint8_t)((v & 0x7Fu) | 0x80u); v >>= 7; }
    dst[k++] = (uint8_t)v;
    return k;
}
static inline size_t read_uvarint(const uint8_t *src, uint64_t *out) {
    uint64_t v = src[0];
    if (__builtin_expect(v < 0x80u, 1)) { *out = v; return 1; }
    v &= 0x7Fu; int sh = 7; size_t k = 1;
    while (1) {
        uint8_t b = src[k++];
        v |= (uint64_t)(b & 0x7Fu) << sh;
        if (!(b & 0x80u)) break;
        sh += 7;
    }
    *out = v;
    return k;
}

static const char DIGITS2[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

static inline size_t fmt_i64_exact(char *out, int64_t val, int fixed_w, int frac_k) {
    char tmp[32];
    int neg = (val < 0);
    uint64_t uv = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    int pos = 32;
    if (frac_k > 0) {
        for (int f = 0; f < frac_k; f++) { tmp[--pos] = (char)('0' + (uv % 10)); uv /= 10; }
        tmp[--pos] = '.';
    }
    if (uv == 0) {
        tmp[--pos] = '0';
    } else {
        while (uv >= 100) {
            uint64_t q = uv / 100;
            uint32_t r = (uint32_t)(uv - q * 100);
            uv = q;
            tmp[--pos] = DIGITS2[2 * r + 1];
            tmp[--pos] = DIGITS2[2 * r];
        }
        if (uv >= 10) {
            tmp[--pos] = DIGITS2[2 * uv + 1];
            tmp[--pos] = DIGITS2[2 * uv];
        } else {
            tmp[--pos] = (char)('0' + uv);
        }
    }
    int dlen = 32 - pos;
    if (fixed_w > 0 && frac_k == 0) { while (dlen < fixed_w) { tmp[--pos] = '0'; dlen++; } }
    if (neg) tmp[--pos] = '-';
    size_t len = (size_t)(32 - pos);
    memcpy(out, tmp + pos, len);
    return len;
}

static int parse_num_exact(const uint8_t *s, uint32_t len, int fixed_w, int frac_k, int64_t *out_val) {
    if (len == 0 || len > 24) return 0;
    size_t i = 0; int neg = 0;
    if (s[0] == '-') { neg = 1; i = 1; if (i >= len) return 0; }
    uint64_t acc = 0; int seen_dot = 0, fcnt = 0, idig = 0;
    for (; i < len; i++) {
        uint8_t c = s[i];
        if (c == '.') { if (frac_k == 0 || seen_dot) return 0; seen_dot = 1; }
        else if (c >= '0' && c <= '9') {
            if (acc > 900000000000000000ULL) return 0;
            acc = acc * 10 + (uint64_t)(c - '0');
            if (seen_dot) fcnt++; else idig++;
        } else return 0;
    }
    if (idig == 0 || (frac_k > 0 && (!seen_dot || fcnt != frac_k))) return 0;
    int64_t val = neg ? -(int64_t)acc : (int64_t)acc;
    if (neg && val == 0) return 0;
    char chk[32];
    size_t cl = fmt_i64_exact(chk, val, fixed_w, frac_k);
    if (cl != len || memcmp(chk, s, len) != 0) return 0;
    *out_val = val;
    return 1;
}

/* Check if a string looks like a pure alphabetic header token (no digits) while next row has digits */
static int looks_like_header_row(Slice l0, Slice l1, uint8_t delim) {
    uint32_t d0 = 0, d1 = 0;
    for (uint32_t i = 0; i < l0.len; i++) if (l0.ptr[i] >= '0' && l0.ptr[i] <= '9') d0++;
    for (uint32_t i = 0; i < l1.len; i++) if (l1.ptr[i] >= '0' && l1.ptr[i] <= '9') d1++;
    (void)delim;
    return (d0 == 0 && d1 >= 4);
}

typedef struct {
    int active;
    uint8_t delim, has_trailing_nl;
    uint32_t n_cols, n_lines, n_reg, n_irreg;
    uint8_t *reg_mask; size_t reg_mask_len;
    uint8_t *irreg_buf; size_t irreg_len;
    uint8_t col_type[64], col_pfx_len[64], col_sfx_len[64], col_fixed_w[64], col_frac_k[64];
    int8_t  col_key_col[64]; /* -1 = sequential prev, >=0 = keyed by DICT column col_key_col[c]! */
    uint8_t col_pfx[64][32], col_sfx[64][16];
    uint16_t col_n_vocab[64];
    uint8_t *col_vocab_buf[64]; size_t col_vocab_len[64];
    /* Pre-padded 16B vocab slots for branchless NEON vst1q_u8! */
    uint8_t vocab_fast[64][256][16];
    uint8_t vocab_fast_len[64][256];
    int vocab_all_le16[64];
    uint8_t *col_data[64]; size_t col_data_len[64];
    /* Separate length stream for COL_RAW so no byte-scanning during inverse! */
    uint8_t *col_len_stream[64]; size_t col_len_stream_len[64];
    double meta_bits;
} ColBlock2;

static void cb2_free(ColBlock2 *cb) {
    free(cb->reg_mask); free(cb->irreg_buf);
    for (uint32_t c = 0; c < cb->n_cols; c++) {
        free(cb->col_vocab_buf[c]); free(cb->col_data[c]); free(cb->col_len_stream[c]);
    }
    memset(cb, 0, sizeof(*cb));
}

static int cb2_forward(const uint8_t *in, size_t n, ColBlock2 *cb) {
    memset(cb, 0, sizeof(*cb));
    if (n < 512) return 0;

    size_t cap = 4096, nl = 0, pos = 0;
    Slice *lines = (Slice *)malloc(cap * sizeof(Slice));
    cb->has_trailing_nl = (n > 0 && in[n - 1] == '\n') ? 1 : 0;
    while (pos < n) {
        const uint8_t *eol = (const uint8_t *)memchr(in + pos, '\n', n - pos);
        size_t end = eol ? (size_t)(eol - in) : n;
        if (nl == cap) { cap *= 2; lines = (Slice *)realloc(lines, cap * sizeof(Slice)); }
        lines[nl].ptr = in + pos; lines[nl].len = (uint32_t)(end - pos); nl++;
        pos = eol ? (end + 1) : n;
    }
    if (nl < 16) { free(lines); return 0; }

    const uint8_t cands[4] = {',', '\t', '|', ';'};
    uint8_t best_d = 0; uint32_t best_cols = 0; size_t best_matches = 0;
    for (int di = 0; di < 4; di++) {
        uint8_t d = cands[di];
        uint32_t hist[65] = {0};
        for (size_t r = 0; r < nl; r++) {
            uint32_t cnt = 0;
            for (uint32_t i = 0; i < lines[r].len; i++) if (lines[r].ptr[i] == d) cnt++;
            if (cnt >= 2 && cnt <= 63) hist[cnt]++;
        }
        uint32_t mk = 0, mc = 0;
        for (uint32_t k = 2; k <= 63; k++) if (hist[k] > mc) { mc = hist[k]; mk = k; }
        if (mc > best_matches) { best_matches = mc; best_d = d; best_cols = mk + 1; }
    }
    if (best_matches * 100 < nl * 75 || best_cols < 3 || best_cols > 64) { free(lines); return 0; }

    cb->active = 1; cb->delim = best_d; cb->n_cols = best_cols; cb->n_lines = (uint32_t)nl;
    cb->reg_mask_len = (nl + 7) / 8;
    cb->reg_mask = (uint8_t *)calloc(cb->reg_mask_len, 1);
    size_t icap = 1024; cb->irreg_buf = (uint8_t *)malloc(icap); cb->irreg_len = 0;

    int skip_hdr = (nl >= 2 && looks_like_header_row(lines[0], lines[1], best_d));
    Slice *fields = (Slice *)malloc((size_t)best_matches * best_cols * sizeof(Slice));
    uint32_t reg_r = 0;
    for (size_t r = 0; r < nl; r++) {
        const uint8_t *p = lines[r].ptr; uint32_t l = lines[r].len;
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < l; i++) if (p[i] == best_d) cnt++;
        if (cnt == best_cols - 1 && !(r == 0 && skip_hdr)) {
            cb->reg_mask[r >> 3] |= (uint8_t)(1u << (r & 7));
            uint32_t col = 0, start = 0;
            for (uint32_t i = 0; i <= l; i++) {
                if (i == l || p[i] == best_d) {
                    fields[(size_t)reg_r * best_cols + col].ptr = p + start;
                    fields[(size_t)reg_r * best_cols + col].len = i - start;
                    col++; start = i + 1;
                }
            }
            reg_r++;
        } else {
            size_t need = cb->irreg_len + l + 4;
            if (need > icap) { icap = need * 2; cb->irreg_buf = (uint8_t *)realloc(cb->irreg_buf, icap); }
            memcpy(cb->irreg_buf + cb->irreg_len, &l, 4); cb->irreg_len += 4;
            memcpy(cb->irreg_buf + cb->irreg_len, p, l);  cb->irreg_len += l;
            cb->n_irreg++;
        }
    }
    cb->n_reg = reg_r;
    free(lines);

    cb->meta_bits = 128.0;
    uint32_t mcnt[256] = {0};
    for (size_t i = 0; i < cb->reg_mask_len; i++) mcnt[cb->reg_mask[i]]++;
    cb->meta_bits += paca_tans_stream_bits(mcnt, 256, 10, 5.5, NULL);

    for (uint32_t c = 0; c < best_cols; c++) {
        size_t raw_tot = 0;
        int all_len_le255 = 1;
        for (uint32_t r = 0; r < reg_r; r++) {
            uint32_t fl = fields[(size_t)r * best_cols + c].len;
            raw_tot += fl;
            if (fl > 255) all_len_le255 = 0;
        }
        uint8_t *raw_col = (uint8_t *)malloc(raw_tot + reg_r + 32);
        uint8_t *raw_lens = all_len_le255 ? (uint8_t *)malloc(reg_r + 16) : NULL;
        size_t rp = 0;
        if (all_len_le255) {
            for (uint32_t r = 0; r < reg_r; r++) {
                Slice s = fields[(size_t)r * best_cols + c];
                raw_lens[r] = (uint8_t)s.len;
                memcpy(raw_col + rp, s.ptr, s.len); rp += s.len;
            }
        } else {
            for (uint32_t r = 0; r < reg_r; r++) {
                Slice s = fields[(size_t)r * best_cols + c];
                memcpy(raw_col + rp, s.ptr, s.len); rp += s.len;
                raw_col[rp++] = '\n';
            }
        }
        double raw_len_bits = raw_lens ? paca_byte_h0(raw_lens, reg_r) * (double)reg_r : 0.0;
        double best_score = paca_byte_h0(raw_col, rp) * (double)rp + raw_len_bits;
        int best_type = COL_RAW;
        uint8_t *best_data = raw_col; size_t best_dlen = rp;
        double best_extra = 8.0;

        /* Candidate A: COL_DICT */
        {
            Slice vocab[256]; uint16_t nv = 0; int ok = 1;
            uint8_t *idx_buf = (uint8_t *)malloc(reg_r + 16);
            for (uint32_t r = 0; r < reg_r; r++) {
                Slice s = fields[(size_t)r * best_cols + c];
                if (s.len > 255) { ok = 0; break; }
                int found = -1;
                for (int v = 0; v < nv; v++) {
                    if (vocab[v].len == s.len && memcmp(vocab[v].ptr, s.ptr, s.len) == 0) { found = v; break; }
                }
                if (found < 0) {
                    if (nv >= 256) { ok = 0; break; }
                    found = nv; vocab[nv++] = s;
                }
                idx_buf[r] = (uint8_t)found;
            }
            if (ok && nv <= 256) {
                size_t vlen = 0; int le16 = 1;
                for (int v = 0; v < nv; v++) { vlen += 1 + vocab[v].len; if (vocab[v].len > 16) le16 = 0; }
                double vbits = 16.0 + 8.0 * (double)vlen;
                double ibits = paca_byte_h0(idx_buf, reg_r) * (double)reg_r;
                if (ibits + vbits < best_score) {
                    best_score = ibits + vbits; best_type = COL_DICT;
                    cb->col_n_vocab[c] = nv; cb->col_vocab_len[c] = vlen; cb->vocab_all_le16[c] = le16;
                    cb->col_vocab_buf[c] = (uint8_t *)malloc(vlen);
                    size_t vp = 0;
                    for (int v = 0; v < nv; v++) {
                        cb->col_vocab_buf[c][vp++] = (uint8_t)vocab[v].len;
                        memcpy(cb->col_vocab_buf[c] + vp, vocab[v].ptr, vocab[v].len); vp += vocab[v].len;
                        cb->vocab_fast_len[c][v] = (uint8_t)vocab[v].len;
                        if (le16) { memset(cb->vocab_fast[c][v], 0, 16); memcpy(cb->vocab_fast[c][v], vocab[v].ptr, vocab[v].len); }
                    }
                    if (best_data != raw_col) free(best_data);
                    best_data = idx_buf; best_dlen = reg_r; best_extra = vbits;
                } else free(idx_buf);
            } else free(idx_buf);
        }

        /* Candidate B: COL_INT_DELTA / COL_DEC_DELTA */
        {
            Slice f0 = fields[c];
            uint32_t pfx_l = f0.len < 32 ? f0.len : 32;
            for (uint32_t r = 1; r < reg_r && pfx_l > 0; r++) {
                Slice fr = fields[(size_t)r * best_cols + c];
                uint32_t k = 0;
                while (k < pfx_l && k < fr.len && f0.ptr[k] == fr.ptr[k]) k++;
                pfx_l = k;
            }
            while (pfx_l > 0 && ((f0.ptr[pfx_l-1] >= '0' && f0.ptr[pfx_l-1] <= '9') || f0.ptr[pfx_l-1] == '-' || f0.ptr[pfx_l-1] == '.')) pfx_l--;

            uint32_t sfx_l = (f0.len - pfx_l) < 16 ? (f0.len - pfx_l) : 16;
            for (uint32_t r = 1; r < reg_r && sfx_l > 0; r++) {
                Slice fr = fields[(size_t)r * best_cols + c];
                if (fr.len <= pfx_l) { sfx_l = 0; break; }
                uint32_t maxs = fr.len - pfx_l; if (sfx_l > maxs) sfx_l = maxs;
                uint32_t k = 0;
                while (k < sfx_l && f0.ptr[f0.len-1-k] == fr.ptr[fr.len-1-k]) k++;
                sfx_l = k;
            }
            while (sfx_l > 0 && ((f0.ptr[f0.len-sfx_l] >= '0' && f0.ptr[f0.len-sfx_l] <= '9') || f0.ptr[f0.len-sfx_l] == '.')) sfx_l--;

            const uint8_t *b0 = f0.ptr + pfx_l; uint32_t bl0 = f0.len - pfx_l - sfx_l;
            int frac_k = 0;
            const uint8_t *dot = (const uint8_t *)memchr(b0, '.', bl0);
            if (dot) frac_k = (int)((b0 + bl0) - (dot + 1));
            int fixed_w = (frac_k == 0 && bl0 >= 2 && b0[0] == '0') ? (int)bl0 : 0;

            int64_t *vals = (int64_t *)malloc(reg_r * sizeof(int64_t));
            int all_ok = 1;
            for (uint32_t r = 0; r < reg_r; r++) {
                Slice fr = fields[(size_t)r * best_cols + c];
                if (fr.len <= pfx_l + sfx_l || !parse_num_exact(fr.ptr + pfx_l, fr.len - pfx_l - sfx_l, fixed_w, frac_k, &vals[r])) {
                    all_ok = 0; break;
                }
            }
            if (all_ok) {
                uint8_t *vbuf = (uint8_t *)malloc(reg_r * 10 + 16);
                uint8_t *tbuf = (uint8_t *)malloc(reg_r * 10 + 16);
                size_t vp = 0; int64_t prev = 0;
                for (uint32_t r = 0; r < reg_r; r++) {
                    int64_t d = vals[r] - prev; prev = vals[r];
                    vp += write_uvarint(vbuf + vp, zz_enc64(d));
                }
                double nbits = paca_byte_h0(vbuf, vp) * (double)vp + 32.0 + 8.0 * (pfx_l + sfx_l);
                int8_t best_key = -1;

                /* Test Keyed-Column Delta using any earlier COL_DICT column as group key! */
                for (uint32_t kc = 0; kc < c; kc++) {
                    if (cb->col_type[kc] != COL_DICT) continue;
                    const uint8_t *keys = cb->col_data[kc];
                    int64_t last_k[256] = {0};
                    size_t tp = 0;
                    for (uint32_t r = 0; r < reg_r; r++) {
                        uint8_t kv = keys[r];
                        int64_t d = vals[r] - last_k[kv];
                        last_k[kv] = vals[r];
                        tp += write_uvarint(tbuf + tp, zz_enc64(d));
                    }
                    double kbits = paca_byte_h0(tbuf, tp) * (double)tp + 40.0 + 8.0 * (pfx_l + sfx_l);
                    if (kbits + 64.0 < nbits) {
                        nbits = kbits;
                        best_key = (int8_t)kc;
                        memcpy(vbuf, tbuf, tp);
                        vp = tp;
                    }
                }
                free(tbuf);

                if (nbits < best_score) {
                    best_score = nbits; best_type = (frac_k > 0) ? COL_DEC_DELTA : COL_INT_DELTA;
                    cb->col_key_col[c] = best_key;
                    cb->col_pfx_len[c] = (uint8_t)pfx_l; if (pfx_l) memcpy(cb->col_pfx[c], f0.ptr, pfx_l);
                    cb->col_sfx_len[c] = (uint8_t)sfx_l; if (sfx_l) memcpy(cb->col_sfx[c], f0.ptr + f0.len - sfx_l, sfx_l);
                    cb->col_fixed_w[c] = (uint8_t)fixed_w; cb->col_frac_k[c] = (uint8_t)frac_k;
                    if (best_data != raw_col) free(best_data);
                    best_data = vbuf; best_dlen = vp; best_extra = 40.0 + 8.0 * (pfx_l + sfx_l);
                    if (cb->col_vocab_buf[c]) { free(cb->col_vocab_buf[c]); cb->col_vocab_buf[c] = NULL; cb->col_vocab_len[c] = 0; }
                } else free(vbuf);
            }
            free(vals);
        }

        if (best_data != raw_col) { free(raw_col); free(raw_lens); raw_lens = NULL; }
        cb->col_type[c] = (uint8_t)best_type;
        cb->col_data[c] = best_data;
        cb->col_data_len[c] = best_dlen;
        cb->col_len_stream[c] = raw_lens;
        cb->col_len_stream_len[c] = raw_lens ? reg_r : 0;
        cb->meta_bits += best_extra;
    }

    free(fields);
    return 1;
}

/* Fast NEON-accelerated single-pass inverse columnar reconstruction! (out padded +32B) */
static size_t cb2_inverse_fast(const ColBlock2 *cb, uint8_t *out) {
    const uint8_t *vocab_ptr[64][256];
    const uint8_t *cur[64];
    const uint8_t *lcur[64];
    int64_t acc[64];
    int64_t (*key_acc)[256] = (int64_t (*)[256])calloc(64, sizeof(int64_t[256]));
    uint8_t row_dict_val[64];

    for (uint32_t c = 0; c < cb->n_cols; c++) {
        cur[c] = cb->col_data[c];
        lcur[c] = cb->col_len_stream[c];
        acc[c] = 0;
        if (cb->col_type[c] == COL_DICT && !cb->vocab_all_le16[c]) {
            const uint8_t *vp = cb->col_vocab_buf[c];
            for (int v = 0; v < cb->col_n_vocab[c]; v++) {
                uint8_t l = *vp++; vocab_ptr[c][v] = vp; vp += l;
            }
        }
    }

    const uint8_t *irreg_p = cb->irreg_buf;
    uint8_t *dst = out;
    uint8_t delim = cb->delim;
    uint32_t ncols = cb->n_cols, nl = cb->n_lines;

    for (uint32_t r = 0; r < nl; r++) {
        if (__builtin_expect((cb->reg_mask[r >> 3] >> (r & 7)) & 1u, 1)) {
            for (uint32_t c = 0; c < ncols; c++) {
                if (c > 0) *dst++ = delim;
                uint8_t ct = cb->col_type[c];
                if (ct == COL_DICT) {
                    uint8_t idx = *cur[c]++;
                    row_dict_val[c] = idx;
                    uint8_t vl = cb->vocab_fast_len[c][idx];
                    if (__builtin_expect(cb->vocab_all_le16[c], 1)) {
                        vst1q_u8(dst, vld1q_u8(cb->vocab_fast[c][idx]));
                    } else {
                        memcpy(dst, vocab_ptr[c][idx], vl);
                    }
                    dst += vl;
                } else if (ct == COL_INT_DELTA || ct == COL_DEC_DELTA) {
                    uint64_t z = 0;
                    cur[c] += read_uvarint(cur[c], &z);
                    int64_t val;
                    int8_t kc = cb->col_key_col[c];
                    if (kc >= 0) {
                        uint8_t kv = row_dict_val[kc];
                        val = key_acc[c][kv] + zz_dec64(z);
                        key_acc[c][kv] = val;
                    } else {
                        acc[c] += zz_dec64(z);
                        val = acc[c];
                    }
                    uint8_t pl = cb->col_pfx_len[c];
                    if (pl) { memcpy(dst, cb->col_pfx[c], pl); dst += pl; }
                    dst += fmt_i64_exact((char *)dst, val, cb->col_fixed_w[c], cb->col_frac_k[c]);
                    uint8_t sl = cb->col_sfx_len[c];
                    if (sl) { memcpy(dst, cb->col_sfx[c], sl); dst += sl; }
                } else {
                    if (__builtin_expect(lcur[c] != NULL, 1)) {
                        uint8_t fl = *lcur[c]++;
                        if (__builtin_expect(fl <= 16, 1)) {
                            vst1q_u8(dst, vld1q_u8(cur[c]));
                        } else {
                            memcpy(dst, cur[c], fl);
                        }
                        cur[c] += fl; dst += fl;
                    } else {
                        const uint8_t *p = cur[c];
                        const uint8_t *nl_p = (const uint8_t *)memchr(p, '\n', 65536);
                        size_t fl = (size_t)(nl_p - p);
                        memcpy(dst, p, fl); dst += fl; cur[c] = nl_p + 1;
                    }
                }
            }
        } else {
            uint32_t ll = 0; memcpy(&ll, irreg_p, 4); irreg_p += 4;
            memcpy(dst, irreg_p, ll); irreg_p += ll; dst += ll;
        }
        if (r + 1 < nl || cb->has_trailing_nl) *dst++ = '\n';
    }
    free(key_acc);
    return (size_t)(dst - out);
}

static void eval_file(const char *split, int s_idx, int dom_idx, size_t blk_sz) {
    char path[512];
    snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/%s", split, PACA_DOMAINS[dom_idx]);
    size_t n = 0; uint8_t *buf = paca_read_file(path, &n);
    uint8_t *verify = (uint8_t *)malloc(blk_sz + 64);

    double tot_tans = 0.0, tot_lz = 0.0;
    int act = 0, tblk = 0;
    for (size_t off = 0; off < n; off += blk_sz) {
        size_t len = (off + blk_sz <= n) ? blk_sz : (n - off);
        tblk++;
        ColBlock2 cb;
        if (cb2_forward(buf + off, len, &cb)) {
            act++;
            size_t dl = cb2_inverse_fast(&cb, verify);
            if (dl != len || memcmp(buf + off, verify, len) != 0) {
                fprintf(stderr, "CB2 FAIL %s/%s off=%zu\n", split, PACA_DOMAINS[dom_idx], off); exit(1);
            }
            if (off == 0 || (dom_idx == 3 && act == 1)) {
                static const char *tn[4] = {"RAW","DICT","INT_D","DEC_D"};
                printf("  [%s/%s off=%zuK] delim='%c' cols=%u reg=%u/%u: ",
                       split, PACA_DOMAINS[dom_idx], off/1024, cb.delim, cb.n_cols, cb.n_reg, cb.n_lines);
                for (uint32_t c = 0; c < cb.n_cols; c++) printf("%s ", tn[cb.col_type[c]]);
                printf("\n");
            }
            double bt = cb.meta_bits, blz = cb.meta_bits;
            if (cb.irreg_len > 0) {
                uint32_t ic[256] = {0};
                for (size_t i = 0; i < cb.irreg_len; i++) ic[cb.irreg_buf[i]]++;
                bt += paca_tans_stream_bits(ic, 256, 10, 5.5, NULL);
                blz += paca_v0_eval_buf(cb.irreg_buf, cb.irreg_len, len, 0, 2).bits;
            }
            for (uint32_t c = 0; c < cb.n_cols; c++) {
                uint32_t cc[256] = {0};
                for (size_t i = 0; i < cb.col_data_len[c]; i++) cc[cb.col_data[c][i]]++;
                double ct = paca_tans_stream_bits(cc, 256, 10, 5.5, NULL);
                if (cb.col_len_stream[c]) {
                    uint32_t lc[256] = {0};
                    for (size_t i = 0; i < cb.col_len_stream_len[c]; i++) lc[cb.col_len_stream[c][i]]++;
                    ct += paca_tans_stream_bits(lc, 256, 10, 5.5, NULL);
                }
                bt += ct;

                PacaEvalResult lr = paca_v0_eval_buf(cb.col_data[c], cb.col_data_len[c], len, 0, 2);
                double clz = lr.bits;
                if (cb.col_len_stream[c]) {
                    uint32_t lc[256] = {0};
                    for (size_t i = 0; i < cb.col_len_stream_len[c]; i++) lc[cb.col_len_stream[c][i]]++;
                    double lt = paca_tans_stream_bits(lc, 256, 10, 5.5, NULL);
                    PacaEvalResult llr = paca_v0_eval_buf(cb.col_len_stream[c], cb.col_len_stream_len[c], len, 0, 2);
                    clz += (llr.bits < lt) ? llr.bits : lt;
                }
                blz += ((clz < ct) ? clz : ct) + 1.0;
            }
            PacaEvalResult rr = paca_v0_eval_buf(buf + off, len, len, 0, 2);
            tot_tans += (bt < rr.bits) ? bt : rr.bits;
            tot_lz   += (blz < rr.bits) ? blz : rr.bits;
            cb2_free(&cb);
        } else {
            PacaEvalResult rr = paca_v0_eval_buf(buf + off, len, len, 0, 2);
            tot_tans += rr.bits; tot_lz += rr.bits;
        }
    }
    printf("%-7s/%-16s (blk=%zuK) | act=%2d/%2d | brot11=%.4f xz6=%.4f | Col+tANS=%.4f Col+LZ=%.4f (vs xz6: %+.4f)\n",
           split, PACA_DOMAINS[dom_idx], blk_sz/1024, act, tblk,
           ARENA_BROTLI11[s_idx][dom_idx], ARENA_XZ6[s_idx][dom_idx],
           tot_tans/(double)n, tot_lz/(double)n, tot_lz/(double)n - ARENA_XZ6[s_idx][dom_idx]);
    free(verify); free(buf);
}

int main(void) {
    double t0 = paca_now_sec();
    printf("=== MATH ATTACK 3B: HEADER-AWARE COLUMNAR + INT/DEC DELTA + NEON 16B RECONSTRUCTION ===\n\n");
    eval_file("train", 0, 4, 262144);
    eval_file("holdout", 1, 4, 262144);
    eval_file("train", 0, 3, 65536);
    eval_file("holdout", 1, 3, 65536);

    printf("\n--- Apple M4 Single-Core Fast NEON Columnar Inverse Speed (256KB) ---\n");
    const char *splits[2] = {"train", "holdout"};
    for (int s = 0; s < 2; s++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/saksham/Research/paca/corpora/%s/tabular.csv", splits[s]);
        size_t n = 0; uint8_t *buf = paca_read_file(path, &n);
        ColBlock2 cb; cb2_forward(buf, 262144, &cb);
        uint8_t *out = (uint8_t *)malloc(262144 + 64);
        if (cb2_inverse_fast(&cb, out) != 262144 || memcmp(buf, out, 262144) != 0) { fprintf(stderr, "BM3B FAIL\n"); exit(1); }
        int reps = 1024;
        double tb = paca_now_sec(); size_t sink = 0;
        for (int r = 0; r < reps; r++) sink += cb2_inverse_fast(&cb, out);
        double dt = paca_now_sec() - tb;
        printf("  %-7s/tabular.csv (%2u cols) : %7.1f MB/s [sink=%zu]\n",
               splits[s], cb.n_cols, ((double)reps * 262144.0 / 1e6) / dt, sink);
        cb2_free(&cb); free(out); free(buf);
    }
    printf("\nElapsed: %.2f s\n", paca_now_sec() - t0);
    return 0;
}
