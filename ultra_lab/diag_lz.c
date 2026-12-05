#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../codec/paca_internal.h"
#include "../codec/paca_mf.h"

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static double h0_bytes(const uint32_t *cnt, int nsym) {
    uint64_t tot = 0;
    for (int i = 0; i < nsym; i++) tot += cnt[i];
    if (!tot) return 0.0;
    double h = 0.0, inv = 1.0 / (double)tot;
    for (int i = 0; i < nsym; i++) {
        if (cnt[i]) {
            double p = (double)cnt[i] * inv;
            h -= (double)cnt[i] * log2(p);
        }
    }
    return h;
}

static void analyze_slice(const char *label, const uint8_t *buf, size_t len, bool is_pb2) {
    size_t blk_cap = 262144;
    paca_mf_ctx_t *mf = paca_mf_create(9, blk_cap, 32u * 1024u * 1024u);
    paca_mf_seq_t *seqs = (paca_mf_seq_t *)malloc((blk_cap + 64) * sizeof(paca_mf_seq_t));

    uint64_t tot_seqs = 0, tot_lits = 0, tot_post = 0, tot_match_bytes = 0;
    uint64_t tot_rb_bits = 0, tot_off_rb = 0, tot_len_rb = 0;
    uint64_t tot_rep = 0, tot_dcache = 0;
    uint64_t tot_al4 = 0, tot_al2 = 0;
    uint64_t tot_match_byte_eq = 0, tot_match_byte_all = 0;
    uint64_t tot_dist_mod4[4] = {0};

    uint32_t lit_cnt[256] = {0};
    uint32_t lit_o1[256][256]; memset(lit_o1, 0, sizeof(lit_o1));
    uint32_t lit_pb4[4][256]; memset(lit_pb4, 0, sizeof(lit_pb4));
    uint32_t lit_pb8[8][256]; memset(lit_pb8, 0, sizeof(lit_pb8));
    uint32_t lit_pb4_o1[4][64][256]; memset(lit_pb4_o1, 0, sizeof(lit_pb4_o1));
    uint32_t lit_dlt_all[256] = {0};
    uint32_t lit_dlt_pb4[4][256]; memset(lit_dlt_pb4, 0, sizeof(lit_dlt_pb4));
    uint32_t post_cnt[256] = {0}, post_pb4[4][256]; memset(post_pb4, 0, sizeof(post_pb4));
    uint32_t ll_cnt[PACA_LEN_BINS] = {0}, ll_pb4[4][PACA_LEN_BINS]; memset(ll_pb4, 0, sizeof(ll_pb4));
    uint32_t ml_cnt[2][PACA_LEN_BINS]; memset(ml_cnt, 0, sizeof(ml_cnt));
    uint32_t ml_pb8[8][PACA_LEN_BINS]; memset(ml_pb8, 0, sizeof(ml_pb8));
    uint32_t off_cnt[4][PACA_OFF_BINS]; memset(off_cnt, 0, sizeof(off_cnt));
    uint32_t al4_cnt[16] = {0}, al2_cnt[4] = {0};

    uint64_t comp_bytes_paca = 0;
    uint8_t *dst = (uint8_t *)malloc(blk_cap * 2);
    paca_lz_reuse_t reuse; memset(&reuse, 0, sizeof(reuse));

    for (size_t off = 0; off < len; off += blk_cap) {
        size_t blen = (len - off < blk_cap) ? (len - off) : blk_cap;
        size_t hlen = (off > 32u * 1024u * 1024u) ? (32u * 1024u * 1024u) : off;
        const uint8_t *wbase = buf + off - hlen;
        const uint8_t *data = buf + off;

        uint32_t tail_ll = 0;
        int use_post = 0;
        size_t nseq = paca_mf_parse_block(mf, wbase, hlen, blen, 9, is_pb2, seqs, &tail_ll, &use_post);

        size_t pos = 0;
        uint32_t rep0 = 1;
        for (size_t s = 0; s < nseq; s++) {
            uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
            uint32_t ev; int ex;
            uint8_t lb = paca_len_to_bin(ll, &ev, &ex);
            ll_cnt[lb]++; ll_pb4[(off + pos) & 3u][lb]++;
            tot_len_rb += (uint64_t)ex; tot_rb_bits += (uint64_t)ex;

            for (uint32_t k = 0; k < ll; k++) {
                uint8_t ch = data[pos];
                uint8_t prev = (hlen + pos > 0) ? data[(ptrdiff_t)pos - 1] : 0;
                uint8_t mbyte = (rep0 <= hlen + pos) ? data[(ptrdiff_t)pos - (ptrdiff_t)rep0] : 0;
                uint8_t dlt = (uint8_t)(ch - mbyte);
                size_t gpos = off + pos;
                if (k == 0 && s > 0) {
                    post_cnt[dlt]++;
                    post_pb4[gpos & 3u][dlt]++;
                    tot_post++;
                } else {
                    lit_cnt[ch]++;
                    lit_o1[prev][ch]++;
                    lit_pb4[gpos & 3u][ch]++;
                    lit_pb8[gpos & 7u][ch]++;
                    lit_pb4_o1[gpos & 3u][prev >> 2][ch]++;
                    lit_dlt_all[dlt]++;
                    lit_dlt_pb4[gpos & 3u][dlt]++;
                    tot_lits++;
                    if (ch == mbyte) tot_match_byte_eq++;
                    tot_match_byte_all++;
                }
                pos++;
            }
            uint8_t mb = paca_len_to_bin(ml - 2u, &ev, &ex);
            uint32_t lst = (ll == 0) ? 1u : 0u;
            ml_cnt[lst][mb]++; ml_pb8[(lst << 2) | ((off + pos) & 3u)][mb]++;
            tot_len_rb += (uint64_t)ex; tot_rb_bits += (uint64_t)ex;

            uint8_t osym;
            if (seqs[s].rep_idx >= 0) {
                osym = (uint8_t)seqs[s].rep_idx;
                if (osym < 4) tot_rep++;
                tot_dcache++;
            } else {
                uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
                uint8_t slot = paca_dist_to_slot_v2(seqs[s].dist, is_pb2, &rv, &rb, &ua, &asym);
                osym = (uint8_t)(PACA_DCACHE_N + slot);
                tot_off_rb += (uint64_t)rb; tot_rb_bits += (uint64_t)rb;
                if (ua == 1) { al4_cnt[asym]++; tot_al4++; }
                else if (ua == 2) { al2_cnt[asym]++; tot_al2++; }
            }
            tot_dist_mod4[seqs[s].dist & 3u]++;
            off_cnt[paca_ml_to_cat(ml)][osym]++;
            rep0 = seqs[s].dist;
            pos += ml;
            tot_match_bytes += ml;
        }
        tot_seqs += nseq;
    }

    // Also run actual paca_lz_compress_block_v2 with is_pb2
    paca_mf_reset(mf);
    for (size_t off = 0; off < len; off += blk_cap) {
        size_t blen = (len - off < blk_cap) ? (len - off) : blk_cap;
        size_t hlen = (off > 32u * 1024u * 1024u) ? (32u * 1024u * 1024u) : off;
        size_t c = paca_lz_compress_block_v2(mf, buf + off - hlen, hlen, blen, 9,
                                             PACA_TRANS_ID, is_pb2, NULL, 0,
                                             &reuse, dst, blk_cap * 2);
        comp_bytes_paca += c;
    }

    double b_lit_o0 = h0_bytes(lit_cnt, 256);
    double b_lit_o1 = 0, b_lit_pb4 = 0, b_lit_pb8 = 0, b_lit_pb4o1 = 0, b_lit_dlt = 0, b_lit_dlt4 = 0;
    for (int i = 0; i < 256; i++) b_lit_o1 += h0_bytes(lit_o1[i], 256);
    for (int i = 0; i < 4; i++) b_lit_pb4 += h0_bytes(lit_pb4[i], 256);
    for (int i = 0; i < 8; i++) b_lit_pb8 += h0_bytes(lit_pb8[i], 256);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 64; j++) b_lit_pb4o1 += h0_bytes(lit_pb4_o1[i][j], 256);
    b_lit_dlt = h0_bytes(lit_dlt_all, 256);
    for (int i = 0; i < 4; i++) b_lit_dlt4 += h0_bytes(lit_dlt_pb4[i], 256);

    double b_post = h0_bytes(post_cnt, 256), b_post4 = 0;
    for (int i = 0; i < 4; i++) b_post4 += h0_bytes(post_pb4[i], 256);
    double b_ll = h0_bytes(ll_cnt, PACA_LEN_BINS), b_ll4 = 0;
    for (int i = 0; i < 4; i++) b_ll4 += h0_bytes(ll_pb4[i], PACA_LEN_BINS);
    double b_ml = h0_bytes(ml_cnt[0], PACA_LEN_BINS) + h0_bytes(ml_cnt[1], PACA_LEN_BINS), b_ml8 = 0;
    for (int i = 0; i < 8; i++) b_ml8 += h0_bytes(ml_pb8[i], PACA_LEN_BINS);
    double b_off = 0;
    for (int i = 0; i < 4; i++) b_off += h0_bytes(off_cnt[i], PACA_OFF_BINS);
    double b_al = h0_bytes(al4_cnt, 16) + h0_bytes(al2_cnt, 4);

    printf("\n=== %s (%.2f MB, is_pb2=%d) ===\n", label, len / 1e6, is_pb2);
    printf("  Actual paca_lz_v2: %llu B (%.4f bpb)\n", (unsigned long long)comp_bytes_paca, 8.0 * comp_bytes_paca / len);
    printf("  Seqs=%llu, MatchBytes=%llu (%.1f%%), Lits=%llu, Post=%llu, Rep0..3=%.1f%%, DCache=%.1f%%\n",
           (unsigned long long)tot_seqs, (unsigned long long)tot_match_bytes, 100.0 * tot_match_bytes / len,
           (unsigned long long)tot_lits, (unsigned long long)tot_post,
           100.0 * tot_rep / (tot_seqs + 1), 100.0 * tot_dcache / (tot_seqs + 1));
    printf("  Dist mod4: [0]=%.1f%% [1]=%.1f%% [2]=%.1f%% [3]=%.1f%% | non-post lit==mbyte: %.1f%%\n",
           100.0*tot_dist_mod4[0]/(tot_seqs+1), 100.0*tot_dist_mod4[1]/(tot_seqs+1),
           100.0*tot_dist_mod4[2]/(tot_seqs+1), 100.0*tot_dist_mod4[3]/(tot_seqs+1),
           100.0*tot_match_byte_eq/(tot_match_byte_all+1));
    printf("  Entropy breakdown (bpb of raw len):\n");
    printf("    lit_main: O0=%.3f | O1=%.3f | pb4=%.3f | pb8=%.3f | pb4+O1(64)=%.3f | dlt=%.3f | dlt4=%.3f\n",
           b_lit_o0/len, b_lit_o1/len, b_lit_pb4/len, b_lit_pb8/len, b_lit_pb4o1/len, b_lit_dlt/len, b_lit_dlt4/len);
    printf("    post_dlt: O0=%.3f | pb4=%.3f\n", b_post/len, b_post4/len);
    printf("    LL:       O0=%.3f | pb4=%.3f   (len_rb=%.3f)\n", b_ll/len, b_ll4/len, (double)tot_len_rb/len);
    printf("    ML:       O0=%.3f | pb8=%.3f\n", b_ml/len, b_ml8/len);
    printf("    OFF:      4cat=%.3f (off_rb=%.3f, al=%.3f)\n", b_off/len, (double)tot_off_rb/len, b_al/len);
    double sum_best = (b_lit_pb4o1 + b_post4 + b_ll4 + b_ml8 + b_off + b_al + (double)tot_rb_bits) / len;
    printf("    SUM (ideal): %.4f bpb\n", sum_best);

    free(dst); free(seqs); paca_mf_destroy(mf);
}

int main(void) {
    size_t sz;
    uint8_t *moz = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/mozilla", &sz);
    // Test on libgkcontent.so (7.0 MB @ 15110144+512)
    analyze_slice("libgkcontent.so (7MB)", moz + 15110144 + 512, 7036928, false);
    analyze_slice("libgkcontent.so (7MB)", moz + 15110144 + 512, 7036928, true);
    free(moz);

    uint8_t *osdb = read_all("/Users/saksham/Research/paca/corpora/standard/silesia/osdb", &sz);
    analyze_slice("osdb (10MB)", osdb, sz, false);
    analyze_slice("osdb (10MB)", osdb, sz, true);
    free(osdb);
    return 0;
}
