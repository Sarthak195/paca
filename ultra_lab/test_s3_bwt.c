/* Fast 5-second Stage-3 BWT entropy coder shootout on enwik8-10M (M0 pure BWT vs M1 WRT+BWT) */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>

static uint8_t *read_part(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    uint8_t *b = malloc(n + 16);
    if (fread(b, 1, n, f) != n) exit(1);
    fclose(f);
    return b;
}

/* Reuse SA-IS */
#define IS_LMS(t, i) ((i) > 0 && (t)[i] && !(t)[(i)-1])
static void get_bkt(const int32_t *s, int32_t *bkt, int32_t n, int32_t K, bool end) {
    memset(bkt, 0, (size_t)K * 4);
    for (int32_t i = 0; i < n; i++) bkt[s[i]]++;
    int32_t sum = 0;
    for (int32_t i = 0; i < K; i++) { sum += bkt[i]; bkt[i] = end ? sum : (sum - bkt[i]); }
}
static void ind_l(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt, int32_t n, int32_t K) {
    get_bkt(s, bkt, n, K, false);
    for (int32_t i = 0; i < n; i++) { int32_t j = SA[i] - 1; if (j >= 0 && !t[j]) SA[bkt[s[j]]++] = j; }
}
static void ind_s(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt, int32_t n, int32_t K) {
    get_bkt(s, bkt, n, K, true);
    for (int32_t i = n - 1; i >= 0; i--) { int32_t j = SA[i] - 1; if (j >= 0 && t[j]) SA[--bkt[s[j]]] = j; }
}
static void sais(const int32_t *s, int32_t *SA, int32_t n, int32_t K) {
    uint8_t *t = malloc((size_t)n);
    t[n-1]=1; if(n>=2) t[n-2]=0;
    for (int32_t i=n-3;i>=0;i--) t[i]=(s[i]<s[i+1]||(s[i]==s[i+1]&&t[i+1]))?1:0;
    int32_t *bkt = malloc((size_t)K * 4);
    get_bkt(s, bkt, n, K, true);
    for (int32_t i=0;i<n;i++) SA[i]=-1;
    for (int32_t i=1;i<n;i++) if(IS_LMS(t,i)) SA[--bkt[s[i]]]=i;
    ind_l(t,SA,s,bkt,n,K); ind_s(t,SA,s,bkt,n,K);
    int32_t n1=0;
    for (int32_t i=0;i<n;i++) if(IS_LMS(t,SA[i])) SA[n1++]=SA[i];
    for (int32_t i=n1;i<n;i++) SA[i]=-1;
    int32_t name=0, prev=-1;
    for (int32_t i=0;i<n1;i++) {
        int32_t pos=SA[i]; bool diff=false;
        for (int32_t d=0;d<n;d++) {
            if(prev==-1||s[pos+d]!=s[prev+d]||t[pos+d]!=t[prev+d]){diff=true;break;}
            else if(d>0&&(IS_LMS(t,pos+d)||IS_LMS(t,prev+d))) break;
        }
        if(diff){name++;prev=pos;}
        SA[n1+(pos>>1)]=name-1;
    }
    for (int32_t i=n-1,j=n-1;i>=n1;i--) if(SA[i]>=0) SA[j--]=SA[i];
    int32_t *SA1=SA, *s1=SA+n-n1;
    if(name<n1) sais(s1,SA1,n1,name); else for(int32_t i=0;i<n1;i++) SA1[s1[i]]=i;
    get_bkt(s,bkt,n,K,true);
    int32_t j=0; for(int32_t i=1;i<n;i++) if(IS_LMS(t,i)) s1[j++]=i;
    for(int32_t i=0;i<n1;i++) SA1[i]=s1[SA1[i]];
    for(int32_t i=n1;i<n;i++) SA[i]=-1;
    for(int32_t i=n1-1;i>=0;i--){int32_t p=SA[i];SA[i]=-1;SA[--bkt[s[p]]]=p;}
    ind_l(t,SA,s,bkt,n,K); ind_s(t,SA,s,bkt,n,K);
    free(bkt); free(t);
}

static void make_bwt(const uint8_t *in, uint32_t N, uint8_t *bwt) {
    int32_t *s = malloc((N+1)*4), *SA = malloc((N+1)*4);
    for (uint32_t i=0;i<N;i++) s[i] = in[i] + 1;
    s[N] = 0;
    sais(s, SA, (int32_t)(N+1), 257);
    free(s);
    uint32_t w = 0;
    for (uint32_t r=0;r<=N;r++) if (SA[r] > 0) bwt[w++] = in[SA[r]-1];
    free(SA);
}

/* Exact binary entropy simulator (matches binary arithmetic / rANS to within 0.001 bpb) */
static inline double bit_code(uint16_t *p, int bit, int rate) {
    double pr = (double)(*p) / 4096.0;
    double cost = bit ? -log2(pr) : -log2(1.0 - pr);
    if (bit) *p = (uint16_t)(*p + ((4095 - *p) >> rate));
    else     *p = (uint16_t)(*p - ((*p - 1) >> rate));
    return cost;
}

/* Test A: Direct BWT Order-0 Binary Bit-Tree (255 probs) + RLE0 flag (16 probs), NO MTF! */
static double test_direct_bittree(const uint8_t *bwt, size_t n, int rate_b, int rate_r) {
    uint16_t tree[256];
    for (int i=0;i<256;i++) tree[i] = 2048;
    uint16_t rep_p[16];
    for (int i=0;i<16;i++) rep_p[i] = 2048;
    double bits = 0.0;
    uint8_t prev = 0;
    int run = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = bwt[i];
        int is_rep = (ch == prev);
        int rc = (run < 15) ? run : 15;
        bits += bit_code(&rep_p[rc], is_rep, rate_r);
        if (is_rep) { run++; continue; }
        run = 0;
        int ctx = 1;
        for (int b = 7; b >= 0; b--) {
            int bit = (ch >> b) & 1;
            bits += bit_code(&tree[ctx], bit, rate_b);
            ctx = (ctx << 1) | bit;
        }
        prev = ch;
    }
    return bits / (double)n;
}

/* Test B: Direct BWT Order-0 Bit-Tree with 2-speed (fast + slow mixed!) + RLE0! */
static double test_direct_dual(const uint8_t *bwt, size_t n) {
    uint16_t t_fast[256], t_slow[256], rep_f[32], rep_s[32];
    for (int i=0;i<256;i++) { t_fast[i]=2048; t_slow[i]=2048; }
    for (int i=0;i<32;i++) { rep_f[i]=2048; rep_s[i]=2048; }
    double bits = 0.0;
    uint8_t prev = 0;
    int run = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = bwt[i];
        int is_rep = (ch == prev);
        int rc = (run < 31) ? run : 31;
        double pr = 0.5 * (rep_f[rc] + rep_s[rc]) / 4096.0;
        bits += is_rep ? -log2(pr) : -log2(1.0 - pr);
        if (is_rep) {
            rep_f[rc] += (4095 - rep_f[rc]) >> 3;
            rep_s[rc] += (4095 - rep_s[rc]) >> 6;
            run++; continue;
        } else {
            rep_f[rc] -= (rep_f[rc] - 1) >> 3;
            rep_s[rc] -= (rep_s[rc] - 1) >> 6;
        }
        run = 0;
        int ctx = 1;
        for (int b = 7; b >= 0; b--) {
            int bit = (ch >> b) & 1;
            double pb = (0.65 * t_fast[ctx] + 0.35 * t_slow[ctx]) / 4096.0;
            bits += bit ? -log2(pb) : -log2(1.0 - pb);
            if (bit) { t_fast[ctx] += (4095 - t_fast[ctx]) >> 3; t_slow[ctx] += (4095 - t_slow[ctx]) >> 6; }
            else     { t_fast[ctx] -= (t_fast[ctx] - 1) >> 3;    t_slow[ctx] -= (t_slow[ctx] - 1) >> 6; }
            ctx = (ctx << 1) | bit;
        }
        prev = ch;
    }
    return bits / (double)n;
}

/* Test C: MTF + Binary Adaptive (is_zero + unary/exp-golomb rank + rank_ctx) — like bsc QLFC! */
static double test_mtf_binary(const uint8_t *bwt, size_t n, int rate) {
    uint8_t mtf[256];
    for (int i=0;i<256;i++) mtf[i] = (uint8_t)i;
    uint16_t p_z[64];         /* P(rk == 0 | run_cls, prev_rk_cls) */
    uint16_t p_r1[32];        /* P(rk == 1 | prev_zrun_cls, ema_cls) */
    uint16_t p_bkt[32][16];   /* binary tree over rank bucket 0..7 (rk=2, 3, 4, 5..6, 7..10, 11..18, 19..34, 35..255) */
    uint16_t p_ex[8][256];    /* extra bits per bucket */
    for (int i=0;i<64;i++) p_z[i] = 2048;
    for (int i=0;i<32;i++) { p_r1[i] = 2048; for (int j=0;j<16;j++) p_bkt[i][j] = 2048; }
    for (int i=0;i<8;i++) for (int j=0;j<256;j++) p_ex[i][j] = 2048;

    double bits = 0.0;
    int zrun = 0, last_zrun = 0, prev_rc = 0, ema = 16;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = bwt[i];
        uint32_t rk = 0;
        while (mtf[rk] != ch) rk++;
        if (rk > 0) { memmove(mtf + 1, mtf, rk); mtf[0] = ch; }

        int zc = ((zrun > 7 ? 7 : zrun) << 3) | ((zrun == 0) ? (prev_rc & 7) : ((ema >> 4) & 7));
        bits += bit_code(&p_z[zc], rk == 0, rate);
        if (rk == 0) { zrun++; ema = (ema * 15) >> 4; continue; }

        last_zrun = zrun; zrun = 0;
        int c1 = ((last_zrun > 3 ? 3 : last_zrun) << 3) | ((ema >> 4) & 7);
        bits += bit_code(&p_r1[c1], rk == 1, rate);
        if (rk == 1) { prev_rc = 1; ema = (ema * 15 + 4) >> 4; continue; }

        /* rk >= 2: map to 8 buckets: 0:2, 1:3, 2:4..5, 3:6..9, 4:10..17, 5:18..33, 6:34..65, 7:66..255 */
        int bkt, ex_bits = 0, ex_val = 0;
        if (rk == 2)      { bkt = 0; }
        else if (rk == 3) { bkt = 1; }
        else if (rk <= 5) { bkt = 2; ex_bits = 1; ex_val = (int)(rk - 4); }
        else if (rk <= 9) { bkt = 3; ex_bits = 2; ex_val = (int)(rk - 6); }
        else if (rk <= 17){ bkt = 4; ex_bits = 3; ex_val = (int)(rk - 10); }
        else if (rk <= 33){ bkt = 5; ex_bits = 4; ex_val = (int)(rk - 18); }
        else if (rk <= 65){ bkt = 6; ex_bits = 5; ex_val = (int)(rk - 34); }
        else              { bkt = 7; ex_bits = 8; ex_val = (int)(rk - 66); }

        int ctx = 1;
        for (int b = 2; b >= 0; b--) {
            int bit = (bkt >> b) & 1;
            bits += bit_code(&p_bkt[c1][ctx], bit, rate);
            ctx = (ctx << 1) | bit;
        }
        if (ex_bits > 0) {
            int ec = 1;
            for (int b = ex_bits - 1; b >= 0; b--) {
                int bit = (ex_val >> b) & 1;
                bits += bit_code(&p_ex[bkt][ec], bit, 5);
                ec = (ec << 1) | bit;
            }
        }
        prev_rc = bkt + 2; if (prev_rc > 7) prev_rc = 7;
        ema = (ema * 15 + (int)(rk > 128 ? 128 : rk)) >> 4;
    }
    return bits / (double)n;
}

/* Test D: 2-Level Nibble-Adaptive (Direct BWT, NO MTF, 17 cdf16s, rate=3/4) + is_rep! */
static double test_direct_nibble(const uint8_t *bwt, size_t n, int rate) {
    double c_hi[16], c_lo[16][16], p_rep[16];
    for (int i=0;i<16;i++) { c_hi[i] = 1.0/16.0; p_rep[i] = 0.5; for (int j=0;j<16;j++) c_lo[i][j] = 1.0/16.0; }
    double alpha = 1.0 / (double)(1 << rate);
    double bits = 0.0;
    uint8_t prev = 0; int run = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = bwt[i];
        int is_rep = (ch == prev);
        int rc = (run < 15) ? run : 15;
        double pr = p_rep[rc];
        bits += is_rep ? -log2(pr) : -log2(1.0 - pr);
        p_rep[rc] += ((is_rep ? 0.999 : 0.001) - p_rep[rc]) * 0.125;
        if (is_rep) { run++; continue; }
        run = 0;
        int hi = ch >> 4, lo = ch & 15;
        bits -= log2(c_hi[hi]);
        bits -= log2(c_lo[hi][lo]);
        for (int k=0;k<16;k++) c_hi[k] = c_hi[k]*(1.0-alpha) + (k==hi ? alpha*0.996 : alpha*0.00025);
        for (int k=0;k<16;k++) c_lo[hi][k] = c_lo[hi][k]*(1.0-alpha) + (k==lo ? alpha*0.996 : alpha*0.00025);
        prev = ch;
    }
    return bits / (double)n;
}

int main(void) {
    size_t N = 10000000;
    uint8_t *raw = read_part("/Users/saksham/Research/paca/corpora/standard/enwik8/enwik8", N);
    uint8_t *bwt = malloc(N);
    make_bwt(raw, (uint32_t)N, bwt);
    printf("=== Stage-3 BWT Shootout on enwik8-10M (Pure Byte BWT, M0) ===\n");
    printf("  Direct BitTree (rate=3,3): %.4f bpb\n", test_direct_bittree(bwt, N, 3, 3));
    printf("  Direct BitTree (rate=4,4): %.4f bpb\n", test_direct_bittree(bwt, N, 4, 4));
    printf("  Direct Dual-Speed Tree   : %.4f bpb\n", test_direct_dual(bwt, N));
    printf("  MTF + Binary Adaptive r=4: %.4f bpb\n", test_mtf_binary(bwt, N, 4));
    printf("  MTF + Binary Adaptive r=5: %.4f bpb\n", test_mtf_binary(bwt, N, 5));
    printf("  Direct Nibble EMA r=3    : %.4f bpb\n", test_direct_nibble(bwt, N, 3));
    printf("  Direct Nibble EMA r=4    : %.4f bpb\n", test_direct_nibble(bwt, N, 4));
    free(bwt); free(raw);
    return 0;
}
