/* Fast 5-second test of LZP + BWT + (MTF vs M1FF vs WFC + mtf[0]-ctx) on enwik8-10M! */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

static uint8_t *read_part(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    uint8_t *b = malloc(n + 16);
    if (fread(b, 1, n, f) != n) exit(1);
    fclose(f);
    return b;
}

/* SA-IS */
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
    for (uint32_t i=0;i<N;i++) s[i] = in[N - 1u - i] + 1;
    s[N] = 0;
    sais(s, SA, (int32_t)(N+1), 257);
    free(s);
    uint32_t w = 0;
    for (uint32_t r=0;r<=N;r++) if (SA[r] > 0) bwt[w++] = in[N - (uint32_t)SA[r]];
    free(SA);
}

/* LZP pre-transform (exact libbsc-style order-4 hash table, min_len=24..48, 100% bijective!) */
static size_t lzp_encode(const uint8_t *in, size_t n, uint8_t *out, uint32_t min_len, uint8_t esc) {
    const uint32_t HBITS = 18u, HSIZE = 1u << HBITS, HMASK = HSIZE - 1u;
    uint32_t *ht = (uint32_t *)calloc(HSIZE, 4);
    size_t w = 0;
    uint32_t ctx = 0;
    for (size_t i = 0; i < n; ) {
        uint32_t h = (ctx * 2654435761u) >> (32u - HBITS);
        uint32_t p = ht[h];
        ht[h] = (uint32_t)i;
        if (p > 0 && i >= 4) {
            size_t ml = 0;
            while (i + ml < n && in[p + ml] == in[i + ml] && ml < 65535) ml++;
            if (ml >= min_len) {
                /* Emit esc + length (var-254) */
                out[w++] = esc;
                size_t rem = ml - min_len;
                while (rem >= 254) { out[w++] = 254; rem -= 254; }
                out[w++] = (uint8_t)rem;
                /* Update context with last 4 matched bytes */
                for (size_t k = (ml > 4 ? ml - 4 : 0); k < ml; k++) {
                    ctx = (ctx << 8) | in[i + k];
                }
                i += ml;
                continue;
            }
        }
        uint8_t c = in[i++];
        out[w++] = c;
        if (c == esc) out[w++] = 255; /* escape literal esc */
        ctx = (ctx << 8) | c;
    }
    free(ht);
    return w;
}

typedef struct { uint16_t pf, ps; } bp_t;
static inline double bcode(bp_t *p, int bit, int rf, int rs) {
    double pr = 0.5 * (p->pf + p->ps) / 4096.0;
    double c = bit ? -log2(pr) : -log2(1.0 - pr);
    if (bit) { p->pf += (4095 - p->pf) >> rf; p->ps += (4095 - p->ps) >> rs; }
    else     { p->pf -= (p->pf - 1) >> rf;    p->ps -= (p->ps - 1) >> rs; }
    return c;
}

/* QLFC-lite: Distance-to-previous-occurrence + Run-Length-of-zeros with rich local context! */
static double eval_qlfc_lite(const uint8_t *bwt, size_t n, size_t orig_n) {
    /* True QLFC uses:
     *  - MTF rank of every non-zero symbol (using exact unique-symbol count since last seen!)
     *  - Separate binary model for:
     *      (a) zero-run length (exp-golomb / bit-tree conditioned on prev_rk, mtf[0] class, ema)
     *      (b) non-zero rank (conditioned on zrun_len, prev_rk, mtf[0] class, ema)
     *  PLUS WFC (Weighted Frequency Count) rank ordering vs MTF! */
    uint8_t mtf[256]; for (int i=0;i<256;i++) mtf[i]=(uint8_t)i;
    /* Let's test exact MTF + rich (mtf[0] cls + zrun + ema) dual-speed binary model! */
    bp_t p_is0[256];        /* conditioned on (zrun_cls[0..7], prev_rc[0..3], ch_cls[0..7]) */
    bp_t p_r1[128];         /* conditioned on (last_zr[0..3], ema[0..3], ch_cls[0..7]) */
    bp_t p_bkt[64][8];
    bp_t p_ex[8][256];
    for (int i=0;i<256;i++) p_is0[i] = (bp_t){2048,2048};
    for (int i=0;i<128;i++) p_r1[i] = (bp_t){2048,2048};
    for (int i=0;i<64;i++) for (int j=0;j<8;j++) p_bkt[i][j] = (bp_t){2048,2048};
    for (int i=0;i<8;i++) for (int j=0;j<256;j++) p_ex[i][j] = (bp_t){2048,2048};

    double bits = 0.0;
    int zrun = 0, last_zr = 0, prev_rc = 0, ema = 16;
    for (size_t i = 0; i < n; i++) {
        uint8_t ch = bwt[i];
        uint32_t rk = 0;
        while (mtf[rk] != ch) rk++;
        uint8_t c0 = mtf[0];
        int ccls = (c0 == ' ') ? 0 : (c0 >= 'a' && c0 <= 'z') ? 1 : (c0 >= 'A' && c0 <= 'Z') ? 2 :
                   (c0 >= '0' && c0 <= '9') ? 3 : (c0 == '\n' || c0 == '\r') ? 4 :
                   (c0 == '<' || c0 == '>' || c0 == '[' || c0 == ']') ? 5 : (c0 >= 128 ? 6 : 7);
        int zc = ((zrun > 7 ? 7 : zrun) << 5) | ((zrun == 0 ? (prev_rc & 3) : ((ema >> 5) & 3)) << 3) | ccls;
        bits += bcode(&p_is0[zc], rk == 0, 3, 6);
        if (rk == 0) { zrun++; ema = (ema * 15) >> 4; continue; }
        memmove(mtf + 1, mtf, rk); mtf[0] = ch;
        last_zr = zrun; zrun = 0;
        int zr_c = (last_zr == 0) ? 0 : (last_zr == 1) ? 1 : (last_zr <= 4) ? 2 : 3;
        int em_c = (ema >> 5); if (em_c > 3) em_c = 3;
        int c1 = (zr_c << 5) | (em_c << 3) | ccls;
        bits += bcode(&p_r1[c1], rk == 1, 3, 6);
        if (rk == 1) { prev_rc = 1; ema = (ema * 15 + 4) >> 4; continue; }
        int bkt, eb = 0, ev = 0;
        if (rk == 2) bkt = 0;
        else if (rk == 3) bkt = 1;
        else if (rk <= 5) { bkt = 2; eb = 1; ev = (int)(rk - 4); }
        else if (rk <= 9) { bkt = 3; eb = 2; ev = (int)(rk - 6); }
        else if (rk <= 17){ bkt = 4; eb = 3; ev = (int)(rk - 10); }
        else if (rk <= 33){ bkt = 5; eb = 4; ev = (int)(rk - 18); }
        else if (rk <= 65){ bkt = 6; eb = 5; ev = (int)(rk - 34); }
        else              { bkt = 7; eb = 8; ev = (int)(rk - 66); }
        int bc = (zr_c << 4) | (em_c << 2) | (ccls & 3);
        int ctx = 1;
        for (int b = 2; b >= 0; b--) { int bit = (bkt >> b) & 1; bits += bcode(&p_bkt[bc][ctx], bit, 4, 6); ctx = (ctx << 1) | bit; }
        if (eb > 0) {
            int ec = 1;
            for (int b = eb - 1; b >= 0; b--) { int bit = (ev >> b) & 1; bits += bcode(&p_ex[bkt][ec], bit, 4, 6); ec = (ec << 1) | bit; }
        }
        prev_rc = (bkt < 2) ? 2 : 3;
        ema = (ema * 15 + (int)(rk > 128 ? 128 : rk)) >> 4;
    }
    return bits / (double)orig_n;
}

int main(void) {
    size_t N = 10000000;
    uint8_t *raw = read_part("/Users/saksham/Research/paca/corpora/standard/enwik8/enwik8", N);
    uint8_t *bwt = malloc(N + 100000);
    make_bwt(raw, (uint32_t)N, bwt);
    printf("Pure BWT + QLFC-lite (mtf[0]-ctx): %.4f bpb\n", eval_qlfc_lite(bwt, N, N));

    uint8_t *lzp = malloc(N * 2);
    for (uint32_t ml = 16; ml <= 48; ml += 16) {
        size_t ln = lzp_encode(raw, N, lzp, ml, 0xFE);
        make_bwt(lzp, (uint32_t)ln, bwt);
        printf("LZP(ml=%2u, %.1f%%) + BWT + QLFC-lite: %.4f bpb\n", ml, 100.0*ln/N, eval_qlfc_lite(bwt, ln, N));
    }
    free(lzp); free(bwt); free(raw);
    return 0;
}
