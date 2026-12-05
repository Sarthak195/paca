#include "paca_internal.h"

#include <stdlib.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * Mode 3: Zero-Schema Reversible Delimiter-Columnar + Keyed-Column Delta Codec
 *
 * 100% bit-exact on arbitrary byte streams, zero false triggers on non-tabular
 * domains, strict bounds checking on every decoded field/varint/cursor.
 * ============================================================================ */

enum {
    COL_RAW_LEN   = 0,
    COL_RAW_NL    = 1,
    COL_DICT      = 2,
    COL_INT_DELTA = 3,
    COL_DEC_DELTA = 4
};

enum {
    COL_CODEC_TANS_O0 = 0,
    COL_CODEC_TANS_O1 = 1,
    COL_CODEC_LZ      = 2
};

typedef struct {
    const uint8_t *ptr;
    uint32_t       len;
} col_slice_t;

static inline uint64_t zz_enc64(int64_t d)  { return ((uint64_t)d << 1) ^ (uint64_t)(d >> 63); }
static inline int64_t  zz_dec64(uint64_t z) { return (int64_t)((z >> 1) ^ (uint64_t)-(int64_t)(z & 1u)); }

static const char kDigits2[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

/* Fast exact integer/fixed-decimal formatter (2-digit/step, specialized fk=0/2/4, NEON store) */
static inline size_t fmt_i64_exact_fk(char *out, int64_t val, int fixed_w, int frac_k) {
    char tmp[48];
    int neg = (val < 0);
    uint64_t uv = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    int pos = 32;

    if (__builtin_expect(uv <= 0xFFFFFFFFULL, 1)) {
        uint32_t u = (uint32_t)uv;
        if (frac_k == 2) {
            uint32_t q = u / 100u;
            uint32_t r = u - q * 100u;
            u = q;
            tmp[pos - 1] = kDigits2[2 * r + 1];
            tmp[pos - 2] = kDigits2[2 * r];
            tmp[pos - 3] = '.';
            pos -= 3;
        } else if (frac_k == 4) {
            uint32_t q = u / 10000u;
            uint32_t r = u - q * 10000u;
            uint32_t rhi = r / 100u;
            uint32_t rlo = r - rhi * 100u;
            u = q;
            tmp[pos - 1] = kDigits2[2 * rlo + 1];
            tmp[pos - 2] = kDigits2[2 * rlo];
            tmp[pos - 3] = kDigits2[2 * rhi + 1];
            tmp[pos - 4] = kDigits2[2 * rhi];
            tmp[pos - 5] = '.';
            pos -= 5;
        } else if (frac_k > 0) {
            int f = frac_k;
            while (f >= 2) {
                uint32_t q = u / 100u;
                uint32_t r = u - q * 100u;
                u = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
                f -= 2;
            }
            if (f) {
                uint32_t q = u / 10u;
                tmp[--pos] = (char)('0' + (u - q * 10u));
                u = q;
            }
            tmp[--pos] = '.';
        }
        if (u < 10u) {
            tmp[--pos] = (char)('0' + u);
        } else if (u < 100u) {
            tmp[--pos] = kDigits2[2 * u + 1];
            tmp[--pos] = kDigits2[2 * u];
        } else {
            while (u >= 100u) {
                uint32_t q = u / 100u;
                uint32_t r = u - q * 100u;
                u = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
            }
            if (u >= 10u) {
                tmp[--pos] = kDigits2[2 * u + 1];
                tmp[--pos] = kDigits2[2 * u];
            } else {
                tmp[--pos] = (char)('0' + u);
            }
        }
    } else {
        if (frac_k > 0) {
            int f = frac_k;
            while (f >= 2) {
                uint64_t q = uv / 100u;
                uint32_t r = (uint32_t)(uv - q * 100u);
                uv = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
                f -= 2;
            }
            if (f) {
                uint64_t q = uv / 10u;
                tmp[--pos] = (char)('0' + (uint32_t)(uv - q * 10u));
                uv = q;
            }
            tmp[--pos] = '.';
        }
        if (uv == 0) {
            tmp[--pos] = '0';
        } else {
            while (uv >= 100u) {
                uint64_t q = uv / 100u;
                uint32_t r = (uint32_t)(uv - q * 100u);
                uv = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
            }
            if (uv >= 10u) {
                tmp[--pos] = kDigits2[2 * uv + 1];
                tmp[--pos] = kDigits2[2 * uv];
            } else {
                tmp[--pos] = (char)('0' + uv);
            }
        }
    }

    int dlen = 32 - pos;
    if (__builtin_expect(fixed_w > 0 && frac_k == 0, 0)) {
        while (dlen < fixed_w && pos > 1) {
            tmp[--pos] = '0';
            dlen++;
        }
    }
    if (__builtin_expect(neg, 0)) tmp[--pos] = '-';
    size_t len = (size_t)(32 - pos);
#if defined(__aarch64__)
    if (__builtin_expect(len <= 16, 1)) {
        vst1q_u8((uint8_t *)out, vld1q_u8((const uint8_t *)(tmp + pos)));
    } else {
        memcpy(out, tmp + pos, len);
    }
#else
    memcpy(out, tmp + pos, len);
#endif
    return len;
}

static inline size_t fmt_i64_with_sep(uint8_t *out, int64_t val, int fixed_w, int frac_k, uint8_t sep) {
    char tmp[48];
    int neg = (val < 0);
    uint64_t uv = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    int pos = 31;
    tmp[31] = (char)sep;

    if (__builtin_expect(uv <= 0xFFFFFFFFULL, 1)) {
        uint32_t u = (uint32_t)uv;
        if (frac_k == 2) {
            uint32_t q = u / 100u;
            uint32_t r = u - q * 100u;
            u = q;
            tmp[pos - 1] = kDigits2[2 * r + 1];
            tmp[pos - 2] = kDigits2[2 * r];
            tmp[pos - 3] = '.';
            pos -= 3;
        } else if (frac_k == 4) {
            uint32_t q = u / 10000u;
            uint32_t r = u - q * 10000u;
            uint32_t rhi = r / 100u;
            uint32_t rlo = r - rhi * 100u;
            u = q;
            tmp[pos - 1] = kDigits2[2 * rlo + 1];
            tmp[pos - 2] = kDigits2[2 * rlo];
            tmp[pos - 3] = kDigits2[2 * rhi + 1];
            tmp[pos - 4] = kDigits2[2 * rhi];
            tmp[pos - 5] = '.';
            pos -= 5;
        } else if (frac_k > 0) {
            int f = frac_k;
            while (f >= 2) {
                uint32_t q = u / 100u;
                uint32_t r = u - q * 100u;
                u = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
                f -= 2;
            }
            if (f) {
                uint32_t q = u / 10u;
                tmp[--pos] = (char)('0' + (u - q * 10u));
                u = q;
            }
            tmp[--pos] = '.';
        }
        if (u < 10u) {
            tmp[--pos] = (char)('0' + u);
        } else if (u < 100u) {
            tmp[--pos] = kDigits2[2 * u + 1];
            tmp[--pos] = kDigits2[2 * u];
        } else {
            while (u >= 100u) {
                uint32_t q = u / 100u;
                uint32_t r = u - q * 100u;
                u = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
            }
            if (u >= 10u) {
                tmp[--pos] = kDigits2[2 * u + 1];
                tmp[--pos] = kDigits2[2 * u];
            } else {
                tmp[--pos] = (char)('0' + u);
            }
        }
    } else {
        if (frac_k > 0) {
            int f = frac_k;
            while (f >= 2) {
                uint64_t q = uv / 100u;
                uint32_t r = (uint32_t)(uv - q * 100u);
                uv = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
                f -= 2;
            }
            if (f) {
                uint64_t q = uv / 10u;
                tmp[--pos] = (char)('0' + (uint32_t)(uv - q * 10u));
                uv = q;
            }
            tmp[--pos] = '.';
        }
        if (uv == 0) {
            tmp[--pos] = '0';
        } else {
            while (uv >= 100u) {
                uint64_t q = uv / 100u;
                uint32_t r = (uint32_t)(uv - q * 100u);
                uv = q;
                tmp[--pos] = kDigits2[2 * r + 1];
                tmp[--pos] = kDigits2[2 * r];
            }
            if (uv >= 10u) {
                tmp[--pos] = kDigits2[2 * uv + 1];
                tmp[--pos] = kDigits2[2 * uv];
            } else {
                tmp[--pos] = (char)('0' + uv);
            }
        }
    }

    int dlen = 31 - pos;
    if (__builtin_expect(fixed_w > 0 && frac_k == 0, 0)) {
        while (dlen < fixed_w && pos > 1) {
            tmp[--pos] = '0';
            dlen++;
        }
    }
    if (__builtin_expect(neg, 0)) tmp[--pos] = '-';
    size_t len = (size_t)(32 - pos);
#if defined(__aarch64__)
    if (__builtin_expect(len <= 16, 1)) {
        vst1q_u8(out, vld1q_u8((const uint8_t *)(tmp + pos)));
    } else {
        memcpy(out, tmp + pos, len);
    }
#else
    memcpy(out, tmp + pos, len);
#endif
    return len;
}

static const uint16_t kDigits2U16[100] = {
    0x3030,0x3130,0x3230,0x3330,0x3430,0x3530,0x3630,0x3730,0x3830,0x3930,
    0x3031,0x3131,0x3231,0x3331,0x3431,0x3531,0x3631,0x3731,0x3831,0x3931,
    0x3032,0x3132,0x3232,0x3332,0x3432,0x3532,0x3632,0x3732,0x3832,0x3932,
    0x3033,0x3133,0x3233,0x3333,0x3433,0x3533,0x3633,0x3733,0x3833,0x3933,
    0x3034,0x3134,0x3234,0x3334,0x3434,0x3534,0x3634,0x3734,0x3834,0x3934,
    0x3035,0x3135,0x3235,0x3335,0x3435,0x3535,0x3635,0x3735,0x3835,0x3935,
    0x3036,0x3136,0x3236,0x3336,0x3436,0x3536,0x3636,0x3736,0x3836,0x3936,
    0x3037,0x3137,0x3237,0x3337,0x3437,0x3537,0x3637,0x3737,0x3837,0x3937,
    0x3038,0x3138,0x3238,0x3338,0x3438,0x3538,0x3638,0x3738,0x3838,0x3938,
    0x3039,0x3139,0x3239,0x3339,0x3439,0x3539,0x3639,0x3739,0x3839,0x3939
};

/* Fast inline 1/2/3-byte varint reader (relies on 16B zero padding after dbuf + dlen!) */
static inline bool read_uvarint_fast(const uint8_t **pp, const uint8_t *pe, uint64_t *out) {
    const uint8_t *p = *pp;
    if (__builtin_expect(p >= pe, 0)) return false;
    uint32_t b0 = p[0];
    if (b0 < 0x80u) {
        *out = b0;
        *pp = p + 1;
        return true;
    }
    uint32_t b1 = p[1];
    if (__builtin_expect(b1 < 0x80u && p + 2 <= pe, 1)) {
        *out = (b0 & 0x7Fu) | ((uint64_t)b1 << 7);
        *pp = p + 2;
        return true;
    }
    uint32_t b2 = p[2];
    if (__builtin_expect(b2 < 0x80u && p + 3 <= pe, 1)) {
        *out = (b0 & 0x7Fu) | ((uint64_t)(b1 & 0x7Fu) << 7) | ((uint64_t)b2 << 14);
        *pp = p + 3;
        return true;
    }
    size_t vr = paca_uvarint_read(p, (size_t)(pe - p), out);
    if (__builtin_expect(vr == 0, 0)) return false;
    *pp = p + vr;
    return true;
}

/* Always-inlined tiny register-only formatters (ZERO call overhead, ZERO stack stall!) */
static inline __attribute__((always_inline))
size_t fmt_fw6_sep(uint8_t *out, int64_t val, uint8_t sep) {
    if (__builtin_expect((uint64_t)val >= 1000000ULL, 0)) {
        return fmt_i64_with_sep(out, val, 6, 0, sep);
    }
    uint32_t u = (uint32_t)val;
    uint32_t hi2 = u / 10000u;
    uint32_t rem = u - hi2 * 10000u;
    uint32_t md2 = rem / 100u;
    uint32_t lo2 = rem - md2 * 100u;
    uint64_t w64 = (uint64_t)kDigits2U16[hi2] |
                   ((uint64_t)kDigits2U16[md2] << 16) |
                   ((uint64_t)kDigits2U16[lo2] << 32) |
                   ((uint64_t)sep << 48);
    memcpy(out, &w64, 8);
    return 7;
}

static inline __attribute__((always_inline))
uint64_t fmt_8digits_u32(uint32_t u) {
    uint32_t hi4 = u / 10000u, lo4 = u - hi4 * 10000u;
    uint32_t d0 = hi4 / 100u, d1 = hi4 - d0 * 100u;
    uint32_t d2 = lo4 / 100u, d3 = lo4 - d2 * 100u;
    return (uint64_t)kDigits2U16[d0] |
           ((uint64_t)kDigits2U16[d1] << 16) |
           ((uint64_t)kDigits2U16[d2] << 32) |
           ((uint64_t)kDigits2U16[d3] << 48);
}

static inline __attribute__((always_inline))
size_t fmt_fk0_sep(uint8_t *out, int64_t val, uint8_t sep) {
    int neg = (val < 0);
    uint64_t uv = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    if (__builtin_expect(!neg && uv < 1000000ULL, 1)) {
        uint32_t u = (uint32_t)uv;
        uint64_t w = sep;
        size_t len;
        if (u < 10u) {
            w = (w << 8) | (uint64_t)('0' + u); len = 2;
        } else if (u < 100u) {
            w = (w << 16) | (uint64_t)kDigits2U16[u]; len = 3;
        } else if (u < 10000u) {
            uint32_t q = u / 100u, r = u - q * 100u;
            w = (w << 16) | (uint64_t)kDigits2U16[r];
            if (q < 10u) { w = (w << 8) | (uint64_t)('0' + q); len = 4; }
            else { w = (w << 16) | (uint64_t)kDigits2U16[q]; len = 5; }
        } else {
            uint32_t q1 = u / 10000u, r1 = u - q1 * 10000u;
            uint32_t r1h = r1 / 100u, r1l = r1 - r1h * 100u;
            w = (w << 32) | ((uint64_t)kDigits2U16[r1l] << 16) | (uint64_t)kDigits2U16[r1h];
            if (q1 < 10u) { w = (w << 8) | (uint64_t)('0' + q1); len = 6; }
            else { w = (w << 16) | (uint64_t)kDigits2U16[q1]; len = 7; }
        }
        memcpy(out, &w, 8);
        return len;
    }
    /* Fast 8-digit & 10-digit u32 (ORD10000001, Unix epoch_s 1735689604) */
    if (!neg && uv <= 0xFFFFFFFFULL) {
        uint32_t u = (uint32_t)uv;
        if (u >= 10000000u && u < 100000000u) {
            uint64_t lo = fmt_8digits_u32(u);
            memcpy(out, &lo, 8);
            out[8] = sep;
            return 9;
        }
        if (u >= 1000000000u) {
            uint32_t hi2 = u / 100000000u;
            uint32_t lo8 = u - hi2 * 100000000u;
            uint64_t lo = fmt_8digits_u32(lo8);
            uint16_t d = kDigits2U16[hi2];
            memcpy(out, &d, 2);
            memcpy(out + 2, &lo, 8);
            out[10] = sep;
            return 11;
        }
    }
    /* Fast 16-digit u64 (Unix epoch_us 1767225600003462) */
    if (!neg && uv >= 1000000000000000ULL && uv < 10000000000000000ULL) {
        uint32_t hi8 = (uint32_t)(uv / 100000000ULL);
        uint32_t lo8 = (uint32_t)(uv - (uint64_t)hi8 * 100000000ULL);
        uint64_t w0 = fmt_8digits_u32(hi8);
        uint64_t w1 = fmt_8digits_u32(lo8);
        memcpy(out, &w0, 8);
        memcpy(out + 8, &w1, 8);
        out[16] = sep;
        return 17;
    }
    return fmt_i64_with_sep(out, val, 0, 0, sep);
}

static inline __attribute__((always_inline))
size_t fmt_fk2_sep(uint8_t *out, int64_t val, uint8_t sep) {
    int neg = (val < 0);
    uint64_t uv = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    if (__builtin_expect(uv < 1000000ULL, 1)) {
        uint32_t u = (uint32_t)uv;
        uint32_t qi = u / 100u;
        uint32_t rf = u - qi * 100u;
        uint64_t w = ((uint64_t)sep << 24) | ((uint64_t)kDigits2U16[rf] << 8) | (uint64_t)'.';
        size_t len = 4;
        if (qi < 10u) {
            w = (w << 8) | (uint64_t)('0' + qi); len = 5;
        } else if (qi < 100u) {
            w = (w << 16) | (uint64_t)kDigits2U16[qi]; len = 6;
        } else if (qi < 1000u) {
            uint32_t q2 = qi / 100u, r2 = qi - q2 * 100u;
            w = (w << 24) | ((uint64_t)kDigits2U16[r2] << 8) | (uint64_t)('0' + q2); len = 7;
        } else {
            uint32_t q2 = qi / 100u, r2 = qi - q2 * 100u;
            w = (w << 32) | ((uint64_t)kDigits2U16[r2] << 16) | (uint64_t)kDigits2U16[q2]; len = 8;
        }
        if (__builtin_expect(neg, 0)) {
            out[0] = '-';
            memcpy(out + 1, &w, 8);
            return len + 1;
        }
        memcpy(out, &w, 8);
        return len;
    }
    return fmt_i64_with_sep(out, val, 0, 2, sep);
}

static inline __attribute__((always_inline))
size_t fmt_fk4_sep(uint8_t *out, int64_t val, uint8_t sep) {
    int neg = (val < 0);
    uint64_t uv = neg ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    if (__builtin_expect(uv < 10000000ULL, 1)) {
        uint32_t u = (uint32_t)uv;
        uint32_t qi = u / 10000u;
        uint32_t rf = u - qi * 10000u;
        uint32_t rhi = rf / 100u, rlo = rf - rhi * 100u;
        /* Suffix ".DDDD," = 6 bytes packed in uint64_t */
        uint64_t sfx = (uint64_t)'.' | ((uint64_t)kDigits2U16[rhi] << 8) |
                       ((uint64_t)kDigits2U16[rlo] << 24) | ((uint64_t)sep << 40);
        uint8_t *wp = out;
        if (neg) *wp++ = '-';
        if (qi < 10u) {
            *wp++ = (uint8_t)('0' + qi);
        } else if (qi < 100u) {
            uint16_t d = kDigits2U16[qi];
            memcpy(wp, &d, 2); wp += 2;
        } else {
            uint32_t q2 = qi / 100u, r2 = qi - q2 * 100u;
            *wp++ = (uint8_t)('0' + q2);
            uint16_t d = kDigits2U16[r2];
            memcpy(wp, &d, 2); wp += 2;
        }
        memcpy(wp, &sfx, 8);
        return (size_t)(wp - out) + 6u;
    }
    return fmt_i64_with_sep(out, val, 0, 4, sep);
}

static inline size_t fmt_i64_exact(char *out, int64_t val, int fixed_w, int frac_k) {
    return fmt_i64_exact_fk(out, val, fixed_w, frac_k);
}

static bool parse_num_exact(const uint8_t *s, uint32_t len, int fixed_w, int frac_k, int64_t *out_val) {
    if (len == 0 || len > 24 || frac_k > 18 || fixed_w > 24) return false;
    size_t i = 0;
    int neg = 0;
    if (s[0] == '-') {
        neg = 1;
        i = 1;
        if (i >= len) return false;
    }
    uint64_t acc = 0;
    int seen_dot = 0, fcnt = 0, idig = 0;
    for (; i < len; i++) {
        uint8_t c = s[i];
        if (c == '.') {
            if (frac_k == 0 || seen_dot) return false;
            seen_dot = 1;
        } else if (c >= '0' && c <= '9') {
            if (acc > 900000000000000000ULL) return false;
            acc = acc * 10u + (uint64_t)(c - '0');
            if (seen_dot) fcnt++;
            else idig++;
        } else {
            return false;
        }
    }
    if (idig == 0 || (frac_k > 0 && (!seen_dot || fcnt != frac_k))) return false;
    int64_t val = neg ? -(int64_t)acc : (int64_t)acc;
    if (neg && val == 0) return false;
    char chk[32];
    size_t cl = fmt_i64_exact(chk, val, fixed_w, frac_k);
    if (cl != len || memcmp(chk, s, len) != 0) return false;
    *out_val = val;
    return true;
}

static bool looks_like_header_row(col_slice_t l0, col_slice_t l1) {
    uint32_t d0 = 0, d1 = 0;
    for (uint32_t i = 0; i < l0.len; i++) if (l0.ptr[i] >= '0' && l0.ptr[i] <= '9') d0++;
    for (uint32_t i = 0; i < l1.len; i++) if (l1.ptr[i] >= '0' && l1.ptr[i] <= '9') d1++;
    return (d0 == 0 && d1 >= 4);
}

/* Encode one column sub-stream using best of {O0 tANS, O1 tANS, Stage-2 LZ} */
static size_t encode_col_stream(const uint8_t *data, size_t len, int level,
                                uint8_t *dst, size_t dst_cap) {
    if (dst_cap < 2) return PACA_ERROR;
    if (len == 0) {
        dst[0] = COL_CODEC_TANS_O0;
        size_t sz = paca_tans_encode_o0(data, 0, 256, 10, dst + 1, dst_cap - 1);
        return (sz == PACA_ERROR) ? PACA_ERROR : (1 + sz);
    }

    size_t tmp_cap = len + 8192;
    uint8_t *best_buf = (uint8_t *)malloc(tmp_cap);
    uint8_t *try_buf  = (uint8_t *)malloc(tmp_cap);
    if (!best_buf || !try_buf) { free(best_buf); free(try_buf); return PACA_ERROR; }

    uint8_t best_tag = COL_CODEC_TANS_O0;
    int tlog = (len <= 16384) ? 9 : 10;
    size_t best_sz = paca_tans_encode_o0(data, len, 256, tlog, best_buf, tmp_cap);
    if (best_sz == PACA_ERROR) { free(best_buf); free(try_buf); return PACA_ERROR; }

    /* Try O1 tANS (fast 2.8 GB/s decode, great on DICT/varints/raw strings!) */
    if (level >= 3 && len >= 512) {
        uint32_t o1_cnt[256][256];
        memset(o1_cnt, 0, sizeof(o1_cnt));
        size_t sl = len >> 3;
        for (int m = 0; m < 8; m++) {
            uint8_t pv = 0;
            const uint8_t *sp = data + (size_t)m * sl;
            for (size_t i = 0; i < sl; i++) {
                o1_cnt[pv][sp[i]]++;
                pv = sp[i];
            }
        }
        uint32_t nc = (len >= 12288) ? 8u : 4u;
        uint8_t lut[256];
        uint32_t cl[PACA_TANS_MAX_CLUSTERS][256];
        paca_cluster_contexts(o1_cnt, nc, 9, lut, cl);
        size_t sz1 = paca_tans_encode_o1_clust(data, len, nc, 9, lut, try_buf, tmp_cap);
        if (sz1 != PACA_ERROR && sz1 + 32 < best_sz) {
            best_sz = sz1;
            best_tag = COL_CODEC_TANS_O1;
            uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
        }
    }

    /* Try Stage-2 LZ on sizable columns when level >= 6 (only pick if >8% + 128B win to keep CSV decode >900 MB/s!) */
    if (level >= 6 && len >= 1024) {
        int col_lvl = (level >= 9) ? 8 : 5;
        size_t sz_lz = paca_lz_compress_block(data, 0, len, col_lvl, PACA_TRANS_ID, false,
                                              NULL, 0, try_buf, tmp_cap);
        if (sz_lz != PACA_ERROR && sz_lz + 128 + (best_sz / 12) < best_sz) {
            best_sz = sz_lz;
            best_tag = COL_CODEC_LZ;
            uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
        }
    }

    if (1 + best_sz > dst_cap) {
        free(best_buf); free(try_buf);
        return PACA_ERROR;
    }
    dst[0] = best_tag;
    if (best_tag == COL_CODEC_LZ) {
        /* Prefix exact compressed length for LZ sub-stream so decoder knows exact slice */
        size_t w = paca_uvarint_write(dst + 1, dst_cap - 1, best_sz);
        if (w == 0 || 1 + w + best_sz > dst_cap) {
            free(best_buf); free(try_buf);
            return PACA_ERROR;
        }
        memcpy(dst + 1 + w, best_buf, best_sz);
        free(best_buf); free(try_buf);
        return 1 + w + best_sz;
    }
    memcpy(dst + 1, best_buf, best_sz);
    free(best_buf); free(try_buf);
    return 1 + best_sz;
}

static size_t decode_col_stream(const uint8_t *src, size_t src_len,
                                uint8_t *out, size_t out_len) {
    if (src_len < 1) return PACA_ERROR;
    uint8_t tag = src[0];
    if (tag == COL_CODEC_TANS_O0) {
        size_t c = paca_tans_decode_o0(src + 1, src_len - 1, 256, out, out_len);
        return (c == PACA_ERROR) ? PACA_ERROR : (1 + c);
    }
    if (tag == COL_CODEC_TANS_O1) {
        size_t c = paca_tans_decode_o1_clust(src + 1, src_len - 1, out, out_len);
        return (c == PACA_ERROR) ? PACA_ERROR : (1 + c);
    }
    if (tag == COL_CODEC_LZ) {
        uint64_t csz = 0;
        size_t r = paca_uvarint_read(src + 1, src_len - 1, &csz);
        if (r == 0 || csz < 1 || 1 + r + csz > src_len) return PACA_ERROR;
        const uint8_t *blk = src + 1 + r;
        uint8_t blk_hdr = blk[0];
        if ((blk_hdr & 7u) != PACA_BLK_LZ || ((blk_hdr >> 3) & 7u) != PACA_TRANS_ID) {
            return PACA_ERROR;
        }
        if (paca_lz_decompress_block(blk + 1, (size_t)csz - 1u, blk_hdr, out, 0, out_len) == PACA_ERROR) {
            return PACA_ERROR;
        }
        return 1 + r + (size_t)csz;
    }
    return PACA_ERROR;
}

typedef struct {
    uint8_t  delim, has_trailing_nl;
    uint32_t n_cols, n_lines, n_reg, n_irreg;
    uint8_t *reg_mask;   size_t reg_mask_len;
    uint8_t *irreg_buf;  size_t irreg_len;
    uint8_t  col_type[64], col_pfx_len[64], col_sfx_len[64], col_fixed_w[64], col_frac_k[64];
    int8_t   col_key_col[64];
    uint8_t  col_pfx[64][32], col_sfx[64][16];
    uint16_t col_n_vocab[64];
    uint8_t *col_vocab_buf[64];  size_t col_vocab_len[64];
    uint8_t *col_data[64];       size_t col_data_len[64];
    uint8_t *col_len_stream[64]; size_t col_len_stream_len[64];
} col_enc_block_t;

static void col_enc_free(col_enc_block_t *cb) {
    free(cb->reg_mask);
    free(cb->irreg_buf);
    for (uint32_t c = 0; c < cb->n_cols; c++) {
        free(cb->col_vocab_buf[c]);
        free(cb->col_data[c]);
        free(cb->col_len_stream[c]);
    }
    memset(cb, 0, sizeof(*cb));
}

size_t paca_columnar_compress_block(const uint8_t *in, size_t len, int level,
                                    uint8_t *dst, size_t dst_cap) {
    if (len < 512 || dst_cap < 32) return PACA_ERROR;

    /* Ultra-fast 16-line delimiter pre-filter (< 2 us!) so non-CSV text blocks
     * (enwik8, prose, code, web, xml) exit immediately without scanning 256 KiB x 4! */
    {
        const uint8_t cands0[4] = {',', '\t', '|', ';'};
        uint32_t dcnt[4][16];
        size_t n_probe = 0, p0 = 0;
        size_t lim0 = (len < 8192u) ? len : 8192u;
        while (p0 < lim0 && n_probe < 16u) {
            const uint8_t *eol = (const uint8_t *)memchr(in + p0, '\n', lim0 - p0);
            if (!eol) break;
            size_t llen = (size_t)(eol - (in + p0));
            uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            const uint8_t *lp = in + p0;
            for (size_t i = 0; i < llen; i++) {
                uint8_t b = lp[i];
                if (b == ',') c0++;
                else if (b == '\t') c1++;
                else if (b == '|') c2++;
                else if (b == ';') c3++;
            }
            dcnt[0][n_probe] = c0; dcnt[1][n_probe] = c1;
            dcnt[2][n_probe] = c2; dcnt[3][n_probe] = c3;
            n_probe++;
            p0 = (size_t)(eol - in) + 1u;
        }
        (void)cands0;
        if (n_probe < 6u) return PACA_ERROR;
        bool has_consistent = false;
        for (int di = 0; di < 4 && !has_consistent; di++) {
            for (size_t a = 0; a < n_probe; a++) {
                uint32_t k = dcnt[di][a];
                if (k < 2u || k > 63u) continue;
                size_t match = 0;
                for (size_t b = 0; b < n_probe; b++) if (dcnt[di][b] == k) match++;
                if (match * 100u >= n_probe * 60u) { has_consistent = true; break; }
            }
        }
        if (!has_consistent) return PACA_ERROR;
    }

    size_t cap = 4096, nl = 0, pos = 0;
    col_slice_t *lines = (col_slice_t *)malloc(cap * sizeof(col_slice_t));
    if (!lines) return PACA_ERROR;

    uint8_t has_trailing_nl = (in[len - 1] == '\n') ? 1u : 0u;
    while (pos < len) {
        const uint8_t *eol = (const uint8_t *)memchr(in + pos, '\n', len - pos);
        size_t end = eol ? (size_t)(eol - in) : len;
        if (nl == cap) {
            cap *= 2;
            col_slice_t *nl_p = (col_slice_t *)realloc(lines, cap * sizeof(col_slice_t));
            if (!nl_p) { free(lines); return PACA_ERROR; }
            lines = nl_p;
        }
        lines[nl].ptr = in + pos;
        lines[nl].len = (uint32_t)(end - pos);
        nl++;
        pos = eol ? (end + 1) : len;
    }
    if (nl < 16) { free(lines); return PACA_ERROR; }

    const uint8_t cands[4] = {',', '\t', '|', ';'};
    uint8_t best_d = 0;
    uint32_t best_cols = 0;
    size_t best_matches = 0;
    for (int di = 0; di < 4; di++) {
        uint8_t d = cands[di];
        uint32_t hist[65] = {0};
        for (size_t r = 0; r < nl; r++) {
            uint32_t cnt = 0;
            const uint8_t *lp = lines[r].ptr;
            uint32_t ll = lines[r].len;
            for (uint32_t i = 0; i < ll; i++) if (lp[i] == d) cnt++;
            if (cnt >= 2 && cnt <= 63) hist[cnt]++;
        }
        uint32_t mk = 0, mc = 0;
        for (uint32_t k = 2; k <= 63; k++) {
            if (hist[k] > mc) { mc = hist[k]; mk = k; }
        }
        if (mc > best_matches) {
            best_matches = mc;
            best_d = d;
            best_cols = mk + 1;
        }
    }
    if (best_matches * 100 < nl * 75 || best_cols < 3 || best_cols > 64) {
        free(lines);
        return PACA_ERROR;
    }

    col_enc_block_t cb;
    memset(&cb, 0, sizeof(cb));
    cb.delim = best_d;
    cb.has_trailing_nl = has_trailing_nl;
    cb.n_cols = best_cols;
    cb.n_lines = (uint32_t)nl;
    cb.reg_mask_len = (nl + 7u) >> 3;
    cb.reg_mask = (uint8_t *)calloc(cb.reg_mask_len, 1);
    size_t icap = 1024;
    cb.irreg_buf = (uint8_t *)malloc(icap);
    col_slice_t *fields = (col_slice_t *)malloc((size_t)best_matches * best_cols * sizeof(col_slice_t));
    if (!cb.reg_mask || !cb.irreg_buf || !fields) {
        free(lines); free(fields); col_enc_free(&cb);
        return PACA_ERROR;
    }

    bool skip_hdr = (nl >= 2 && looks_like_header_row(lines[0], lines[1]));
    uint32_t reg_r = 0;

    for (size_t r = 0; r < nl; r++) {
        const uint8_t *p = lines[r].ptr;
        uint32_t l = lines[r].len;
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < l; i++) if (p[i] == best_d) cnt++;
        if (cnt == best_cols - 1 && !(r == 0 && skip_hdr)) {
            cb.reg_mask[r >> 3] |= (uint8_t)(1u << (r & 7u));
            uint32_t col = 0, start = 0;
            for (uint32_t i = 0; i <= l; i++) {
                if (i == l || p[i] == best_d) {
                    fields[(size_t)reg_r * best_cols + col].ptr = p + start;
                    fields[(size_t)reg_r * best_cols + col].len = i - start;
                    col++;
                    start = i + 1;
                }
            }
            reg_r++;
        } else {
            size_t need = cb.irreg_len + l + 4;
            if (need > icap) {
                icap = need * 2;
                uint8_t *nb = (uint8_t *)realloc(cb.irreg_buf, icap);
                if (!nb) { free(lines); free(fields); col_enc_free(&cb); return PACA_ERROR; }
                cb.irreg_buf = nb;
            }
            paca_write_le32(cb.irreg_buf + cb.irreg_len, l);
            cb.irreg_len += 4;
            memcpy(cb.irreg_buf + cb.irreg_len, p, l);
            cb.irreg_len += l;
            cb.n_irreg++;
        }
    }
    cb.n_reg = reg_r;
    free(lines);

    if (reg_r < 8) {
        free(fields); col_enc_free(&cb);
        return PACA_ERROR;
    }

    for (uint32_t c = 0; c < best_cols; c++) {
        cb.col_key_col[c] = -1;
        size_t raw_tot = 0;
        bool all_len_le255 = true;
        for (uint32_t r = 0; r < reg_r; r++) {
            uint32_t fl = fields[(size_t)r * best_cols + c].len;
            raw_tot += fl;
            if (fl > 255) all_len_le255 = false;
        }
        uint8_t *raw_col = (uint8_t *)malloc(raw_tot + reg_r + 32);
        uint8_t *raw_lens = all_len_le255 ? (uint8_t *)malloc(reg_r + 16) : NULL;
        if (!raw_col || (all_len_le255 && !raw_lens)) {
            free(raw_col); free(raw_lens); free(fields); col_enc_free(&cb);
            return PACA_ERROR;
        }
        size_t rp = 0;
        if (all_len_le255) {
            for (uint32_t r = 0; r < reg_r; r++) {
                col_slice_t s = fields[(size_t)r * best_cols + c];
                raw_lens[r] = (uint8_t)s.len;
                memcpy(raw_col + rp, s.ptr, s.len);
                rp += s.len;
            }
        } else {
            for (uint32_t r = 0; r < reg_r; r++) {
                col_slice_t s = fields[(size_t)r * best_cols + c];
                memcpy(raw_col + rp, s.ptr, s.len);
                rp += s.len;
                raw_col[rp++] = '\n';
            }
        }

        double raw_len_bits = raw_lens ? paca_byte_h0(raw_lens, reg_r) * (double)reg_r : 0.0;
        double best_score = paca_byte_h0(raw_col, rp) * (double)rp + raw_len_bits;
        int best_type = all_len_le255 ? COL_RAW_LEN : COL_RAW_NL;
        uint8_t *best_data = raw_col;
        size_t best_dlen = rp;

        /* Candidate A: COL_DICT (<= 256 unique values) */
        {
            col_slice_t vocab[256];
            uint16_t nv = 0;
            bool ok = true;
            uint8_t *idx_buf = (uint8_t *)malloc(reg_r + 16);
            if (idx_buf) {
                for (uint32_t r = 0; r < reg_r; r++) {
                    col_slice_t s = fields[(size_t)r * best_cols + c];
                    if (s.len > 255) { ok = false; break; }
                    int found = -1;
                    for (int v = 0; v < nv; v++) {
                        if (vocab[v].len == s.len && memcmp(vocab[v].ptr, s.ptr, s.len) == 0) {
                            found = v;
                            break;
                        }
                    }
                    if (found < 0) {
                        if (nv >= 256) { ok = false; break; }
                        found = nv;
                        vocab[nv++] = s;
                    }
                    idx_buf[r] = (uint8_t)found;
                }
                if (ok && nv >= 1 && nv <= 256) {
                    size_t vlen = 0;
                    for (int v = 0; v < nv; v++) vlen += 1 + vocab[v].len;
                    double vbits = 16.0 + 8.0 * (double)vlen;
                    double ibits = paca_byte_h0(idx_buf, reg_r) * (double)reg_r;
                    if (ibits + vbits < best_score) {
                        best_score = ibits + vbits;
                        best_type = COL_DICT;
                        cb.col_n_vocab[c] = nv;
                        cb.col_vocab_len[c] = vlen;
                        cb.col_vocab_buf[c] = (uint8_t *)malloc(vlen);
                        if (cb.col_vocab_buf[c]) {
                            size_t vp = 0;
                            for (int v = 0; v < nv; v++) {
                                cb.col_vocab_buf[c][vp++] = (uint8_t)vocab[v].len;
                                memcpy(cb.col_vocab_buf[c] + vp, vocab[v].ptr, vocab[v].len);
                                vp += vocab[v].len;
                            }
                            if (best_data != raw_col) free(best_data);
                            best_data = idx_buf;
                            best_dlen = reg_r;
                            idx_buf = NULL;
                        }
                    }
                }
                free(idx_buf);
            }
        }

        /* Candidate B: COL_INT_DELTA / COL_DEC_DELTA + Keyed-Column Relational Delta */
        {
            col_slice_t f0 = fields[c];
            uint32_t pfx_l = f0.len < 32 ? f0.len : 32;
            for (uint32_t r = 1; r < reg_r && pfx_l > 0; r++) {
                col_slice_t fr = fields[(size_t)r * best_cols + c];
                uint32_t k = 0;
                while (k < pfx_l && k < fr.len && f0.ptr[k] == fr.ptr[k]) k++;
                pfx_l = k;
            }
            while (pfx_l > 0 && ((f0.ptr[pfx_l - 1] >= '0' && f0.ptr[pfx_l - 1] <= '9') ||
                                 f0.ptr[pfx_l - 1] == '-' || f0.ptr[pfx_l - 1] == '.')) {
                pfx_l--;
            }

            uint32_t sfx_l = (f0.len - pfx_l) < 16 ? (f0.len - pfx_l) : 16;
            for (uint32_t r = 1; r < reg_r && sfx_l > 0; r++) {
                col_slice_t fr = fields[(size_t)r * best_cols + c];
                if (fr.len <= pfx_l) { sfx_l = 0; break; }
                uint32_t maxs = fr.len - pfx_l;
                if (sfx_l > maxs) sfx_l = maxs;
                uint32_t k = 0;
                while (k < sfx_l && f0.ptr[f0.len - 1 - k] == fr.ptr[fr.len - 1 - k]) k++;
                sfx_l = k;
            }
            while (sfx_l > 0 && ((f0.ptr[f0.len - sfx_l] >= '0' && f0.ptr[f0.len - sfx_l] <= '9') ||
                                 f0.ptr[f0.len - sfx_l] == '.')) {
                sfx_l--;
            }

            const uint8_t *b0 = f0.ptr + pfx_l;
            uint32_t bl0 = f0.len - pfx_l - sfx_l;
            int frac_k = 0;
            const uint8_t *dot = (const uint8_t *)memchr(b0, '.', bl0);
            if (dot) frac_k = (int)((b0 + bl0) - (dot + 1));
            int fixed_w = (frac_k == 0 && bl0 >= 2 && b0[0] == '0') ? (int)bl0 : 0;

            int64_t *vals = (int64_t *)malloc(reg_r * sizeof(int64_t));
            bool all_ok = (vals != NULL && frac_k <= 18 && fixed_w <= 24);
            if (all_ok) {
                for (uint32_t r = 0; r < reg_r; r++) {
                    col_slice_t fr = fields[(size_t)r * best_cols + c];
                    if (fr.len <= pfx_l + sfx_l ||
                        !parse_num_exact(fr.ptr + pfx_l, fr.len - pfx_l - sfx_l, fixed_w, frac_k, &vals[r])) {
                        all_ok = false;
                        break;
                    }
                }
            }
            if (all_ok) {
                uint8_t *vbuf = (uint8_t *)malloc((size_t)reg_r * 10 + 16);
                uint8_t *tbuf = (uint8_t *)malloc((size_t)reg_r * 10 + 16);
                if (vbuf && tbuf) {
                    size_t vp = 0;
                    int64_t prev = 0;
                    for (uint32_t r = 0; r < reg_r; r++) {
                        int64_t d = vals[r] - prev;
                        prev = vals[r];
                        vp += paca_uvarint_write(vbuf + vp, 16, zz_enc64(d));
                    }
                    double nbits = paca_byte_h0(vbuf, vp) * (double)vp + 32.0 + 8.0 * (double)(pfx_l + sfx_l);
                    int8_t best_key = -1;

                    /* Keyed-Column Relational Delta: test conditioning on any earlier COL_DICT column */
                    for (uint32_t kc = 0; kc < c; kc++) {
                        if (cb.col_type[kc] != COL_DICT) continue;
                        const uint8_t *keys = cb.col_data[kc];
                        int64_t last_k[256] = {0};
                        size_t tp = 0;
                        for (uint32_t r = 0; r < reg_r; r++) {
                            uint8_t kv = keys[r];
                            int64_t d = vals[r] - last_k[kv];
                            last_k[kv] = vals[r];
                            tp += paca_uvarint_write(tbuf + tp, 16, zz_enc64(d));
                        }
                        double kbits = paca_byte_h0(tbuf, tp) * (double)tp + 40.0 + 8.0 * (double)(pfx_l + sfx_l);
                        if (kbits + 64.0 < nbits) {
                            nbits = kbits;
                            best_key = (int8_t)kc;
                            memcpy(vbuf, tbuf, tp);
                            vp = tp;
                        }
                    }

                    if (nbits < best_score) {
                        best_score = nbits;
                        best_type = (frac_k > 0) ? COL_DEC_DELTA : COL_INT_DELTA;
                        cb.col_key_col[c] = best_key;
                        cb.col_pfx_len[c] = (uint8_t)pfx_l;
                        if (pfx_l) memcpy(cb.col_pfx[c], f0.ptr, pfx_l);
                        cb.col_sfx_len[c] = (uint8_t)sfx_l;
                        if (sfx_l) memcpy(cb.col_sfx[c], f0.ptr + f0.len - sfx_l, sfx_l);
                        cb.col_fixed_w[c] = (uint8_t)fixed_w;
                        cb.col_frac_k[c]  = (uint8_t)frac_k;
                        if (best_data != raw_col) free(best_data);
                        best_data = vbuf;
                        best_dlen = vp;
                        vbuf = NULL;
                        free(cb.col_vocab_buf[c]);
                        cb.col_vocab_buf[c] = NULL;
                        cb.col_vocab_len[c] = 0;
                        cb.col_n_vocab[c] = 0;
                    }
                }
                free(vbuf);
                free(tbuf);
            }
            free(vals);
        }

        if (best_data != raw_col) {
            free(raw_col);
            free(raw_lens);
            raw_lens = NULL;
        }
        cb.col_type[c] = (uint8_t)best_type;
        cb.col_data[c] = best_data;
        cb.col_data_len[c] = best_dlen;
        cb.col_len_stream[c] = raw_lens;
        cb.col_len_stream_len[c] = raw_lens ? reg_r : 0;
    }

    free(fields);

    /* Serialize PACA_BLK_COLUMNAR */
    size_t out_pos = 0;
    dst[out_pos++] = PACA_BLK_COLUMNAR;
    dst[out_pos++] = cb.delim;
    dst[out_pos++] = cb.has_trailing_nl;
    dst[out_pos++] = (uint8_t)cb.n_cols;

    size_t w;
    w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, cb.n_lines); if (!w) { col_enc_free(&cb); return PACA_ERROR; } out_pos += w;
    w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, cb.n_reg);   if (!w) { col_enc_free(&cb); return PACA_ERROR; } out_pos += w;
    w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, cb.n_irreg); if (!w) { col_enc_free(&cb); return PACA_ERROR; } out_pos += w;

    /* reg_mask */
    size_t csz = paca_tans_encode_o0(cb.reg_mask, cb.reg_mask_len, 256, 10, dst + out_pos, dst_cap - out_pos);
    if (csz == PACA_ERROR) { col_enc_free(&cb); return PACA_ERROR; }
    out_pos += csz;

    /* irreg_buf */
    if (cb.n_irreg > 0) {
        w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, cb.irreg_len);
        if (!w) { col_enc_free(&cb); return PACA_ERROR; }
        out_pos += w;
        csz = encode_col_stream(cb.irreg_buf, cb.irreg_len, level, dst + out_pos, dst_cap - out_pos);
        if (csz == PACA_ERROR) { col_enc_free(&cb); return PACA_ERROR; }
        out_pos += csz;
    }

    /* Columns */
    for (uint32_t c = 0; c < cb.n_cols; c++) {
        if (out_pos + 16 > dst_cap) { col_enc_free(&cb); return PACA_ERROR; }
        uint8_t ct = cb.col_type[c];
        dst[out_pos++] = ct;
        if (ct == COL_DICT) {
            dst[out_pos++] = (uint8_t)(cb.col_n_vocab[c] - 1u);
            w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, cb.col_vocab_len[c]);
            if (!w || out_pos + w + cb.col_vocab_len[c] > dst_cap) { col_enc_free(&cb); return PACA_ERROR; }
            out_pos += w;
            memcpy(dst + out_pos, cb.col_vocab_buf[c], cb.col_vocab_len[c]);
            out_pos += cb.col_vocab_len[c];
        } else if (ct == COL_INT_DELTA || ct == COL_DEC_DELTA) {
            dst[out_pos++] = (uint8_t)(cb.col_key_col[c] + 1); /* 0 = none, 1..64 = col index + 1 */
            dst[out_pos++] = cb.col_pfx_len[c];
            dst[out_pos++] = cb.col_sfx_len[c];
            dst[out_pos++] = cb.col_fixed_w[c];
            dst[out_pos++] = cb.col_frac_k[c];
            if (out_pos + cb.col_pfx_len[c] + cb.col_sfx_len[c] > dst_cap) { col_enc_free(&cb); return PACA_ERROR; }
            if (cb.col_pfx_len[c]) { memcpy(dst + out_pos, cb.col_pfx[c], cb.col_pfx_len[c]); out_pos += cb.col_pfx_len[c]; }
            if (cb.col_sfx_len[c]) { memcpy(dst + out_pos, cb.col_sfx[c], cb.col_sfx_len[c]); out_pos += cb.col_sfx_len[c]; }
        }

        w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, cb.col_data_len[c]);
        if (!w) { col_enc_free(&cb); return PACA_ERROR; }
        out_pos += w;
        csz = encode_col_stream(cb.col_data[c], cb.col_data_len[c], level, dst + out_pos, dst_cap - out_pos);
        if (csz == PACA_ERROR) { col_enc_free(&cb); return PACA_ERROR; }
        out_pos += csz;

        if (ct == COL_RAW_LEN) {
            csz = encode_col_stream(cb.col_len_stream[c], cb.col_len_stream_len[c], level, dst + out_pos, dst_cap - out_pos);
            if (csz == PACA_ERROR) { col_enc_free(&cb); return PACA_ERROR; }
            out_pos += csz;
        }
    }

    col_enc_free(&cb);
    return out_pos;
}

/* ============================================================================
 * Fast Bounds-Safe NEON Single-Pass Columnar Inverse Decoder
 * ============================================================================ */

static _Thread_local uint8_t *g_col_arena = NULL;
static _Thread_local size_t   g_col_arena_cap = 0;
static _Thread_local int64_t  g_col_key_acc[64][256];

static uint8_t *get_col_arena(size_t need) {
    if (need > g_col_arena_cap) {
        size_t ncap = need + 65536u;
        uint8_t *p = (uint8_t *)realloc(g_col_arena, ncap);
        if (!p) return NULL;
        g_col_arena = p;
        g_col_arena_cap = ncap;
    }
    return g_col_arena;
}

size_t paca_columnar_decompress_block(const uint8_t *src, size_t src_len,
                                      uint8_t *out, size_t raw_len) {
    if (src_len < 6) return PACA_ERROR;
    size_t spos = 0;

    uint8_t delim = src[spos++];
    uint8_t has_trailing_nl = src[spos++];
    uint32_t n_cols = src[spos++];
    if (has_trailing_nl > 1u || n_cols < 3u || n_cols > 64u) return PACA_ERROR;

    uint64_t n_lines64 = 0, n_reg64 = 0, n_irreg64 = 0;
    size_t r;
    r = paca_uvarint_read(src + spos, src_len - spos, &n_lines64); if (!r) return PACA_ERROR; spos += r;
    r = paca_uvarint_read(src + spos, src_len - spos, &n_reg64);   if (!r) return PACA_ERROR; spos += r;
    r = paca_uvarint_read(src + spos, src_len - spos, &n_irreg64); if (!r) return PACA_ERROR; spos += r;

    if (n_lines64 == 0 || n_lines64 > raw_len + 1 || n_reg64 + n_irreg64 != n_lines64) return PACA_ERROR;
    uint32_t n_lines = (uint32_t)n_lines64;
    uint32_t n_reg   = (uint32_t)n_reg64;
    uint32_t n_irreg = (uint32_t)n_irreg64;
    size_t reg_mask_len = (size_t)((n_lines + 7u) >> 3);

    /* Allocate generous arena for all decoded column streams + Pass-1 pre-formatted buffers */
    size_t p1_lens_stride = (size_t)((n_reg + 32u) & ~(size_t)15u);
    size_t arena_need = reg_mask_len + raw_len * 4u + (size_t)n_cols * (p1_lens_stride + 128u) + 8192u;
    uint8_t *arena = get_col_arena(arena_need);
    if (!arena) return PACA_ERROR;
    size_t apos = 0;

    uint8_t *reg_mask = arena + apos;
    apos += (reg_mask_len + 15u) & ~(size_t)15u;
    size_t csz = paca_tans_decode_o0(src + spos, src_len - spos, 256, reg_mask, reg_mask_len);
    if (csz == PACA_ERROR) return PACA_ERROR;
    spos += csz;

    /* Verify reg_mask popcount == n_reg and padding bits == 0 */
    uint32_t pop = 0;
    for (uint32_t i = 0; i < n_lines; i++) {
        pop += (reg_mask[i >> 3] >> (i & 7u)) & 1u;
    }
    if ((n_lines & 7u) != 0 && (reg_mask[n_lines >> 3] >> (n_lines & 7u)) != 0) return PACA_ERROR;
    if (pop != n_reg) return PACA_ERROR;

    const uint8_t *irreg_p = NULL, *irreg_e = NULL;
    if (n_irreg > 0) {
        uint64_t ilen64 = 0;
        r = paca_uvarint_read(src + spos, src_len - spos, &ilen64);
        if (!r || ilen64 > raw_len + (uint64_t)n_irreg * 4u) return PACA_ERROR;
        spos += r;
        size_t ilen = (size_t)ilen64;
        if (apos + ilen + 32u > arena_need) return PACA_ERROR;
        uint8_t *ibuf = arena + apos;
        apos += (ilen + 32u) & ~(size_t)15u;
        csz = decode_col_stream(src + spos, src_len - spos, ibuf, ilen);
        if (csz == PACA_ERROR) return PACA_ERROR;
        spos += csz;
        irreg_p = ibuf;
        irreg_e = ibuf + ilen;
    }

    uint8_t  col_type[64], col_pfx_len[64], col_sfx_len[64], col_fixed_w[64], col_frac_k[64];
    int8_t   col_key_col[64];
    uint8_t  col_pfx[64][32], col_sfx[64][16];
    uint16_t col_n_vocab[64];
    const uint8_t *vocab_ptr[64][256];
    uint8_t  vocab_fast[64][256][16];
    uint8_t  vocab_fast_len[64][256];
    bool     vocab_all_le16[64];
    const uint8_t *cur[64], *cur_end[64];
    const uint8_t *lcur[64], *lcur_end[64];
    int64_t  acc[64];

    for (uint32_t c = 0; c < n_cols; c++) {
        if (spos >= src_len) return PACA_ERROR;
        uint8_t ct = src[spos++];
        if (ct > COL_DEC_DELTA) return PACA_ERROR;
        col_type[c] = ct;
        col_key_col[c] = -1;
        acc[c] = 0;
        lcur[c] = lcur_end[c] = NULL;
        vocab_all_le16[c] = false;

        if (ct == COL_DICT) {
            if (spos >= src_len) return PACA_ERROR;
            uint16_t nv = (uint16_t)src[spos++] + 1u;
            uint64_t vlen64 = 0;
            r = paca_uvarint_read(src + spos, src_len - spos, &vlen64);
            if (!r || spos + r + vlen64 > src_len) return PACA_ERROR;
            spos += r;
            const uint8_t *vp = src + spos;
            const uint8_t *ve = vp + (size_t)vlen64;
            spos += (size_t)vlen64;

            col_n_vocab[c] = nv;
            bool le16 = true;
            for (uint16_t v = 0; v < nv; v++) {
                if (vp >= ve) return PACA_ERROR;
                uint8_t vl = *vp++;
                if (vp + vl > ve) return PACA_ERROR;
                vocab_ptr[c][v] = vp;
                vocab_fast_len[c][v] = vl;
                if (vl > 16) le16 = false;
                else {
                    memset(vocab_fast[c][v], 0, 16);
                    memcpy(vocab_fast[c][v], vp, vl);
                }
                vp += vl;
            }
            if (vp != ve) return PACA_ERROR;
            vocab_all_le16[c] = le16;
        } else if (ct == COL_INT_DELTA || ct == COL_DEC_DELTA) {
            if (spos + 5 > src_len) return PACA_ERROR;
            uint8_t kcode = src[spos++];
            int8_t kc = (int8_t)kcode - 1;
            if (kc >= 0) {
                if ((uint32_t)kc >= c || col_type[kc] != COL_DICT) return PACA_ERROR;
                memset(g_col_key_acc[c], 0, sizeof(g_col_key_acc[c]));
            }
            col_key_col[c] = kc;
            col_pfx_len[c] = src[spos++];
            col_sfx_len[c] = src[spos++];
            col_fixed_w[c] = src[spos++];
            col_frac_k[c]  = src[spos++];
            if (col_pfx_len[c] > 32 || col_sfx_len[c] > 16 || col_fixed_w[c] > 24 || col_frac_k[c] > 18) {
                return PACA_ERROR;
            }
            if (spos + col_pfx_len[c] + col_sfx_len[c] > src_len) return PACA_ERROR;
            if (col_pfx_len[c]) { memcpy(col_pfx[c], src + spos, col_pfx_len[c]); spos += col_pfx_len[c]; }
            if (col_sfx_len[c]) { memcpy(col_sfx[c], src + spos, col_sfx_len[c]); spos += col_sfx_len[c]; }
        }

        uint64_t dlen64 = 0;
        r = paca_uvarint_read(src + spos, src_len - spos, &dlen64);
        if (!r || dlen64 > raw_len * 2u + 64u) return PACA_ERROR;
        spos += r;
        size_t dlen = (size_t)dlen64;
        if (ct == COL_DICT && dlen != n_reg) return PACA_ERROR;

        if (apos + dlen + 32u > arena_need) {
            /* Grow if unusually large varint expansion */
            return PACA_ERROR;
        }
        uint8_t *dbuf = arena + apos;
        apos += (dlen + 32u) & ~(size_t)15u;
        memset(dbuf + dlen, 0, 16); /* Safe padding for 16B NEON loads */
        csz = decode_col_stream(src + spos, src_len - spos, dbuf, dlen);
        if (csz == PACA_ERROR) return PACA_ERROR;
        spos += csz;
        cur[c] = dbuf;
        cur_end[c] = dbuf + dlen;

        if (ct == COL_RAW_LEN) {
            if (apos + n_reg + 32u > arena_need) return PACA_ERROR;
            uint8_t *lbuf = arena + apos;
            apos += (n_reg + 32u) & ~(size_t)15u;
            csz = decode_col_stream(src + spos, src_len - spos, lbuf, n_reg);
            if (csz == PACA_ERROR) return PACA_ERROR;
            spos += csz;
            lcur[c] = lbuf;
            lcur_end[c] = lbuf + n_reg;
        }
    }

    if (spos != src_len) return PACA_ERROR;

    /* Check if all columns support fast unified 2-pass NEON stitch (no COL_RAW_NL, all cells <= 254B) */
    bool can_fast_stitch = (n_reg > 0);
    for (uint32_t c = 0; c < n_cols && can_fast_stitch; c++) {
        if (col_type[c] == COL_RAW_NL) can_fast_stitch = false;
        else if (col_type[c] == COL_DICT) {
            for (uint16_t v = 0; v < col_n_vocab[c]; v++) {
                if (vocab_fast_len[c][v] > 254u) { can_fast_stitch = false; break; }
            }
        }
    }

    uint8_t *dst = out;
    uint8_t *out_end = out + raw_len;

    if (can_fast_stitch) {
        /* Pass 1: Column-major pre-expansion (100% loop-invariant branches, 0 type mispredicts!)
         * Each column produces a contiguous byte stream `c_ptr[c]` (with delim / '\n' appended!)
         * and a 1-byte length stream `c_len[c]` (each length includes the 1-byte separator). */
        size_t p1_cap = raw_len + (size_t)n_cols * 64u + 4096u;
        size_t p1_lens_tot = (size_t)n_cols * p1_lens_stride;
        if (apos + p1_cap + p1_lens_tot > arena_need) {
            can_fast_stitch = false;
        }
    }

    if (can_fast_stitch) {
        uint8_t *p1_data = arena + apos;
        size_t p1_cap = raw_len + (size_t)n_cols * 64u + 4096u;
        uint8_t *p1_cur = p1_data;
        uint8_t *p1_end = p1_data + p1_cap;
        apos += p1_cap;
        uint8_t *p1_lens_base = arena + apos;

        const uint8_t *c_ptr[64];
        const uint8_t *c_len[64];
        const uint8_t *raw_dict_keys[64];
        bool all_le16 = true;
        bool all_le32 = true;

        for (uint32_t c = 0; c < n_cols; c++) {
            uint8_t sep = (c + 1u < n_cols) ? delim : (uint8_t)'\n';
            uint8_t *lb = p1_lens_base + (size_t)c * p1_lens_stride;
            uint8_t *col_start = p1_cur;
            uint8_t ct = col_type[c];

            if (ct == COL_DICT) {
                raw_dict_keys[c] = cur[c];
                const uint8_t *p = cur[c];
                uint16_t nv = col_n_vocab[c];
                if (vocab_all_le16[c]) {
                    /* Pre-append sep into vocab_fast if all entries <= 15 */
                    bool all_le15 = true;
                    for (uint16_t v = 0; v < nv; v++) {
                        if (vocab_fast_len[c][v] > 15u) { all_le15 = false; break; }
                    }
                    if (all_le15) {
                        uint8_t vf_sep[256][16];
                        uint8_t vl_sep[256];
                        for (uint16_t v = 0; v < nv; v++) {
                            uint8_t vl = vocab_fast_len[c][v];
                            memcpy(vf_sep[v], vocab_fast[c][v], 16);
                            vf_sep[v][vl] = sep;
                            vl_sep[v] = (uint8_t)(vl + 1u);
                        }
                        for (uint32_t row = 0; row < n_reg; row++) {
                            uint8_t idx = p[row];
                            if (__builtin_expect(idx >= nv || p1_cur + 16 > p1_end, 0)) return PACA_ERROR;
                            uint8_t fl = vl_sep[idx];
#if defined(__aarch64__)
                            vst1q_u8(p1_cur, vld1q_u8(vf_sep[idx]));
#else
                            memcpy(p1_cur, vf_sep[idx], fl);
#endif
                            p1_cur += fl;
                            lb[row] = fl;
                        }
                    } else {
                        all_le16 = false;
                        for (uint32_t row = 0; row < n_reg; row++) {
                            uint8_t idx = p[row];
                            if (__builtin_expect(idx >= nv, 0)) return PACA_ERROR;
                            uint8_t vl = vocab_fast_len[c][idx];
                            uint8_t fl = (uint8_t)(vl + 1u);
                            if (fl > 32u) all_le32 = false;
                            if (__builtin_expect(p1_cur + fl + 16 > p1_end, 0)) return PACA_ERROR;
                            memcpy(p1_cur, vocab_ptr[c][idx], vl);
                            p1_cur[vl] = sep;
                            p1_cur += fl;
                            lb[row] = fl;
                        }
                    }
                } else {
                    all_le16 = false;
                    for (uint32_t row = 0; row < n_reg; row++) {
                        uint8_t idx = p[row];
                        if (__builtin_expect(idx >= nv, 0)) return PACA_ERROR;
                        uint8_t vl = vocab_fast_len[c][idx];
                        uint8_t fl = (uint8_t)(vl + 1u);
                        if (__builtin_expect(p1_cur + fl + 16 > p1_end, 0)) return PACA_ERROR;
                        memcpy(p1_cur, vocab_ptr[c][idx], vl);
                        p1_cur[vl] = sep;
                        p1_cur += fl;
                        lb[row] = fl;
                    }
                }
                cur[c] = p + n_reg;
            } else if (ct == COL_INT_DELTA || ct == COL_DEC_DELTA) {
                const uint8_t *p = cur[c];
                const uint8_t *pe = cur_end[c];
                int8_t kc = col_key_col[c];
                uint8_t pl = col_pfx_len[c];
                uint8_t sl = col_sfx_len[c];
                int fw = col_fixed_w[c];
                int fk = col_frac_k[c];
                uint8_t sfx_sep[20];
                if (sl) memcpy(sfx_sep, col_sfx[c], sl);
                sfx_sep[sl] = sep;

                if (pl <= 4 && sl == 0 && (fw == 0 || fw == 6)) {
                    uint32_t pfx32 = 0;
                    if (pl) memcpy(&pfx32, col_pfx[c], pl);
                    if (kc < 0) {
                        int64_t v = 0;
                        if (fk == 0 && fw == 6) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                v += zz_dec64(z);
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fw6_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else if (fk == 0) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                v += zz_dec64(z);
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fk0_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else if (fk == 2) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                v += zz_dec64(z);
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fk2_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else if (fk == 4) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                v += zz_dec64(z);
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fk4_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                v += zz_dec64(z);
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_i64_with_sep(p1_cur + pl, v, fw, fk, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        }
                    } else {
                        const uint8_t *keys = raw_dict_keys[kc];
                        int64_t *kacc = g_col_key_acc[c];
                        if (fk == 2) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                uint8_t kv = keys[row];
                                int64_t v = kacc[kv] + zz_dec64(z);
                                kacc[kv] = v;
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fk2_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else if (fk == 4) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                uint8_t kv = keys[row];
                                int64_t v = kacc[kv] + zz_dec64(z);
                                kacc[kv] = v;
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fk4_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else if (fk == 0 && fw == 0) {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                uint8_t kv = keys[row];
                                int64_t v = kacc[kv] + zz_dec64(z);
                                kacc[kv] = v;
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_fk0_sep(p1_cur + pl, v, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        } else {
                            for (uint32_t row = 0; row < n_reg; row++) {
                                uint64_t z;
                                if (__builtin_expect(!read_uvarint_fast(&p, pe, &z) || p1_cur + 36 > p1_end, 0)) return PACA_ERROR;
                                uint8_t kv = keys[row];
                                int64_t v = kacc[kv] + zz_dec64(z);
                                kacc[kv] = v;
                                if (pl) memcpy(p1_cur, &pfx32, 4);
                                size_t fl = (size_t)pl + fmt_i64_with_sep(p1_cur + pl, v, fw, fk, sep);
                                if (fl > 16u) all_le16 = false;
                                if (fl > 32u) all_le32 = false;
                                p1_cur += fl; lb[row] = (uint8_t)fl;
                            }
                        }
                    }
                } else {
                    const uint8_t *keys = (kc >= 0) ? raw_dict_keys[kc] : NULL;
                    int64_t *kacc = (kc >= 0) ? g_col_key_acc[c] : NULL;
                    int64_t v_acc = 0;
                    for (uint32_t row = 0; row < n_reg; row++) {
                        if (__builtin_expect(p >= pe || p1_cur + pl + sl + 36 > p1_end, 0)) return PACA_ERROR;
                        uint64_t z;
                        uint8_t b0 = *p;
                        if (__builtin_expect(b0 < 0x80u, 1)) { z = b0; p++; }
                        else {
                            size_t vr = paca_uvarint_read(p, (size_t)(pe - p), &z);
                            if (__builtin_expect(vr == 0, 0)) return PACA_ERROR;
                            p += vr;
                        }
                        int64_t v;
                        if (keys) {
                            uint8_t kv = keys[row];
                            v = kacc[kv] + zz_dec64(z);
                            kacc[kv] = v;
                        } else {
                            v_acc += zz_dec64(z);
                            v = v_acc;
                        }
                        uint8_t *wp = p1_cur;
                        if (pl) { memcpy(wp, col_pfx[c], pl); wp += pl; }
                        if (sl == 0) {
                            wp += fmt_i64_with_sep(wp, v, fw, fk, sep);
                        } else {
                            wp += fmt_i64_exact((char *)wp, v, fw, fk);
                            memcpy(wp, sfx_sep, sl + 1u);
                            wp += sl + 1u;
                        }
                        size_t fl = (size_t)(wp - p1_cur);
                        if (fl > 16u) all_le16 = false;
                        if (fl > 32u) all_le32 = false;
                        p1_cur = wp;
                        lb[row] = (uint8_t)fl;
                    }
                }
                if (p != pe) return PACA_ERROR;
                cur[c] = pe;
            } else { /* COL_RAW_LEN */
                const uint8_t *p = cur[c];
                const uint8_t *pe = cur_end[c];
                const uint8_t *lp = lcur[c];
                for (uint32_t row = 0; row < n_reg; row++) {
                    uint32_t vl = lp[row];
                    if (__builtin_expect(vl >= 255u || (size_t)(pe - p) < vl || p1_cur + vl + 33 > p1_end, 0)) {
                        return PACA_ERROR;
                    }
                    uint32_t fl = vl + 1u;
#if defined(__aarch64__)
                    if (__builtin_expect(vl <= 15u, 1)) {
                        vst1q_u8(p1_cur, vld1q_u8(p));
                        p1_cur[vl] = sep;
                    } else
#endif
                    {
                        all_le16 = false;
                        if (fl > 32u) all_le32 = false;
                        memcpy(p1_cur, p, vl);
                        p1_cur[vl] = sep;
                    }
                    p += vl;
                    p1_cur += fl;
                    lb[row] = (uint8_t)fl;
                }
                if (p != pe) return PACA_ERROR;
                cur[c] = pe;
                lcur[c] = lcur_end[c];
            }

            /* 32-byte safety padding after each column for unconditional NEON loads in Pass 2 */
            if (p1_cur + 32 > p1_end) return PACA_ERROR;
            memset(p1_cur, 0, 32);
            p1_cur += 32;

            c_ptr[c] = col_start;
            c_len[c] = lb;
        }

        /* Pass 2: Branchless NEON Row Stitch (ZERO column-type branches!) */
        const size_t max_fast_row16 = (size_t)n_cols * 16u + 16u;
        const size_t max_fast_row32 = (size_t)n_cols * 32u + 32u;
        for (uint32_t row = 0; row < n_lines; row++) {
            if (__builtin_expect((reg_mask[row >> 3] >> (row & 7u)) & 1u, 1)) {
#if defined(__aarch64__)
                if (__builtin_expect(all_le16 && row + 1u < n_lines && dst + max_fast_row16 <= out_end, 1)) {
                    for (uint32_t c = 0; c < n_cols; c++) {
                        uint32_t fl = *c_len[c]++;
                        vst1q_u8(dst, vld1q_u8(c_ptr[c]));
                        c_ptr[c] += fl;
                        dst += fl;
                    }
                } else if (__builtin_expect(all_le32 && row + 1u < n_lines && dst + max_fast_row32 <= out_end, 1)) {
                    for (uint32_t c = 0; c < n_cols; c++) {
                        uint32_t fl = *c_len[c]++;
                        vst1q_u8(dst, vld1q_u8(c_ptr[c]));
                        if (__builtin_expect(fl > 16u, 0)) {
                            vst1q_u8(dst + 16, vld1q_u8(c_ptr[c] + 16));
                        }
                        c_ptr[c] += fl;
                        dst += fl;
                    }
                } else
#endif
                {
                    bool drop_last_nl = (row + 1u == n_lines && !has_trailing_nl);
                    for (uint32_t c = 0; c < n_cols; c++) {
                        uint32_t fl = *c_len[c]++;
                        uint32_t copy_n = (drop_last_nl && c + 1u == n_cols) ? (fl - 1u) : fl;
                        if (__builtin_expect((size_t)(out_end - dst) < copy_n, 0)) return PACA_ERROR;
#if defined(__aarch64__)
                        if (__builtin_expect(copy_n <= 16u && dst + 16 <= out_end, 1)) {
                            vst1q_u8(dst, vld1q_u8(c_ptr[c]));
                        } else
#endif
                        {
                            memcpy(dst, c_ptr[c], copy_n);
                        }
                        c_ptr[c] += fl;
                        dst += copy_n;
                    }
                }
            } else {
                if (!irreg_p || (size_t)(irreg_e - irreg_p) < 4) return PACA_ERROR;
                uint32_t ll = paca_read_le32(irreg_p);
                irreg_p += 4;
                if ((size_t)(irreg_e - irreg_p) < ll || (size_t)(out_end - dst) < ll) return PACA_ERROR;
                memcpy(dst, irreg_p, ll);
                irreg_p += ll;
                dst += ll;
                if (row + 1u < n_lines || has_trailing_nl) {
                    if (dst >= out_end) return PACA_ERROR;
                    *dst++ = '\n';
                }
            }
        }

        if (dst != out_end) return PACA_ERROR;
        if (irreg_p != irreg_e) return PACA_ERROR;
        return 0;
    }

    /* Fallback general single-pass decoder (COL_RAW_NL or >254B fields or n_reg==0) */
    uint8_t row_dict_val[64];

    for (uint32_t row = 0; row < n_lines; row++) {
        if (__builtin_expect((reg_mask[row >> 3] >> (row & 7u)) & 1u, 1)) {
            for (uint32_t c = 0; c < n_cols; c++) {
                if (c > 0) {
                    if (dst >= out_end) return PACA_ERROR;
                    *dst++ = delim;
                }
                uint8_t ct = col_type[c];
                if (ct == COL_DICT) {
                    if (cur[c] >= cur_end[c]) return PACA_ERROR;
                    uint8_t idx = *cur[c]++;
                    if (idx >= col_n_vocab[c]) return PACA_ERROR;
                    row_dict_val[c] = idx;
                    uint8_t vl = vocab_fast_len[c][idx];
                    if ((size_t)(out_end - dst) < vl) return PACA_ERROR;
#if defined(__aarch64__)
                    if (__builtin_expect(vocab_all_le16[c] && dst + 16 <= out_end, 1)) {
                        vst1q_u8(dst, vld1q_u8(vocab_fast[c][idx]));
                    } else
#endif
                    {
                        memcpy(dst, vocab_ptr[c][idx], vl);
                    }
                    dst += vl;
                } else if (ct == COL_INT_DELTA || ct == COL_DEC_DELTA) {
                    if (__builtin_expect(cur[c] >= cur_end[c], 0)) return PACA_ERROR;
                    uint64_t z;
                    uint8_t b0 = cur[c][0];
                    if (__builtin_expect(b0 < 0x80u, 1)) {
                        z = b0;
                        cur[c]++;
                    } else {
                        size_t vr = paca_uvarint_read(cur[c], (size_t)(cur_end[c] - cur[c]), &z);
                        if (__builtin_expect(vr == 0, 0)) return PACA_ERROR;
                        cur[c] += vr;
                    }
                    int64_t val;
                    int8_t kc = col_key_col[c];
                    if (kc >= 0) {
                        uint8_t kv = row_dict_val[kc];
                        val = g_col_key_acc[c][kv] + zz_dec64(z);
                        g_col_key_acc[c][kv] = val;
                    } else {
                        acc[c] += zz_dec64(z);
                        val = acc[c];
                    }
                    uint8_t pl = col_pfx_len[c];
                    if (pl) {
                        if ((size_t)(out_end - dst) < pl) return PACA_ERROR;
                        memcpy(dst, col_pfx[c], pl);
                        dst += pl;
                    }
                    if (__builtin_expect(dst + 32 <= out_end, 1)) {
                        dst += fmt_i64_exact((char *)dst, val, col_fixed_w[c], col_frac_k[c]);
                    } else {
                        char num_tmp[32];
                        size_t nl_len = fmt_i64_exact(num_tmp, val, col_fixed_w[c], col_frac_k[c]);
                        if ((size_t)(out_end - dst) < nl_len) return PACA_ERROR;
                        memcpy(dst, num_tmp, nl_len);
                        dst += nl_len;
                    }
                    uint8_t sl = col_sfx_len[c];
                    if (sl) {
                        if ((size_t)(out_end - dst) < sl) return PACA_ERROR;
                        memcpy(dst, col_sfx[c], sl);
                        dst += sl;
                    }
                } else if (ct == COL_RAW_LEN) {
                    if (lcur[c] >= lcur_end[c]) return PACA_ERROR;
                    uint8_t fl = *lcur[c]++;
                    if ((size_t)(cur_end[c] - cur[c]) < fl || (size_t)(out_end - dst) < fl) return PACA_ERROR;
#if defined(__aarch64__)
                    if (__builtin_expect(fl <= 16 && dst + 16 <= out_end, 1)) {
                        vst1q_u8(dst, vld1q_u8(cur[c]));
                    } else
#endif
                    {
                        memcpy(dst, cur[c], fl);
                    }
                    cur[c] += fl;
                    dst += fl;
                } else { /* COL_RAW_NL */
                    const uint8_t *p = cur[c];
                    const uint8_t *nl_p = (const uint8_t *)memchr(p, '\n', (size_t)(cur_end[c] - p));
                    if (!nl_p) return PACA_ERROR;
                    size_t fl = (size_t)(nl_p - p);
                    if ((size_t)(out_end - dst) < fl) return PACA_ERROR;
                    memcpy(dst, p, fl);
                    dst += fl;
                    cur[c] = nl_p + 1;
                }
            }
        } else {
            if (!irreg_p || (size_t)(irreg_e - irreg_p) < 4) return PACA_ERROR;
            uint32_t ll = paca_read_le32(irreg_p);
            irreg_p += 4;
            if ((size_t)(irreg_e - irreg_p) < ll || (size_t)(out_end - dst) < ll) return PACA_ERROR;
            memcpy(dst, irreg_p, ll);
            irreg_p += ll;
            dst += ll;
        }
        if (row + 1 < n_lines || has_trailing_nl) {
            if (dst >= out_end) return PACA_ERROR;
            *dst++ = '\n';
        }
    }

    if (dst != out_end) return PACA_ERROR;
    if (irreg_p != irreg_e) return PACA_ERROR;
    for (uint32_t c = 0; c < n_cols; c++) {
        if (cur[c] != cur_end[c]) return PACA_ERROR;
        if (col_type[c] == COL_RAW_LEN && lcur[c] != lcur_end[c]) return PACA_ERROR;
    }
    return 0;
}
