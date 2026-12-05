#include "paca.h"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void print_usage(FILE *f) {
    fprintf(f,
            "Usage:\n"
            "  paca [-1..-10|--max] c <input_path> <output_path>   Compress (default: -9)\n"
            "  paca c [-1..-10|--max] <input_path> <output_path>\n"
            "  paca d <input_path> <output_path>                   Decompress\n"
            "  paca [-1..-10|--max] c                              Stdio compress (stdin -> stdout)\n"
            "  paca d                                              Stdio decompress (stdin -> stdout)\n");
}

static uint8_t *read_all_stream(FILE *fp, size_t *out_len) {
    size_t cap = 65536;
    size_t len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return NULL;

    for (;;) {
        if (len == cap) {
            if (cap > (size_t)1024 * 1024 * 1024) {
                free(buf);
                return NULL;
            }
            size_t ncap = cap * 2;
            uint8_t *nb = (uint8_t *)realloc(buf, ncap);
            if (!nb) {
                free(buf);
                return NULL;
            }
            buf = nb;
            cap = ncap;
        }
        size_t got = fread(buf + len, 1, cap - len, fp);
        len += got;
        if (got == 0) {
            if (ferror(fp)) {
                free(buf);
                return NULL;
            }
            break;
        }
    }
    *out_len = len;
    return buf;
}

static uint8_t *read_all_file(const char *path, size_t *out_len) {
    if (strcmp(path, "-") == 0) {
        return read_all_stream(stdin, out_len);
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "paca: cannot open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) == 0) {
        long sz = ftell(fp);
        if (sz >= 0 && fseek(fp, 0, SEEK_SET) == 0) {
            size_t len = (size_t)sz;
            uint8_t *buf = (uint8_t *)malloc(len > 0 ? len : 1);
            if (!buf) {
                fclose(fp);
                fprintf(stderr, "paca: out of memory (%zu bytes)\n", len);
                return NULL;
            }
            if (len > 0 && fread(buf, 1, len, fp) != len) {
                fclose(fp);
                free(buf);
                fprintf(stderr, "paca: read failed on '%s'\n", path);
                return NULL;
            }
            fclose(fp);
            *out_len = len;
            return buf;
        }
    }
    uint8_t *buf = read_all_stream(fp, out_len);
    fclose(fp);
    return buf;
}

static bool write_all_file(const char *path, const uint8_t *buf, size_t len) {
    if (!path || strcmp(path, "-") == 0) {
        if (len > 0 && fwrite(buf, 1, len, stdout) != len) {
            fprintf(stderr, "paca: write to stdout failed\n");
            return false;
        }
        return fflush(stdout) == 0;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "paca: cannot create '%s': %s\n", path, strerror(errno));
        return false;
    }
    if (len > 0 && fwrite(buf, 1, len, fp) != len) {
        fclose(fp);
        remove(path);
        fprintf(stderr, "paca: write failed on '%s'\n", path);
        return false;
    }
    if (fclose(fp) != 0) {
        remove(path);
        fprintf(stderr, "paca: close failed on '%s'\n", path);
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    int level = PACA_DEFAULT_LEVEL;
    char mode = 0;
    const char *in_path = NULL;
    const char *out_path = NULL;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (arg[0] == '-' && arg[1] >= '1' && arg[1] <= '9' && arg[2] == '\0') {
            level = arg[1] - '0';
        } else if (strcmp(arg, "-10") == 0 || strcmp(arg, "--max") == 0 || strcmp(arg, "-max") == 0) {
            level = 10;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(stdout);
            return 0;
        } else if (!mode && (strcmp(arg, "c") == 0 || strcmp(arg, "-c") == 0)) {
            mode = 'c';
        } else if (!mode && (strcmp(arg, "d") == 0 || strcmp(arg, "-d") == 0)) {
            mode = 'd';
        } else if (!in_path) {
            in_path = arg;
        } else if (!out_path) {
            out_path = arg;
        } else {
            fprintf(stderr, "paca: unexpected argument '%s'\n", arg);
            print_usage(stderr);
            return 1;
        }
    }

    if (!mode || (in_path && !out_path)) {
        print_usage(stderr);
        return 1;
    }

    size_t in_len = 0;
    uint8_t *in_buf = in_path ? read_all_file(in_path, &in_len) : read_all_stream(stdin, &in_len);
    if (!in_buf) return 1;

    if (mode == 'c') {
        size_t cap = paca_max_compressed_size(in_len);
        uint8_t *out_buf = (uint8_t *)malloc(cap);
        if (!out_buf) {
            free(in_buf);
            fprintf(stderr, "paca: out of memory allocating %zu bytes\n", cap);
            return 1;
        }
        size_t comp_len = paca_compress(in_buf, in_len, out_buf, cap, level);
        free(in_buf);
        if (comp_len == 0) {
            free(out_buf);
            fprintf(stderr, "paca: compression failed\n");
            return 1;
        }
        bool ok = write_all_file(out_path, out_buf, comp_len);
        free(out_buf);
        return ok ? 0 : 1;
    } else {
        size_t orig_len = paca_decompressed_size(in_buf, in_len);
        if (orig_len == PACA_ERROR) {
            free(in_buf);
            fprintf(stderr, "paca: invalid or corrupted PACA stream\n");
            return 1;
        }
        uint8_t *out_buf = (uint8_t *)malloc(orig_len > 0 ? orig_len : 1);
        if (!out_buf) {
            free(in_buf);
            fprintf(stderr, "paca: out of memory allocating %zu bytes\n", orig_len);
            return 1;
        }
        size_t dec_len = paca_decompress(in_buf, in_len, out_buf, orig_len);
        free(in_buf);
        if (dec_len == PACA_ERROR || dec_len != orig_len) {
            free(out_buf);
            fprintf(stderr, "paca: decompression failed (corrupted payload or CRC mismatch)\n");
            return 1;
        }
        bool ok = write_all_file(out_path, out_buf, dec_len);
        free(out_buf);
        return ok ? 0 : 1;
    }
}
