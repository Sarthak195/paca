#ifndef PACA_TURBO_H
#define PACA_TURBO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PACA_ERROR ((size_t)-1)

#define PACA_TURBO_FLAG_CRC32C 0x01u

/* Upper bound on compressed output size for `src_len` input bytes. */
size_t paca_max_compressed_size(size_t src_len);

/* Inspect a PACA-Turbo frame header and validate framing bounds.
 * Returns exact uncompressed size, or PACA_ERROR if invalid/truncated. */
size_t paca_decompressed_size(const uint8_t *src, size_t src_len);

/* Compress `src[0..src_len)` into `dst[0..dst_cap)` at `level` (1..9).
 * Levels 1..9: fast raw-block mode (no CRC32C, apples-to-apples with liblz4).
 * Levels 11..19: same compression levels with 4-way HW CRC32C enabled.
 * Returns compressed byte count (> 0) on success, or 0 on error. */
size_t paca_compress(const uint8_t *src, size_t src_len,
                     uint8_t *dst, size_t dst_cap, int level);

/* Explicit flags variant (e.g. PACA_TURBO_FLAG_CRC32C for CLI). */
size_t paca_compress_ex(const uint8_t *src, size_t src_len,
                        uint8_t *dst, size_t dst_cap, int level, uint32_t flags);

/* Decompress `src[0..src_len)` into `dst[0..dst_cap)`.
 * Automatically verifies 4-way HW CRC32C if PACA_TURBO_FLAG_CRC32C is set in header.
 * Returns exact uncompressed byte count on success, or PACA_ERROR on any error. */
size_t paca_decompress(const uint8_t *src, size_t src_len,
                       uint8_t *dst, size_t dst_cap);

#ifdef __cplusplus
}
#endif

#endif /* PACA_TURBO_H */
