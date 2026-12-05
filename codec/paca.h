#ifndef PACA_H
#define PACA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PACA_ERROR ((size_t)-1)

#define PACA_DEFAULT_LEVEL 9
#define PACA_MIN_LEVEL     1
#define PACA_MAX_LEVEL     10

#ifndef PACA_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(PACA_BUILD_DLL)
#      define PACA_API __declspec(dllexport)
#    elif defined(PACA_USE_DLL)
#      define PACA_API __declspec(dllimport)
#    else
#      define PACA_API
#    endif
#  else
#    define PACA_API
#  endif
#endif

/* Upper bound on compressed output size for `src_len` input bytes. */
PACA_API size_t paca_max_compressed_size(size_t src_len);

/* Inspect a PACA frame header and validate framing bounds.
 * Returns exact uncompressed size, or PACA_ERROR if invalid/truncated. */
PACA_API size_t paca_decompressed_size(const uint8_t *src, size_t src_len);

/* Compress `src[0..src_len)` into `dst[0..dst_cap)` at `level` (1..10).
 * Returns compressed byte count (> 0) on success, or 0 on error. */
PACA_API size_t paca_compress(const uint8_t *src, size_t src_len,
                              uint8_t *dst, size_t dst_cap, int level);

/* Decompress `src[0..src_len)` into `dst[0..dst_cap)`.
 * Returns exact uncompressed byte count on success, or PACA_ERROR on any
 * framing/bounds/entropy/CRC32 corruption error. */
PACA_API size_t paca_decompress(const uint8_t *src, size_t src_len,
                                uint8_t *dst, size_t dst_cap);

#ifdef __cplusplus
}
#endif

#endif /* PACA_H */
