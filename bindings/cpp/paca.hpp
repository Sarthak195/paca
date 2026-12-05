#ifndef PACA_HPP
#define PACA_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "paca.h"

namespace paca {

inline constexpr int kMinLevel = PACA_MIN_LEVEL;
inline constexpr int kMaxLevel = PACA_MAX_LEVEL;
inline constexpr int kDefaultLevel = PACA_DEFAULT_LEVEL;

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline size_t max_compressed_size(size_t src_len) noexcept {
    return ::paca_max_compressed_size(src_len);
}

inline size_t decompressed_size(const uint8_t* src, size_t src_len) {
    if (!src && src_len > 0) {
        throw Error("paca::decompressed_size: null input buffer");
    }
    static const uint8_t kEmpty = 0;
    const uint8_t* ptr = (src_len > 0) ? src : &kEmpty;
    const size_t sz = ::paca_decompressed_size(ptr, src_len);
    if (sz == PACA_ERROR) {
        throw Error("paca::decompressed_size: invalid, truncated, or corrupted PACA frame");
    }
    return sz;
}

inline size_t decompressed_size(const std::vector<uint8_t>& src) {
    return decompressed_size(src.data(), src.size());
}

inline std::vector<uint8_t> compress(const uint8_t* src, size_t src_len,
                                     int level = kDefaultLevel) {
    if (!src && src_len > 0) {
        throw Error("paca::compress: null input buffer");
    }
    if (level < kMinLevel || level > kMaxLevel) {
        throw Error("paca::compress: level must be between " +
                    std::to_string(kMinLevel) + " and " +
                    std::to_string(kMaxLevel));
    }

    const size_t cap = ::paca_max_compressed_size(src_len);
    std::vector<uint8_t> dst(cap);
    static const uint8_t kEmpty = 0;
    const uint8_t* in_ptr = (src_len > 0) ? src : &kEmpty;

    const size_t out_len = ::paca_compress(in_ptr, src_len, dst.data(), dst.size(), level);
    if (out_len == 0) {
        throw Error("paca::compress: compression failed");
    }
    dst.resize(out_len);
    return dst;
}

inline std::vector<uint8_t> compress(std::string_view sv, int level = kDefaultLevel) {
    return compress(reinterpret_cast<const uint8_t*>(sv.data()), sv.size(), level);
}

inline std::vector<uint8_t> compress(const std::vector<uint8_t>& src,
                                     int level = kDefaultLevel) {
    return compress(src.data(), src.size(), level);
}

inline std::vector<uint8_t> decompress(const uint8_t* src, size_t src_len) {
    const size_t orig_len = decompressed_size(src, src_len);
    if (orig_len == 0) {
        return {};
    }

    std::vector<uint8_t> dst(orig_len);
    const size_t got = ::paca_decompress(src, src_len, dst.data(), dst.size());
    if (got == PACA_ERROR || got != orig_len) {
        throw Error("paca::decompress: corrupted payload or CRC32C mismatch");
    }
    return dst;
}

inline std::vector<uint8_t> decompress(const std::vector<uint8_t>& src) {
    return decompress(src.data(), src.size());
}

} // namespace paca

#endif // PACA_HPP
