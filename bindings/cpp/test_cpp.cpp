#include "paca.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "FAIL: " << label << "\n";
    }
}

void roundtrip(const std::vector<uint8_t>& input, int level, const std::string& name) {
    const auto compressed = paca::compress(input.data(), input.size(), level);
    check(!compressed.empty(), name + " L" + std::to_string(level) + " non-empty frame");

    const size_t reported = paca::decompressed_size(compressed.data(), compressed.size());
    check(reported == input.size(), name + " L" + std::to_string(level) + " decompressed_size");

    const auto restored = paca::decompress(compressed.data(), compressed.size());
    check(restored == input, name + " L" + std::to_string(level) + " bit-exact roundtrip");
}

} // namespace

int main() {
    // 1. Empty input across levels
    for (int lvl : {1, 3, 6, 8, 9, 10}) {
        roundtrip({}, lvl, "empty");
    }

    // 2. Single-byte inputs
    roundtrip({0x00}, 1, "single_zero");
    roundtrip({0xFF}, 9, "single_ff");

    // 3. string_view API
    {
        std::string text;
        for (int i = 0; i < 400; ++i) {
            text += "PACA C++17 header-only binding test line #" + std::to_string(i) + "\n";
        }
        const auto comp = paca::compress(std::string_view(text), 6);
        check(comp.size() < text.size(), "string_view actually compresses");
        const auto dec = paca::decompress(comp);
        const std::string restored(reinterpret_cast<const char*>(dec.data()), dec.size());
        check(restored == text, "string_view exact match");
    }

    // 4. All levels 1..9 on structured + repetitive payload
    {
        std::vector<uint8_t> payload;
        payload.reserve(131072);
        for (size_t i = 0; i < 131072; ++i) {
            if (i % 64 < 32) {
                payload.push_back(static_cast<uint8_t>('A' + (i % 26)));
            } else {
                payload.push_back(static_cast<uint8_t>((i * 131u) & 0xFFu));
            }
        }
        for (int lvl = paca::kMinLevel; lvl <= paca::kMaxLevel; ++lvl) {
            roundtrip(payload, lvl, "mixed_128k");
        }
    }

    // 5. Incompressible pseudorandom data
    {
        std::mt19937_64 rng(0x50414341ULL);
        std::vector<uint8_t> rnd(65537);
        for (auto& b : rnd) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (int lvl : {1, 3, 9}) {
            roundtrip(rnd, lvl, "random_64k_plus_1");
        }
    }

    // 6. All-zeros / constant run (RLE path)
    {
        std::vector<uint8_t> zeros(300000, 0x00);
        roundtrip(zeros, 3, "zeros_300k");
    }

    // 7. Error handling: invalid level
    {
        bool threw = false;
        try {
            (void)paca::compress(std::string_view("hello"), 0);
        } catch (const paca::Error&) {
            threw = true;
        }
        check(threw, "invalid level 0 throws paca::Error");

        threw = false;
        try {
            (void)paca::compress(std::string_view("hello"), 11);
        } catch (const paca::Error&) {
            threw = true;
        }
        check(threw, "invalid level 11 throws paca::Error");
    }

    // 8. Corruption rejection: truncated, bit-flipped header, bit-flipped payload, random garbage
    {
        std::string sample(8192, 'Z');
        for (size_t i = 0; i < sample.size(); i += 17) sample[i] = static_cast<char>('a' + (i % 26));
        auto comp = paca::compress(std::string_view(sample), 6);

        // Truncated
        bool threw = false;
        try {
            (void)paca::decompress(comp.data(), comp.size() / 2);
        } catch (const paca::Error&) {
            threw = true;
        }
        check(threw, "truncated frame rejected");

        // Header bitflip
        auto bad_hdr = comp;
        bad_hdr[4] ^= 0x01;
        threw = false;
        try {
            (void)paca::decompress(bad_hdr);
        } catch (const paca::Error&) {
            threw = true;
        }
        check(threw, "header bitflip rejected");

        // Payload bitflip
        auto bad_pay = comp;
        bad_pay[bad_pay.size() - 1] ^= 0x80;
        threw = false;
        try {
            (void)paca::decompress(bad_pay);
        } catch (const paca::Error&) {
            threw = true;
        }
        check(threw, "payload bitflip rejected");

        // Random garbage
        std::vector<uint8_t> garbage = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04};
        threw = false;
        try {
            (void)paca::decompressed_size(garbage);
        } catch (const paca::Error&) {
            threw = true;
        }
        check(threw, "garbage rejected by decompressed_size");
    }

    std::cout << "[C++17 binding] " << g_passed << " passed, " << g_failed << " failed\n";
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
