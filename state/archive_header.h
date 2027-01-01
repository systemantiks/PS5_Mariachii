// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::state {

struct Identity {
    uint64_t title = 0, image = 0, player = 0;
    bool operator==(const Identity&) const = default;
};

struct Preview {
    uint64_t created = 0, game_ms = 0;
    std::vector<uint8_t> thumbnail;
};

inline constexpr uint64_t kMagicV2 = 0x32544154534c4f53ull; // "SOLSTAT2" LE
inline constexpr uint32_t kFormatVersion = 2;
// Bump only when changing serialized field order/meaning in state/*.cpp.
inline constexpr uint32_t kStateWireRevision = 7u;
inline constexpr size_t kBlockSize = 1u << 20;
inline constexpr size_t kMaxPreviewBytes = 512u << 10;
inline constexpr uint64_t kArchiveLimitBytes = 64ull << 30;

inline constexpr uint32_t kSecRam = 1u << 0;
inline constexpr uint32_t kSecCpu = 1u << 1;
inline constexpr uint32_t kSecFs = 1u << 2;
inline constexpr uint32_t kSecAudioHid = 1u << 3;
inline constexpr uint32_t kSecGpu = 1u << 4;
inline constexpr uint32_t kSecSaveTree = 1u << 5;
inline constexpr uint32_t kSecIpc = 1u << 6;
// A graphics section may contain front-end state, renderer history or both.
// Require the same owners at restore before the first RAM page is changed.
inline constexpr uint32_t kUsesStage1 = 1u << 7;
inline constexpr uint32_t kUsesRecorder = 1u << 8;
// Live snapshots bind external file trees without rolling them back.
inline constexpr uint32_t kSecExternalTrees = 1u << 9;
inline constexpr uint32_t kUsesProfileSd = 1u << 10;

struct HeaderV2 {
    uint64_t magic = 0;
    uint32_t version = 0;
    uint32_t flags = 0;
    uint64_t schema = 0;
    Identity identity{};
    uint64_t created = 0;
    uint64_t elapsed = 0;
    uint64_t bytes = 0;
    uint64_t stored = 0;
    uint32_t png = 0;
    uint32_t thumbnail_crc = 0;
    uint32_t body_crc = 0;
    uint32_t header_crc = 0;
};
static_assert(sizeof(HeaderV2) == 96);
static_assert(offsetof(HeaderV2, header_crc) == 92);

struct ChunkV2 {
    uint32_t length = 0;
    uint32_t compressed = 0;
    uint32_t block_crc = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(ChunkV2) == 16);

inline constexpr std::array<std::array<uint32_t, 256>, 8> kCrc32Slice8 = []() {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = t[0][i];
        for (size_t s = 1; s < 8; ++s) {
            c = t[0][c & 0xFFu] ^ (c >> 8);
            t[s][i] = c;
        }
    }
    return t;
}();

inline uint32_t Crc32Update(uint32_t initial, const void* data, size_t length) {
    if (!data || !length) return initial;
    uint32_t c = initial ^ 0xFFFFFFFFu;
    const auto* p = static_cast<const uint8_t*>(data);
    while (length >= 8u) {
        const uint32_t lo = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                            (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        const uint32_t hi = uint32_t(p[4]) | (uint32_t(p[5]) << 8) |
                            (uint32_t(p[6]) << 16) | (uint32_t(p[7]) << 24);
        const uint32_t x = c ^ lo;
        c = kCrc32Slice8[7][x & 0xFFu] ^
            kCrc32Slice8[6][(x >> 8) & 0xFFu] ^
            kCrc32Slice8[5][(x >> 16) & 0xFFu] ^
            kCrc32Slice8[4][(x >> 24) & 0xFFu] ^
            kCrc32Slice8[3][hi & 0xFFu] ^
            kCrc32Slice8[2][(hi >> 8) & 0xFFu] ^
            kCrc32Slice8[1][(hi >> 16) & 0xFFu] ^
            kCrc32Slice8[0][(hi >> 24) & 0xFFu];
        p += 8u;
        length -= 8u;
    }
    while (length--) c = kCrc32Slice8[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

inline uint32_t Crc32(const void* data, size_t length) {
    return Crc32Update(0u, data, length);
}

bool MatchesArchiveSchema(uint64_t stored, uint64_t expected);

inline bool ValidateHeaderV2(const HeaderV2& h, uint64_t file_size, const Identity* expected_id,
                             uint64_t expected_schema, const char** out_err = nullptr) {
    auto fail = [&](const char* msg) {
        if (out_err && !*out_err) *out_err = msg;
        return false;
    };
    if (h.magic != kMagicV2 || h.version != kFormatVersion)
        return fail("State is from an incompatible version");
    if (h.header_crc != Crc32(&h, offsetof(HeaderV2, header_crc)))
        return fail("State header is damaged");
    if (!MatchesArchiveSchema(h.schema, expected_schema))
        return fail("State is from an incompatible version");
    if (expected_id && h.identity != *expected_id)
        return fail("State belongs to another title or profile");
    if (!h.created || !h.bytes || h.bytes > kArchiveLimitBytes || !h.stored ||
        h.stored > 2 * kArchiveLimitBytes || h.png > kMaxPreviewBytes)
        return fail("State metadata is invalid");
    const uint64_t prefix = uint64_t(sizeof(HeaderV2)) + uint64_t(h.png);
    if (file_size < prefix || file_size - prefix != h.stored)
        return fail("State file size is invalid");
    return true;
}

} // namespace mariachii::state
