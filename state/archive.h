// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/archive_header.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <vector>

// State files are private, wire-versioned checkpoints. Never follow a path or
// restore a host address from their contents. All counts have explicit caps.
namespace mariachii::state {
class Archive {
public:
    Archive();
    ~Archive();
    Archive(const Archive&) = delete;
    Archive& operator=(const Archive&) = delete;

    using Progress = void (*)(void*, const char*, uint64_t, uint64_t);

    static uint64_t SchemaVersion();
    uint32_t AudioHidVersion() const;
    uint32_t IpcVersion() const;

    // Header inspection never reads guest data. Verify checks the complete
    // stored stream before leaving a running session for an in-process load.
    static bool Inspect(const std::string& path, Identity id, Preview& preview, bool verify = false,
                        Progress progress = nullptr, void* progress_user = nullptr, uint32_t expected_flags = 0);
    bool Create(const std::string& path, Identity id, const Preview& preview);
    bool Open(const std::string& path, Identity id, Preview& preview);
    bool InputStatus(struct stat& status) const;
    bool DestinationStatus(struct stat& status) const;
    bool Finish();
    void SetFlags(uint32_t flags);
    uint32_t Flags() const;
    bool Reading() const { return reading_; }
    bool Good() const { return started_ && !has_error_; }
    bool Require(bool condition, const char* why = "Invalid state data") {
        if (!condition && !has_error_) {
            has_error_ = true;
            error_msg_ = (why && *why) ? why : "Invalid state data";
        }
        return Good();
    }
    bool Require(bool condition, const std::string& why) {
        return Require(condition, why.empty() ? nullptr : why.c_str());
    }
    const char* Error() const {
        return has_error_ ? error_msg_.c_str() : "Couldn’t complete this state";
    }
    uint64_t Position() const { return position_; }
    uint64_t Length() const;
    bool Tag(uint32_t expected);
    bool BeginSection(uint32_t tag, uint32_t sec_ver = 1);
    bool EndSection(uint32_t tag);
    bool Bytes(void* data, size_t length);
    bool Write(const void* data, size_t length);
    template <class T> bool Value(T& value) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T> && !std::is_const_v<T>);
        if constexpr (std::is_same_v<T, bool>) {
            uint8_t v = Reading() ? 0 : uint8_t(value);
            if (!Bytes(&v, 1) || !Require(v <= 1)) return false;
            if (Reading()) value = v != 0;
            return true;
        } else
            return Bytes(&value, sizeof(value));
    }
    template <class... T> bool operator()(T&... args) { return (Value(args) && ...); }
    template <class T> bool Array(T* data, size_t count) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        return Require(count <= SIZE_MAX / sizeof(T)) && Bytes(data, count * sizeof(T));
    }
    template <class C> bool Count(C& values, size_t limit, uint32_t& n) {
        if (!Reading() && !Require(values.size() <= UINT32_MAX)) return false;
        n = Reading() ? 0 : uint32_t(values.size());
        return Value(n) && Require(n <= limit);
    }
    template <class C> bool Vector(C& values, size_t limit) {
        uint32_t n;
        if (!Count(values, limit, n) || !Require(n <= (Length() - position_) / sizeof(typename C::value_type)))
            return false;
        if (Reading()) values.resize(n);
        return Array(values.data(), n);
    }
    bool Text(std::string& s, size_t max) { return Vector(s, max) && Require(s.find('\0') == std::string::npos); }
    template <class T> bool Atomic(std::atomic<T>& value) {
        T tmp = value.load(std::memory_order_relaxed);
        if (!Value(tmp)) return false;
        if (Reading()) value.store(tmp, std::memory_order_relaxed);
        return true;
    }
    template <class M, class F> bool Map(M& map, size_t max, F item) {
        uint32_t n;
        if (!Count(map, max, n)) return false;
        if (Reading()) {
            map.clear();
            for (uint32_t i = 0; i < n; ++i) {
                typename M::key_type key{};
                if (!Value(key)) return false;
                auto [it, fresh] = map.try_emplace(key);
                if (!Require(fresh) || !item(key, it->second)) return false;
            }
        } else {
            for (auto& [id, v] : map) {
                auto key = id;
                if (!Value(key) || !item(key, v)) return false;
            }
        }
        return Good();
    }
    template <class M> bool Map(M& map, size_t max) {
        return Map(map, max, [&](auto, auto& value) { return Value(value); });
    }
    template <class C> bool Sequence(C& c, size_t max) {
        uint32_t n;
        if (!Count(c, max, n)) return false;
        if (Reading()) c.resize(n);
        for (auto& e : c)
            if (!Value(e)) return false;
        return Good();
    }
    template <class C> bool Atomics(C& c) {
        for (auto& e : c)
            if (!Atomic(e)) return false;
        return Good();
    }
    void Observe(Progress fn, void* user) {
        progress_ = fn;
        user_ = user;
    }
    void Step(const char* label, uint64_t done = 0, uint64_t total = 0) const {
        if (progress_) progress_(user_, label, done, total);
    }

private:
    bool FlushWriteBatch();
    bool FillReadBatch();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool started_ = false, reading_ = false, has_error_ = false;
    std::string error_msg_;
    uint64_t position_ = 0;
    uint32_t flags_ = 0;
    Progress progress_ = nullptr;
    void* user_ = nullptr;
};
} // namespace mariachii::state
