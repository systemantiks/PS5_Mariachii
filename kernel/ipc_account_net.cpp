// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_account_net.h"
#include "kernel/ipc_hle.h"
#include "kernel/ipc_hle_internal.h"
#include "loader/nup_archive.h"
#include "kernel/microkernel.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <unistd.h>
#ifdef MARIACHII_HOST_BUILD
#include <sys/random.h>
#endif

namespace mariachii::kernel {
using namespace ipc_internal;

const char* FallbackPolicyName(FallbackPolicy policy) noexcept {
    switch (policy) {
    case FallbackPolicy::Implemented: return "implemented";
    case FallbackPolicy::Approximate: return "approximate";
    case FallbackPolicy::CompatFallback: return "compat_fallback";
    case FallbackPolicy::ExplicitlyUnsupported: return "explicitly_unsupported";
    case FallbackPolicy::Unclassified: return "unclassified";
    }
    return "unclassified";
}

FallbackPolicy ClassifyFallbackService(const char* name, uint32_t cmd_id) noexcept {
    if (name == nullptr || name[0] == '\0') return FallbackPolicy::Unclassified;
    // Implemented local services / deterministic primitives
    if (std::strcmp(name, "csrng") == 0) return FallbackPolicy::Implemented;
    if (std::strcmp(name, "lm") == 0 && cmd_id == 0u) return FallbackPolicy::Implemented;
    if (std::strcmp(name, "irs") == 0 || std::strcmp(name, "irs:sys") == 0) {
        return FallbackPolicy::Implemented;
    }
    // Approximate offline-mode models
    if (std::strncmp(name, "acc:", 4) == 0) return FallbackPolicy::Approximate;
    if (std::strncmp(name, "mii:", 4) == 0) return FallbackPolicy::Approximate;
    if (std::strncmp(name, "nifm:", 5) == 0) return FallbackPolicy::Approximate;
    if (std::strncmp(name, "bsd:", 4) == 0) return FallbackPolicy::Approximate;
    if (std::strcmp(name, "ntc") == 0 || std::strcmp(name, "ntc:task") == 0) {
        return FallbackPolicy::Approximate;
    }
    // Safe compatibility fallbacks (no-op / empty inventory / offline defaults)
    if (std::strncmp(name, "pctl", 4) == 0) return FallbackPolicy::CompatFallback;
    if (std::strncmp(name, "friend:", 7) == 0) return FallbackPolicy::CompatFallback;
    if (std::strncmp(name, "prepo:", 6) == 0) return FallbackPolicy::CompatFallback;
    if (std::strncmp(name, "nsd:", 4) == 0) return FallbackPolicy::CompatFallback;
    if (std::strcmp(name, "bt") == 0 || std::strncmp(name, "btm:", 4) == 0) {
        return FallbackPolicy::CompatFallback;
    }
    if (std::strncmp(name, "nfp:", 4) == 0) return FallbackPolicy::CompatFallback;
    if (std::strcmp(name, "chat:u") == 0) return FallbackPolicy::CompatFallback;
    // Explicitly unsupported hardware/online-only services
    if (std::strncmp(name, "ssl:", 4) == 0) return FallbackPolicy::ExplicitlyUnsupported;
    if (std::strcmp(name, "aoc:u") == 0) return FallbackPolicy::ExplicitlyUnsupported;
    if (std::strcmp(name, "nx2:camera") == 0) return FallbackPolicy::ExplicitlyUnsupported;
    return FallbackPolicy::Unclassified;
}

namespace {
void FillRandomBytes(uint8_t* dst, size_t len) {
    if (dst == nullptr || len == 0u) return;
#ifndef MARIACHII_HOST_BUILD
    arc4random_buf(dst, len);
#else
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::getrandom(dst + off, len - off, 0);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    if (off < len) {
        const int fd = ::open("/dev/urandom", O_RDONLY);
        if (fd >= 0) {
            while (off < len) {
                const ssize_t n = ::read(fd, dst + off, len - off);
                if (n > 0) {
                    off += static_cast<size_t>(n);
                    continue;
                }
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            ::close(fd);
        }
    }
    if (off < len) {
        uint64_t s = platform::NowNs() ^ reinterpret_cast<uintptr_t>(dst) ^ 0x9E3779B97F4A7C15ull;
        while (off < len) {
            s += 0x9E3779B97F4A7C15ull;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z = z ^ (z >> 31);
            const size_t take = std::min<size_t>(sizeof(z), len - off);
            std::memcpy(dst + off, &z, take);
            off += take;
        }
    }
#endif
}

} // namespace

bool IpcHle::TryNotifyBsdPause() {
    if (pthread_mutex_trylock(&bsd_mtx_)) return false;
    pthread_cond_broadcast(&bsd_cv_);
    pthread_mutex_unlock(&bsd_mtx_);
    return true;
}

// Only while the guest is frozen: the parked waiter cannot consume the wake.
uint32_t IpcHle::BsdWakeSince(const BsdWaitStart& start) {
    pthread_mutex_lock(&bsd_mtx_);
    const uint32_t wake = (bsd_write_epoch_ != start.write ? kBsdWakeWrite : 0u) |
                          (bsd_close_epoch_ != start.close ? kBsdWakeClose : 0u);
    pthread_mutex_unlock(&bsd_mtx_);
    return wake;
}

// Call before any restored guest runs, so that a write or close from another
// restored thread cannot slip in ahead of the waiter it has to wake.
IpcHle::BsdWaitStart IpcHle::RebaseBsdWait(uint32_t wake) {
    pthread_mutex_lock(&bsd_mtx_);
    const BsdWaitStart start{bsd_write_epoch_ - ((wake & kBsdWakeWrite) ? 1u : 0u),
                             bsd_close_epoch_ - ((wake & kBsdWakeClose) ? 1u : 0u)};
    pthread_mutex_unlock(&bsd_mtx_);
    return start;
}


uint64_t IpcHle::HandleAccountRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                      bool is_domain, DomainObjKind dom_kind) {
        static constexpr uint32_t kUid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
        if (is_domain && dom_kind == DomainObjKind::Root) {
            if (cmd_id == 0 || cmd_id == 1) { // GetUserCount=1, GetUserExistence=true
                const uint32_t one[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, one, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 3 || cmd_id == 60 || cmd_id == 131 || cmd_id == 141) { // ListAll/Open/OpenContextStored/QualifiedUsers
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (dst_addr != 0 && dst_sz >= 16) {
                    std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    std::memcpy(fastmem_base_ + dst_addr, kUid, 16);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 5) { // GetProfile -> IProfile
                ReplyDomainObj(tls, DomainObjKind::AccProfile);
                return kResultSuccess;
            }
            if (cmd_id == 101) { // GetBaasAccountManagerForApplication -> IManagerForApplication
                ReplyDomainObj(tls, DomainObjKind::AccManager);
                return kResultSuccess;
            }
            if (cmd_id == 102) { // acc:u0 AuthenticateApplicationAsync -> IAsyncContext; acc:su/u1 -> AccManager
                const bool is_sys = (std::strcmp(handle_name_[slot], "acc:su") == 0 ||
                                     std::strcmp(handle_name_[slot], "acc:u1") == 0);
                ReplyDomainObj(tls, is_sys ? DomainObjKind::AccManager : DomainObjKind::AccLicenseAsync);
                return kResultSuccess;
            }
            if (cmd_id == 170) { // GetNasOp2MembershipStateChangeNotifier (17.0.0+)
                ReplyDomainObj(tls, DomainObjKind::Generic);
                return kResultSuccess;
            }
            if (cmd_id == 4 || cmd_id == 51 || cmd_id == 52) { // GetLastOpenedUser / TrySelectUserWithoutInteraction*
                WriteCmifResponse(tls, kResultSuccess, 0, kUid, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 50 || cmd_id == 100 || cmd_id == 140 || cmd_id == 150 || cmd_id == 160) {
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
                return kResultSuccess;
            }
        }
        if (is_domain && dom_kind == DomainObjKind::AccProfile) {
            if (cmd_id == 0 || cmd_id == 1) {
                // IProfile::Get(0) writes 0x80-byte UserData out-buffer + returns ProfileBase (0x38B);
                // IProfile::GetBase(1) returns ProfileBase (0x38B = 14 words): uuid(16), ts(8), nickname(32).
                if (cmd_id == 0) {
                    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                    const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                    const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                    const uint32_t raw_words = tls[1] & 0x3FFu;
                    const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                    const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                    const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                    uint64_t dst_addr = 0, dst_sz = 0;
                    if (num_b > 0) {
                        const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                        dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                   (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                        const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                        dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                        dst_sz = (w1 >> 16) & 0xFFFFu;
                    }
                    if (dst_addr != 0 && dst_sz > 0 && fastmem_base_ != nullptr) {
                        std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    }
                }
                uint32_t base[14]{};
                std::memcpy(base, kUid, 16);
                base[4] = 1u;
                std::memcpy(reinterpret_cast<char*>(base) + 24, "Mariachii", 10);
                WriteCmifResponse(tls, kResultSuccess, 0, base, 14, true);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // IProfile::GetImageSize -> 0 bytes
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 11) { // IProfile::LoadImage -> 0 bytes
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::AccManager) {
            // Standard Horizon OS offline response (Module 124, Desc 200: NetworkServiceAccountUnavailable).
            // Returning Success without an IAsyncContext on EnsureIdTokenCacheAsync (cmd 2) causes nnSdk's
            // online fiber to dereference obj=1/h=0 and call SetTerminateResult + svcBreak while holding
            // an internal nnSdk mutex, deadlocking later thread/vdec teardown on loading screens.
            constexpr uint64_t kResultNsaUnavailable = (200ull << 9) | 124ull;
            if (cmd_id == 170) { // LoadNetworkServiceLicenseKindAsync -> IAsyncNetworkServiceLicenseKindContext
                ReplyDomainObj(tls, DomainObjKind::AccLicenseAsync);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNsaUnavailable, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::AccLicenseAsync) {
            constexpr uint64_t kResultNsaUnavailable = (200ull << 9) | 124ull;
            if (cmd_id == 0) { // GetSystemEvent -> already signaled
                const uint32_t ev = AllocEventHandle();
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // Cancel
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // HasDone -> true
                const uint32_t done[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, done, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 3) { // GetResult -> NetworkServiceAccountRegistrationRequired
                WriteCmifResponse(tls, kResultNsaUnavailable, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // GetNetworkServiceLicenseKind -> 0
                const uint32_t kind[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, kind, 2, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNsaUnavailable, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, kResultSuccess, 0, kUid, cmd_id == 0 ? 2 : 4, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandlePctlRequest(uint32_t slot, ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                                   bool is_domain, DomainObjKind dom_kind) {
        const bool is_pctl_root = is_domain ? (dom_kind == DomainObjKind::Root)
                                            : (std::strcmp(handle_name_[slot], "pctl:svc") != 0);
        if ((cmd_id == 0 || cmd_id == 1) && is_pctl_root) { // CreateService / CreateServiceEx -> IParentalControlService
            if (is_domain) {
                ReplyDomainObj(tls, DomainObjKind::Generic);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Pctl);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "pctl:svc", 9);
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (cmd_id == 1001 || cmd_id == 1002 || cmd_id == 1004 || cmd_id == 1061) {
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1018) { // IsFreeCommunicationAvailable -> true
            const uint32_t avail[2] = {1u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, avail, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1031) { // IsRestrictionEnabled -> false
            const uint32_t dis[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, dis, 2, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleAocRequest(uint32_t in_dom_obj_id, ServiceKind svc, uint32_t* tls,
                                  uint32_t cmd_id, const uint32_t* args, bool is_domain,
                                  DomainObjKind dom_kind) {
        // A local inventory cannot establish purchase, preparation or mount status.
        // Dispatch child objects before the root. Their command numbers overlap.
        const bool purchase_child = svc == ServiceKind::Aoc && is_domain &&
                                    dom_kind == DomainObjKind::AocPurchaseEvent;
        if (is_domain && in_dom_obj_id != 1 && !purchase_child) {
            WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (purchase_child || svc == ServiceKind::AocPurchaseEvent) {
            constexpr uint64_t kResultNoPurchasedProductInfo = (400ull << 9) | 164ull;
            if (cmd_id == 0 || cmd_id == 1) { // SetDefaultDeliveryTarget / SetDeliveryTarget
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            } else if (cmd_id == 2) { // GetPurchasedEvent. No purchase is signaled.
                if (aoc_purchased_ev_ == 0u) { aoc_purchased_ev_ = next_event_handle_++; TagEventName(aoc_purchased_ev_, "aoc:purch"); }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, aoc_purchased_ev_);
            } else if (cmd_id == 3 || cmd_id == 4) {
                WriteCmifResponse(tls, kResultNoPurchasedProductInfo, 0, nullptr, 0, is_domain);
            } else {
                WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            }
            return kResultSuccess;
        }
        if (cmd_id == 8 || cmd_id == 10) { // GetAddOnContentListChangedEvent{,WithProcessId}
            if (aoc_changed_ev_ == 0u) { aoc_changed_ev_ = next_event_handle_++; TagEventName(aoc_changed_ev_, "aoc:chg"); }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, aoc_changed_ev_);
            return kResultSuccess;
        }
        if (cmd_id == 100 || cmd_id == 101) { // Create{,Permanent}EcPurchasedEventManager -> IPurchaseEventManager
            if (is_domain) {
                const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::AocPurchaseEvent);
                WriteCmifResponse(tls, (in_dom_obj_id >= 2u && in_dom_obj_id < kMaxDomainObjs) ? kResultSuccess : 0x3E8002ull,
                                  0, nullptr, 0, true, (in_dom_obj_id >= 2u && in_dom_obj_id < kMaxDomainObjs) ? in_dom_obj_id : 0u);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::AocPurchaseEvent);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "aoc:ev");
                }
                WriteCmifResponse(tls, sub_h ? kResultSuccess : kResultInvalidHandle, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (cmd_id == 50) { // CheckAddOnContentMountStatus (no inconsistent mount state).
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id != 2 && cmd_id != 3 && cmd_id != 5 && cmd_id != 7 && cmd_id != 11 && cmd_id != 12) {
            // No unimplemented contents manager or online rights service.
            WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // Count, list, and prepare only local addon data storages bundled in the
        // active NUP container that fsp-srv OpenDataStorageByDataId can mount.
        auto get_base_tid = [](uint64_t tid) -> uint64_t { return tid & ~0x1FFFull; };
        auto get_sw1_tid = [](uint64_t tid) -> uint64_t {
            return ((tid >> 56) == 0x04ull) ? ((tid & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull) : tid;
        };
        const uint64_t own_base = get_base_tid(program_id_);
        const uint64_t sw1_base = get_sw1_tid(own_base);
        std::vector<uint64_t> all_addons;
        if (nup_ != nullptr && nup_->IsOpen()) {
            for (const auto& pkg : nup_->Packages()) {
                if (pkg.kind == loader::NupArchive::kPkgAddon && pkg.romfs_dir != loader::NupArchive::kNoDir) {
                    if (std::find(all_addons.begin(), all_addons.end(), pkg.title_id) == all_addons.end()) {
                        all_addons.push_back(pkg.title_id);
                    }
                }
            }
            std::sort(all_addons.begin(), all_addons.end());
        }
        auto has_base = [&](uint64_t base) {
            return std::any_of(all_addons.begin(), all_addons.end(),
                               [&](uint64_t tid) { return get_base_tid(tid) == base; });
        };
        const uint64_t match_base = (sw1_base != own_base && !has_base(own_base) && has_base(sw1_base))
                                        ? sw1_base
                                        : own_base;
        const uint64_t aoc_base_id = match_base + 0x1000ull;
        std::vector<uint32_t> aoc_indices;
        for (uint64_t tid : all_addons) {
            if (get_base_tid(tid) == match_base) {
                aoc_indices.push_back(static_cast<uint32_t>(tid & 0x7FFu));
            }
        }
        if (cmd_id == 2) { // CountAddOnContent -> u32
            const uint32_t out[1] = {static_cast<uint32_t>(aoc_indices.size())};
            if (out[0] > 0u) {
                platform::Log("aoc: CountAddOnContent -> %u (base=%016llX)",
                              out[0], static_cast<unsigned long long>(aoc_base_id));
            }
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // ListAddOnContent(u32 offset, u32 count) -> (u32 written, B/C u32[])
            const uint32_t offset = args[0];
            const uint32_t req_cnt = args[1];
            if (offset > aoc_indices.size()) {
                WriteCmifResponse(tls, 0x200ull | 128ull, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            uint64_t dst_va = 0, dst_sz = 0;
            const bool have_dst = GetCmifRecvBuffer(tls, 0, &dst_va, &dst_sz);
            const uint32_t avail = static_cast<uint32_t>(aoc_indices.size() - offset);
            const uint32_t cap = have_dst ? static_cast<uint32_t>(dst_sz / sizeof(uint32_t)) : 0u;
            const uint32_t take = std::min({avail, req_cnt, cap});
            if (take > 0u && fastmem_base_ != nullptr) {
                std::memcpy(fastmem_base_ + dst_va, aoc_indices.data() + offset, take * sizeof(uint32_t));
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, take * sizeof(uint32_t));
            }
            if (take > 0u) {
                static std::atomic<uint32_t> s_aoc_list_logs{0u};
                if (s_aoc_list_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                    platform::Log("aoc: ListAddOnContent(ofs=%u, req=%u) -> %u", offset, req_cnt, take);
                }
            }
            const uint32_t out[1] = {take};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // GetAddOnContentBaseId -> u64
            const uint32_t out[2] = {static_cast<uint32_t>(aoc_base_id & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(aoc_base_id >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // PrepareAddOnContent(s32 addon_index)
            const bool present = std::find(aoc_indices.begin(), aoc_indices.end(), args[0]) != aoc_indices.end();
            WriteCmifResponse(tls, present ? kResultSuccess : kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // cmd_id == 11 (NotifyMountAddOnContent) / cmd_id == 12 (NotifyUnmountAddOnContent)
        WriteCmifResponse(tls, !aoc_indices.empty() ? kResultSuccess : kResultHipcNotSupported,
                          0, nullptr, 0, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleFriendRequest(uint32_t slot, ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                                     bool is_domain, DomainObjKind dom_kind) {
        // Horizon friend:{u,a,m,v,s} (IServiceCreator -> IFriendService / INotificationService).
        // Critical: INotificationService::Pop (cmd 2) must return Account::ResultNoNotifications
        // when the queue is empty, or titles loop draining notifications indefinitely.
        constexpr uint64_t kResultNoNotifications = (15ull << 9) | 124ull; // Account::ResultNoNotifications (0x1E7C)
        auto reply_sub = [&](DomainObjKind dkind, const char* sname) {
            if (is_domain) {
                ReplyDomainObj(tls, dkind);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Friend);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "%s", sname);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        const bool is_notif =
            (is_domain && dom_kind == DomainObjKind::FriendNotification) ||
            (!is_domain && std::strcmp(handle_name_[slot], "friend:ntf") == 0);
        const bool is_fsvc =
            (is_domain && dom_kind == DomainObjKind::FriendService) ||
            (!is_domain && std::strcmp(handle_name_[slot], "friend:svc") == 0);
        if (is_notif) {
            if (cmd_id == 0) { // INotificationService::GetEvent -> copy handle (unsignaled)
                if (friend_notify_ev_ == 0u) { friend_notify_ev_ = next_event_handle_++; TagEventName(friend_notify_ev_, "friend:notif"); }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, friend_notify_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // INotificationService::Clear
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // INotificationService::Pop -> empty queue
                WriteCmifResponse(tls, kResultNoNotifications, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (is_fsvc) {
            if (cmd_id == 0) { // IFriendService::GetCompletionEvent
                if (friend_completion_ev_ == 0u) { friend_completion_ev_ = next_event_handle_++; TagEventName(friend_completion_ev_, "friend:comp"); }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, friend_completion_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 10120 || cmd_id == 10420) { // Check{Friend,BlockedUser}ListAvailability -> true
                const uint32_t out[1] = {1u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 10700 || cmd_id == 10701) { // GetPlayHistoryRegistrationKey
                uint64_t dst_va = 0, dst_sz = 0;
                if (GetCmifRecvBuffer(tls, 0, &dst_va, &dst_sz) && dst_sz > 0 && fastmem_base_ != nullptr) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(dst_sz, 0x400ull));
                    std::memset(fastmem_base_ + dst_va, 0, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            // GetFriendListIds (10100), GetFriendList (10101), GetBlockedUserListIds (10400),
            // GetProfileList (10500/10501), etc. -> count=0 / success.
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        // Root IServiceCreator:
        if (cmd_id == 0) { // CreateFriendService
            reply_sub(DomainObjKind::FriendService, "friend:svc");
            return kResultSuccess;
        }
        if (cmd_id == 1) { // CreateNotificationService
            reply_sub(DomainObjKind::FriendNotification, "friend:ntf");
            return kResultSuccess;
        }
        if (cmd_id == 2) { // CreateDaemonSuspendSessionService
            reply_sub(DomainObjKind::Generic, "friend:sus");
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleIrsRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                  const uint32_t* args, bool is_domain) {
        const bool is_irs_sys = (!is_domain && std::strcmp(handle_name_[slot], "irs:sys") == 0);
        auto valid_ir_camera_handle = [](uint32_t packed) -> bool {
            const uint8_t npad_idx = static_cast<uint8_t>(packed & 0xFFu);
            const uint8_t npad_type = static_cast<uint8_t>((packed >> 8) & 0xFFu);
            return npad_idx <= 8u && npad_type == 0u;
        };
        // ResultInvalidIrCameraHandle = module 205 (HID), desc 204
        constexpr uint64_t kResultInvalidIrCameraHandle = (205ull) | (204ull << 9);
        // ResultInvalidNpadId = module 205 (HID), desc 100
        constexpr uint64_t kResultInvalidNpadId = (205ull) | (100ull << 9);
        if (is_irs_sys) {
            // 500 SetAppletResourceUserId, 501 Register, 502 Unregister, 503 EnableAppletToGetInput
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 302u || cmd_id == 303u || cmd_id == 319u) {
            // ActivateIrsensor / DeactivateIrsensor / ActivateIrsensorWithFunctionLevel
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 304u) { // GetIrsensorSharedMemoryHandle -> copy handle
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, kIrsShmemHandle);
            return kResultSuccess;
        }
        if (cmd_id == 311u) { // GetNpadIrCameraHandle(NpadIdType) -> IrCameraHandle
            const uint32_t npad_id = args[0];
            uint32_t idx = 0u;
            if (npad_id <= 7u) idx = npad_id;
            else if (npad_id == 0x20u) idx = 8u; // Handheld
            else {
                WriteCmifResponse(tls, kResultInvalidNpadId, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t out[1] = {idx}; // {u8 npad_id_idx, u8 npad_type=0, 0, 0}
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 305u || cmd_id == 306u || cmd_id == 307u || cmd_id == 308u ||
            cmd_id == 310u || cmd_id == 312u || cmd_id == 313u || cmd_id == 314u ||
            cmd_id == 315u || cmd_id == 316u || cmd_id == 317u || cmd_id == 318u) {
            if (!valid_ir_camera_handle(args[0])) {
                WriteCmifResponse(tls, kResultInvalidIrCameraHandle, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleMiiRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                  const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        constexpr uint32_t kDefaultMiiCount = 6u;
        constexpr uint32_t kMiiSourceDefault = 1u;      // Source::Default
        constexpr uint32_t kMiiSourceFlagDefault = 2u;  // SourceFlag::Default
        constexpr uint64_t kResultMiiInvalidArgument = (126ull << 9) | 1ull;
        constexpr uint64_t kResultMiiInvalidArgumentSize = (126ull << 9) | 2ull;
        constexpr uint64_t kResultMiiNotFound = (126ull << 9) | 4ull;
        auto crc16_ccitt = [](const uint8_t* data, size_t len) -> uint16_t {
            uint16_t crc = 0u;
            for (size_t i = 0; i < len; ++i) {
                crc ^= static_cast<uint16_t>(data[i]) << 8;
                for (int b = 0; b < 8; ++b) {
                    crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1) ^ 0x1021u) : static_cast<uint16_t>(crc << 1);
                }
            }
            return static_cast<uint16_t>((crc << 8) | (crc >> 8));
        };
        auto build_char_info = [&](uint8_t (&ci)[0x58], uint32_t seq, uint8_t gender) {
            std::memset(ci, 0, sizeof(ci));
            if (seq == 0u) seq = 1u;
            const uint8_t uuid[16] = {
                0x4Du, 0x41u, 0x52u, 0x49u, 0x41u, 0x43u, 0x48u, 0x49u,
                0x80u, 0x49u, 0x00u, 0x00u,
                static_cast<uint8_t>((seq >> 24) & 0xFFu),
                static_cast<uint8_t>((seq >> 16) & 0xFFu),
                static_cast<uint8_t>((seq >> 8) & 0xFFu),
                static_cast<uint8_t>(seq & 0xFFu),
            };
            std::memcpy(ci, uuid, 16);
            static constexpr char16_t kMiiName[] = u"Mariachii";
            std::memcpy(ci + 0x10, kMiiName, sizeof(kMiiName));
            // Exact nn::mii::detail::CharInfoRaw layout (0x58 bytes) matching Verify().
            ci[0x26] = 0u;     // font_region (0..3)
            ci[0x27] = 4u;     // favorite_color (0..11)
            ci[0x28] = gender; // gender (0..1)
            ci[0x29] = 64u;    // height (0..127)
            ci[0x2A] = 64u;    // build (0..127)
            ci[0x2B] = 0u;     // type = Normal (0..1)
            ci[0x2C] = 0u;     // region_move (0..3)
            ci[0x2D] = 0u;     // faceline_type
            ci[0x2E] = 0u;     // faceline_color
            ci[0x2F] = 0u;     // faceline_wrinkle
            ci[0x30] = 0u;     // faceline_make
            ci[0x31] = 33u;    // hair_type
            ci[0x32] = 8u;     // hair_color
            ci[0x33] = 0u;     // hair_flip
            ci[0x34] = 2u;     // eye_type
            ci[0x35] = 8u;     // eye_color
            ci[0x36] = 4u;     // eye_scale
            ci[0x37] = 3u;     // eye_aspect
            ci[0x38] = 4u;     // eye_rotate
            ci[0x39] = 2u;     // eye_x
            ci[0x3A] = 12u;    // eye_y
            ci[0x3B] = 6u;     // eyebrow_type
            ci[0x3C] = 8u;     // eyebrow_color
            ci[0x3D] = 4u;     // eyebrow_scale
            ci[0x3E] = 3u;     // eyebrow_aspect
            ci[0x3F] = 6u;     // eyebrow_rotate
            ci[0x40] = 2u;     // eyebrow_x
            ci[0x41] = 10u;    // eyebrow_y (3..18; Verify checks eyebrow_y - 3 <= 15)
            ci[0x42] = 1u;     // nose_type
            ci[0x43] = 4u;     // nose_scale
            ci[0x44] = 9u;     // nose_y
            ci[0x45] = 23u;    // mouth_type
            ci[0x46] = 19u;    // mouth_color
            ci[0x47] = 4u;     // mouth_scale
            ci[0x48] = 3u;     // mouth_aspect
            ci[0x49] = 13u;    // mouth_y
            ci[0x4A] = 8u;     // beard_color
            ci[0x4B] = 0u;     // beard_type
            ci[0x4C] = 0u;     // mustache_type
            ci[0x4D] = 4u;     // mustache_scale
            ci[0x4E] = 10u;    // mustache_y
            ci[0x4F] = 0u;     // glass_type
            ci[0x50] = 8u;     // glass_color
            ci[0x51] = 4u;     // glass_scale
            ci[0x52] = 10u;    // glass_y
            ci[0x53] = 0u;     // mole_type
            ci[0x54] = 4u;     // mole_scale
            ci[0x55] = 2u;     // mole_x
            ci[0x56] = 20u;    // mole_y
            ci[0x57] = 0u;     // padding
        };
        auto build_default_char_info = [&](uint8_t (&ci)[0x58], uint32_t idx) {
            build_char_info(ci, 0x1001u + idx, static_cast<uint8_t>(idx & 1u));
            ci[0x27] = static_cast<uint8_t>(idx % 12u); // favorite_color (0..11)
            std::memset(ci + 0x10, 0, 22);
            static constexpr char16_t kDefPrefix[] = u"Default";
            std::memcpy(ci + 0x10, kDefPrefix, 14);
            const char16_t digit = static_cast<char16_t>(u'1' + (idx % 6u));
            std::memcpy(ci + 0x10 + 14, &digit, sizeof(digit));
        };
        auto write_char_info = [&](const uint8_t (&ci)[0x58], uint64_t out_va, uint64_t out_sz) {
            if (fastmem_base_ == nullptr || out_va == 0ull || out_va >= memory::kFastmemSize ||
                out_sz > memory::kFastmemSize - out_va || out_sz < 0x58ull) {
                return;
            }
            std::memcpy(fastmem_base_ + out_va, ci, sizeof(ci));
            if (out_sz >= 0x5Aull) {
                const uint16_t crc = crc16_ccitt(ci, sizeof(ci));
                std::memcpy(fastmem_base_ + out_va + 0x58, &crc, 2);
            }
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, static_cast<size_t>(std::min<uint64_t>(out_sz, 0x5Aull)));
        };
        const bool is_db = is_domain ? (dom_kind == DomainObjKind::MiiDatabase)
                                     : (std::strcmp(handle_name_[slot], "mii:db") == 0);
        if (!is_db && cmd_id == 0) { // GetDatabaseService -> IDatabaseService
            if (is_domain) {
                ReplyDomainObj(tls, DomainObjKind::MiiDatabase);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Mii);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::memcpy(handle_name_[sub_h - 0x10000u], "mii:db", 7);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (cmd_id == 0 || cmd_id == 1) { // IsUpdated / IsFullDatabase -> false
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetCount(SourceFlag)
            const uint32_t count = ((args[0] & kMiiSourceFlagDefault) != 0u) ? kDefaultMiiCount : 0u;
            const uint32_t out[2] = {count, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // Get(SourceFlag, OutArray<CharInfoElement>)
            uint32_t count = 0u;
            uint64_t rc = kResultSuccess;
            if ((args[0] & kMiiSourceFlagDefault) != 0u) {
                uint64_t out_va = 0, out_sz = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) &&
                    fastmem_base_ != nullptr && out_va != 0ull && out_va < memory::kFastmemSize &&
                    out_sz <= memory::kFastmemSize - out_va) {
                    const uint64_t cap = out_sz / 0x5Cull;
                    const uint32_t to_write = static_cast<uint32_t>(std::min<uint64_t>(cap, kDefaultMiiCount));
                    for (uint32_t i = 0; i < to_write; ++i) {
                        uint8_t ci[0x58]{};
                        build_default_char_info(ci, i);
                        const uint64_t elem_va = out_va + static_cast<uint64_t>(i) * 0x5Cull;
                        std::memcpy(fastmem_base_ + elem_va, ci, sizeof(ci));
                        const uint32_t src = kMiiSourceDefault;
                        std::memcpy(fastmem_base_ + elem_va + 0x58ull, &src, sizeof(src));
                    }
                    if (to_write > 0u) {
                        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, static_cast<size_t>(to_write) * 0x5Cu);
                    }
                    count = to_write;
                    if (cap < kDefaultMiiCount) {
                        rc = kResultMiiInvalidArgumentSize;
                    }
                } else {
                    rc = kResultMiiInvalidArgumentSize;
                }
            }
            const uint32_t out[2] = {count, 0u};
            WriteCmifResponse(tls, rc, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // Get1(SourceFlag, OutArray<CharInfo>)
            uint32_t count = 0u;
            uint64_t rc = kResultSuccess;
            if ((args[0] & kMiiSourceFlagDefault) != 0u) {
                uint64_t out_va = 0, out_sz = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) &&
                    fastmem_base_ != nullptr && out_va != 0ull && out_va < memory::kFastmemSize &&
                    out_sz <= memory::kFastmemSize - out_va) {
                    const uint64_t cap = out_sz / 0x58ull;
                    const uint32_t to_write = static_cast<uint32_t>(std::min<uint64_t>(cap, kDefaultMiiCount));
                    for (uint32_t i = 0; i < to_write; ++i) {
                        uint8_t ci[0x58]{};
                        build_default_char_info(ci, i);
                        const uint64_t elem_va = out_va + static_cast<uint64_t>(i) * 0x58ull;
                        std::memcpy(fastmem_base_ + elem_va, ci, sizeof(ci));
                    }
                    if (to_write > 0u) {
                        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, static_cast<size_t>(to_write) * 0x58u);
                    }
                    count = to_write;
                    if (cap < kDefaultMiiCount) {
                        rc = kResultMiiInvalidArgumentSize;
                    }
                } else {
                    rc = kResultMiiInvalidArgumentSize;
                }
            }
            const uint32_t out[2] = {count, 0u};
            WriteCmifResponse(tls, rc, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5 || cmd_id == 10) { // UpdateLatest / UpdateLatest1 -> ResultNotFound
            WriteCmifResponse(tls, kResultMiiNotFound, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 6) { // BuildRandom(age, gender, race) -> 0x58B CharInfo
            uint8_t ci[0x58]{};
            uint32_t seq = ++mii_create_id_seq_;
            if (seq == 0u) seq = 1u;
            const uint8_t gender = (args[1] <= 1u) ? static_cast<uint8_t>(args[1]) : static_cast<uint8_t>(seq & 1u);
            build_char_info(ci, seq, gender);
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz)) {
                write_char_info(ci, out_va, out_sz);
            }
            uint32_t out[22]{};
            std::memcpy(out, ci, sizeof(ci));
            WriteCmifResponse(tls, kResultSuccess, 0, out, 22, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // BuildDefault(s32 index) -> 0x58B CharInfo
            if (static_cast<int32_t>(args[0]) < 0 || args[0] >= kDefaultMiiCount) {
                WriteCmifResponse(tls, kResultMiiInvalidArgument, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            uint8_t ci[0x58]{};
            build_default_char_info(ci, args[0]);
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz)) {
                write_char_info(ci, out_va, out_sz);
            }
            uint32_t out[22]{};
            std::memcpy(out, ci, sizeof(ci));
            WriteCmifResponse(tls, kResultSuccess, 0, out, 22, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 11) { // FindIndex(UUID, bool) -> Out<s32> = -1
            const uint32_t out[2] = {0xFFFFFFFFu, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 21) { // GetIndex(CharInfo) -> ResultNotFound
            WriteCmifResponse(tls, kResultMiiNotFound, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleGenericStubRequest(uint32_t session_handle, uint32_t slot,
                                          uint32_t in_dom_obj_id, uint32_t* tls, uint32_t sfci_pos,
                                          uint32_t cmd_id, const uint32_t* args, bool is_domain,
                                          DomainObjKind dom_kind, cpu::CpuState* caller_state) {
#ifndef MARIACHII_PUBLIC_BUILD
        ipc_call_was_stub_ = true;
#endif
        {
            const char* gname = handle_name_[slot][0] ? handle_name_[slot] : "?";
            size_t empty_idx = kGenericStubStatsCap;
            bool found = false;
            for (size_t i = 0; i < kGenericStubStatsCap; ++i) {
                if (generic_stub_stats_[i].count == 0u) {
                    if (empty_idx == kGenericStubStatsCap) empty_idx = i;
                } else if (generic_stub_stats_[i].cmd_id == cmd_id &&
                           std::strncmp(generic_stub_stats_[i].name, gname, 16) == 0) {
                    ++generic_stub_stats_[i].count;
                    found = true;
                    break;
                }
            }
            if (!found && empty_idx < kGenericStubStatsCap) {
                const size_t glen = ::strnlen(gname, 15u);
                std::memcpy(generic_stub_stats_[empty_idx].name, gname, glen);
                generic_stub_stats_[empty_idx].name[glen] = '\0';
                generic_stub_stats_[empty_idx].cmd_id = cmd_id;
                generic_stub_stats_[empty_idx].count = 1u;
            }
        }
        if (std::strncmp(handle_name_[slot], "prepo:", 6) == 0) {
            // IPrepoService: SaveReport* / RequestImmediateTransmission / GetTransmissionStatusHandle
#ifndef MARIACHII_PUBLIC_BUILD
            if ((cmd_id >= 10100u && cmd_id <= 10109u) && fastmem_base_ != nullptr) {
                if (prepo_log_count_ < kPrepoLogCap) {
                    const uint32_t slot_idx = prepo_log_count_++;
                    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                    uint32_t dw = 2u;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2u;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    char ev_str[65]{};
                    if (num_x >= 1u) {
                        const uint32_t x0 = tls[dw];
                        const uint32_t x1 = tls[dw + 1u];
                        const uint64_t xaddr = static_cast<uint64_t>(x1) |
                                               (static_cast<uint64_t>((x0 >> 12) & 0xFu) << 32) |
                                               (static_cast<uint64_t>((x0 >> 6) & 0x7u) << 36);
                        const uint32_t xsz = (x0 >> 16) & 0xFFFFu;
                        if (xaddr >= 0x100000ull && xaddr + xsz < memory::kFastmemSize && xsz > 0u) {
                            const size_t n = std::min<size_t>(xsz, 64u);
                            for (size_t k = 0; k < n; ++k) {
                                const uint8_t ch = fastmem_base_[xaddr + k];
                                if (ch == 0u) break;
                                ev_str[k] = (ch >= 0x20u && ch < 0x7Fu) ? static_cast<char>(ch) : '.';
                            }
                        }
                    }
                    char ascii_buf[129]{};
                    uint32_t asz = 0u;
                    if (num_a >= 1u) {
                        const uint32_t aw = dw + num_x * 2u;
                        const uint32_t a0 = tls[aw];
                        const uint32_t a1 = tls[aw + 1u];
                        const uint32_t a2 = tls[aw + 2u];
                        const uint64_t aaddr = static_cast<uint64_t>(a1) |
                                               (static_cast<uint64_t>((a2 >> 28) & 0xFu) << 32) |
                                               (static_cast<uint64_t>((a2 >> 2) & 0x7u) << 36);
                        asz = a0;
                        if (aaddr >= 0x100000ull && aaddr + asz < memory::kFastmemSize && asz > 0u) {
                            const size_t n = std::min<size_t>(asz, 128u);
                            for (size_t k = 0; k < n; ++k) {
                                const uint8_t ch = fastmem_base_[aaddr + k];
                                ascii_buf[k] = (ch >= 0x20u && ch < 0x7Fu) ? static_cast<char>(ch) : '.';
                            }
                        }
                    }
                    std::snprintf(prepo_logs_[slot_idx], sizeof(prepo_logs_[slot_idx]),
                                  "cmd=%u event='%s' payload_len=%u ascii='%s'",
                                  cmd_id, ev_str, asz, ascii_buf);
                    platform::Log("ipc: prepo %s", prepo_logs_[slot_idx]);
                }
            }
#endif
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "nsd:", 4) == 0) {
            // nsd:u / nsd:a: cmd 11 GetEnvironmentIdentifier writes "lp1\0" to out buffer (B/C).
            if (cmd_id == 11) {
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (dst_addr >= 0x100000ull && dst_addr < 0x3F80000000ull && dst_sz >= 4u && fastmem_base_) {
                    std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    std::memcpy(fastmem_base_ + dst_addr, "lp1", 4);
                }
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "ssl:", 4) == 0) {
            constexpr uint64_t kResultSslConnectionRefused = (207ull << 9) | 123ull;
            const bool is_ctx = (std::strcmp(handle_name_[slot], "ssl:ctx") == 0) ||
                                (is_domain && dom_kind == DomainObjKind::SslContext);
            const bool is_conn = (std::strcmp(handle_name_[slot], "ssl:con") == 0) ||
                                 (is_domain && dom_kind == DomainObjKind::SslConnection);
            if (!is_ctx && !is_conn && (cmd_id == 0 || cmd_id == 100)) { // CreateContext / CreateContextForSystem -> ISslContext
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::SslContext);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "ssl:ctx", 8);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_ctx && (cmd_id == 2 || cmd_id == 100)) { // CreateConnection / CreateConnectionEx -> ISslConnection
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::SslConnection);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "ssl:con", 8);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_conn && (cmd_id == 8 || cmd_id == 9 || cmd_id == 10 || cmd_id == 11)) {
                // Offline: fail DoHandshake / DoHandshakeGetServerCert / Read / Write cleanly.
                WriteCmifResponse(tls, kResultSslConnectionRefused, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "csrng") == 0) {
            if (cmd_id == 0) { // GenerateRandomBytes
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0 && b_start + 3u <= 64u) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0 && c_start + 2u <= 64u) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (fastmem_base_ != nullptr && dst_addr >= 0x100000ull && dst_addr < 0x3F80000000ull &&
                    dst_sz > 0u && dst_sz <= 0x3F80000000ull - dst_addr && dst_sz <= (16ull << 20)) {
                    FillRandomBytes(fastmem_base_ + dst_addr, static_cast<size_t>(dst_sz));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_addr, static_cast<size_t>(dst_sz));
                }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "bt") == 0) {
            if (cmd_id == 9) { // IBluetoothUser::RegisterBleEvent
                if (bt_ble_event_ == 0u) bt_ble_event_ = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, bt_ble_event_);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "btm:u") == 0 ||
            std::strcmp(handle_name_[slot], "btm:u:core") == 0) {
            const bool is_core = (std::strcmp(handle_name_[slot], "btm:u:core") == 0) ||
                                 (is_domain && dom_kind == DomainObjKind::BtmUserCore);
            if (!is_core && cmd_id == 0) { // IBtmUser::GetCore
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::BtmUserCore);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "btm:u:core", 11);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_core && (cmd_id == 0 || cmd_id == 17 || cmd_id == 26 || cmd_id == 33)) {
                // AcquireBleScanEvent / Connection / ServiceDiscovery / MtuConfig
                if (btm_ble_event_ == 0u) btm_ble_event_ = AllocEventHandle();
                const uint32_t out_valid[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out_valid, 2, is_domain, 0, btm_ble_event_);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "nfp:", 4) == 0) {
            // Horizon nfp:user / nfp:sys / nfp:dbg: IUserManager -> IUser
            if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 0) {
                ReplyDomainObj(tls, DomainObjKind::NfpUser);
                return kResultSuccess;
            }
            if (!is_domain && std::strcmp(handle_name_[slot], "nfp:iuser") != 0 && cmd_id == 0) {
                const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "nfp:iuser", 10);
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                return kResultSuccess;
            }
            if (cmd_id == 17 || cmd_id == 18 || cmd_id == 23) {
                // AttachActivateEvent / AttachDeactivateEvent / AttachAvailabilityChangeEvent -> copy event handle
                uint32_t& ev = (cmd_id == 17) ? nfp_activate_ev_
                             : (cmd_id == 18) ? nfp_deactivate_ev_ : nfp_avail_ev_;
                if (ev == 0u) ev = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 19) { // GetState -> Initialized (1)
                const uint32_t st[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, st, 2, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (std::strncmp(handle_name_[slot], "bsd:", 4) == 0) {
            if (cmd_id == 41) { // CreateNoSfEventFdPair -> 3 pairs (6 copy event handles) + {ret=0, errno=0}
                const uint32_t ev0 = AllocEventHandle();
                const uint32_t ev1 = AllocEventHandle();
                const uint32_t ev2 = AllocEventHandle();
                const uint32_t copy_hs[6] = {ev0, ev0, ev1, ev1, ev2, ev2};
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponseMultiCopy(tls, kResultSuccess, out, 2, is_domain, copy_hs, 6);
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 3 || cmd_id == 31 || cmd_id == 39) {
                // Socket / SocketExempt / EventFd / NoSfEventFd (20.0.0+)
                const int32_t fd = bsd_next_fd_;
                bsd_next_fd_ = (bsd_next_fd_ >= 120) ? 1 : (bsd_next_fd_ + 1);
                if (fd >= 0 && fd < 128) {
                    bsd_fd_flags_[fd] = 0u;
                    bsd_nonblock_[fd] = false;
                    if (cmd_id == 2 || cmd_id == 3) {
                        bsd_sock_type_[fd] = args[1];
                        bsd_sock_proto_[fd] = args[2];
                    } else {
                        bsd_sock_type_[fd] = 0u;
                        bsd_sock_proto_[fd] = 0u;
                    }
                }
                const uint32_t out[2] = {static_cast<uint32_t>(fd), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            const uint32_t bsd_num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t bsd_c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t bsd_num_c = (bsd_c_flags == 2u) ? 1u : ((bsd_c_flags >= 3u) ? (bsd_c_flags - 2u) : 0u);
            if (cmd_id == 17 || (cmd_id == 20 && (bsd_num_b > 0u || bsd_num_c > 0u))) {
                // GetSockOpt(fd, level, optname) -> {ret, errno, optlen} + out buf
                const int32_t fd = static_cast<int32_t>(args[0]);
                const uint32_t level = args[1];
                const uint32_t optname = args[2];
                uint32_t optval = 0u;
                uint32_t optlen = 4u;
                if (level == 0xFFFFu && optname == 0x1008u) { // SOL_SOCKET, SO_TYPE
                    optval = (fd >= 0 && fd < 128 && bsd_sock_type_[fd] != 0u) ? bsd_sock_type_[fd] : 1u;
                } else if (level == 0xFFFFu && (optname == 0x1029u || optname == 0x100Bu)) { // SO_PROTOCOL
                    if (fd >= 0 && fd < 128 && bsd_sock_proto_[fd] != 0u) {
                        optval = bsd_sock_proto_[fd];
                    } else if (fd >= 0 && fd < 128 && bsd_sock_type_[fd] == 2u) {
                        optval = 17u; // IPPROTO_UDP
                    } else {
                        optval = 6u; // IPPROTO_TCP
                    }
                }
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                if ((bsd_num_b > 0u || bsd_num_c > 0u) && fastmem_base_ != nullptr) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    uint64_t b_addr = 0, b_sz = 0;
                    if (bsd_num_b > 0u) {
                        const uint32_t bw = dw + num_x * 2u + num_a * 3u;
                        const uint32_t w0 = tls[bw], w1 = tls[bw + 1], w2 = tls[bw + 2];
                        b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((b_addr == 0 || b_sz == 0) && bsd_num_c > 0u) {
                        const uint32_t data_words = tls[1] & 0x3FFu;
                        const uint32_t cw = dw + num_x * 2u + (num_a + bsd_num_b + num_w) * 3u + data_words;
                        if (cw + 2u <= 64u) {
                            const uint32_t w0 = tls[cw], w1 = tls[cw + 1];
                            b_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                            b_sz = (w1 >> 16) & 0xFFFFu;
                        }
                    }
                    if (b_addr >= 0x100000ull && b_addr <= memory::kFastmemSize &&
                        b_sz <= memory::kFastmemSize - b_addr && b_sz >= 4ull) {
                        std::memcpy(fastmem_base_ + b_addr, &optval, 4);
                        optlen = 4u;
                    }
                }
                const uint32_t out[3] = {0u, 0u, optlen};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 18) { // Listen(fd, backlog)
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 20) { // Fcntl(fd, cmd, arg) when no recv buffer is attached
                const int32_t fd = static_cast<int32_t>(args[0]);
                const uint32_t fcmd = args[1];
                const uint32_t farg = args[2];
                constexpr uint32_t kFlagONonblock = 0x800u;
                uint32_t ret = 0u;
                if (fd >= 0 && fd < 128) {
                    if (fcmd == 3u) { // F_GETFL
                        ret = bsd_fd_flags_[fd];
                    } else if (fcmd == 4u) { // F_SETFL
                        bsd_fd_flags_[fd] = farg;
                        bsd_nonblock_[fd] = (farg & kFlagONonblock) != 0u;
                    }
                }
                const uint32_t out[2] = {ret, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 21 || cmd_id == 22) { // SetSockOpt / Shutdown
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 27) { // DuplicateSocket -> EINVAL on bsd:u
                const uint32_t out[2] = {0xFFFFFFFFu, 22u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 42 || cmd_id == 43) { // SendMMsgNoMem / RecvMMsgNoMem (21.0.0+)
                int32_t fd = -1;
                uint32_t req_flags = 0u;
                uint32_t per_msg_flags = 0u;
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                if ((num_a > 0 || num_x > 0) && fastmem_base_ != nullptr) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    uint64_t a_addr = 0, a_sz = 0;
                    if (num_a > 0) {
                        const uint32_t aw = dw + num_x * 2u;
                        const uint32_t w0 = tls[aw], w1 = tls[aw + 1], w2 = tls[aw + 2];
                        a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((a_addr == 0 || a_sz == 0) && num_x > 0) {
                        const uint32_t w0 = tls[dw], w1 = tls[dw + 1];
                        a_sz = (w0 >> 16) & 0xFFFFu;
                        a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    }
                    if (a_addr >= 0x100000ull && a_addr <= memory::kFastmemSize &&
                        a_sz <= memory::kFastmemSize - a_addr && a_sz >= 4ull) {
                        std::memcpy(&fd, fastmem_base_ + a_addr, 4);
                        if (a_sz >= 12ull) {
                            std::memcpy(&req_flags, fastmem_base_ + a_addr + 8u, 4);
                        }
                        if (a_sz >= 0x38ull) {
                            std::memcpy(&per_msg_flags, fastmem_base_ + a_addr + 12u + 0x28u, 4);
                        }
                    }
                }
                const bool lb = (fd >= 0 && fd < 64 && ((bsd_loopback_mask_ >> fd) & 1ull) != 0ull);
                const bool nonblock = (fd >= 0 && fd < 128 && bsd_nonblock_[fd]) ||
                                      ((req_flags & 0x80u) != 0u) || ((per_msg_flags & 0x80u) != 0u);
                uint32_t out[9]{}; // { ret, errno, msg_lens[7] }
                if (cmd_id == 42 && lb) {
                    pthread_mutex_lock(&bsd_mtx_);
                    ++bsd_write_epoch_;
                    pthread_cond_broadcast(&bsd_cv_);
                    pthread_mutex_unlock(&bsd_mtx_);
                    out[0] = 1u;
                    out[1] = 0u;
                } else {
                    out[0] = 0xFFFFFFFFu;
                    out[1] = (cmd_id == 43 && (lb || nonblock)) ? 35u : 57u; // EAGAIN on loopback/MSG_DONTWAIT, ENOTCONN offline
                }
                WriteCmifResponse(tls, kResultSuccess, 0, out, 9, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 24) { // Write (e.g. eventfd wakeup)
                pthread_mutex_lock(&bsd_mtx_);
                ++bsd_write_epoch_;
                pthread_cond_broadcast(&bsd_cv_);
                pthread_mutex_unlock(&bsd_mtx_);
                const uint32_t out[2] = {8u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 12 || cmd_id == 15 || cmd_id == 16) { // Accept / GetPeerName / GetSockName
                const int32_t fd = (cmd_id == 12) ? bsd_next_fd_ : static_cast<int32_t>(args[0]);
                if (cmd_id == 12) {
                    bsd_next_fd_ = (bsd_next_fd_ >= 120) ? 1 : (bsd_next_fd_ + 1);
                    if (fd >= 0 && fd < 64) bsd_loopback_mask_ |= (1ull << fd);
                }
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags >= 2u) ? (c_flags - 2u) : 0u;
                if ((num_b > 0 || num_c > 0) && fastmem_base_ != nullptr) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    uint64_t b_addr = 0, b_sz = 0;
                    if (num_b > 0) {
                        const uint32_t bw = dw + num_x * 2u + num_a * 3u;
                        const uint32_t w0 = tls[bw], w1 = tls[bw + 1], w2 = tls[bw + 2];
                        b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((b_addr == 0 || b_sz == 0) && num_c > 0) {
                        const uint32_t data_words = tls[1] & 0x3FFu;
                        const uint32_t cw = dw + num_x * 2u + (num_a + num_b + num_w) * 3u + data_words;
                        if (cw + 2u <= 64u) {
                            const uint32_t w0 = tls[cw], w1 = tls[cw + 1];
                            b_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                            b_sz = (w1 >> 16) & 0xFFFFu;
                        }
                    }
                    if (b_addr >= 0x100000ull && b_addr + 16ull <= 0x4000000000ull && b_sz >= 16ull) {
                        uint8_t sa[16]{};
                        const uint16_t port = static_cast<uint16_t>(49152u + (static_cast<uint32_t>(fd) & 0x3FFu));
                        sa[0] = 16u; sa[1] = 2u; // sin_len=16, AF_INET=2
                        sa[2] = static_cast<uint8_t>(port >> 8);
                        sa[3] = static_cast<uint8_t>(port & 0xFFu);
                        sa[4] = 127u; sa[5] = 0u; sa[6] = 0u; sa[7] = 1u; // 127.0.0.1
                        std::memcpy(fastmem_base_ + b_addr, sa, 16);
                    }
                }
                const uint32_t out[3] = {(cmd_id == 12) ? static_cast<uint32_t>(fd) : 0u, 0u, 16u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 13 || cmd_id == 14) { // Bind / Connect(fd, sockaddr)
                const int32_t fd = static_cast<int32_t>(args[0]);
                bool is_loopback = false;
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                if ((num_a > 0 || num_x > 0) && fastmem_base_ != nullptr) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    const uint32_t dw_x = dw;
                    uint64_t a_addr = 0, a_sz = 0;
                    if (num_a > 0) {
                        const uint32_t aw = dw_x + num_x * 2u;
                        const uint32_t w0 = tls[aw], w1 = tls[aw + 1], w2 = tls[aw + 2];
                        a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                    if ((a_addr == 0 || a_sz == 0) && num_x > 0) {
                        const uint32_t w0 = tls[dw_x], w1 = tls[dw_x + 1];
                        a_sz = (w0 >> 16) & 0xFFFFu;
                        a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                 (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    }
                    if (a_addr >= 0x100000ull && a_addr + 8ull <= 0x4000000000ull && a_sz >= 8ull) {
                        uint8_t sa[8]{};
                        std::memcpy(sa, fastmem_base_ + a_addr, 8);
                        if ((sa[1] == 2u || sa[0] == 2u) &&
                            (sa[4] == 127u || (sa[4] == 0u && sa[5] == 0u && sa[6] == 0u && sa[7] == 0u))) {
                            is_loopback = true;
                        }
                    }
                }
                if (cmd_id == 13) {
                    if (is_loopback && fd >= 0 && fd < 64) bsd_loopback_mask_ |= (1ull << fd);
                    const uint32_t out[2] = {0u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                } else if (is_loopback) {
                    if (fd >= 0 && fd < 64) bsd_loopback_mask_ |= (1ull << fd);
                    const uint32_t out[2] = {0u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                } else {
                    const uint32_t out[2] = {0xFFFFFFFFu, 51u}; // -1, ENETUNREACH
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                }
                return kResultSuccess;
            }
            if (cmd_id == 8 || cmd_id == 9) { // Recv / RecvFrom
                const int32_t fd = static_cast<int32_t>(args[0]);
                const bool lb = (fd >= 0 && fd < 64 && ((bsd_loopback_mask_ >> fd) & 1ull) != 0ull);
                const uint32_t out[3] = {0xFFFFFFFFu, lb ? 35u : 57u, 0u}; // EAGAIN on loopback, ENOTCONN offline
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 10 || cmd_id == 11) { // Send / SendTo
                const int32_t fd = static_cast<int32_t>(args[0]);
                const bool lb = (fd >= 0 && fd < 64 && ((bsd_loopback_mask_ >> fd) & 1ull) != 0ull);
                if (lb) {
                    pthread_mutex_lock(&bsd_mtx_);
                    ++bsd_write_epoch_;
                    pthread_cond_broadcast(&bsd_cv_);
                    pthread_mutex_unlock(&bsd_mtx_);
                    const uint32_t out[2] = {1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                } else {
                    const uint32_t out[2] = {0xFFFFFFFFu, 57u}; // -1, ENOTCONN
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                }
                return kResultSuccess;
            }
            if (cmd_id == 23 || cmd_id == 26) { // ShutdownAllSockets / Close
                if (cmd_id == 26) {
                    const int32_t fd = static_cast<int32_t>(args[0]);
                    if (fd >= 0 && fd < 64) bsd_loopback_mask_ &= ~(1ull << fd);
                } else {
                    bsd_loopback_mask_ = 0;
                }
                pthread_mutex_lock(&bsd_mtx_);
                ++bsd_close_epoch_;
                pthread_cond_broadcast(&bsd_cv_);
                pthread_mutex_unlock(&bsd_mtx_);
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            // Capture both epochs before dropping IPC ownership. A write or
            // close racing the pause must be delivered once after resume.
            // Nothing is written to the guest before this wait returns, so a
            // checkpoint of a parked caller holds the unanswered request and
            // the restored thread issues it again.
            auto wait_bsd = [&](int64_t timeout_ns) {
                pthread_mutex_lock(&bsd_mtx_);
                BsdWaitStart start{bsd_write_epoch_, bsd_close_epoch_};
                pthread_mutex_unlock(&ipc_mtx_);
                auto* kernel = caller_state ? kern_ : nullptr;
                uint64_t deadline = kernel ? kernel->GuestDeadline(timeout_ns)
                    : timeout_ns < 0 ? uint64_t(INT64_MAX) : platform::NowNs() + uint64_t(timeout_ns);
                // A reissued request keeps the deadline and the pending wake it was saved with.
                if (kernel) kernel->TakeLoadedBsdWait(*caller_state, deadline, start);
                while (!bsd_shutdown_ && bsd_write_epoch_ == start.write && bsd_close_epoch_ == start.close) {
                    if (kernel && kernel->StopRequested()) break;
                    if (kernel && kernel->Pausing()) {
                        // Park releases bsd_mtx_ before acknowledging the pause.
                        kernel->Park(*caller_state, Microkernel::WaitSite::Bsd, deadline, &bsd_mtx_,
                                     nullptr, nullptr, &start);
                        continue;
                    }
                    if (timeout_ns < 0) {
                        pthread_cond_wait(&bsd_cv_, &bsd_mtx_);
                        continue;
                    }
                    const uint64_t now = kernel ? GuestNowNs() : platform::NowNs();
                    if (now >= deadline) break;
                    const uint64_t wait_ns = kernel ? kernel->HostDuration(deadline - now) : deadline - now;
                    struct timespec ts{};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    ts.tv_nsec += static_cast<long>(wait_ns);
                    ts.tv_sec += ts.tv_nsec / 1'000'000'000L;
                    ts.tv_nsec %= 1'000'000'000L;
                    if (pthread_cond_timedwait(&bsd_cv_, &bsd_mtx_, &ts) != 0) break;
                }
                const bool wrote = bsd_write_epoch_ != start.write;
                pthread_mutex_unlock(&bsd_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                return wrote;
            };
            if (cmd_id == 5) { // Select(nfds, pad, timeval{sec, usec}, timeout_is_null)
                const int32_t nfds = static_cast<int32_t>(args[0]);
                const int64_t t_sec = static_cast<int64_t>(
                    static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32));
                const int64_t t_usec = static_cast<int64_t>(
                    static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32));
                const bool timeout_is_null = (args[6] & 0xFFu) != 0u;
                if (nfds < 0 || (!timeout_is_null && (t_sec < 0 || t_usec < 0 || t_usec >= 1'000'000))) {
                    const uint32_t out[2] = {0xFFFFFFFFu, 22u}; // -1, EINVAL
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                    return kResultSuccess;
                }
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint64_t b_addrs[3]{}, b_szs[3]{};
                if (num_b > 0) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    dw += num_x * 2u + num_a * 3u;
                    const uint32_t nb = num_b < 3u ? num_b : 3u;
                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        const uint32_t w0 = tls[dw + bi * 3u];
                        const uint32_t w1 = tls[dw + bi * 3u + 1u];
                        const uint32_t w2 = tls[dw + bi * 3u + 2u];
                        b_szs[bi] = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                        b_addrs[bi] = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                      (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    }
                }
                const bool wait_forever = timeout_is_null || (t_sec > INT32_MAX);
                const bool should_sleep = wait_forever || t_sec > 0 || t_usec > 0;
                int32_t ret = 0;
                uint32_t ready_rd_fd = UINT32_MAX;
                if (should_sleep) {
                    const bool woke_write = wait_bsd(wait_forever ? -1 :
                        std::min<int64_t>(t_sec * 1'000'000'000ll + t_usec * 1'000ll, 1'000'000'000ll));
                    if (woke_write && nfds > 0 && b_addrs[0] >= 0x100000ull &&
                        b_addrs[0] + b_szs[0] <= 0x4000000000ull && b_szs[0] >= 8ull) {
                        uint64_t rd_mask = 0ull;
                        std::memcpy(&rd_mask, fastmem_base_ + b_addrs[0], 8);
                        const uint64_t hit = rd_mask & bsd_loopback_mask_;
                        if (hit != 0ull) {
                            ready_rd_fd = static_cast<uint32_t>(__builtin_ctzll(hit));
                            ret = 1;
                        }
                    }
                }
                const uint64_t set_bytes = ((static_cast<uint64_t>(nfds) + 63ull) / 64ull) * 8ull;
                for (uint32_t bi = 0; bi < 3u; ++bi) {
                    if (b_addrs[bi] >= 0x100000ull && b_szs[bi] > 0ull &&
                        b_addrs[bi] + b_szs[bi] <= 0x4000000000ull) {
                        const size_t clr = static_cast<size_t>(b_szs[bi] < set_bytes ? b_szs[bi] : set_bytes);
                        if (clr > 0u) std::memset(fastmem_base_ + b_addrs[bi], 0, clr);
                    }
                }
                if (ret == 1 && ready_rd_fd < 64u && b_addrs[0] >= 0x100000ull && b_szs[0] >= 8ull &&
                    b_addrs[0] + 8ull <= 0x4000000000ull) {
                    const uint64_t out_mask = 1ull << ready_rd_fd;
                    std::memcpy(fastmem_base_ + b_addrs[0], &out_mask, 8);
                }
                const uint32_t out[2] = {static_cast<uint32_t>(ret), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 6) { // Poll(nfds, timeout_ms)
                const int32_t nfds = static_cast<int32_t>(args[0]);
                const int32_t timeout_ms = static_cast<int32_t>(args[1]);
                uint64_t b_addr = 0, b_sz = 0;
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                if (num_b > 0) {
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    dw += num_x * 2u + num_a * 3u;
                    const uint32_t w0 = tls[dw], w1 = tls[dw + 1], w2 = tls[dw + 2];
                    b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                int32_t ret = 0;
                uint32_t bsd_errno = 0;
                if (timeout_ms != 0) {
                    const bool woke_write = wait_bsd(timeout_ms < 0 ? -1 :
                        std::min<int64_t>(timeout_ms, 1000) * 1'000'000ll);
                    if (woke_write && nfds > 0 && b_addr >= 0x100000ull &&
                        b_addr + 8ull <= 0x4000000000ull && b_sz >= 8ull) {
                        uint16_t revents = 1u; // POLLIN
                        std::memcpy(fastmem_base_ + b_addr + 6, &revents, 2);
                        ret = 1;
                    }
                }
                const uint32_t out[2] = {static_cast<uint32_t>(ret), bsd_errno};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "ntc") == 0 ||
            std::strcmp(handle_name_[slot], "ntc:task") == 0) {
            const bool is_task = (std::strcmp(handle_name_[slot], "ntc:task") == 0) ||
                                 (is_domain && dom_kind == DomainObjKind::NtcTask);
            if (!is_task && cmd_id == 0) { // OpenEnsureNetworkClockAvailabilityService
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::NtcTask);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "ntc:task", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_task) {
                if (cmd_id == 1) { // GetFinishNotificationEvent -> signaled copy event handle
                    const uint32_t ev = next_event_handle_++;
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                    return kResultSuccess;
                }
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (std::strncmp(handle_name_[slot], "nifm:", 5) == 0) {
            constexpr uint64_t kResultNoInternet = (300ull << 9) | 110ull;
            const bool is_gen = (std::strcmp(handle_name_[slot], "nifm:gen") == 0) ||
                                (is_domain && dom_kind == DomainObjKind::NifmGeneral);
            const bool is_req = (std::strcmp(handle_name_[slot], "nifm:req") == 0) ||
                                (is_domain && dom_kind == DomainObjKind::NifmRequest);
            if (!is_gen && !is_req && (cmd_id == 4 || cmd_id == 5)) { // CreateGeneralService*
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::NifmGeneral);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "nifm:gen", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (is_gen) {
                if (cmd_id == 1) { // GetClientId
                    const uint32_t out[2] = {1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 4) { // CreateRequest -> IRequest
                    if (is_domain) {
                        const uint32_t req_id = AllocDomainObj(DomainObjKind::NifmRequest);
                        if (req_id < 2u || req_id >= kMaxDomainObjs) {
                            WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                            return kResultSuccess;
                        }
                        nifm_requests_[req_id] = {};
                        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, req_id);
                    } else {
                        const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
                        if (sub_h != 0) {
                            std::memcpy(handle_name_[sub_h - 0x10000u], "nifm:req", 9);
                            nifm_requests_[sub_h] = {};
                        }
                        WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                    }
                    return kResultSuccess;
                }
                if (cmd_id == 5 || cmd_id == 12 || cmd_id == 15 || cmd_id == 18) {
                    // GetCurrentNetworkProfile / GetCurrentIpAddress / GetCurrentIpConfigInfo / GetInternetConnectionStatus
                    WriteCmifResponse(tls, kResultNoInternet, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 20 || cmd_id == 21) { // IsEthernetCommunicationEnabled / IsAnyInternetRequestAccepted -> false
                    const uint32_t out[2] = {0u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                    return kResultSuccess;
                }
                const uint32_t zero[4] = {0u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
                return kResultSuccess;
            }
            if (is_req) {
                constexpr uint64_t kResultPendingConnection = (111ull << 9) | 110ull;
                constexpr uint64_t kResultNetCommDisabled = (1111ull << 9) | 110ull;
                auto& req = nifm_requests_[is_domain ? in_dom_obj_id : session_handle];
                if (cmd_id == 0) { // GetRequestState: 1=NotSubmitted/Invalid, 2=OnHold, 3=Accepted
                    const uint32_t st[2] = {req.state, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, st, 2, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 1) { // GetResult
                    uint64_t res = kResultSuccess;
                    if (req.state == 1u) { // NotSubmitted / Invalid (offline)
                        res = kResultNetCommDisabled;
                    } else if (req.state == 2u) { // OnHold -> fail offline back to Invalid(1)
                        req.state = 1u;
                        req.failed_after_submit = true;
                        if (req.ev0 != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, req.ev0);
                        res = kResultPendingConnection;
                    }
                    WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 2) { // GetSystemEventReadableHandles -> 2 copy event handles
                    if (req.ev0 == 0) { req.ev0 = AllocEventHandle(); TagEventName(req.ev0, "nifm:ev0"); }
                    if (req.ev1 == 0) { req.ev1 = AllocEventHandle(); TagEventName(req.ev1, "nifm:ev1"); }
                    if (req.state != 1u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, req.ev0);
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, req.ev0, req.ev1);
                    return kResultSuccess;
                }
                if (cmd_id == 3) { // Cancel
                    req.state = 1u;
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 4) { // Submit -> OnHold(2) & signal state event
                    if (req.state == 1u) {
                        req.state = 2u;
                        if (req.ev0 != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, req.ev0);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (cmd_id == 21) { // GetAppletInfo -> clean empty info
                    uint64_t out_va = 0, out_sz = 0;
                    if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                        out_va >= 0x100000ull && out_va <= memory::kFastmemSize && out_sz <= memory::kFastmemSize - out_va &&
                        out_sz > 0) {
                        std::memset(fastmem_base_ + out_va, 0, static_cast<size_t>(out_sz));
                        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, static_cast<size_t>(out_sz));
                    }
                    const uint32_t zero4[4] = {0u, 0u, 0u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, zero4, 4, is_domain);
                    return kResultSuccess;
                }
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (is_domain && std::strcmp(handle_name_[slot], "chat:u") == 0) {
            // NX2 chat:u service: cmds 0/1 open a ChatSession; cmds 2..4 open helper interfaces;
            // cmd 11 (GetRoomInfo) fills a zeroed RoomInfo buffer without allocating a domain object;
            // session cmds 1..4 return system events (never signalled outside an active chat room).
            if (dom_kind == DomainObjKind::Root && (cmd_id == 0 || cmd_id == 1)) {
                ReplyDomainObj(tls, DomainObjKind::ChatSession);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && (cmd_id == 2 || cmd_id == 3 || cmd_id == 4)) {
                ReplyDomainObj(tls, DomainObjKind::Generic);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::Root && cmd_id == 11) {
                uint64_t rva = 0, rsz = 0;
                if (GetCmifRecvBuffer(tls, 0, &rva, &rsz) && fastmem_base_ != nullptr && rsz > 0u) {
                    const size_t n = std::min<size_t>(static_cast<size_t>(rsz), 4096u);
                    std::memset(fastmem_base_ + rva, 0, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), rva, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (dom_kind == DomainObjKind::ChatSession && cmd_id >= 1 && cmd_id <= 4) {
                uint32_t& ev = chat_session_events_[cmd_id - 1];
                if (ev == 0) ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, ev);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "lm") == 0 && cmd_id == 0) {
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            uint64_t p_addr = 0, p_sz = 0;
            if (num_x > 0) {
                const uint32_t w0 = tls[dw], w1 = tls[dw + 1];
                p_sz = (w0 >> 16) & 0xFFFFu;
                p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            } else if (num_a > 0) {
                const uint32_t w0 = tls[dw], w1 = tls[dw + 1], w2 = tls[dw + 2];
                p_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if (p_addr >= 0x8000000ull && p_addr < 0x4000000000ull && p_sz > 24 && p_sz < 4096) {
                char msg[256]{};
                size_t mlen = 0;
                const uint8_t* p = fastmem_base_ + p_addr;
                for (size_t k = 24; k < p_sz && mlen + 1 < sizeof(msg); ++k) {
                    if (p[k] >= 0x20 && p[k] < 0x7F) msg[mlen++] = static_cast<char>(p[k]);
                    else if (mlen > 0 && msg[mlen - 1] != ' ') msg[mlen++] = ' ';
                }
                if (mlen > 0) platform::Log("lm: %s", msg);
            }
            if (is_domain && in_dom_obj_id > 1u) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
        }
        {
            uint64_t hwopus_res = kResultSuccess;
            if (HandleHwOpusRequest(session_handle, slot, in_dom_obj_id, tls, sfci_pos, cmd_id, args,
                                    is_domain, dom_kind, &hwopus_res)) {
                return hwopus_res;
            }
        }
        if (!is_domain && std::strcmp(handle_name_[slot], "nx2:camera") == 0) {
            // nn::camera::sdk context (gsv 602):
            // cmd 3 OpenCamera(name[16]) -> u64 camera_id (0)
            // cmd 21 GetCameraEvent(u64 id) -> copy event handle (never signalled)
            // cmd 29 CheckImagePreference -> Success
            if (cmd_id == 3) {
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
                return kResultSuccess;
            }
            if (cmd_id == 21) {
                if (nx2_camera_event_ == 0u) { nx2_camera_event_ = next_event_handle_++; TagEventName(nx2_camera_event_, "nx2:cam"); }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false, 0, nx2_camera_event_);
                return kResultSuccess;
            }
            if (cmd_id != 12 && cmd_id != 18 && cmd_id != 19) {
                // Avoid returning sub-session handles on polled cmds (leaks handle slots at ~60 Hz).
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
                return kResultSuccess;
            }
        }
        if (is_domain) {
            ReplyDomainObj(tls, DomainObjKind::Generic);
        } else {
            const uint32_t sub_h = AllocHandle(ServiceKind::GenericStub);
            if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], handle_name_[slot], 16);
            WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
        }
        return kResultSuccess;
    return kResultSuccess;
}

} // namespace mariachii::kernel
