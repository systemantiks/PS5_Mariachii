// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit.h"
#include "gpu/stage1_front.h"
#include "gpu/ubo_ring.h"
#include "kernel/ipc_hle.h"
#include "kernel/microkernel.h"
#include "memory/guest_memory.h"
#include "src/live_state_backend.h"
#include "src/quick_transaction.h"
#include "state/audio_state.h"
#include "state/fs_state.h"
#include "state/ipc_state.h"
#include "ui/quick_store.h"
#include "ui/save_store.h"
#include "display_handoff_test.h"

#ifdef MARIACHII_SAVE_FAULT_TEST
#include "memory/scene_residency.h"
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>
#endif

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mariachii;

#ifdef MARIACHII_SAVE_FAULT_TEST
// Active only for a named disposable file, before creating any guest threads.
namespace {
enum class FileFault { Rename, ExitAfterRename, Sync, CreateDuringSync, NoSpace, ShortWrite, ExitDuringWrite };
struct FileFailure {
    FileFault operation;
    std::string path;
    int remaining = 1;
    FileFailure* then = nullptr;
    bool Matches(int fd) const {
        char link[64]{}, actual[1024]{};
        std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
        const auto n = ::readlink(link, actual, sizeof(actual) - 1);
        return n > 0 && (path == actual || (operation == FileFault::ExitDuringWrite && path + ".new" == actual));
    }
};
FileFailure* failure = nullptr;
std::atomic<int> fail_thread_start{0};
pthread_t preparing_thread{};
// Count actual calls on the restore thread. Residency telemetry counts
// logical pages, even when the allocator writes a contiguous run.
struct SwapWrites {
    int fd = -1;
    pthread_t owner{};
    bool fail_tail = false;
    size_t calls = 0;
    size_t bytes[2]{};
};
std::atomic<SwapWrites*> swap_writes{nullptr};
} // namespace

extern "C" int __real_rename(const char*, const char*);
extern "C" int __real_fsync(int);
extern "C" ssize_t __real_write(int, const void*, size_t);
extern "C" ssize_t __real_pwrite(int, const void*, size_t, off_t);
extern "C" ssize_t __wrap_pwrite(int fd, const void* data, size_t size, off_t offset) {
    auto* trace = swap_writes.load(std::memory_order_acquire);
    if (trace && trace->fd == fd && pthread_equal(trace->owner, pthread_self())) {
        const size_t call = trace->calls++;
        if (call < 2) trace->bytes[call] = size;
        if (trace->fail_tail && call) {
            errno = ENOSPC;
            return -1;
        }
    }
    return __real_pwrite(fd, data, size, offset);
}
extern "C" int __real_pthread_create(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
extern "C" int __wrap_pthread_create(pthread_t* id, const pthread_attr_t* attr,
                                     void* (*entry)(void*), void* user) {
    if (fail_thread_start.load(std::memory_order_acquire) > 0 &&
        pthread_equal(pthread_self(), preparing_thread) && fail_thread_start.fetch_sub(1) == 1)
        return EAGAIN;
    return __real_pthread_create(id, attr, entry, user);
}
extern "C" int __wrap_rename(const char* from, const char* to) {
    if (failure && failure->operation == FileFault::Rename && failure->path == from &&
        failure->remaining > 0 && --failure->remaining == 0) {
        failure = failure->then;
        errno = EIO;
        return -1;
    }
    const int rc = __real_rename(from, to);
    if (!rc && failure && failure->operation == FileFault::ExitAfterRename &&
        failure->path == from) _exit(86);
    return rc;
}
extern "C" int __wrap_fsync(int fd) {
    if (failure && failure->operation == FileFault::Sync && failure->Matches(fd) &&
        failure->remaining > 0 && --failure->remaining == 0) {
        failure = failure->then;
        errno = EIO;
        return -1;
    }
    if (failure && failure->operation == FileFault::CreateDuringSync && failure->Matches(fd) &&
        failure->remaining > 0 && --failure->remaining == 0) {
        const int competing = ::openat(fd, "resume.sol", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (competing < 0) return -1;
        const bool wrote = __real_write(competing, "different", 9) == 9;
        if (::close(competing) || !wrote) return -1;
    }
    return __real_fsync(fd);
}
extern "C" ssize_t __wrap_write(int fd, const void* bytes, size_t n) {
    if (failure && failure->operation == FileFault::ExitDuringWrite && failure->Matches(fd) && n > 1) {
        _exit(__real_write(fd, bytes, n / 2) == ssize_t(n / 2) ? 86 : 87);
    }
    if (failure && (failure->operation == FileFault::NoSpace || failure->operation == FileFault::ShortWrite) &&
        failure->Matches(fd) && failure->remaining > 0 && --failure->remaining == 0) {
        if (failure->operation == FileFault::ShortWrite && n > 1) return __real_write(fd, bytes, n / 2);
        errno = ENOSPC;
        return -1;
    }
    return __real_write(fd, bytes, n);
}
#endif

#define CHECK(cond)                                                                                 \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "live_state_backend_test FAIL at line %d: %s\n", __LINE__, #cond); \
            return 1;                                                                               \
        }                                                                                           \
    } while (0)

#ifdef MARIACHII_SAVE_FAULT_TEST
namespace mariachii::memory {
// Seed the source through the same host-only seam as the residency harness.
// The checkpoint then has to reconstruct every slot in a fresh allocator.
struct GuestResidencyTest {
    static int SwapFd(GuestMemory& mem) {
        for (int i = 0; i < 1000 && !mem.swap_preallocated_.load(); ++i) ::usleep(1000);
        return mem.swap_preallocated_.load() ? mem.swap_fd_ : -1;
    }

    static int SeedSparse(GuestMemory& mem, size_t first, const std::vector<uint8_t>& data) {
        CHECK(mem.pack_thread_running_ && !mem.state_transfer_.load());
        mem.state_transfer_.store(1);
        struct Release {
            std::atomic<unsigned>& gate;
            ~Release() { gate.store(0); }
        } release{mem.state_transfer_};
        for (int i = 0; i < 2000 && mem.state_transfer_.load() != 2; ++i) ::usleep(1000);
        CHECK(mem.state_transfer_.load() == 2);
        for (size_t p = 0; p < data.size() / kUnitSize; p += 3) {
            const auto u = first + p;
            CHECK(mem.GetUnitState(u) == UnitState::Unbacked);
            const auto index = mem.AllocPackedSlot();
            const auto block = mem.AllocSwapBlock();
            CHECK(index != UINT32_MAX && block != GuestMemory::kFlexSlabMalloc);
            CHECK(mem.WriteSwap(block, u, data.data() + p * kUnitSize));
            auto& slot = mem.packed_slots_[index];
            slot.slab_idx = block;
            slot.size = GuestMemory::kSwapSizeMarker;
            mem.InitSlotMetaRef1(index);
            slot.state.store(1);
            ++mem.packed_swap_units_;
            ++mem.live_uncomp_swap_units_;
            ++mem.packed_units_;
            ++mem.total_packed_units_;
            mem.unit_table_[u].store((uint64_t(index) << GuestMemory::kPhysShift) | uint64_t(UnitState::Packed));
        }
        return 0;
    }
};
} // namespace mariachii::memory
#endif

namespace {

// Compare names, empty directories and every byte, including adjacent profiles and titles.
std::map<std::string, std::string> SaveContents(const std::string& root) {
    std::map<std::string, std::string> files;
    for (const auto& item : fs::recursive_directory_iterator(root)) {
        const auto name = item.path().lexically_relative(root).string();
        if (item.is_directory()) {
            files[name + "/"] = {};
        } else {
            std::ifstream in(item.path(), std::ios::binary);
            files[name].assign(std::istreambuf_iterator<char>(in), {});
        }
    }
    return files;
}

// Include scratch files and journal entries so replacing even an identical
// slot or leaving a partial archive behind cannot pass as a read-only load.
using ArchiveInventory = std::map<std::string, ui::sol::handoff::FileVersion>;
ArchiveInventory QuickArchives(const ui::sol::Store& store) {
    ArchiveInventory versions;
    for (const auto& item : fs::recursive_directory_iterator(store.Directory())) {
        const auto key = item.path().lexically_relative(store.Directory()).string();
        if (key.find(".sol") != std::string::npos)
            versions.emplace(key, ui::sol::handoff::Version(item.path().string()));
    }
    return versions;
}

void SeedObsoleteArchives(const ui::sol::Store& store) {
    for (const char* name : {"pre_load.sol", "undo.sol", "pending_undo.sol", "pre_load.sol.part"})
        std::ofstream(store.Directory() + "/" + name) << "legacy " << name;
}

int TestRejectedInstall(const std::string& root) {
    using Store = ui::SaveStore;
    const state::Identity id{11, 22, 33};
    const auto archive = root + "/snapshot.sol";
    const auto profiles = root + "/profiles";
    fs::create_directories(profiles);
    for (const auto& sibling : {Store(profiles, 12), Store(profiles + "/other", 11)}) {
        fs::create_directories(sibling.LivePath());
        std::ofstream(sibling.LivePath() + "/preserve") << "unrelated";
    }
    Store store(profiles, 11);
    const auto& live = store.LivePath();
    fs::create_directories(profiles + "/backups/" + fs::path(live).filename().string());
    for (int saved = 0; saved < 3; ++saved) {
        fs::remove_all(live);
        if (saved) fs::create_directories(live);
        if (saved == 2) std::ofstream(live + "/first") << "old";
        state::Preview preview{123, 456, {}};
        {
            state::Archive out;
            CHECK(out.Create(archive, id, preview) && store.StateFiles(out) && out.Finish());
        }
        fs::create_directories(live + "/nested/empty");
        std::ofstream(live + "/new") << "later progress";
        std::ofstream(live + "/nested/other", std::ios::binary).write("x\0y", 3);
        const auto before = SaveContents(profiles);
        state::Archive in;
        CHECK(in.Open(archive, id, preview) && store.StateFiles(in) && in.Finish());
        // Restrict the backup writer only. The original tree is still in place on failure.
        const auto child = ::fork();
        CHECK(child >= 0);
        if (!child) {
            const rlimit limit{0, 0};
            if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR || ::setrlimit(RLIMIT_FSIZE, &limit)) _exit(2);
            if (store.InstallStateFiles()) _exit(3);
            (void)store.FinishStateFiles(false);
            _exit(0);
        }
        int status = 0;
        CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        CHECK(fs::exists(live + "/new"));
        CHECK(!fs::exists(live + ".previous"));
        CHECK(!fs::exists(live + ".incoming"));
        CHECK(SaveContents(profiles) == before);
        for (int restart = 0; restart < 2; ++restart) {
            Store boot(profiles, 11);
            CHECK(boot.Recover() == Store::Result::Ok);
            CHECK(SaveContents(profiles) == before);
        }
    }
    return 0;
}

int TestInterruptedSwap(const std::string& root) {
    using Store = ui::SaveStore;
    const auto profile = root + "/interrupted";
    Store store(profile, 11);
    const auto& live = store.LivePath();
    const auto stage = live + ".incoming";
    const auto old = live + ".previous";
    const auto saves = profile + "/save";
    fs::create_directories(saves);
    fs::create_directories(profile + "/backups/" + fs::path(live).filename().string());
    enum Phase { BeforePark, Parked, Installed, Uninstalling, Restored, Committed };
    for (int original = 0; original < 3; ++original) {
        for (auto phase : {BeforePark, Parked, Installed, Uninstalling, Restored, Committed}) {
            fs::remove_all(live);
            if (original) fs::create_directory(live);
            if (original == 2) std::ofstream(live + "/later") << "preserve";
            auto expected = SaveContents(saves);
            fs::create_directory(stage);
            std::ofstream(stage + "/snapshot") << "checkpoint";
            const auto marker = live + (original ? ".replacing" : ".creating");
            if (phase == BeforePark || phase == Parked) {
                fs::create_directory(marker);
                if (original && phase == Parked) fs::rename(live, old);
            } else {
                const auto child = ::fork();
                CHECK(child >= 0);
                if (!child) _exit(store.InstallStateFiles() ? 0 : 1);
                int status = 0;
                CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
                CHECK(fs::exists(live + "/snapshot"));
                if (phase == Uninstalling || phase == Restored) fs::rename(live, stage);
                if (phase == Restored && original) fs::rename(old, live);
                if (phase == Committed) {
                    fs::rename(marker, live + ".committed");
                    expected.clear();
                    const auto key = fs::path(live).filename().string() + "/";
                    expected[key] = {};
                    expected[key + "snapshot"] = "checkpoint";
                }
            }
            for (int boot = 0; boot < 2; ++boot) {
                const auto status = Store(profile, 11).Recover();
                CHECK(status == Store::Result::Ok || status == Store::Result::Recovered);
                CHECK(SaveContents(saves) == expected);
            }
        }
    }
    return 0;
}

#ifdef MARIACHII_SAVE_FAULT_TEST
int TestInterruptedSlotLoad(const std::string& root) {
    using Store = ui::SaveStore;
    enum Phase { Consumed, Parked, Installed, Committed, Uninstalling, Restored, SyncError, Stale };
    for (bool legacy : {false, true}) {
        for (auto phase : {Consumed, Parked, Installed, Committed, Uninstalling, Restored, SyncError, Stale}) {
            const auto profile = root + "/cut-" + std::to_string(legacy) + "-" + std::to_string(phase);
            Store store(profile, 11);
            const auto& live = store.LivePath();
            const auto marker = live + ".replacing";
            fs::create_directories(live);
            fs::create_directories(profile + "/backups/" + fs::path(live).filename().string());
            std::ofstream(live + "/progress") << "current B";
            auto expected = SaveContents(profile + "/save");
            fs::create_directory(live + ".incoming");
            std::ofstream(live + ".incoming/progress") << "saved A";
            ui::sol::Store menu;
            ui::sol::Menu model;
            CHECK(menu.Open(profile, 11, model, profile));
            const auto slot = menu.SlotPath(0);
            std::ofstream(slot) << "A";
            if (legacy) SeedObsoleteArchives(menu);
            const auto archives = SaveContents(menu.Directory());
            const auto versions = QuickArchives(menu);
            CHECK(menu.WritePendingLoad(slot));
            const auto child = ::fork();
            CHECK(child >= 0);
            if (!child) {
                std::string target;
                if (!menu.ConsumePendingLoad(target) || target != slot) _exit(1);
                if (phase == Consumed) _exit(86);
                FileFailure cut{FileFault::ExitAfterRename, phase == Installed ? live + ".incoming" : live};
                if (phase == Parked || phase == Installed) failure = &cut;
                if (!store.InstallStateFiles()) _exit(2);
                FileFailure commit{phase == Committed ? FileFault::ExitAfterRename : FileFault::Rename, marker};
                FileFailure sync{FileFault::Sync, profile + "/save"};
                if (phase == Stale)
                    std::ofstream(menu.Directory() + "/restoring") << "stale";
                else
                    failure = phase == SyncError ? &sync : &commit;
                if (store.FinishStateFiles(true, target)) _exit(3);
                if (failure) _exit(4);
                if (phase == Restored) cut.path = live + ".previous";
                if (phase == Uninstalling || phase == Restored) failure = &cut;
                if (!store.FinishStateFiles(false)) _exit(5);
                _exit(phase == SyncError || phase == Stale ? 86 : 6);
            }
            int status = 0;
            CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86);
            if (phase == Committed)
                expected[fs::path(live).filename().string() + "/progress"] = "saved A";
            for (int boot = 0; boot < 2; ++boot) {
                const auto result = Store(profile, 11).Recover();
                CHECK(result == Store::Result::Ok || result == Store::Result::Recovered);
                CHECK(SaveContents(profile + "/save") == expected);
                ui::sol::Store restart;
                CHECK(restart.Open(profile, 11, model, profile));
                CHECK(SaveContents(menu.Directory()) == archives && QuickArchives(restart) == versions);
            }
        }
    }
    return 0;
}

int TestArchiveReplace(const std::string& root) {
    const auto profile = root + "/archive-replace";
    const state::Identity id{11, 22, 33};
    fs::create_directory(profile);
    ui::sol::Menu menu;
    ui::sol::Store store;
    CHECK(store.Open(profile, id.title, menu, profile));
    const auto path = store.ResumePath(), dir = store.Directory();
    auto save = [&](uint32_t tag) {
        state::Archive out;
        return out.Create(path, id, {tag, 456, {}}) && out.Tag(tag) && out.Finish();
    };
    CHECK(save(1));
    const auto previous = SaveContents(dir);
    for (auto fail : {FileFailure{FileFault::Sync, dir}, FileFailure{FileFault::Sync, dir, 2},
                      FileFailure{FileFault::Sync, dir, 3}, FileFailure{FileFault::Sync, dir, 4},
                      FileFailure{FileFault::Sync, path + ".part"}, FileFailure{FileFault::Rename, path},
                      FileFailure{FileFault::Rename, path + ".part"},
                      FileFailure{FileFault::Rename, path + ".replacing"}}) {
        failure = &fail;
        const bool ok = save(2);
        failure = nullptr;
        CHECK(!ok && !fail.remaining);
        CHECK(SaveContents(dir) == previous);
        ui::sol::Store boot;
        CHECK(boot.Open(profile, id.title, menu, profile) && menu.resume.created == 1);
        CHECK(SaveContents(dir) == previous);
    }
    for (bool persistent : {false, true}) {
        FileFailure again{FileFault::Rename, path + ".committed"};
        FileFailure revert{FileFault::Rename, path + ".committed", 1, persistent ? &again : nullptr};
        FileFailure sync{FileFault::Sync, dir, 4, &revert};
        failure = &sync;
        const bool ok = save(2);
        failure = nullptr;
        CHECK(!ok && !sync.remaining && !revert.remaining);
        ui::sol::Store boot;
        if (persistent) {
            CHECK(!again.remaining);
            const auto blocked = SaveContents(dir);
            CHECK(boot.Open(profile, id.title, menu, profile) && !boot.SlotUnchanged(-1));
            CHECK(SaveContents(dir) == blocked);
            // Resolve the ambiguity explicitly in this isolated fixture.
            CHECK(fs::is_empty(path + ".replacing") && fs::remove(path + ".replacing"));
            fs::rename(path + ".committed", path + ".replacing");
        }
        CHECK(boot.Open(profile, id.title, menu, profile) && SaveContents(dir) == previous);
    }
    {
        // The old file has moved into the journal. A new, unrelated file at
        // the chosen destination must block publication and automatic recovery.
        FileFailure race{FileFault::CreateDuringSync, dir, 2};
        failure = &race;
        const bool ok = save(2);
        failure = nullptr;
        CHECK(!ok && !race.remaining);
        const auto blocked = SaveContents(dir);
        CHECK(blocked.at("resume.sol") == "different");
        ui::sol::Store boot;
        CHECK(boot.Open(profile, id.title, menu, profile));
        CHECK(menu.resume.status == ui::sol::SlotStatus::Unreadable && SaveContents(dir) == blocked);
        fs::rename(path, profile + "/competing");
        CHECK(boot.Open(profile, id.title, menu, profile) && SaveContents(dir) == previous);
    }
    for (const auto& from : {path, path + ".part", path + ".replacing"}) {
        const auto child = ::fork();
        CHECK(child >= 0);
        if (!child) {
            FileFailure cut{FileFault::ExitAfterRename, from};
            failure = &cut;
            save(2);
            _exit(87);
        }
        int status = 0;
        CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86);
        const bool committed = from == path + ".replacing";
        const auto journal = path + (committed ? ".committed" : ".replacing");
        const auto prior = fs::directory_iterator(journal)->path().string();
        // A same-sized file with a copied mtime must not be consumed as either
        // the archived predecessor or the newly published file.
        const auto changed = from == path ? prior : path;
        fs::rename(changed, profile + "/parked");
        fs::copy_file(profile + "/parked", changed);
        fs::last_write_time(changed, fs::last_write_time(profile + "/parked"));
        const auto altered = SaveContents(dir);
        ui::sol::Store blocked;
        CHECK(blocked.Open(profile, id.title, menu, profile));
        CHECK(menu.resume.status == ui::sol::SlotStatus::Unreadable && !blocked.SlotUnchanged(-1));
        CHECK(!blocked.RemoveResume() && !blocked.WritePendingLoad(path) && !save(3));
        CHECK(SaveContents(dir) == altered);
        fs::rename(profile + "/parked", changed);
        if (!committed) {
            FileFailure fail{FileFault::Rename, prior};
            failure = &fail;
            const bool opened = blocked.Open(profile, id.title, menu, profile);
            failure = nullptr;
            CHECK(opened && !fail.remaining && menu.resume.status == ui::sol::SlotStatus::Unreadable);
        }
        for (int boot_index = 0; boot_index < 2; ++boot_index) {
            ui::sol::Store boot;
            CHECK(boot.Open(profile, id.title, menu, profile));
            CHECK(menu.resume.created == (committed ? 2u : 1u));
            CHECK(committed ? SaveContents(dir).size() == 1 : SaveContents(dir) == previous);
        }
    }
    return 0;
}

int TestSaveFaults(const std::string& root) {
    using Store = ui::SaveStore;
    const auto profile = root + "/faults";
    const auto saves = profile + "/save";
    Store store(profile, 11);
    const auto& live = store.LivePath();
    const auto stage = live + ".incoming";
    const auto archive = profile + "/test.sol";
    const state::Identity id{11, 22, 33};
    state::Preview preview{123, 456, {}};
    fs::create_directories(live);
    std::ofstream(live + "/data") << "snapshot";
    const auto saved = SaveContents(live);
    {
        state::Archive out;
        CHECK(out.Create(archive, id, preview) && store.StateFiles(out) && out.Finish());
    }
    std::ofstream(live + "/data") << "newer";
    const auto before = SaveContents(saves);
    auto extract = [&] {
        state::Archive in;
        return in.Open(archive, id, preview) && store.StateFiles(in) && in.Finish();
    };
    for (auto fault : {FileFault::NoSpace, FileFault::ShortWrite, FileFault::Sync}) {
        FileFailure fail{fault, stage + "/data"};
        failure = &fail;
        const bool ok = extract();
        failure = nullptr;
        CHECK(!fail.remaining && ok == (fault == FileFault::ShortWrite));
        if (ok) CHECK(SaveContents(stage) == saved);
        CHECK(store.FinishStateFiles(false) && SaveContents(saves) == before);
    }
    for (auto fail : {FileFailure{FileFault::Rename, live}, FileFailure{FileFault::Rename, stage},
                      FileFailure{FileFault::Rename, live + ".replacing"},
                      FileFailure{FileFault::Sync, saves, 1}, FileFailure{FileFault::Sync, saves, 2},
                      FileFailure{FileFault::Sync, saves, 3}, FileFailure{FileFault::Sync, saves, 4}}) {
        CHECK(extract());
        failure = &fail;
        const bool ok = store.InstallStateFiles() && store.FinishStateFiles(true);
        failure = nullptr;
        CHECK(!fail.remaining && !ok && store.FinishStateFiles(false));
        CHECK(SaveContents(saves) == before);
        CHECK(Store(profile, 11).Recover() == Store::Result::Ok && SaveContents(saves) == before);
    }
    for (bool persistent : {false, true}) {
        CHECK(extract() && store.InstallStateFiles());
        FileFailure again{FileFault::Rename, live + ".committed"};
        FileFailure revert{FileFault::Rename, live + ".committed", 1, persistent ? &again : nullptr};
        FileFailure sync{FileFault::Sync, saves, 1, &revert};
        failure = &sync;
        const bool ok = store.FinishStateFiles(true);
        failure = nullptr;
        CHECK(!ok && !sync.remaining && !revert.remaining);
        if (persistent) {
            CHECK(!again.remaining);
            const auto blocked = SaveContents(saves);
            CHECK(!store.FinishStateFiles(false) && Store(profile, 11).Recover() == Store::Result::IoError);
            CHECK(SaveContents(saves) == blocked && SaveContents(live + ".previous").at("data") == "newer");
            CHECK(fs::is_empty(live + ".replacing") && fs::remove(live + ".replacing"));
            fs::rename(live + ".committed", live + ".replacing");
        }
        CHECK(store.FinishStateFiles(false) && SaveContents(saves) == before);
        CHECK(Store(profile, 11).Recover() == Store::Result::Ok && SaveContents(saves) == before);
    }
    for (const auto& from : {live, live + ".previous"}) {
        CHECK(extract() && store.InstallStateFiles());
        FileFailure fail{FileFault::Rename, from};
        failure = &fail;
        const bool rolled_back = store.FinishStateFiles(false);
        failure = nullptr;
        CHECK(!fail.remaining && !rolled_back);
        CHECK(Store(profile, 11).Recover() == Store::Result::Recovered && SaveContents(saves) == before);
        CHECK(Store(profile, 11).Recover() == Store::Result::Ok && SaveContents(saves) == before);
    }
    return 0;
}
#endif

int TestLegacyDuplicates(const std::string& root) {
    const state::Identity id{11, 22, 33};
    for (const bool discard : {false, true}) {
        const auto profile = root + "/conflict" + (discard ? "-discard" : "-restore");
        fs::create_directory(profile);
        ui::sol::Store store;
        ui::sol::Menu menu;
        CHECK(store.Open(profile, id.title, menu, profile));
        const auto dir = store.Directory(), canonical = store.ResumePath();
        const auto legacy = dir + "/pending_" + fs::path(canonical).filename().string();
        auto save = [&](const std::string& file, uint32_t tag) {
            state::Archive archive;
            return archive.Create(file, id, {tag, 456, {}}) && archive.Tag(tag) && archive.Finish();
        };
        CHECK(save(legacy, 1) && save(canonical, 2));
        fs::create_directory(legacy + ".conflict-0");
        const auto previous = legacy + ".conflict-0/retained";
        std::ofstream(previous) << "retained";
        const auto original = SaveContents(dir);
        std::string selected;
        if (!discard) {
            CHECK(store.WritePendingLoad(canonical) && store.ConsumePendingLoad(selected));
            CHECK(selected == canonical && store.FinishPendingLoad(selected, true));
        } else {
#ifdef MARIACHII_SAVE_FAULT_TEST
            FileFailure fail{FileFault::Rename, legacy};
            failure = &fail;
            const bool removed = store.RemoveResume();
            failure = nullptr;
            CHECK(!removed && !fail.remaining && SaveContents(dir) == original);
#endif
            CHECK(store.RemoveResume());
        }
        for (int boot = 0; boot < 2; ++boot) {
            CHECK(store.Open(profile, id.title, menu, profile));
            CHECK(!fs::exists(canonical) && !fs::exists(legacy));
            CHECK(!menu.resume.Occupied());
            CHECK(fs::file_size(previous) == 8);
            unsigned retained = 0;
            for (const auto& item : SaveContents(dir))
                retained += item.second == original.at(fs::path(legacy).filename().string());
            CHECK(retained == 1);
        }
    }
    return 0;
}

#ifdef MARIACHII_SAVE_FAULT_TEST
int TestInterruptedPicture(const std::string& root, bool usb) {
    const auto profile = root + (usb ? "/usb-picture" : "/local-picture");
    const auto drive = profile + "/usb0";
    const auto exported = drive + "/Mariachii/Screenshots";
    fs::create_directories(exported);
    ui::sol::Store store;
    ui::sol::Menu menu;
    CHECK(store.Open(profile, 11, menu, profile));
    const ui::UiBitmap image{2, 2, std::vector<uint8_t>(16, 255)};
    CHECK(store.Capture(image, 100));
    const auto first = SaveContents(store.Directory()).at("100.png");
    const auto dir = usb ? exported : store.Directory();
    const auto path = dir + (usb ? "/000000000000000B-100.png" : "/101.png");
    auto write = [&] { return usb ? store.Export(0, 100) : store.Capture(image, 101); };
    const auto child = ::fork();
    CHECK(child >= 0);
    if (!child) {
        FileFailure cut{FileFault::ExitDuringWrite, path};
        failure = &cut;
        write();
        _exit(88);
    }
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86);
    CHECK(!fs::exists(path));
    CHECK(store.Open(profile, 11, menu, profile) && store.Count() == 1 && store.Created(0) == 100);
    FileFailure sync{FileFault::Sync, dir};
    failure = &sync;
    const bool ok = write();
    failure = nullptr;
    CHECK(!ok && !sync.remaining && !fs::exists(path));
    std::ofstream(path) << "not ours";
    CHECK(!write() && fs::file_size(path) == 8);
    fs::rename(path, profile + "/external");
    CHECK(write());
    CHECK(SaveContents(dir).at(fs::path(path).filename().string()) == first);
    CHECK(SaveContents(store.Directory()).at("100.png") == first);
    return 0;
}
#endif

int TestQuickFiles(const std::string& root) {
    const auto profile = root + "/quick-files";
    fs::create_directory(profile);
    ui::sol::Store store;
    ui::sol::Menu menu;
    CHECK(store.Open(profile, 11, menu, profile));
    const auto slot = store.SlotPath(0);
    const state::Identity id{11, 22, 33};
    const state::Preview stamp{123, 456, {}};
    CHECK(!menu.slots[0].Occupied() && store.SlotUnchanged(0));
    {
        state::Archive out;
        CHECK(out.Create(slot, id, stamp) && out.Tag(1));
        fs::rename(slot + ".part", slot + ".detached");
        std::ofstream(slot + ".part") << "another writer";
        CHECK(!out.Finish());
    }
    CHECK(!fs::exists(slot) && fs::file_size(slot + ".part") == 14);
    {
        state::Archive out;
        CHECK(out.Create(slot, id, stamp) && out.Tag(1));
        std::ofstream(slot) << "another writer";
        CHECK(!store.SlotUnchanged(0) && !out.Finish());
        CHECK(fs::file_size(slot) == 14);
    }
    CHECK(store.SyncSlots(menu, 11) && menu.slots[0].status == ui::sol::SlotStatus::Corrupt);
    for (uint32_t tag : {1u, 2u}) {
        const auto revision = store.SlotRevision(0);
        state::Archive out;
        CHECK(out.Create(slot, id, stamp) && out.Tag(tag) && out.Finish());
        CHECK(!store.SlotUnchanged(0) && store.SyncSlots(menu, 11) && store.SlotUnchanged(0));
        CHECK(menu.slots[0].Used() && store.SlotRevision(0) != revision);
    }
    // Old archives must not become load targets, even with valid payloads.
    fs::copy_file(slot, store.ResumePath());
    const auto prior = store.Directory() + "/undo.sol";
    const auto scratch = store.Directory() + "/pre_load.sol";
    const auto orphan = store.Directory() + "/pending_undo.sol";
    fs::copy_file(slot, orphan);
    CHECK(store.Open(profile, id.title, menu, profile) && fs::exists(orphan) && !fs::exists(prior));
    fs::copy_file(slot, prior);
    fs::copy_file(slot, scratch);
    for (const auto& path : {prior, scratch, orphan})
        CHECK(!store.WritePendingLoad(path) && !fs::exists(store.PendingPath()));
    auto replace = [&](const std::string& path) {
        fs::copy_file(path, path + ".other");
        fs::rename(path + ".other", path);
    };
    std::string restart;
    bool rejected = true;
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && !rejected && restart.empty());
    // Even a matching old request cannot replace fresh confirmation.
    const auto legacy_archives = QuickArchives(store);
    std::ofstream(store.PendingPath()) << "SolLoad2\n" << ui::sol::handoff::Version(scratch).Key()
                                      << ui::sol::handoff::Version(prior).Key()
                                      << ui::sol::handoff::Version(slot).Key() << slot;
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && rejected && restart.empty());
    CHECK(!fs::exists(store.PendingPath()) && QuickArchives(store) == legacy_archives);
    fs::create_symlink(slot, store.PendingPath());
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && rejected && fs::exists(slot));
    fs::remove(store.PendingPath());
    std::ofstream(store.PendingPath()).close();
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && rejected && !fs::exists(store.PendingPath()));
    CHECK(store.WritePendingLoad(slot) && !store.WritePendingLoad(store.ResumePath()));
    replace(slot);
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && rejected && restart.empty());
    CHECK(store.WritePendingLoad(slot));
    // An unrelated archive replacement cannot authorize or invalidate this selection.
    replace(scratch);
    replace(prior);
    const auto versions = QuickArchives(store);
    CHECK(store.ConsumePendingLoad(restart, &rejected) && !rejected && restart == slot);
    CHECK(store.FinishPendingLoad(restart, true) && QuickArchives(store) == versions);
    CHECK(store.WritePendingLoad(slot) && store.ConsumePendingLoad(restart) && restart == slot);
    replace(slot);
    CHECK(!store.FinishPendingLoad(restart, true) && fs::exists(slot));
    CHECK(store.WritePendingLoad(store.ResumePath()) && store.ConsumePendingLoad(restart));
    replace(store.ResumePath());
    CHECK(!store.FinishPendingLoad(restart, true) && fs::exists(store.ResumePath()));
    // An old path-only request can point to a replacement. Retain the state
    // for a new selection instead of treating an obsolete marker as consent.
    std::ofstream(store.PendingPath()) << store.ResumePath() << "\n";
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && rejected && restart.empty());
    CHECK(fs::exists(store.ResumePath()) && !store.FinishPendingLoad(restart, true));
    const auto legacy = store.Directory() + "/pending_resume.sol";
    fs::rename(store.ResumePath(), legacy);
    std::ofstream(store.PendingPath()) << legacy << "\r\n";
    CHECK(!store.ConsumePendingLoad(restart, &rejected) && rejected && fs::exists(legacy));
    CHECK(store.Open(profile, id.title, menu, profile) && menu.resume.Used() && !fs::exists(legacy));
    std::ofstream(legacy) << "other";
    const auto both = SaveContents(store.Directory());
    CHECK(store.Open(profile, id.title, menu, profile) && menu.resume.Used() &&
          SaveContents(store.Directory()) == both);
    CHECK(store.WritePendingLoad(store.ResumePath()) && store.ConsumePendingLoad(restart) &&
          store.FinishPendingLoad(restart, false) && fs::exists(store.ResumePath()));
    fs::create_symlink(slot, store.SlotPath(1));
    CHECK(store.SyncSlots(menu, 11) && menu.slots[1].status == ui::sol::SlotStatus::Unreadable);
    CHECK(menu.slots[1].Occupied() && !menu.slots[1].Used() && !store.SlotUnchanged(1));
    const ui::UiBitmap image{2, 2, std::vector<uint8_t>(16, 255)};
    CHECK(store.Capture(image, 100));
    const auto selected = store.Created(0);
    for (int i = 0; i < ui::sol::kSlots; ++i) CHECK(store.Capture(image, 100));
    CHECK(store.Created(0) == 106 && store.IndexOf(selected) == ui::sol::kSlots);
    CHECK(!store.Remove(0, selected) && !store.Export(0, selected));
    const auto index = store.IndexOf(selected);
    CHECK(!store.Export(index, selected));
    const auto drive = profile + "/usb0";
    fs::create_directory(drive);
    CHECK(store.Export(index, selected) && store.Export(index, selected));
    const auto copied = fs::directory_iterator(drive + "/Mariachii/Screenshots")->path();
    std::ofstream(copied) << "different";
    CHECK(!store.Export(index, selected) && fs::file_size(copied) == 9);
    fs::rename(drive, profile + "/removed");
    CHECK(!store.Export(index, selected) && store.Remove(index, selected) && store.IndexOf(selected) == -1);
    const auto newest = store.Created(0);
    std::ofstream(store.Directory() + "/" + std::to_string(newest) + ".png") << "changed";
    CHECK(!store.Remove(0, newest) && !store.Export(0, newest));
#ifdef MARIACHII_SAVE_FAULT_TEST
    menu.prefs.rumble = 25;
    CHECK(store.SavePreferences(menu.prefs));
    for (auto op : {FileFault::Rename, FileFault::Sync, FileFault::NoSpace}) {
        FileFailure fail{op, store.Directory() + "/controls.new"};
        menu.prefs.rumble = 75;
        failure = &fail;
        const bool written = store.SavePreferences(menu.prefs);
        failure = nullptr;
        CHECK(!written && !fail.remaining);
        ui::sol::Menu fresh;
        CHECK(store.Open(profile, 11, fresh, profile) && fresh.prefs.rumble == 25);
    }
#endif
    return 0;
}

struct CmifReply {
    uint64_t rc = 0;
    uint32_t move_h = 0;
    uint32_t dom_obj = 0;
    uint32_t words[16]{};
};

void BuildCmifReq(uint32_t* tls, uint32_t cmd_id, const uint32_t* args, uint32_t arg_cnt,
                  bool is_domain = false, uint32_t dom_obj_id = 0,
                  uint64_t send_va = 0, uint64_t send_sz = 0,
                  uint64_t recv_va = 0, uint64_t recv_sz = 0) {
    std::memset(tls, 0, 256);
    const uint32_t num_a = (send_va && send_sz) ? 1u : 0u;
    const uint32_t num_b = (recv_va && recv_sz) ? 1u : 0u;
    tls[0] = 4u | (num_a << 20) | (num_b << 24);
    uint32_t w = 2u;
    auto push_desc = [&](uint64_t va, uint64_t sz) {
        tls[w++] = static_cast<uint32_t>(sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((va >> 36) & 0x7u) << 2);
    };
    if (num_a) push_desc(send_va, send_sz);
    if (num_b) push_desc(recv_va, recv_sz);
    const uint32_t raw_start = w;
    while ((w & 3u) != 0u) ++w;
    if (is_domain) {
        const uint32_t data_bytes = 16u + arg_cnt * 4u;
        tls[w++] = 1u | (data_bytes << 16);
        tls[w++] = dom_obj_id;
        tls[w++] = 0u;
        tls[w++] = 0u;
    }
    tls[w++] = 0x49434653u; // "SFCI"
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

CmifReply ReadCmifResp(const uint32_t* t, bool is_domain) {
    CmifReply rep{};
    uint32_t w = 2u;
    if ((t[1] >> 31) & 1u) {
        const uint32_t sh = t[w++];
        if (sh & 1u) w += 2u;
        const uint32_t ncopy = (sh >> 1) & 0xFu;
        const uint32_t nmove = (sh >> 5) & 0xFu;
        w += ncopy;
        if (nmove > 0u) rep.move_h = t[w];
        w += nmove;
    }
    while ((w & 3u) != 0u) ++w;
    uint32_t num_dom = 0u;
    if (is_domain) {
        num_dom = t[w] & 0xFFu;
        w += 4u;
    }
    rep.rc = static_cast<uint64_t>(t[w + 2u]) | (static_cast<uint64_t>(t[w + 3u]) << 32);
    w += 4u;
    for (uint32_t i = 0; i < 16u && (w + i) < 64u; ++i) rep.words[i] = t[w + i];
    if (num_dom > 0u && w < 64u) rep.dom_obj = t[w];
    return rep;
}

int TestLegacyHidArchive(const std::string& root, const std::string& current, state::Identity key,
                         state::AudioHidSnapshot& loaded) {
    // Rebuild a v2 section from the unchanged prefix, with the original host schema and fresh CRCs.
    constexpr uint64_t legacy_schema = 0x5124cdbc52f6f125ull;
    constexpr size_t extra = 8 * sizeof(uint32_t) + 10 * 6;
    state::Preview preview;
    state::Archive src;
    CHECK(src.Open(current, key, preview) && src.BeginSection(state::kTagAudioHid, 3));
    CHECK(src.Length() > 16 + extra);
    std::vector<uint8_t> prefix(src.Length() - 16 - extra);
    uint8_t fields[extra]{};
    CHECK(src.Bytes(prefix.data(), prefix.size()) && src.Value(fields));
    CHECK(src.EndSection(state::kTagAudioHid) && src.Finish());
    ui::sol::Store store;
    ui::sol::Menu menu;
    CHECK(store.Open(root, key.title, menu, root));
    const auto path = store.ResumePath();
    auto fixture = [&](uint32_t version, uint64_t schema) {
        state::Archive dst;
        CHECK(dst.Create(path, key, preview));
        dst.SetFlags(state::kSecAudioHid);
        CHECK(dst.BeginSection(state::kTagAudioHid, version) && dst.Bytes(prefix.data(), prefix.size()));
        if (version == 3) CHECK(dst.Value(fields));
        CHECK(dst.EndSection(state::kTagAudioHid) && dst.Finish());
        state::HeaderV2 header;
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(file.read(reinterpret_cast<char*>(&header), sizeof(header)));
        header.schema = schema;
        header.header_crc = state::Crc32(&header, offsetof(state::HeaderV2, header_crc));
        CHECK(file.seekp(0).write(reinterpret_cast<const char*>(&header), sizeof(header)));
        return 0;
    };
    const auto schema = state::Archive::SchemaVersion();
    CHECK(schema != legacy_schema);
    for (uint32_t version : {2u, 3u, 4u}) {
        CHECK(fixture(version, version == 3 ? legacy_schema : schema) == 0);
        state::Archive mixed;
        CHECK(mixed.Open(path, key, preview));
        CHECK(!state::AudioHidState::Transfer(mixed, loaded) && !mixed.Good());
    }
    CHECK(fixture(2, legacy_schema ^ 1) == 0);
    CHECK(store.SyncSlots(menu, key.title, schema) && menu.resume.status == ui::sol::SlotStatus::Incompatible);
    CHECK(!state::Archive::Inspect(path, key, preview, true));
    state::Archive unknown;
    CHECK(!unknown.Open(path, key, preview));
    CHECK(fixture(2, legacy_schema) == 0);
    CHECK(store.SyncSlots(menu, key.title, schema, nullptr, nullptr, key, state::kSecAudioHid));
    CHECK(menu.resume.Used());
    ui::UiBitmap thumbnail;
    CHECK(store.ReadSlotThumbnail(-1, thumbnail, key.title, schema));
    CHECK(state::Archive::Inspect(path, key, preview, true, nullptr, nullptr, state::kSecAudioHid));
    loaded.hid.drift_mode[7] = 2;
    loaded.hid.sixaxis_newly_assigned[0][0] = 1;
    state::Archive legacy;
    CHECK(legacy.Open(path, key, preview) && state::AudioHidState::Transfer(legacy, loaded) && legacy.Finish());
    CHECK(loaded.hid.slot_active_style[0] == 1 && loaded.hid.slot_active_style[7] == 1);
    for (auto mode : loaded.hid.drift_mode) CHECK(mode == 1);
    for (const auto& slot : loaded.hid.sixaxis_newly_assigned)
        for (auto flag : slot) CHECK(flag == 0);
    const auto actions = state::ComputeAudioRestoreActions(loaded);
    CHECK(actions.zero_rumble && actions.arm_shortcut_release_gate);
    return 0;
}

int TestHidRestore(const std::string& root) {
    constexpr uint64_t tls_va = 0x10000, name_va = 0x11000, hid_va = 0x20000;
    std::vector<uint8_t> ram(hid_va + kernel::IpcHle::kHidShmemSize);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    auto debug = std::make_unique<gpu::DebugControlState>();
    for (auto& pad : debug->remote_pads) pad.until_ns = UINT64_MAX;
    auto start = [&] {
        auto service = std::make_unique<kernel::IpcHle>();
        service->Init(ram.data(), nullptr);
        service->SetDebugState(debug.get());
        return service;
    };
    auto ipc = start();
    std::memcpy(ram.data() + name_va, "sm:", 4);
    uint32_t sm = 0, name[2]{};
    CHECK(!ipc->ConnectToNamedPort(&sm, name_va) && sm);
    std::memcpy(name, "hid", 3);
    BuildCmifReq(tls, 1, name, 2);
    CHECK(!ipc->SendSyncRequest(sm, tls_va));
    const auto hid = ReadCmifResp(tls, false).move_h;
    CHECK(hid);
    auto command = [&](uint32_t id, std::initializer_list<uint32_t> args, uint32_t expected = 0) {
        BuildCmifReq(tls, id, args.begin(), args.size());
        if (ipc->SendSyncRequest(hid, tls_va)) return false;
        const auto reply = ReadCmifResp(tls, false);
        if (!reply.rc && id == 80 && reply.words[0] != expected) {
            std::fprintf(stderr, "Drift mode for handle 0x%x: expected %u, got %u\n",
                         *args.begin(), expected, reply.words[0]);
            return false;
        }
        return !reply.rc;
    };
    auto assigned = [&](unsigned player) {
        return ram[hid_va + 0x9a00 + player * 0x5000 + 0x43f0];
    };
    constexpr auto full_key = [](uint32_t player) { return 0x20003u | (player << 8); };
    constexpr auto selected_mode = [](uint32_t player) { return (player & 1u) ? 0u : 2u; };
    constexpr uint32_t p1 = full_key(0), p8 = full_key(7);
    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, hid_va, kernel::IpcHle::kHidShmemSize);
    CHECK(assigned(0) == 1 && assigned(7) == 1);
    // Untouched controllers, reset and legacy restores must agree on normal mode.
    for (uint32_t player = 0; player < platform::kMaxControllers; ++player)
        CHECK(command(80, {full_key(player), 0, 0}, 1));
    for (uint32_t player = 0; player < platform::kMaxControllers; ++player)
        CHECK(command(79, {full_key(player), selected_mode(player), 0, 0}));
    for (uint32_t player = 0; player < platform::kMaxControllers; ++player)
        CHECK(command(80, {full_key(player), 0, 0}, selected_mode(player)));
    CHECK(command(89, {p8, 0, 0}) && assigned(0) == 1 && assigned(7) == 0);
    const auto saved_ram = ram;
    auto handles = std::make_unique<state::IpcSnapshot>();
    auto snapshot = std::make_unique<state::AudioHidSnapshot>();
    CHECK(ipc->CaptureIpcSnapshot(*handles) && ipc->CaptureAudioHidSnapshot(*snapshot));
    const auto path = root + "/controllers.sol";
    constexpr state::Identity key{12, 3, 4};
    state::Preview preview{1, 0, {}};
    {
        state::Archive out;
        CHECK(out.Create(path, key, preview) && state::AudioHidState::Transfer(out, *snapshot) && out.Finish());
    }
    for (uint32_t player = 0; player < platform::kMaxControllers; ++player) {
        CHECK(command(81, {full_key(player), 0, 0}));
        CHECK(command(80, {full_key(player), 0, 0}, 1));
    }
    // Change styles and return to the saved style with both assignment flags inverted.
    CHECK(command(100, {4, 0}) && command(100, {0x1f, 0}) && command(89, {p1, 0, 0}));
    CHECK(assigned(0) == 0 && assigned(7) == 1);
    for (bool fresh : {false, true}) {
        if (fresh) {
            ipc.reset();
            ipc = start();
        }
        std::memcpy(ram.data(), saved_ram.data(), ram.size());
        state::Archive in;
        CHECK(in.Open(path, key, preview) && state::AudioHidState::Transfer(in, *snapshot) && in.Finish());
        CHECK(ipc->RestoreIpcSnapshot(*handles) && ipc->RestoreAudioHidSnapshot(*snapshot));
        CHECK(assigned(0) == 1 && assigned(7) == 0);
        CHECK(command(100, {0x1f, 0}));
        CHECK(assigned(0) == 1 && assigned(7) == 0);
        for (uint32_t player = 0; player < platform::kMaxControllers; ++player)
            CHECK(command(80, {full_key(player), 0, 0}, selected_mode(player)));
        CHECK(command(89, {p1, 0, 0}) && command(100, {0x1f, 0}));
        CHECK(assigned(0) == 0 && assigned(7) == 0);
    }
    CHECK(command(100, {4, 0}) && command(100, {0x1f, 0}));
    CHECK(assigned(0) == 1 && assigned(7) == 1);
    CHECK(TestLegacyHidArchive(root, path, key, *snapshot) == 0);
    CHECK(ipc->RestoreAudioHidSnapshot(*snapshot) && command(100, {0x1f, 0}));
    CHECK(assigned(0) == 0 && assigned(7) == 0);
    for (uint32_t player = 0; player < platform::kMaxControllers; ++player)
        CHECK(command(80, {full_key(player), 0, 0}, 1));
    return 0;
}

constexpr uint32_t kQmd = 0x80024000u;
constexpr uint32_t kCounter = 0x80024100u;

bool SetupInstance(memory::GuestMemory& mem, cpu::A64Jit& jit, kernel::Microkernel& kern,
                   gpu::Stage1FrontEnd& stage1, gpu::DeviceBumpBuffer& ubo, cpu::CpuState& st,
                   const std::string& profile_root, uint64_t program_id) {
    if (!mem.Init()) return false;
    // Map a minimal deterministic static code + stack + TLS image (units 0..3).
    constexpr uint64_t kCodeVa = 0x80000000ull;
    constexpr uint64_t kStackVa = 0x80020000ull;
    constexpr uint64_t kTlsVa = 0x80030000ull;
    for (size_t u = 0; u < 4u; ++u) {
        if (!mem.EnsureWarm(u)) return false;
    }
    if (!mem.MapFastmemUnit(kCodeVa, 0) || !mem.MapFastmemUnit(kCodeVa + 0x10000ull, 1) ||
        !mem.MapFastmemUnit(kStackVa, 2) || !mem.MapFastmemUnit(kTlsVa, 3)) {
        return false;
    }
    // Deterministic instruction payload (NOP).
    const uint32_t nop = 0xD503201Fu;
    std::memcpy(mem.FastmemBase() + kCodeVa, &nop, 4);
    if (!jit.Init(mem.FastmemBase(), 16ull << 20, kCodeVa + 0x10000ull)) return false;
    stage1.Init(&ubo, 64u);
    stage1.BeginFrame();
    kern.Init(&jit, mem.FastmemBase(), nullptr, &stage1, nullptr, &mem);
    stage1.SetGpuVaSpanMapper(nullptr, nullptr);
    stage1.SetGpuVaMapper([](uint64_t va, void* base) -> uint8_t* {
        return va >= kQmd && va < kQmd + 512u ? static_cast<uint8_t*>(base) + va : nullptr;
    }, mem.FastmemBase());
    if (!kern.ConfigureBackingLayout(4u)) return false;
    kern.SetProgramId(program_id);
    kern.RegisterMemoryRegion(kCodeVa, 0x20000ull, 3, 5);
    kern.RegisterMemoryRegion(kStackVa, 0x10000ull, 11, 3);
    kern.RegisterMemoryRegion(kTlsVa, 0x10000ull, 12, 3);
    ui::SaveStore saves(profile_root, program_id);
    if (!kern.Ipc().SetSaveDirectory(saves.LivePath().c_str())) return false;
    jit.InitState(st, 0, kCodeVa, kStackVa + 0xF000ull);
    st.tpidrro_el0 = kTlsVa;
    return true;
}

// Keep the same layout for the fast test and the optional large checkpoint.
// Each group of four guest units spans a hole, a backed zero page, repeated
// bytes and incompressible data. Regenerate the expectation on every boot.
int HeapBoot(const std::string& root, size_t mib, bool reading) {
    using namespace std::chrono;
    auto mem = std::make_unique<memory::GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    gpu::DeviceBumpBuffer ubo;
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    cpu::CpuState st{};
    CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, root, 11));
    LiveStateSession session;
    CHECK(session.Init(*mem, *kern, st, nullptr, stage.get(), root, 1, 11, 11));
    const auto path = root + "/heap.sol";
    const auto file = ui::SaveStore(root, 11).LivePath() + "/progress";
    const size_t bytes = mib << 20;
    const auto base = kernel::Microkernel::HeapBaseVa();
    std::string error;
    if (reading) {
        CHECK(std::ifstream(file).get() == 'B');
        const auto t0 = steady_clock::now();
        state::Preview preview;
        CHECK(session.VerifyFile(path, preview, &error));
        CHECK(preview.created == 7 && preview.game_ms == 99);
        CHECK(session.PrepareLoad(path, &error));
        const auto t1 = steady_clock::now();
        CHECK(std::ifstream(file).get() == 'B');
        CHECK(session.RestoreFromFile(path, &error));
        const auto t2 = steady_clock::now();
        CHECK(session.RestoredGameMs() == 99 && st.x[8] == bytes);
        CHECK(std::ifstream(file).get() == 'A');
        std::printf("heap: %zu MiB verify+prepare=%.2f restore=%.2f ms\n", mib,
                    duration<double, std::milli>(t1 - t0).count(), duration<double, std::milli>(t2 - t1).count());
    } else {
        cpu::CpuState svc{};
        svc.svc_num = kernel::kSvcSetHeapSize;
        svc.x[1] = bytes;
        CHECK(kern->HandleSvc(svc) && !svc.x[0] && svc.x[1] == base);
        st.x[8] = bytes;
        fs::create_directories(fs::path(file).parent_path());
        std::ofstream(file) << 'A';
    }
    constexpr size_t unit = memory::kUnitSize;
    std::vector<uint32_t> expected(unit / 4);
    for (size_t u = 0; u < bytes / unit; ++u) {
        if (!reading && u % 4 == 0) continue;
        auto* dst = mem->FastmemBase() + base + u * unit;
        CHECK(mem->HandleFault(dst));
        if (u % 4 == 3) {
            uint32_t v = uint32_t(u) + 1;
            for (auto& word : expected) {
                v ^= v << 13;
                v ^= v >> 17;
                v ^= v << 5;
                word = v;
            }
        } else {
            std::memset(expected.data(), u % 4 == 2 ? int(1 + u % 255) : 0, unit);
        }
        if (reading) {
            CHECK(std::memcmp(dst, expected.data(), unit) == 0);
        } else {
            std::memcpy(dst, expected.data(), unit);
        }
    }
    if (!reading) {
        CHECK(kern->FreezeQuiescentAtBoot(st));
        const auto start = steady_clock::now();
        CHECK(session.SaveToFile(path, {7, 99, {}}, &error));
        const auto stop = steady_clock::now();
        CHECK(fs::file_size(path) > bytes / 5);
        std::printf("heap: %zu MiB save=%.2f ms length=%ju bytes\n", mib,
                    duration<double, std::milli>(stop - start).count(), fs::file_size(path));
        kern->UnfreezeQuiescentAtBoot();
        std::ofstream(file) << 'B';
    }
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    return 0;
}

int TestHeapRoundTrip(const std::string& root, size_t mib) {
    fs::create_directories(root + "/save");
    CHECK(fs::space(root).available > (mib << 20));
    for (bool reading : {false, true}) {
        std::fflush(nullptr);
        const pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (!pid) {
            const int result = HeapBoot(root, mib, reading);
            std::fflush(nullptr);
            ::_exit(result);
        }
        int status = 0;
        rusage usage{};
        CHECK(::wait4(pid, &status, 0, &usage) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        std::printf("heap: %s peak RSS %ld KiB\n", reading ? "reader" : "writer", usage.ru_maxrss);
    }
    return 0;
}

#ifdef MARIACHII_SAVE_FAULT_TEST
enum class PackedBoot { Save, FailTail, Pressure, Flex, Reserve };

int PackedHeapBoot(const std::string& root, PackedBoot mode) {
    using namespace memory;
    constexpr size_t pages = 64, bytes = pages * kUnitSize;
    const bool reserve = mode == PackedBoot::Reserve;
    const bool flex = mode == PackedBoot::Flex;
    const bool fail = mode == PackedBoot::FailTail;
    mariachii_host_set_dm_pool_bytes(reserve ? 12ull << 30 : ColdReserve::kStorageFloor);
    mariachii_host_set_flex_available(flex ? 512u << 20 : 0);
    auto mem = std::make_unique<GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    gpu::DeviceBumpBuffer ubo;
    cpu::CpuState st{};
    CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, root, 11));
    mem->SetPrefetchEnabled(false);
    LiveStateSession session;
    CHECK(session.Init(*mem, *kern, st, nullptr, nullptr, root, 1, 11, 11));
    const auto path = root + "/packed.sol";
    const auto progress = ui::SaveStore(root, 11).LivePath() + "/progress";
    const auto first = kern->HeapFirstUnit();
    const auto base = kernel::Microkernel::HeapBaseVa();
    std::string error;

    // Independent expected heap on each boot. Five repeated pages interleave
    // 17 incompressible ones. The other 42 units remain unbacked and zero.
    std::vector<uint8_t> expected(bytes);
    for (size_t p = 0; p < pages; p += 3) {
        auto* dst = expected.data() + p * kUnitSize;
        if ((p / 3) % 4 == 2) {
            std::memset(dst, int(p + 1), kUnitSize);
            continue;
        }
        uint32_t v = uint32_t(p + 1);
        for (size_t i = 0; i < kUnitSize; ++i) {
            v ^= v << 13;
            v ^= v >> 17;
            v ^= v << 5;
            dst[i] = uint8_t(v);
        }
    }
    if (mode == PackedBoot::Save) {
        cpu::CpuState svc{};
        svc.svc_num = kernel::kSvcSetHeapSize;
        svc.x[1] = bytes;
        CHECK(kern->HandleSvc(svc) && !svc.x[0] && svc.x[1] == base);
        CHECK(kern->FreezeQuiescentAtBoot(st));
        CHECK(GuestResidencyTest::SeedSparse(*mem, first, expected) == 0);
        CHECK(mem->GetResidency().packed_swap_units == 22);
        std::ofstream(progress) << 'A';
        CHECK(session.SaveToFile(path, {7, 99, {}}, &error));
        kern->UnfreezeQuiescentAtBoot();
    } else {
        std::ofstream(progress) << 'B';
        const auto version = ui::sol::handoff::Version(path);
        CHECK(session.PrepareLoad(path, &error));
        static SwapWrites trace;
        trace.fd = GuestResidencyTest::SwapFd(*mem);
        trace.owner = pthread_self();
        trace.fail_tail = fail;
        CHECK(trace.fd >= 0);
        ps5_memory_stats pool{};
        CHECK(ps5_memory_query(&pool));
        platform::UpdateCachedDmStats(pool.total_bytes, pool.free_bytes, pool.largest_bytes);
        CHECK((pool.free_bytes > ColdReserve::kStorageFloor) == reserve);
        swap_writes.store(&trace, std::memory_order_release);
        const bool ok = session.RestoreFromFile(path, &error);
        swap_writes.store(nullptr, std::memory_order_release);
        const auto resident = mem->GetResidency();
        const size_t disk = reserve || flex ? 17 : 22;
        std::fprintf(stderr, "packed: reserve=%d flex=%d failure=%d calls=%zu bytes=%zu+%zu "
                     "swap=%llu DM=%llu status=%s\n", int(reserve), int(flex), int(fail), trace.calls,
                     trace.bytes[0], trace.bytes[1], static_cast<unsigned long long>(resident.packed_swap_units),
                     static_cast<unsigned long long>(resident.packed_dm_bytes), ok ? "ok" : error.c_str());
        CHECK(trace.calls == 2 && trace.bytes[0] == 16 * kUnitSize && trace.bytes[1] == (disk - 16) * kUnitSize);
        CHECK(version == ui::sol::handoff::Version(path));
        if (fail) {
            CHECK(!ok && !error.empty() && kern->StopRequested() && session.RestoredGameMs() == 0);
            CHECK(std::ifstream(progress).get() == 'B' && resident.errors && resident.packed_units == 16);
            for (size_t p = 48; p < pages; ++p)
                CHECK(mem->GetUnitState(first + p) == UnitState::Unbacked);
        } else {
            CHECK(ok && session.RestoredGameMs() == 99 && std::ifstream(progress).get() == 'A');
            CHECK(!resident.errors && resident.packed_units == 22 && resident.packed_swap_units == disk);
            CHECK((resident.packed_bytes > 0) == (flex || reserve));
            CHECK(resident.packed_dm_bytes == (reserve ? PackedSlab::kBytes : 0));
            auto* heap = mem->FastmemBase() + base;
            std::vector<uint8_t> lazy(bytes, 0xff);
            CHECK(mem->ReadFastmemNoUnpack(heap, bytes, lazy.data(), bytes, nullptr, nullptr) == lazy.data());
            CHECK(lazy == expected);
            for (size_t p = 0; p < pages; ++p)
                CHECK(mem->GetUnitState(first + p) == (p % 3 ? UnitState::Unbacked : UnitState::Packed));
            for (size_t p = pages; p > 0; --p) CHECK(mem->HandleFault(heap + (p - 1) * kUnitSize));
            CHECK(!std::memcmp(heap, expected.data(), bytes) && !mem->GetResidency().packed_units);
        }
    }
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    return 0;
}

int TestPackedHeap(const std::string& root) {
    fs::create_directories(ui::SaveStore(root, 11).LivePath());
    for (auto mode : {PackedBoot::Save, PackedBoot::FailTail, PackedBoot::Pressure,
                      PackedBoot::Flex, PackedBoot::Reserve}) {
        const auto child = ::fork();
        CHECK(child >= 0);
        if (!child) ::_exit(PackedHeapBoot(root, mode));
        int status = 0;
        CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
    }
    return 0;
}

int TestThreadStartupFailure(const std::string& root) {
    ui::SaveStore saves(root, 11);
    fs::create_directories(saves.LivePath());
    const auto progress = saves.LivePath() + "/value";
    const auto path = root + "/restart.sol";
    std::ofstream(progress) << "checkpoint";
    enum Boot { Capture, FailSecond, Retry };
    for (Boot boot : {Capture, FailSecond, Retry}) {
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
        gpu::DeviceBumpBuffer ubo;
        cpu::CpuState st{};
        CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, 11));
        constexpr uint64_t entry = 0x80000100u, output = 0x80020100u;
        constexpr uint32_t program[]{
            0x52800541u, // mov w1, #42
            0x889ffc01u, // stlr w1, [x0]
            0xd4000141u, // svc #0x0a (ExitThread)
        };
        std::memcpy(mem->FastmemBase() + entry, program, sizeof(program));
        auto result = [&](int i) {
            auto* word = reinterpret_cast<uint32_t*>(mem->FastmemBase() + output + 64 * i);
            return __atomic_load_n(word, __ATOMIC_ACQUIRE);
        };
        LiveStateSession session;
        CHECK(session.Init(*mem, *kern, st, nullptr, nullptr, root, 1, 11, 11));
        if (boot == Capture) {
            kern->RequestPause();
            for (unsigned i = 0; i < 2; ++i) {
                cpu::CpuState ctl{};
                ctl.svc_num = kernel::kSvcCreateThread;
                ctl.x[1] = entry;
                ctl.x[2] = output + 64 * i;
                ctl.x[3] = 0x8002d000u - 4096u * i;
                ctl.x[4] = 30;
                ctl.x[5] = i + 1;
                CHECK(kern->HandleSvc(ctl) && !ctl.x[0]);
                ctl.svc_num = kernel::kSvcStartThread;
                ctl.x[0] = ctl.x[1];
                CHECK(kern->HandleSvc(ctl) && !ctl.x[0]);
            }
            std::thread dispatcher([&] { kern->ParkDispatcher(st); });
            for (int i = 0; i < 1000 && !kern->TryFreeze(st); ++i) ::usleep(1000);
            const bool saved = kern->Frozen() && session.SaveToFile(path, {1, 2, {}});
            kern->RequestStop();
            dispatcher.join();
            CHECK(saved && !result(0) && !result(1));
            std::ofstream(progress) << "newer";
        } else {
            CHECK(session.PrepareLoad(path));
            if (boot == FailSecond) {
                session.SetProgress([](void*, const char* label, uint64_t, uint64_t) {
                    if (label && !std::strcmp(label, "Preparing threads")) {
                        preparing_thread = pthread_self();
                        fail_thread_start.store(2, std::memory_order_release);
                    }
                }, nullptr);
            }
            std::string error;
            const bool restored = session.RestoreFromFile(path, &error);
            if (boot == FailSecond) {
                CHECK(!restored && error == "Could not prepare guest threads");
                CHECK(!fail_thread_start.load() && kern->StopRequested());
                CHECK(SaveContents(saves.LivePath()).at("value") == "newer" && fs::exists(path));
            } else {
                CHECK(restored && SaveContents(saves.LivePath()).at("value") == "checkpoint");
                for (int i = 0; i < 1000 && (!result(0) || !result(1)); ++i) ::usleep(1000);
            }
        }
        kern->Shutdown();
        const unsigned expected = boot == Retry ? 42 : 0;
        CHECK(result(0) == expected && result(1) == expected);
        jit->Shutdown();
        mem->Shutdown();
    }
    return 0;
}
#endif

// A thread that loops on poll or select is paused inside that request almost
// every time. Park one there, save through the session, then finish the same
// request both after a resume and in a fresh instance.
int TestSocketWaitCheckpoint(const std::string& root) {
    ui::SaveStore saves(root, 11);
    fs::create_directories(saves.LivePath());
    constexpr uint64_t entry = 0x80000100u, block = 0x80020100u, data = 0x80021000u;
    constexpr uint64_t control = 0x80031000u, buffer = 0x80032000u;
    constexpr uint64_t timeout_ns = 400'000'000u;
    // A guest thread polls from its own message buffer and is woken by a write.
    // The main thread selects through a user buffer and runs out its timeout.
    // A woken select reports a descriptor only while the session knows it as loopback.
    struct Case {
        bool select, timed, main;
    };
    unsigned index = 0;
    for (const Case wait : {Case{false, false, false}, Case{true, true, true}, Case{true, false, false}}) {
        const auto path = root + "/wait" + std::to_string(index++) + ".sol";
        uint64_t request = 0, input = 0, done = 0, issued = 0;
        uint32_t bsd = 0, fd = 0;
        for (bool restore : {false, true}) {
            auto mem = std::make_unique<memory::GuestMemory>();
            auto jit = std::make_unique<cpu::A64Jit>();
            auto kern = std::make_unique<kernel::Microkernel>();
            auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
            gpu::DeviceBumpBuffer ubo;
            cpu::CpuState st{};
            CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, 11));
            LiveStateSession session;
            CHECK(session.Init(*mem, *kern, st, nullptr, nullptr, root, 1, 11, 11));
            auto& ipc = kern->Ipc();
            // The caller stores stage 1 before its request, then the SVC result and stage 2.
            auto* stage = reinterpret_cast<uint32_t*>(mem->FastmemBase() + block);
            auto* ready = reinterpret_cast<uint64_t*>(mem->FastmemBase() + data);
            auto at = [&] { return __atomic_load_n(stage, __ATOMIC_ACQUIRE); };
            auto answered = [&] {
                stage[1] = uint32_t(st.x[0]);
                __atomic_store_n(stage, 2u, __ATOMIC_RELEASE);
            };
            auto finished = [&] {
                for (int i = 0; i < 10000 && at() != 2; ++i) ::usleep(1000);
                CHECK(at() == 2 && !stage[1] && *ready == done);
                const auto reply = ReadCmifResp(reinterpret_cast<uint32_t*>(mem->FastmemBase() + request), false);
                CHECK(!reply.rc && !reply.words[1] && reply.words[0] == unsigned(!wait.timed));
                if (wait.timed) CHECK(ipc.GuestNowNs() - issued >= timeout_ns - 1'000'000u);
                return 0;
            };
            std::string error;
            auto* msg = reinterpret_cast<uint32_t*>(mem->FastmemBase() + control);
            if (restore) {
                CHECK(session.PrepareLoad(path, &error) && session.RestoreFromFile(path, &error));
                CHECK(at() != 0);
                kern->ContinueLoadedWait(st);
                if (wait.main) answered();
                CHECK(!finished());
                // The descriptors the guest still holds keep their meaning and their numbers.
                BuildCmifReq(msg, 8, &fd, 1); // Recv: nothing queued on loopback, not a lost connection.
                CHECK(!ipc.SendSyncRequest(bsd, control) && ReadCmifResp(msg, false).words[1] == 35);
                const uint32_t stream[]{2, 1, 0};
                BuildCmifReq(msg, 2, stream, 3); // Socket
                CHECK(!ipc.SendSyncRequest(bsd, control) && ReadCmifResp(msg, false).words[0] == fd + 1);
            } else {
                std::strcpy(reinterpret_cast<char*>(msg), "sm:");
                uint32_t sm = 0, name[2]{};
                CHECK(!ipc.ConnectToNamedPort(&sm, control) && sm);
                std::memcpy(name, "bsd:u", 5);
                BuildCmifReq(msg, 1, name, 2);
                CHECK(!ipc.SendSyncRequest(sm, control));
                bsd = ReadCmifResp(msg, false).move_h;
                BuildCmifReq(msg, 12, nullptr, 0); // Accept yields a loopback descriptor.
                CHECK(bsd && !ipc.SendSyncRequest(bsd, control));
                fd = ReadCmifResp(msg, false).words[0];
                CHECK(fd && fd < 63);

                cpu::CpuState ctl{};
                request = wait.select ? buffer : st.tpidrro_el0;
                if (!wait.main) {
                    // x0 points at the block: stage, result, then x0..x2 of the request.
                    const uint32_t program[]{
                        0xaa0003f3u, // mov x19, x0
                        0x52800021u, // mov w1, #1
                        0x889ffe61u, // stlr w1, [x19]
                        0xf9400660u, // ldr x0, [x19, #8]
                        0xf9400a61u, // ldr x1, [x19, #16]
                        0xf9400e62u, // ldr x2, [x19, #24]
                        wait.select ? 0xd4000441u : 0xd4000421u, // svc #0x22 or #0x21 (SendSyncRequest)
                        0xb9000660u, // str w0, [x19, #4]
                        0x52800041u, // mov w1, #2
                        0x889ffe61u, // stlr w1, [x19]
                        0xd4000141u, // svc #0x0a (ExitThread)
                    };
                    std::memcpy(mem->FastmemBase() + entry, program, sizeof(program));
                    ctl.svc_num = kernel::kSvcCreateThread;
                    ctl.x[1] = entry;
                    ctl.x[2] = block;
                    ctl.x[3] = 0x8002d000u;
                    ctl.x[4] = 30;
                    ctl.x[5] = 1;
                    CHECK(kern->HandleSvc(ctl) && !ctl.x[0]);
                    if (!wait.select) request = kernel::Microkernel::kThreadTlsBaseVa + (ctl.x[1] & 0xffu) * 0x1000u;
                }
                const uint64_t regs[3]{wait.select ? request : bsd, 256, bsd};
                const uint32_t args[]{wait.select ? fd + 1 : 1, wait.timed ? 400u : UINT32_MAX,
                                      0, 0, 400000, 0, wait.timed ? 0u : 1u};
                BuildCmifReq(reinterpret_cast<uint32_t*>(mem->FastmemBase() + request), wait.select ? 5 : 6,
                             args, wait.select ? 7 : 2, false, 0, 0, 0, data, 8);
                const uint64_t mask = uint64_t{1} << fd;
                input = wait.select ? mask | 1u : uint64_t(fd) | (uint64_t{1} << 32);
                done = wait.select ? (wait.timed ? 0 : mask) : (wait.timed ? input : input | (uint64_t{1} << 48));
                *ready = input;

                // Either the main thread's request or the dispatcher that parks it.
                std::thread helper;
                struct Join {
                    kernel::Microkernel& kernel;
                    std::thread& thread;
                    ~Join() {
                        if (!thread.joinable()) return;
                        kernel.RequestStop();
                        thread.join();
                    }
                } join{*kern, helper};
                issued = ipc.GuestNowNs();
                if (wait.main) {
                    st.svc_num = wait.select ? kernel::kSvcSendSyncRequestWithUserBuffer : kernel::kSvcSendSyncRequest;
                    std::memcpy(st.x, regs, sizeof(regs));
                    __atomic_store_n(stage, 1u, __ATOMIC_RELEASE);
                    helper = std::thread([&] {
                        kern->HandleSvc(st);
                        answered();
                    });
                } else {
                    std::memcpy(stage + 2, regs, sizeof(regs));
                    ctl.svc_num = kernel::kSvcStartThread;
                    ctl.x[0] = ctl.x[1];
                    CHECK(kern->HandleSvc(ctl) && !ctl.x[0]);
                    for (int i = 0; i < 10000 && at() != 1; ++i) ::usleep(1000);
                    CHECK(at() == 1);
                }
                // Stage 1 is stored just before the SVC. Retry until the pause lands inside the wait.
                bool parked = false;
                for (int attempt = 0; attempt < (wait.main ? 1 : 200) && !parked; ++attempt) {
                    ::usleep(2000);
                    kern->RequestPause();
                    if (!wait.main) helper = std::thread([&] { kern->ParkDispatcher(st); });
                    for (int i = 0; i < 5000 && !kern->TryFreeze(st); ++i) ::usleep(1000);
                    parked = kern->Frozen() && kern->FrozenInBsdWait();
                    if (parked || wait.main) break;
                    kern->ResumeGuest();
                    helper.join();
                }
                CHECK(parked && at() == 1);
                if (!wait.timed) {
                    // A write that lands while the waiter is parked must wake it exactly once.
                    BuildCmifReq(msg, 24, &fd, 1);
                    CHECK(!ipc.SendSyncRequest(bsd, control) && ReadCmifResp(msg, false).words[0] == 8);
                }
                CHECK(session.SaveToFile(path, {1, 2, {}}, &error));
                // Saving leaves the request unanswered for the thread that still owns it.
                CHECK(at() == 1 && *ready == input);
                kern->ResumeGuest();
                helper.join();
                CHECK(!finished());
            }
            kern->Shutdown();
            jit->Shutdown();
            mem->Shutdown();
        }
    }
    return 0;
}

int TestWithoutSaveTree(const std::string& root) {
    fs::create_directory(root);
    const auto slot = root + "/memory.sol";
    for (bool restore : {false, true}) {
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
        gpu::DeviceBumpBuffer ubo;
        cpu::CpuState st{};
        CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, 0));
        LiveStateSession session;
        CHECK(session.Init(*mem, *kern, st, nullptr, nullptr, "", 1, 11, 0));
        const auto backend = session.MakeQuickBackend();
        CHECK(backend.Valid() && !(backend.expected_flags & (state::kSecGpu | state::kSecSaveTree)));
        if (!restore) {
            st.x[7] = 12345;
            CHECK(kern->FreezeQuiescentAtBoot(st));
            CHECK(session.SaveToFile(slot, {123, 456, {}}) && session.PrepareLoad(slot));
            kern->UnfreezeQuiescentAtBoot();
        } else {
            CHECK(session.RestoreFromFile(slot));
            CHECK(st.x[7] == 12345);
        }
        CHECK(!fs::exists(root + "/save") && !fs::exists(root + "/backups"));
        kern->Shutdown();
        jit->Shutdown();
        mem->Shutdown();
    }
    return 0;
}

int TestClaimedVersion(const std::string& root, bool late, bool numbered) {
    ui::SaveStore saves(root, 11);
    fs::create_directories(saves.LivePath());
    const auto progress = saves.LivePath() + "/progress";
    for (bool restore : {false, true}) {
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
        gpu::DeviceBumpBuffer ubo;
        cpu::CpuState st{};
        CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, 11));
        LiveStateSession session;
        CHECK(session.Init(*mem, *kern, st, nullptr, nullptr, root, 2, 11, 11));
        ui::sol::Store store;
        ui::sol::Menu menu;
        CHECK(store.Open(root, 11, menu, root));
        const auto path = numbered ? store.SlotPath(0) : store.ResumePath();
        if (!restore) {
            CHECK(kern->FreezeQuiescentAtBoot(st));
            std::ofstream(progress) << "first";
            st.x[7] = 1;
            CHECK(session.SaveToFile(path, {123, 456, {}}));
            std::ofstream(progress) << "other";
            st.x[7] = 2;
            CHECK(session.SaveToFile(store.SlotPath(1), {123, 456, {}}));
            std::ofstream(progress) << "newer";
            CHECK(store.WritePendingLoad(path));
            kern->UnfreezeQuiescentAtBoot();
        } else {
            std::string target, error;
            CHECK(store.ConsumePendingLoad(target) && target == path);
            const auto selected = store.ClaimedVersion(target);
            CHECK(selected.size > 0 && store.ClaimedVersion(store.SlotPath(1)).size < 0);
            const auto before = SaveContents(root + "/save");
            const auto choices = SaveContents(store.Directory());
            struct Swap {
                std::string path, other;
                bool moved = false;
                void Change() {
                    fs::rename(path, path + ".original");
                    fs::copy_file(other, path);
                    moved = true;
                }
            } swap{path, store.SlotPath(1)};
            if (late) {
                session.SetProgress([](void* u, const char* label, uint64_t, uint64_t) {
                    auto& s = *static_cast<Swap*>(u);
                    if (!s.moved && label && !std::strcmp(label, "Starting guest")) s.Change();
                }, &swap);
            } else {
                swap.Change();
                CHECK(store.ClaimedVersion(path).size < 0);
            }
            st.x[7] = 3;
            CHECK(!session.RestoreFromFile(path, &error, &selected));
            CHECK(swap.moved && !error.empty() && session.RestoredGameMs() == 0);
            CHECK(late ? kern->StopRequested() : !kern->StopRequested() && st.x[7] == 3);
            CHECK(store.FinishPendingLoad(target, false));
            CHECK(SaveContents(root + "/save") == before);
            auto expected = choices;
            if (numbered) CHECK(expected.erase("restoring") == 1);
            const auto original = fs::path(path).filename().string();
            expected[original + ".original"] = choices.at(original);
            expected[original] = choices.at("slot_1.sol");
            CHECK(SaveContents(store.Directory()) == expected);
        }
        kern->Shutdown();
        jit->Shutdown();
        mem->Shutdown();
    }
    return 0;
}

int TestClaimedVersions(const std::string& root) {
    for (bool numbered : {false, true}) {
        const auto dir = root + (numbered ? "/numbered" : "/resume");
        CHECK(TestClaimedVersion(dir + "/early", false, numbered) == 0);
        CHECK(TestClaimedVersion(dir + "/late", true, numbered) == 0);
    }
    return 0;
}

int ReopenFsReferences(const std::string& profile, const std::string& slot, const char* when) {
    auto mem = std::make_unique<memory::GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    gpu::DeviceBumpBuffer ubo;
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    cpu::CpuState st{};
    CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, profile, 11));
    kern->Ipc().SetSdmcDir((profile + "/sdmc").c_str());
    LiveStateSession session;
    CHECK(session.Init(*mem, *kern, st, nullptr, stage.get(), profile, 2, 11, 11));
    std::string error;
    CHECK(session.PrepareLoad(slot, &error));
    if (when) {
        struct ExternalWrite {
            const char* when;
            std::string path;
            bool changed;
        } edit{when, profile + "/sdmc/large.bin", false};
        session.SetProgress([](void* user, const char* label, uint64_t, uint64_t) {
            auto& write = *static_cast<ExternalWrite*>(user);
            if (write.changed || !label || std::strcmp(label, write.when)) return;
            std::fstream file(write.path, std::ios::in | std::ios::out | std::ios::binary);
            file.seekp(8ull << 20).put('X');
            file.close();
            write.changed = file.good();
        }, &edit);
        CHECK(!session.RestoreFromFile(slot, &error) && kern->StopRequested());
        CHECK(edit.changed && !error.empty() && std::ifstream(edit.path).seekg(8ull << 20).get() == 'X');
        if (!std::strcmp(when, "Reopening files"))
            CHECK(error == "Restored file contents do not match checkpoint");
        else
            CHECK(error == "Related save or SD files have changed.");
    } else {
        CHECK(session.RestoreFromFile(slot, &error) && !kern->StopRequested());
    }
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    return 0;
}

int TestExternalTrees(const std::string& data) {
    const auto root = data + "/profiles/1";
    const auto save = root + "/save";
    const auto sd = root + "/sdmc";
    const auto current = ui::SaveStore(root, 11).LivePath();
    const auto foreign = ui::SaveStore(root, 12).LivePath();
    const auto sys = save + "/sys_0000000000000002";
    const auto cache = save + "/cache_000000000000000B_65535";
    const auto temp = save + "/tmp_000000000000000B";
    const auto slot = root + "/state.sol";
    fs::create_directories(root);
    uint64_t absent = 0;
    auto stamp = [&](uint64_t& digest, uint64_t program = 11) {
        return state::ExternalTreeDigest(root, program, sd, digest);
    };
    CHECK(stamp(absent));
    fs::create_directories(current);
    std::ofstream(current + "/story") << 'A';
    uint64_t value = 0, empty = 0;
    CHECK(stamp(value) && value == absent);
    fs::create_directories(sd);
    CHECK(stamp(empty) && empty != absent);
    for (const auto& tree : {foreign, sys, cache, temp}) {
        fs::create_directories(tree);
        CHECK(stamp(value) && value != empty);
        fs::remove(tree);
        CHECK(stamp(value) && value == empty);
    }
    // A transaction directory is never a guest mount.
    fs::create_directories(current + ".incoming");
    CHECK(stamp(value) && value == empty);
    fs::remove(current + ".incoming");
    const auto zero = ui::SaveStore(root, 0).LivePath();
    uint64_t anonymous = 0;
    CHECK(stamp(anonymous, 0));
    fs::create_directories(zero);
    CHECK(stamp(value, 0) && value != anonymous && stamp(value) && value == empty);
    fs::remove(zero);
    fs::create_directories(cache);
    fs::create_directories(foreign);
    const auto closed = foreign + "/entry";
    std::ofstream(closed) << "abc";
    std::ofstream(sd + "/flag") << 'x';
    uint64_t baseline = 0;
    CHECK(stamp(baseline));
    fs::create_symlink(fs::absolute(closed), cache + "/link");
    CHECK(!stamp(value) && value == empty);
    fs::remove(cache + "/link");
    fs::create_hard_link(closed, cache + "/link");
    CHECK(!stamp(value));
    fs::remove(cache + "/link");
    fs::create_directory_symlink(fs::absolute(cache), temp);
    CHECK(!stamp(value));
    fs::remove(temp);
    CHECK(!state::ExternalTreeDigest(root, 11, sd, value, [](const void*) { return true; }));
    CHECK(value == empty && stamp(value) && value == baseline);
    auto mem = std::make_unique<memory::GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    gpu::DeviceBumpBuffer ubo;
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    cpu::CpuState st{};
    CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, root, 11));
    kern->Ipc().SetSdmcDir(sd.c_str());
    LiveStateSession session;
    CHECK(session.Init(*mem, *kern, st, nullptr, stage.get(), root, 2, 11, 11));
    CHECK(kern->FreezeQuiescentAtBoot(st));
    std::string error;
    state::Preview preview;
    CHECK(session.SaveToFile(slot, {1, 2, {}}, &error));
    CHECK(session.VerifyFile(slot, preview) && session.PrepareLoad(slot));
    const auto prior = ui::sol::handoff::Version(slot);
    // These files have no live service handle. A cached slot verification
    // must never mask a change to data outside the checkpoint.
    std::ofstream(current + "/story") << 'B';
    std::ofstream(closed) << "aXc";
    const auto before = SaveContents(save);
    CHECK(!session.PrepareLoad(slot, &error) && !error.empty());
    CHECK(!session.RestoreFromFile(slot, &error) && !kern->StopRequested());
    CHECK(SaveContents(save) == before && ui::sol::handoff::Version(slot) == prior);
    std::ofstream(closed) << "abc";
    CHECK(session.PrepareLoad(slot));
    fs::create_directory(sd + "/empty");
    CHECK(!session.PrepareLoad(slot));
    fs::remove(sd + "/empty");
    fs::remove(sd + "/flag");
    CHECK(!session.PrepareLoad(slot));
    std::ofstream(sd + "/flag") << 'x';
    CHECK(session.PrepareLoad(slot));
    const auto other = root + "/shared";
    fs::copy(sd, other, fs::copy_options::recursive);
    kern->Ipc().SetSdmcDir(other.c_str());
    LiveStateSession shared;
    CHECK(shared.Init(*mem, *kern, st, nullptr, stage.get(), root, 2, 11, 11));
    CHECK(!shared.PrepareLoad(slot) && !shared.RestoreFromFile(slot) && !kern->StopRequested());
    kern->Ipc().SetSdmcDir(sd.c_str());
    fs::create_symlink(fs::absolute(closed), cache + "/link");
    CHECK(!session.SaveToFile(slot, {2, 3, {}}, &error));
    CHECK(ui::sol::handoff::Version(slot) == prior && !fs::exists(slot + ".part"));
    fs::remove(cache + "/link");
    CHECK(session.PrepareLoad(slot));
    kern->UnfreezeQuiescentAtBoot();
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    std::fprintf(stderr, "External mounts: closed writes, new roots, SD, switches and retry verified\n");
    return 0;
}

int TestFsReferences(const std::string& data) {
    const auto profile = data + "/profiles/1";
    const auto foreign = ui::SaveStore(profile, 12).LivePath();
    const auto progress = ui::SaveStore(profile, 11).LivePath() + "/progress";
    const auto sd = profile + "/sdmc";
    const auto file = sd + "/large.bin";
    fs::create_directories(foreign);
    fs::create_directories(fs::path(progress).parent_path());
    fs::create_directories(sd + "/sub");
    std::ofstream(progress) << 'A';
    std::ofstream(foreign + "/entry") << 'F';
    std::ofstream(file) << 'A';
    constexpr uint64_t middle = 8ull << 20;
    fs::resize_file(file, 2 * middle + 1); // Only one byte outside both 8 MiB endpoints.

    auto mem = std::make_unique<memory::GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    gpu::DeviceBumpBuffer ubo;
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    cpu::CpuState st{};
    CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, profile, 11));
    auto& ipc = kern->Ipc();
    ipc.SetSdmcDir(sd.c_str());
    LiveStateSession session;
    CHECK(session.Init(*mem, *kern, st, nullptr, stage.get(), profile, 2, 11, 11));
    constexpr uint64_t tls_va = 0x80030000, path_va = 0x80021000;
    auto* tls = reinterpret_cast<uint32_t*>(mem->FastmemBase() + tls_va);
    auto* path = reinterpret_cast<char*>(mem->FastmemBase() + path_va);
    std::strcpy(path, "sm:");
    uint32_t sm = 0, name[2]{};
    CHECK(ipc.ConnectToNamedPort(&sm, path_va) == 0 && sm);
    std::memcpy(name, "fsp-srv", 7);
    BuildCmifReq(tls, 1, name, 2);
    CHECK(!ipc.SendSyncRequest(sm, tls_va));
    const auto fsp = ReadCmifResp(tls, false).move_h;
    std::memset(tls, 0, 256);
    tls[0] = 5;
    tls[1] = 8;
    tls[4] = 0x49434653u;
    CHECK(fsp && !ipc.SendSyncRequest(fsp, tls_va));
    auto open = [&](uint32_t parent, uint32_t cmd, const uint32_t* args = nullptr, uint32_t count = 0,
                    const char* rel = nullptr) -> uint32_t {
        if (rel) std::strcpy(path, rel);
        BuildCmifReq(tls, cmd, args, count, true, parent, path_va, rel ? std::strlen(rel) + 1 : 0);
        if (ipc.SendSyncRequest(fsp, tls_va)) return 0;
        const auto reply = ReadCmifResp(tls, true);
        return reply.rc ? 0 : reply.dom_obj;
    };
    uint32_t args[14]{};
    args[0] = args[10] = 1;
    const auto live = open(1, 51, args, 14);
    args[2] = 12;
    const auto other = open(1, 51, args, 14);
    const auto temp = open(1, 55), card = open(1, 18);
    args[0] = args[2] = args[10] = 0;
    args[8] = 2;
    const auto system = open(1, 52, args, 14);
    args[0] = 1;
    args[8] = 0;
    args[10] = 5 | (7 << 16);
    const auto cache = open(1, 51, args, 14);
    CHECK(live && other && temp && card && system && cache);
    const uint32_t both = 3, read = 1;
    CHECK(open(live, 9, &both, 1, "/"));
    const auto other_dir = open(other, 9, &both, 1, "/");
    CHECK(other_dir && open(card, 9, &both, 1, "/sub"));
    CHECK(open(card, 8, &read, 1, "/large.bin") && open(card, 8, &read, 1, "/large.bin"));
    CHECK(kern->FreezeQuiescentAtBoot(st));
    std::string err;
    state::IpcSnapshot service;
    state::FsSnapshot files;
    CHECK(ipc.CaptureIpcSnapshot(service, &err) && service.domain_save_roots.size() == 5);
    CHECK(ipc.CaptureFsSnapshot(files, &err) && files.dirs.size() == 3 && files.files.size() == 2);
    CHECK(ipc.RestoreIpcSnapshot(service, &err) && ipc.RestoreFsSnapshot(files, &err));
    bool classified = false;
    for (const auto& d : files.dirs) {
        if (d.dom_obj_id == other_dir)
            classified = d.fs_kind == state::FsKind::ForeignSave && d.foreign_program_id == 12 &&
                         d.rel_path == "/" && d.entries.size() == 1;
    }
    auto broken = service;
    broken.domain_save_roots.pop_back();
    const bool missing = !ipc.RestoreIpcSnapshot(broken, &err);
    broken = service;
    broken.domain_save_roots.push_back(service.domain_save_roots.front());
    const bool duplicate = !ipc.RestoreIpcSnapshot(broken, &err);
    broken = service;
    for (auto& r : broken.domain_save_roots) {
        if (r.dom_id == cache) r.index = 65536;
    }
    CHECK(!ipc.RestoreIpcSnapshot(broken, &err));
    CHECK(ipc.RestoreIpcSnapshot(service, &err));
    auto bad = files;
    bad.dirs.front().fs_kind = state::FsKind::ForeignSave;
    bad.dirs.front().foreign_program_id = 0;
    const bool unknown = !ipc.RestoreFsSnapshot(bad, &err);
    fs::rename(sd + "/sub", sd + "/away");
    state::FsSnapshot ignored;
    const bool absent = !ipc.RestoreFsSnapshot(files, &err) && !ipc.CaptureFsSnapshot(ignored, &err);
    fs::create_directory_symlink(sd + "/away", sd + "/sub");
    CHECK(!ipc.RestoreFsSnapshot(files, &err) && !ipc.CaptureFsSnapshot(ignored, &err));
    fs::remove(sd + "/sub");
    fs::rename(sd + "/away", sd + "/sub");
    CHECK(ipc.RestoreFsSnapshot(files, &err));
    // A legacy sampled record cannot establish that the middle is intact.
    bad = files;
    for (auto& f : bad.files) f.digest_bytes = 2 * middle;
    CHECK(!state::ValidateFsSnapshot(bad));
    // Validate the aggregate bound using metadata only. Repeated readers
    // consume a single budget allocation but must agree on the version.
    for (auto& f : bad.files) f.file_size = f.digest_bytes = state::kMaxFsDigestBytes;
    CHECK(state::ValidateFsSnapshot(bad));
    bad.files.back().content_digest ^= 1;
    CHECK(!state::ValidateFsSnapshot(bad));
    bad.files.back().rel_path = "/different.bin";
    bad.files.back().file_size = bad.files.back().digest_bytes = 1;
    CHECK(!state::ValidateFsSnapshot(bad));
    struct Interrupt { mutable unsigned calls = 0; } interrupt;
    auto stop = [](const void* context) { return ++static_cast<const Interrupt*>(context)->calls == 2; };
    const int fd = ::open(file.c_str(), O_RDONLY);
    uint64_t digest = 7, bytes = 9;
    CHECK(fd >= 0 && ::lseek(fd, 3, SEEK_SET) == 3);
    CHECK(!state::ComputeFdContentDigest(fd, 2 * middle + 1, &digest, &bytes, stop, &interrupt));
    CHECK(interrupt.calls == 2 && digest == 7 && bytes == 9 && ::lseek(fd, 0, SEEK_CUR) == 3);
    CHECK(!::close(fd));
    auto change = [&](char c) {
        std::fstream out(file, std::ios::binary | std::ios::in | std::ios::out);
        out.seekp(middle).put(c);
        out.close();
        return out.good();
    };
    CHECK(change('X'));
    const bool changed = !ipc.RestoreFsSnapshot(files, &err);
    CHECK(change(0) && ipc.RestoreFsSnapshot(files, &err));
    const auto slot = profile + "/state.sol";
    CHECK(session.SaveToFile(slot, {1, 2, {}}, &err));
    const auto prior = ui::sol::handoff::Version(slot);
    for (auto mount : {system, cache}) {
        CHECK(open(mount, 9, &both, 1, "/"));
        CHECK(!ipc.CaptureFsSnapshot(ignored, &err));
        CHECK(ipc.RestoreIpcSnapshot(service, &err) && ipc.RestoreFsSnapshot(files, &err));
    }
    CHECK(open(temp, 9, &both, 1, "/"));
    const bool unsupported = !session.SaveToFile(slot, {2, 3, {}}, &err) &&
                             ui::sol::handoff::Version(slot) == prior && !fs::exists(slot + ".part");
    std::fprintf(stderr, "FSP references foreign=%d missing=%d duplicate=%d unknown=%d absent=%d "
                         "middle=%d unsupported=%d\n",
                 classified, missing, duplicate, unknown, absent, changed, unsupported);
    kern->UnfreezeQuiescentAtBoot();
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    CHECK(classified && missing && duplicate && unknown && absent && changed && unsupported);

    // Reopening happens after installing the checkpoint save tree. A changed
    // external file must roll that installation back and preserve the retry.
    std::ofstream(progress) << 'B';
    const auto before = SaveContents(profile + "/save");
    for (const char* phase : {"Guest memory", "Reopening files", "Starting guest"}) {
        CHECK(!ReopenFsReferences(profile, slot, phase));
        CHECK(before == SaveContents(profile + "/save") && prior == ui::sol::handoff::Version(slot));
        CHECK(change(0));
    }
    CHECK(!ReopenFsReferences(profile, slot, nullptr));
    CHECK(std::ifstream(progress).get() == 'A' && std::ifstream(foreign + "/entry").get() == 'F');
    std::fprintf(stderr, "FSP reference rollback and retry passed\n");
    return 0;
}

int TestDisplayHandoff(const std::string& root) {
    auto mem = std::make_unique<memory::GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    gpu::DeviceBumpBuffer ubo;
    auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
    cpu::CpuState st{};
    fs::create_directories(root + "/save");
    CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, 11));
    LiveStateSession session;
    CHECK(session.Init(*mem, *kern, st, nullptr, stage1.get(), root, 1, 11, 11));
    CHECK(kern->FreezeQuiescentAtBoot(st));
    const auto slot = root + "/video.sol";
    bool unchanged = true;
    kernel::DisplayHandoffTest::VideoState(kern->Ipc(), [&](std::string& error) {
        const auto before = ui::sol::handoff::Version(slot);
        const bool saved = session.SaveToFile(slot, {123, 456, {}}, &error);
        if (!saved && (ui::sol::handoff::Version(slot) != before || fs::exists(slot + ".part")))
            unchanged = false;
        return saved;
    });
    CHECK(unchanged);
    kernel::DisplayHandoffTest::Run(*kern);
    kern->UnfreezeQuiescentAtBoot();
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    return 0;
}

// Inspect the actual descriptor owned by FSP without exposing it in the runtime API.
int GuestWriter(const std::string& path) {
    struct stat file{};
    if (::stat(path.c_str(), &file)) return -1;
    for (int fd = 3; fd < 4096; ++fd) {
        struct stat open{};
        if (::fstat(fd, &open) == 0 && open.st_dev == file.st_dev && open.st_ino == file.st_ino &&
            (::fcntl(fd, F_GETFL) & O_ACCMODE) == O_WRONLY) return fd;
    }
    return -1;
}

// Drive the same consent and preparation path as QuickSession while the synthetic
// guest is parked. No pending request may survive a refused confirmation.
int StageConfirmed(const std::string& data, unsigned profile, kernel::Microkernel& kernel,
                   StateBackend backend, ui::sol::Store& store, ui::sol::Menu& menu, ui::sol::Action action) {
    using namespace ui::sol;
    const auto versions = QuickArchives(store);
    // Even a scratch archive deleted before handoff would be an unwanted save.
    backend.save = [](void*, const std::string&, const state::Preview&, const handoff::FileVersion&,
                      std::string*) -> bool {
        std::fprintf(stderr, "Restore unexpectedly called the save backend\n");
        std::abort();
    };
    CHECK(store.SyncSlots(menu, backend.identity.title, backend.expected_schema, nullptr, nullptr,
                          backend.identity, backend.expected_flags));
    auto ready = [&] {
        return kernel.Frozen() && !kernel.StopRequested() && DisposableRestoreProfile(data, profile);
    };
    menu.states_available = backend.Valid();
    menu.restore_allowed = ready();
    CHECK(menu.CanRestore());
    menu.prefs.quick_resume = true;
    uint64_t now = 1000;
    menu.Open(now, 48000, action == Action::Continue);
    auto tap = [&](unsigned button) {
        menu.Tick(now += 20, {});
        return menu.Tick(now += 20, Input{ui::PadMap::masks[button]});
    };
    int phases = 0;
    std::string error;
    auto stage = [&](Action selected) {
        error.clear();
        return StageQuickRestore(backend, store, menu, selected, error, ready,
                                [&](const char*, float, float) { ++phases; });
    };
    constexpr unsigned cross = 0, down = 13, right = 15;
    if (action == Action::Continue) {
        CHECK(menu.page == Page::Continue && menu.focus == 0);
    } else {
        CHECK(action == Action::Load);
        CHECK(tap(down) == Action::None && tap(right) == Action::None);
        CHECK(tap(cross) == Action::None && menu.page == Page::Load && menu.slot == 0);
        CHECK(tap(cross) == Action::None && menu.page == Page::Confirm && !menu.focus);
        CHECK(!stage(action) && !error.empty() && !phases && !fs::exists(store.PendingPath()));
        CHECK(tap(down) == Action::None && Confirmed(menu, action));
    }
    const auto selected = tap(cross);
    CHECK(selected == action);
    const auto marker = data + "/profiles/" + std::to_string(profile) + "/.sol-disposable";
    fs::rename(marker, marker + ".off");
    CHECK(!stage(selected) && !error.empty() && !phases && !fs::exists(store.PendingPath()));
    fs::rename(marker + ".off", marker);
    if (action == Action::Load) {
        const auto sibling = data + "/profiles/" + std::to_string(profile) + "/save/sys_0000000000000002";
        CHECK(fs::create_directory(sibling));
        std::ofstream(sibling + "/changed") << 'B';
        CHECK(!stage(selected) && !error.empty() && !phases && !fs::exists(store.PendingPath()));
        CHECK(store.SlotUnchanged(0) && QuickArchives(store) == versions);
        CHECK(fs::remove(sibling + "/changed") && fs::remove(sibling));
    }
    CHECK(stage(selected) && error.empty() && fs::exists(store.PendingPath()));
    CHECK(phases == 1 && QuickArchives(store) == versions);
    return 0;
}

int TestLiveCycle(const std::string& data, unsigned profile, bool inject_faults) {
    constexpr uint64_t kProgramId = 0x0400123456780000ull;
    constexpr uint64_t newer_ram = 0xABCDEF0102030405ull;
    const uint64_t kProfileId = profile + 1ull;
    const auto root = data + "/profiles/" + std::to_string(profile);
    fs::create_directories(root);
    CHECK(!DisposableRestoreProfile(data, 0));
    std::ofstream(root + "/.sol-disposable") << "disposable-profile-0\n";
    CHECK(!DisposableRestoreProfile(data, profile));
    std::ofstream(root + "/.sol-disposable") << "disposable-profile-" << profile << '\n';
    CHECK(DisposableRestoreProfile(data, profile));
    ui::sol::Menu menu;
    ui::sol::Store quick;
    CHECK(quick.Open(root, kProgramId, menu, root));
    const auto sol_path = quick.SlotPath(0);
    ArchiveInventory archives;

    // Seed initial live save file before instance 1 runs.
    ui::SaveStore initial_store(root, kProgramId);
    fs::create_directories(initial_store.LivePath());
    const std::string save_file = initial_store.LivePath() + "/progress.bin";
    const std::string writer_file = initial_store.LivePath() + "/writeonly.bin";
    std::ofstream(writer_file, std::ios::binary) << "abcdefghij";
    {
        std::ofstream ofs(save_file, std::ios::binary);
        ofs << "CHECKPOINT_SAVE_V1_DATA_PAYLOAD";
    }

    uint32_t fsp_handle = 0;
    uint32_t file_dom_id = 0;
    uint32_t gpu_handle = 0;

    // --- Instance 1: mutate RAM/CPU/IPC/FS/SaveTree/Audio/GPU, then save state ---
    {
        auto mem_p = std::make_unique<memory::GuestMemory>();
        auto jit_p = std::make_unique<cpu::A64Jit>();
        auto kern_p = std::make_unique<kernel::Microkernel>();
        auto stage1_p = std::make_unique<gpu::Stage1FrontEnd>();
        auto& mem = *mem_p;
        auto& jit = *jit_p;
        auto& kern = *kern_p;
        auto& stage1 = *stage1_p;
        cpu::CpuState st{};
        gpu::DeviceBumpBuffer ubo;
        CHECK(SetupInstance(mem, jit, kern, stage1, ubo, st, root, kProgramId));

        LiveStateSession session;
        CHECK(session.Init(mem, kern, st, nullptr, &stage1, root, kProfileId, kProgramId, kProgramId));
        const auto backend = session.MakeQuickBackend();
        CHECK(backend.Valid());
        CHECK(backend.expected_schema == state::Archive::SchemaVersion());

        // Mutate CPU registers and guest stack memory.
        st.x[0] = 0x1122334455667788ull;
        st.x[7] = 0xCAFEBABE12345678ull;
        st.pc = 0x80000004ull;
        const uint64_t magic_ram = 0xDEADBEEFCAFE0042ull;
        std::memcpy(mem.FastmemBase() + 0x80020100ull, &magic_ram, sizeof(magic_ram));

        // Open sm -> fsp-srv (domain) -> SaveDataFileSystem -> OpenFile("/progress.bin") and read 11 bytes.
        constexpr uint64_t kTlsVa = 0x80030000ull;
        constexpr uint64_t kPortNameVa = 0x80020F00ull;
        std::strcpy(reinterpret_cast<char*>(mem.FastmemBase() + kPortNameVa), "sm:");
        auto* tls = reinterpret_cast<uint32_t*>(mem.FastmemBase() + kTlsVa);
        uint32_t sm_h = 0;
        CHECK(kern.Ipc().ConnectToNamedPort(&sm_h, kPortNameVa) == 0u && sm_h != 0u);
        // 1. GetService("fsp-srv") via sm
        uint32_t sm_args[2]{};
        std::memcpy(sm_args, "fsp-srv", 7);
        BuildCmifReq(tls, 1u, sm_args, 2u);
        CHECK(kern.Ipc().SendSyncRequest(sm_h, kTlsVa) == 0u);
        const auto rep_fsp = ReadCmifResp(tls, false);
        CHECK(rep_fsp.rc == 0u && rep_fsp.move_h != 0u);
        fsp_handle = rep_fsp.move_h;

        // 2. Convert fsp-srv session to domain (control cmd 0)
        std::memset(tls, 0, 256);
        tls[0] = 5u; // Control
        tls[1] = 8u;
        tls[4] = 0x49434653u;
        tls[6] = 0u; // ConvertCurrentObjectToDomain
        CHECK(kern.Ipc().SendSyncRequest(fsp_handle, kTlsVa) == 0u);

        // 3. OpenSaveDataFileSystem (cmd 51)
        uint32_t save_args[14]{};
        save_args[0] = 1u; // User space
        save_args[10] = 1u; // SaveDataType::Account
        BuildCmifReq(tls, 51u, save_args, 14u, true, 1u);
        CHECK(kern.Ipc().SendSyncRequest(fsp_handle, kTlsVa) == 0u);
        const auto rep_sfs = ReadCmifResp(tls, true);
        CHECK(rep_sfs.rc == 0u && rep_sfs.dom_obj >= 2u);
        const uint32_t sfs_dom = rep_sfs.dom_obj;

        // 4. OpenFile(Read|Write, "/progress.bin") -> cmd 8 on sfs_dom
        const uint64_t path_va = 0x80021000ull;
        std::memset(mem.FastmemBase() + path_va, 0, 0x301);
        std::strcpy(reinterpret_cast<char*>(mem.FastmemBase() + path_va), "/progress.bin");
        uint32_t open_args[1]{3u}; // Read | Write
        BuildCmifReq(tls, 8u, open_args, 1u, true, sfs_dom, path_va, 0x301);
        CHECK(kern.Ipc().SendSyncRequest(fsp_handle, kTlsVa) == 0u);
        const auto rep_file = ReadCmifResp(tls, true);
        CHECK(rep_file.rc == 0u && rep_file.dom_obj >= 2u);
        file_dom_id = rep_file.dom_obj;

        CHECK(GuestWriter(writer_file) == -1);
        std::strcpy(reinterpret_cast<char*>(mem.FastmemBase() + path_va), "/writeonly.bin");
        open_args[0] = 2u;
        BuildCmifReq(tls, 8u, open_args, 1u, true, sfs_dom, path_va, 0x301);
        CHECK(kern.Ipc().SendSyncRequest(fsp_handle, kTlsVa) == 0u);
        const auto writer = ReadCmifResp(tls, true);
        CHECK(writer.rc == 0u && writer.dom_obj >= 2u && writer.dom_obj != file_dom_id);
        const int fd = GuestWriter(writer_file);
        CHECK(fd >= 0 && ::lseek(fd, 4, SEEK_SET) == 4);
        char denied = 0;
        CHECK(::pread(fd, &denied, 1, 0) == -1 && errno == EBADF);

        // 5. Also open nx2:gpu session to verify non-FS IPC handles survive restore.
        std::memset(sm_args, 0, sizeof(sm_args));
        std::memcpy(sm_args, "nx2:gpu", 7);
        BuildCmifReq(tls, 1u, sm_args, 2u);
        CHECK(kern.Ipc().SendSyncRequest(sm_h, kTlsVa) == 0u);
        const auto rep_gpu = ReadCmifResp(tls, false);
        CHECK(rep_gpu.rc == 0u && rep_gpu.move_h != 0u);
        gpu_handle = rep_gpu.move_h;

        // Populate Stage1 register state so we verify Stage1 snapshot round-trip.
        stage1.SelectChannel(1);
        const uint32_t s1_words[2] = {0x20010556u, 1u};
        stage1.ProcessPushbuffer(s1_words, 2u);
        // Leave one compute dependency pending across the guest restart.
        uint32_t descriptor[64]{};
        descriptor[4] = 1u << 14;
        descriptor[18] = 0x30;
        descriptor[24] = kCounter;
        descriptor[25] = (1u << 23) | (1u << 30);
        descriptor[26] = 42;
        std::memcpy(mem.FastmemBase() + kQmd, descriptor, sizeof(descriptor));
        const uint32_t enqueue[] = {0x20010000u, 0xc7c0u, 0x200100adu, kQmd >> 8, 0x800300b0u};
        stage1.ProcessPushbuffer(enqueue, std::size(enqueue));
        stage1.EndFrame();

        // Map aliased HID shared memory at a 64 KiB-aligned VA (mirrors real Switch 2 layout).
        constexpr uint64_t kHidVa = 0x2f46870000ull;
        CHECK(kern.Ipc().MapSharedMemory(kernel::IpcHle::kHidShmemHandle, kHidVa,
                                         kernel::IpcHle::kHidShmemSize) == 0u);
        kern.RegisterMemoryRegion(kHidVa, kernel::IpcHle::kHidShmemSize, 6, 3);
        uint32_t hid_cond[4]{};
        std::memcpy(hid_cond, mem.FastmemBase() + kHidVa + 0x3E200u, sizeof(hid_cond));
        CHECK(hid_cond[1] == 1u && hid_cond[3] == 1u);

        // Freeze kernel quiescently and capture state.
        CHECK(kern.FreezeQuiescentAtBoot(st));
        kernel::DisplayHandoffTest::PrepareVideo(kern.Ipc());

        state::Preview preview{123456789ull, 42000ull, {0x89, 0x50, 0x4E, 0x47}};
        std::string err;
        if (inject_faults) {
            // A backup import can finish while the guest GPU is draining. The
            // user approved an empty slot, not overwriting that newer file.
            auto other = quick.SlotPath(5);
            session.SetProgress([](void* u, const char* title, uint64_t, uint64_t) {
                if (!std::strcmp(title, "Syncing GPU state"))
                    std::ofstream(*static_cast<std::string*>(u)) << "unrelated";
            }, &other);
            CHECK(!session.SaveToFile(other, preview, &err));
            session.SetProgress(nullptr, nullptr);
            std::string content;
            CHECK(!err.empty() && (std::ifstream(other) >> content) && content == "unrelated" &&
                  !fs::exists(other + ".part"));
            fs::remove(other);
            err.clear();
        }
        CHECK(backend.save(backend.user, sol_path, preview, ui::sol::handoff::Version(sol_path), &err));
        CHECK(::lseek(fd, 0, SEEK_CUR) == 4);
        CHECK(::pread(fd, &denied, 1, 0) == -1 && errno == EBADF);
        if (inject_faults) {
            // Identical bytes at the same pathname still cannot identify a replaced file.
            fs::rename(writer_file, writer_file + ".old");
            fs::copy_file(writer_file + ".old", writer_file);
            state::FsSnapshot rejected;
            CHECK(!kern.Ipc().CaptureFsSnapshot(rejected, &err));
            fs::rename(writer_file + ".old", writer_file);
            err.clear();
        }

        // Verify overwriting an existing .sol slot when a leftover .part file exists succeeds cleanly.
        {
            std::ofstream part_ofs(sol_path + ".part", std::ios::binary | std::ios::trunc);
            part_ofs << "stale-part";
        }
        CHECK(backend.save(backend.user, sol_path, preview, ui::sol::handoff::Version(sol_path), &err));
        CHECK(!fs::exists(sol_path + ".part"));

        state::Preview checked{};
        CHECK(backend.verify(backend.user, sol_path, checked, &err));
        CHECK(checked.created == 123456789ull && checked.game_ms == 42000ull);
        CHECK(backend.identity == session.Key());
        CHECK(backend.expected_flags & state::kUsesStage1);
        CHECK(quick.SyncSlots(menu, kProgramId, backend.expected_schema, nullptr, nullptr, backend.identity,
                              backend.expected_flags | state::kUsesRecorder));
        CHECK(menu.slots[0].status == ui::sol::SlotStatus::Incompatible && menu.slots[0].Occupied());
        CHECK(quick.SyncSlots(menu, kProgramId, backend.expected_schema, nullptr, nullptr, backend.identity,
                              backend.expected_flags));
        CHECK(menu.slots[0].Used());
        auto wrong = backend.identity;
        ++wrong.image;
        CHECK(quick.SyncSlots(menu, kProgramId, backend.expected_schema, nullptr, nullptr, wrong));
        CHECK(menu.slots[0].status == ui::sol::SlotStatus::Incompatible && menu.slots[0].Occupied());
        wrong = backend.identity;
        ++wrong.player;
        CHECK(quick.SyncSlots(menu, kProgramId, backend.expected_schema, nullptr, nullptr, wrong));
        CHECK(!menu.slots[0].Used() && menu.slots[0].Occupied());
        CHECK(backend.save(backend.user, quick.ResumePath(), preview,
                           ui::sol::handoff::Version(quick.ResumePath()), &err));
        if (inject_faults) SeedObsoleteArchives(quick);
        archives = QuickArchives(quick);
        CHECK(archives.contains("slot_0.sol") && archives.contains("resume.sol"));

        // Advance to B using the same live file handle. Selecting A must leave
        // both the guest and its archives untouched until the fresh boot.
        std::ofstream(save_file, std::ios::binary | std::ios::trunc) << "NEWER_POST_CHECKPOINT_PROGRESS";
        std::memcpy(mem.FastmemBase() + 0x80020100ull, &newer_ram, sizeof(newer_ram));
        st.x[7] = 999;
        CHECK(StageConfirmed(data, profile, kern, backend, quick, menu, ui::sol::Action::Load) == 0);
        CHECK(st.x[7] == 999 && !std::memcmp(mem.FastmemBase() + 0x80020100ull, &newer_ram, sizeof(newer_ram)));
        CHECK(SaveContents(initial_store.LivePath()).at("progress.bin") == "NEWER_POST_CHECKPOINT_PROGRESS");
        CHECK(QuickArchives(quick) == archives);

        kern.UnfreezeQuiescentAtBoot();
        kern.Shutdown();
        CHECK(::fcntl(fd, F_GETFD) == -1 && errno == EBADF);
        CHECK(GuestWriter(writer_file) == -1);
        jit.Shutdown();
        mem.Shutdown();
    }

    // --- Instance 2: fresh boot -> RestoreFromFile -> verify everything restored cleanly ---
    const auto before = SaveContents(root + "/save");
    for (const char* fault : {"Guest memory", "Integrity", "Graphics state", "Reopening files", "Preparing threads",
                               "Starting guest"}) {
        if (!inject_faults) break;
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
        cpu::CpuState st{};
        gpu::DeviceBumpBuffer ubo;
        CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, kProgramId));
        LiveStateSession session;
        CHECK(session.Init(*mem, *kern, st, nullptr, stage1.get(), root, kProfileId, kProgramId, kProgramId));
        const auto retry = root + "/pending_resume.sol";
        fs::copy_file(sol_path, retry, fs::copy_options::overwrite_existing);
        std::string err;
        CHECK(session.PrepareLoad(retry, &err));
        struct Fault {
            kernel::Microkernel* kernel;
            std::string label;
            std::string path;
            bool hit = false;
        } inject{kern.get(), fault, save_file};
        st.x[7] = newer_ram;
        std::memcpy(mem->FastmemBase() + 0x80020100ull, &newer_ram, sizeof(newer_ram));
        if (inject.label == "Integrity") {
            // Keep the header readable but make the final compressed stream CRC fail.
            std::fstream f(retry, std::ios::in | std::ios::out | std::ios::binary);
            state::HeaderV2 header{};
            f.read(reinterpret_cast<char*>(&header), sizeof(header));
            header.body_crc ^= 1u;
            header.header_crc = state::Crc32(&header, offsetof(state::HeaderV2, header_crc));
            f.seekp(0);
            f.write(reinterpret_cast<const char*>(&header), sizeof(header));
            CHECK(f.good());
        } else {
            session.SetProgress([](void* user, const char* label, uint64_t, uint64_t) {
                auto& fault = *static_cast<Fault*>(user);
                if (!label || fault.label != label || fault.hit) return;
                fault.hit = true;
                if (fault.label == "Reopening files") fs::remove(fault.path);
                else fault.kernel->RequestStop();
            }, &inject);
        }
        CHECK(!session.RestoreFromFile(retry, &err));
        CHECK(session.RestoredGameMs() == 0);
        if (inject.label == "Starting guest") {
            using Probe = kernel::DisplayHandoffTest;
            const auto clock = Probe::AudioClock(kern->Ipc()), ticks = Probe::AudioCredits(kern->Ipc());
            ::usleep(50000);
            CHECK(Probe::AudioClock(kern->Ipc()) == clock && Probe::AudioCredits(kern->Ipc()) == ticks);
        }
        if (inject.label == "Guest memory") {
            CHECK(st.x[7] == newer_ram);
            CHECK(!std::memcmp(mem->FastmemBase() + 0x80020100ull, &newer_ram, sizeof(newer_ram)));
        }
        CHECK(inject.hit || err == "State integrity check failed");
        CHECK(!err.empty() && fs::exists(retry) && SaveContents(root + "/save") == before);
        kern->Shutdown();
        CHECK(GuestWriter(writer_file) == -1);
        jit->Shutdown();
        mem->Shutdown();
        CHECK(ui::SaveStore(root, kProgramId).Recover() == ui::SaveStore::Result::Ok);
        CHECK(SaveContents(root + "/save") == before);
    }
    {
        auto mem_p = std::make_unique<memory::GuestMemory>();
        auto jit_p = std::make_unique<cpu::A64Jit>();
        auto kern_p = std::make_unique<kernel::Microkernel>();
        auto stage1_p = std::make_unique<gpu::Stage1FrontEnd>();
        auto& mem = *mem_p;
        auto& jit = *jit_p;
        auto& kern = *kern_p;
        auto& stage1 = *stage1_p;
        cpu::CpuState st{};
        gpu::DeviceBumpBuffer ubo;
        CHECK(SetupInstance(mem, jit, kern, stage1, ubo, st, root, kProgramId));

        LiveStateSession session;
        CHECK(session.Init(mem, kern, st, nullptr, &stage1, root, kProfileId, kProgramId, kProgramId));

        ui::sol::Store boot;
        std::string err, target;
        if (inject_faults) {
            st.x[7] = newer_ram;
            std::memcpy(mem.FastmemBase() + 0x80020100ull, &newer_ram, sizeof(newer_ram));
            auto rejected = [&](LiveStateSession& other, const std::string& source) {
                state::Preview preview{};
                return !other.VerifyFile(source, preview) && !other.PrepareLoad(source) &&
                       !other.RestoreFromFile(source) && !kern.StopRequested() && st.x[7] == newer_ram &&
                       !std::memcmp(mem.FastmemBase() + 0x80020100ull, &newer_ram, sizeof(newer_ram));
            };
            LiveStateSession no_gpu, no_saves;
            CHECK(no_gpu.Init(mem, kern, st, nullptr, nullptr, root, kProfileId, kProgramId, kProgramId));
            CHECK(rejected(no_gpu, sol_path));
            CHECK(!no_saves.Init(mem, kern, st, nullptr, &stage1, "", kProfileId, kProgramId, kProgramId));
            CHECK(no_saves.Init(mem, kern, st, nullptr, &stage1, "", kProfileId, kProgramId, 0));
            CHECK(rejected(no_saves, sol_path));
            const auto other = root + "/recorder.sol";
            fs::copy_file(sol_path, other);
            {
                std::fstream file(other, std::ios::binary | std::ios::in | std::ios::out);
                state::HeaderV2 header{};
                file.read(reinterpret_cast<char*>(&header), sizeof(header));
                header.flags |= state::kUsesRecorder;
                header.header_crc = state::Crc32(&header, offsetof(state::HeaderV2, header_crc));
                file.seekp(0);
                file.write(reinterpret_cast<const char*>(&header), sizeof(header));
                CHECK(file.good());
            }
            CHECK(rejected(session, other));
            CHECK(session.PrepareLoad(sol_path));
            fs::rename(root + "/save", root + "/offline");
            CHECK(rejected(session, sol_path));
            CHECK(fs::create_directory(root + "/save"));
            CHECK(rejected(session, sol_path) && fs::is_empty(root + "/save"));
            CHECK(fs::remove(root + "/save"));
            fs::rename(root + "/offline", root + "/save");
            CHECK(SaveContents(root + "/save") == before);
        }
        CHECK(boot.Open(root, kProgramId, menu, root));
        CHECK(boot.ConsumePendingLoad(target) && target == sol_path);
        const auto selected = boot.ClaimedVersion(target);
        CHECK(selected.size > 0);
        CHECK(session.RestoredGameMs() == 0);
        // Simulate a slow final disk commit while all guest threads are parked.
        // The audio device must not consume the restored queues or grant ticks.
        using Probe = kernel::DisplayHandoffTest;
        struct AudioProbe {
            kernel::IpcHle& ipc;
            bool hit = false;
            uint64_t ticks_before = 0, ticks_after = 0;
            uint64_t frames_before = 0, frames_after = 0;
        } pump{kern.Ipc()};
        if (inject_faults) {
            session.SetProgress([](void* user, const char* label, uint64_t, uint64_t) {
                auto& probe = *static_cast<AudioProbe*>(user);
                if (!label || std::strcmp(label, "Starting guest") || probe.hit) return;
                probe.hit = true;
                probe.ticks_before = Probe::AudioCredits(probe.ipc);
                probe.frames_before = Probe::AudioClock(probe.ipc);
                ::usleep(50000);
                probe.ticks_after = Probe::AudioCredits(probe.ipc);
                probe.frames_after = Probe::AudioClock(probe.ipc);
            }, &pump);
        }
        CHECK(session.RestoreFromFile(target, &err, &selected));
        session.SetProgress(nullptr, nullptr);
        if (inject_faults) {
            CHECK(pump.hit && pump.frames_before == pump.frames_after);
            CHECK(pump.ticks_before == pump.ticks_after);
            for (int i = 0; i < 100 && Probe::AudioClock(pump.ipc) == pump.frames_after; ++i)
                ::usleep(5000);
            CHECK(Probe::AudioClock(pump.ipc) > pump.frames_after);
        }
        CHECK(session.RestoredGameMs() == 42000);
        kernel::DisplayHandoffTest::VerifyVideo(kern.Ipc());
        CHECK(boot.FinishPendingLoad(target, true));
        CHECK(boot.SyncSlots(menu, kProgramId, state::Archive::SchemaVersion(), nullptr, nullptr, session.Key()));
        CHECK(menu.slots[0].Used() && menu.slots[0].created == 123456789ull && menu.slots[0].game_ms == 42000);
        CHECK(QuickArchives(boot) == archives && !fs::exists(boot.PendingPath()));

        std::vector<uint32_t> releases;
        stage1.SetSemaphoreExCallback(nullptr, nullptr);
        stage1.SetSemaphoreCallback([](uint64_t va, uint32_t value, bool, gpu::ReleasePoint, void* user) {
            if (va == kCounter) static_cast<std::vector<uint32_t>*>(user)->push_back(value);
        }, &releases);
        stage1.BeginFrame(1);
        stage1.SelectChannel(1);
        const uint32_t release[] = {0x200100adu, kQmd >> 8, 0x800700b0u};
        stage1.ProcessPushbuffer(release, std::size(release));
        stage1.EndFrame();
        CHECK(releases == std::vector<uint32_t>{42});
        stage1.SetSemaphoreCallback(nullptr, nullptr);

        // 1. Verify CPU registers & RAM restored.
        CHECK(st.pc == 0x80000004ull);
        CHECK(st.x[0] == 0x1122334455667788ull);
        CHECK(st.x[7] == 0xCAFEBABE12345678ull);
        uint64_t got_ram = 0;
        std::memcpy(&got_ram, mem.FastmemBase() + 0x80020100ull, sizeof(got_ram));
        CHECK(got_ram == 0xDEADBEEFCAFE0042ull);

        // 2. Verify live save file was atomically restored to checkpoint contents!
        {
            std::string contents;
            std::ifstream ifs(save_file, std::ios::binary);
            std::getline(ifs, contents);
            CHECK(contents == "CHECKPOINT_SAVE_V1_DATA_PAYLOAD");
        }

        // 3. Verify restored FSP domain file handle works immediately via SendSyncRequest (Read cmd 0)!
        constexpr uint64_t kTlsVa = 0x80030000ull;
        auto* tls = reinterpret_cast<uint32_t*>(mem.FastmemBase() + kTlsVa);
        const uint64_t out_va = 0x80022000ull;
        std::memset(mem.FastmemBase() + out_va, 0, 64);
        uint32_t read_args[6]{0u, 0u, 11u, 0u, 11u, 0u}; // option=0, offset=11 ("SAVE_V1_DAT"), size=11
        BuildCmifReq(tls, 0u, read_args, 6u, true, file_dom_id, 0, 0, out_va, 11);
        CHECK(kern.Ipc().SendSyncRequest(fsp_handle, kTlsVa) == 0u);
        const auto rep_read = ReadCmifResp(tls, true);
        CHECK(rep_read.rc == 0u && rep_read.words[0] == 11u);
        CHECK(std::memcmp(mem.FastmemBase() + out_va, "SAVE_V1_DAT", 11) == 0);
        const int fd = GuestWriter(writer_file);
        CHECK(fd >= 0 && ::lseek(fd, 0, SEEK_CUR) == 4);
        char denied = 0;
        CHECK(::pread(fd, &denied, 1, 0) == -1 && errno == EBADF);
        CHECK(::write(fd, "XY", 2) == 2 && ::lseek(fd, 0, SEEK_CUR) == 6);
        CHECK(SaveContents(initial_store.LivePath()).at("writeonly.bin") == "abcdXYghij");

        // 4. Verify non-FS IPC handle (nx2:gpu) remained live and valid (not ServiceKind::None!).
        BuildCmifReq(tls, 0u, nullptr, 0u, false, 0u);
        CHECK(kern.Ipc().SendSyncRequest(gpu_handle, kTlsVa) == 0u);

        // 4b. Verify aliased HID shared memory was remapped in fastmem and refreshed.
        constexpr uint64_t kHidVa = 0x2f46870000ull;
        CHECK(mem.IsUnitPinned(kernel::IpcHle::kHidShmemFirstUnit));
        uint32_t restored_cond[4]{};
        std::memcpy(restored_cond, mem.FastmemBase() + kHidVa + 0x3E200u, sizeof(restored_cond));
        CHECK(restored_cond[1] == 1u && restored_cond[3] == 1u);
        int64_t debug_pad_total = 0;
        std::memcpy(&debug_pad_total, mem.FastmemBase() + kHidVa + 0x008u, sizeof(debug_pad_total));
        CHECK(debug_pad_total == 17);
        volatile uint32_t npad0_style = 0;
        std::memcpy(const_cast<uint32_t*>(&npad0_style), mem.FastmemBase() + kHidVa + 0x9A00u, sizeof(uint32_t));
        (void)npad0_style;

        // 5. Verify tampered archive is rejected cleanly without touching restored save file!
        const std::string bad_sol = root + "/tampered.sol";
        fs::copy_file(sol_path, bad_sol, fs::copy_options::overwrite_existing);
        state::Preview dummy{};
        CHECK(session.VerifyFile(bad_sol, dummy, &err));
        const auto modified = fs::last_write_time(bad_sol);
        fs::rename(bad_sol, bad_sol + ".old");
        fs::copy_file(bad_sol + ".old", bad_sol);
        {
            std::fstream f(bad_sol, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(-16, std::ios::end);
            const char c = static_cast<char>(f.get() ^ 0xFF);
            f.seekp(-16, std::ios::end);
            f.put(c);
        }
        fs::last_write_time(bad_sol, modified);
        CHECK(!session.PrepareLoad(bad_sol, &err));
        CHECK(!session.VerifyFile(bad_sol, dummy, &err));
        CHECK(kern.FreezeQuiescentAtBoot(st));
        // The separate Quick Resume request can be abandoned and retried.
        // Mutate the live tree again so the next boot must actually restore it.
        std::ofstream(save_file, std::ios::binary | std::ios::trunc) << "NEW_PROGRESS_AFTER_LOAD";
        CHECK(StageConfirmed(data, profile, kern, session.MakeQuickBackend(), boot, menu,
                             ui::sol::Action::Continue) == 0);
        CHECK(boot.ConsumePendingLoad(target) && target == boot.ResumePath() && boot.FinishPendingLoad(target, false));
        ui::sol::Store retry;
        CHECK(retry.Open(root, kProgramId, menu, root) && menu.resume.Used());
        CHECK(StageConfirmed(data, profile, kern, session.MakeQuickBackend(), retry, menu,
                             ui::sol::Action::Continue) == 0);
        CHECK(QuickArchives(retry) == archives);
        kern.UnfreezeQuiescentAtBoot();
        kern.Shutdown();
        CHECK(::fcntl(fd, F_GETFD) == -1 && errno == EBADF);
        CHECK(GuestWriter(writer_file) == -1);
        jit.Shutdown();
        mem.Shutdown();
    }

    // Quick Resume boots a fresh kernel with independent mappings.
    {
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        gpu::DeviceBumpBuffer ubo;
        auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
        cpu::CpuState st{};
        CHECK(SetupInstance(*mem, *jit, *kern, *stage1, ubo, st, root, kProgramId));
        LiveStateSession session;
        CHECK(session.Init(*mem, *kern, st, nullptr, stage1.get(), root, kProfileId, kProgramId, kProgramId));
        ui::sol::Store boot;
        std::string err, target;
        CHECK(boot.Open(root, kProgramId, menu, root));
        CHECK(SaveContents(initial_store.LivePath()).at("progress.bin") == "NEW_PROGRESS_AFTER_LOAD");
        CHECK(boot.ConsumePendingLoad(target) && target == boot.ResumePath());
        const auto selected = boot.ClaimedVersion(target);
        CHECK(selected.size > 0 && session.RestoreFromFile(target, &err, &selected));
        CHECK(session.RestoredGameMs() == 42000);
        CHECK(boot.FinishPendingLoad(target, true) && !fs::exists(target));
        CHECK(archives.erase("resume.sol") == 1 && QuickArchives(boot) == archives);
        const int fd = GuestWriter(writer_file);
        CHECK(fd >= 0 && ::lseek(fd, 0, SEEK_CUR) == 4);
        CHECK(st.x[7] == 0xCAFEBABE12345678ull);
        uint64_t restored = 0;
        std::memcpy(&restored, mem->FastmemBase() + 0x80020100ull, sizeof(restored));
        CHECK(restored == 0xDEADBEEFCAFE0042ull);
        std::string progress;
        std::ifstream(save_file) >> progress;
        CHECK(progress == "CHECKPOINT_SAVE_V1_DATA_PAYLOAD");
        auto* tls = reinterpret_cast<uint32_t*>(mem->FastmemBase() + 0x80030000ull);
        const uint64_t out = 0x80022000ull;
        uint32_t read[6]{0u, 0u, 0u, 0u, 8u, 0u};
        BuildCmifReq(tls, 0u, read, 6u, true, file_dom_id, 0, 0, out, 8);
        CHECK(kern->Ipc().SendSyncRequest(fsp_handle, 0x80030000ull) == 0u);
        CHECK(ReadCmifResp(tls, true).rc == 0u && !std::memcmp(mem->FastmemBase() + out, progress.data(), 8));
        // A failed transfer may stop this guest. Keep it after the final handoff.
        std::ofstream(save_file, std::ios::binary | std::ios::trunc) << "UNTOUCHED_BEFORE_TAMPERED_RESTORE";
        CHECK(!session.RestoreFromFile(root + "/tampered.sol", &err));
        CHECK(session.RestoredGameMs() == 0);
        std::string contents;
        std::ifstream(save_file) >> contents;
        CHECK(contents == "UNTOUCHED_BEFORE_TAMPERED_RESTORE");
        kern->Shutdown();
        CHECK(::fcntl(fd, F_GETFD) == -1 && errno == EBADF);
        CHECK(GuestWriter(writer_file) == -1);
        jit->Shutdown();
        mem->Shutdown();
    }
    return 0;
}
} // namespace

#include "sol_session_test.h"
#ifdef MARIACHII_SOL_SESSION_TEST
#include "sol_guest_report.h"
#endif
#ifdef MARIACHII_SOL_VIDEO_TEST
#include "sol_video_test.h"
#endif

int main(int argc, char** argv) {
#ifdef MARIACHII_SOL_SESSION_TEST
    if (argc > 1 && std::strcmp(argv[1], "--quick-session") != 0)
        return RunSolLoopback(argc, argv);
#endif
    const char* tmp = std::getenv("TMPDIR");
    std::string tmp_dir = std::string(tmp && *tmp == '/' ? tmp : "/tmp") + "/mariachii-live-state-XXXXXX";
    CHECK(mkdtemp(tmp_dir.data()) != nullptr);
    const std::string root(tmp_dir);
    struct Cleanup {
        std::string dir;
        ~Cleanup() { fs::remove_all(dir); }
    } cleanup{root};

    if (argc == 2 && !std::strcmp(argv[1], "--quick-session")) return SolSessionTest::Run(root);
#ifdef MARIACHII_SOL_VIDEO_TEST
    if (argc == 2 && !std::strcmp(argv[1], "--sol-video")) return TestSolVideo(root);
#endif
    if (argc == 2 && !std::strcmp(argv[1], "--large-heap")) return TestHeapRoundTrip(root, 1024);
    if (argc == 2 && !std::strcmp(argv[1], "--heap")) return TestHeapRoundTrip(root, 4);
#ifdef MARIACHII_SAVE_FAULT_TEST
    if (argc == 2 && !std::strcmp(argv[1], "--packed")) return TestPackedHeap(root);
    if (argc == 2 && !std::strcmp(argv[1], "--replacement")) return TestArchiveReplace(root);
    if (argc == 2 && !std::strcmp(argv[1], "--media")) {
        const int local = TestInterruptedPicture(root, false);
        const int usb = TestInterruptedPicture(root, true);
        return local || usb;
    }
#endif
    if (argc == 2 && !std::strcmp(argv[1], "--socket-wait")) return TestSocketWaitCheckpoint(root + "/sockets");
    if (argc == 2 && !std::strcmp(argv[1], "--startup")) return TestLiveCycle(root + "/sessions", 1, true);
    if (argc == 2 && !std::strcmp(argv[1], "--fs-references")) return TestFsReferences(root);
    if (argc == 2 && !std::strcmp(argv[1], "--external-trees")) return TestExternalTrees(root);
    if (argc == 2 && !std::strcmp(argv[1], "--video")) return TestDisplayHandoff(root + "/handoff");
    if (argc == 2 && !std::strcmp(argv[1], "--identity")) return TestClaimedVersions(root);
    CHECK(TestHidRestore(root) == 0);
    CHECK(TestHeapRoundTrip(root + "/heap", 4) == 0);
    CHECK(TestFsReferences(root + "/mounts") == 0);
    CHECK(TestExternalTrees(root + "/external") == 0);
    CHECK(TestLegacyDuplicates(root) == 0);
    CHECK(TestRejectedInstall(root) == 0);
    CHECK(TestInterruptedSwap(root) == 0);
    CHECK(TestQuickFiles(root) == 0);
#ifdef MARIACHII_SAVE_FAULT_TEST
    CHECK(TestInterruptedPicture(root, false) == 0);
    CHECK(TestInterruptedPicture(root, true) == 0);
    CHECK(TestSaveFaults(root) == 0);
    CHECK(TestInterruptedSlotLoad(root) == 0);
    CHECK(TestThreadStartupFailure(root + "/start") == 0);
#endif
    CHECK(TestSocketWaitCheckpoint(root + "/sockets") == 0);
    const int cycles = argc == 2 && !std::strcmp(argv[1], "--soak") ? 20 : 1;
    for (int i = 0; i < cycles; ++i) {
        const int profile = 1 + i % 2;
        CHECK(TestLiveCycle(root + "/sessions", profile, i == 0) == 0);
    }
    CHECK(TestWithoutSaveTree(root + "/memory") == 0);
    CHECK(TestClaimedVersions(root) == 0);
    CHECK(TestDisplayHandoff(root + "/handoff") == 0);
#ifdef MARIACHII_SAVE_FAULT_TEST
    CHECK(TestArchiveReplace(root) == 0);
#endif
    std::printf("live_state_backend_test PASS (%d cycles)\n", cycles);
    return 0;
}
