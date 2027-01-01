// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/debug_server.h"
#include "kernel/ipc_hle.h"
#include "loader/nup_archive.h"
#include "platform/ps5/pad_state.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
void mariachii_host_reset_mock_pads(void);
void mariachii_host_set_mock_pad(uint32_t slot, int32_t user_id, int32_t port_type,
                                 const void* sample120, bool enabled);
}

using namespace mariachii;

namespace {

platform::PadSample MakePad(uint32_t buttons, uint8_t lx, uint8_t ly, uint8_t rx, uint8_t ry,
                            bool connected = true) {
    platform::PadSample s = platform::NeutralPadSample();
    s.buttons = buttons;
    s.left_x = lx;
    s.left_y = ly;
    s.right_x = rx;
    s.right_y = ry;
    s.connected = connected ? 1 : 0;
    return s;
}

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

uint64_t ReadU64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

int32_t ReadI32(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

// Builds a standard non-domain CMIF request in `tls`.
void BuildCmifReq(uint32_t* tls, uint32_t cmd_id, const uint32_t* args, uint32_t arg_cnt,
                  uint64_t send_buf_va = 0, uint64_t send_buf_sz = 0) {
    std::memset(tls, 0, 256);
    const bool has_a = (send_buf_va != 0 && send_buf_sz != 0);
    tls[0] = 4u | (has_a ? (1u << 20) : 0u); // type=4 (Request), num_a=1 if send buffer
    uint32_t w = 2;
    if (has_a) {
        tls[w++] = static_cast<uint32_t>(send_buf_sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(send_buf_va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((send_buf_sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((send_buf_va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((send_buf_va >> 36) & 0x7u) << 2);
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    tls[w++] = 0x49434653u; // SFCI
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

// Builds a domain CMIF request in `tls` targeting `dom_obj_id`, optionally with 1 input object ID.
void BuildDomainReq(uint32_t* tls, uint32_t dom_obj_id, uint32_t cmd_id,
                    const uint32_t* args, uint32_t arg_cnt,
                    uint32_t in_obj_id = 0u,
                    uint64_t send_buf_va = 0, uint64_t send_buf_sz = 0,
                    uint64_t recv_buf_va = 0, uint64_t recv_buf_sz = 0) {
    std::memset(tls, 0, 256);
    const bool has_a = (send_buf_va != 0 && send_buf_sz != 0);
    const bool has_b = (recv_buf_va != 0 && recv_buf_sz != 0);
    tls[0] = 4u | (has_a ? (1u << 20) : 0u) | (has_b ? (1u << 24) : 0u);
    uint32_t w = 2;
    if (has_a) {
        tls[w++] = static_cast<uint32_t>(send_buf_sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(send_buf_va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((send_buf_sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((send_buf_va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((send_buf_va >> 36) & 0x7u) << 2);
    }
    if (has_b) {
        tls[w++] = static_cast<uint32_t>(recv_buf_sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(recv_buf_va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((recv_buf_sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((recv_buf_va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((recv_buf_va >> 36) & 0x7u) << 2);
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    const uint32_t data_bytes = 16u + arg_cnt * 4u;
    const uint32_t num_in_objs = (in_obj_id != 0u) ? 1u : 0u;
    tls[w++] = 1u | (num_in_objs << 8) | (data_bytes << 16);
    tls[w++] = dom_obj_id;
    tls[w++] = 0u;
    tls[w++] = 0u;
    tls[w++] = 0x49434653u; // SFCI
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    if (in_obj_id != 0u) tls[w++] = in_obj_id;
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

uint32_t ReadSfcoWord(const uint32_t* tls, uint32_t offset_from_sfco) {
    for (uint32_t w = 2; w < 48; ++w) {
        if (tls[w] == 0x4F434653u) return tls[w + offset_from_sfco]; // SFCO
    }
    return 0xDEADBEEFu;
}

uint32_t ReadMoveHandle(const uint32_t* tls) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    const uint32_t ncopy = (sh >> 1) & 0xFu;
    const uint32_t nmove = (sh >> 5) & 0xFu;
    if (nmove == 0u) return 0u;
    return tls[3u + ncopy];
}

uint32_t ReadCopyHandle(const uint32_t* tls) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    const uint32_t ncopy = (sh >> 1) & 0xFu;
    if (ncopy == 0u) return 0u;
    return tls[3u];
}

int TestMultiPadSetEightControllers() {
    mariachii_host_reset_mock_pads();

    // 4 standard PS5 logged-in users + 4 auxiliary/special port controllers = 8 total.
    for (uint32_t i = 0; i < 4; ++i) {
        auto s = MakePad(1u << (12 + i), static_cast<uint8_t>(128 + (i + 1) * 20), 128, 128, 128, true);
        mariachii_host_set_mock_pad(i, static_cast<int32_t>(10 + i), platform::kPadPortStandard, &s, true);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        auto s = MakePad(1u << (4 + i), 128, static_cast<uint8_t>(128 - (i + 1) * 20), 128, 128, true);
        mariachii_host_set_mock_pad(4 + i, static_cast<int32_t>(10 + i), platform::kPadPortSpecial, &s, true);
    }

    platform::MultiPadSet pads;
    pads.Init();
    if (pads.OpenCount() != 8u) {
        std::fprintf(stderr, "FAIL: expected 8 open pads, got %u\n", pads.OpenCount());
        return 1;
    }
    if (pads.Slot(0).user_id != 10) {
        std::fprintf(stderr, "FAIL: initial user 10 not pinned to P1 (got %d)\n", pads.Slot(0).user_id);
        return 1;
    }

    platform::PadSample out[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    uint32_t chg = 0u;
    const uint32_t mask = pads.ReadAll(out, conn, &chg);
    if (mask != 0xFFu || pads.ConnectedCount() != 8u) {
        std::fprintf(stderr, "FAIL: expected conn_mask=0xFF, got 0x%x (cnt=%u)\n", mask, pads.ConnectedCount());
        return 1;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        if (out[i].buttons != (1u << (12 + i))) {
            std::fprintf(stderr, "FAIL: P%u buttons mismatch 0x%x\n", i + 1, out[i].buttons);
            return 1;
        }
    }
    // Intercepted bit (0x80000000) keeps pad connected while neutralizing inputs.
    auto intercepted = MakePad(0x80004000u, 255, 0, 255, 0, true);
    mariachii_host_set_mock_pad(1, 11, platform::kPadPortStandard, &intercepted, true);
    pads.ReadAll(out, conn, &chg);
    if (!conn[1] || out[1].buttons != 0u || out[1].left_x != 128) {
        std::fprintf(stderr, "FAIL: intercepted pad should remain connected with neutral inputs\n");
        return 1;
    }

    // Disconnect P2 and verify state transitions cleanly without disturbing P1 or P3..P8.
    auto disc = MakePad(0u, 128, 128, 128, 128, false);
    mariachii_host_set_mock_pad(1, 11, platform::kPadPortStandard, &disc, true);
    const uint32_t mask2 = pads.ReadAll(out, conn, &chg);
    if (mask2 != 0xFDu || (chg & (1u << 1)) == 0u) {
        std::fprintf(stderr, "FAIL: disconnect P2 expected mask=0xFD chg&2, got mask=0x%x chg=0x%x\n", mask2, chg);
        return 1;
    }

    pads.Shutdown();
    mariachii_host_reset_mock_pads();
    std::printf("PASS: TestMultiPadSetEightControllers\n");
    return 0;
}

int TestIpcHleEightPlayerHidAndControllerSupport() {
    mariachii_host_reset_mock_pads();
    // Start with 1 controller connected (Player 1)
    auto p1 = MakePad(0x00002000u /*Circle -> A*/, 200, 128, 128, 128, true);
    mariachii_host_set_mock_pad(0, 100, platform::kPadPortStandard, &p1, true);

    std::vector<uint8_t> guest_ram(0x100000, 0); // 1 MiB guest fastmem slice
    constexpr uint64_t kHidVa = 0x10000;
    constexpr uint64_t kTlsVa = 0x80000;
    constexpr uint64_t kBufVa = 0x90000;

    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(guest_ram.data(), nullptr, nullptr, nullptr, nullptr);
    gpu::DebugControlState dbg{};
    ipc->SetDebugState(&dbg);

    std::vector<uint32_t> signaled_events;
    ipc->SetEventSignaler(
        [](void* ctx, uint32_t h) { static_cast<std::vector<uint32_t>*>(ctx)->push_back(h); },
        &signaled_events);

    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, kHidVa, kernel::IpcHle::kHidShmemSize);

    std::memcpy(guest_ram.data() + kBufVa, "sm:", 4);
    uint32_t sm_h = 0u;
    if (ipc->ConnectToNamedPort(&sm_h, kBufVa) != 0 || sm_h == 0u) {
        std::fprintf(stderr, "FAIL: ConnectToNamedPort(sm:) failed\n");
        return 1;
    }
    auto open_service = [&](const char* name) -> uint32_t {
        uint32_t* tls = reinterpret_cast<uint32_t*>(guest_ram.data() + kTlsVa);
        uint32_t args[2]{};
        std::memcpy(args, name, std::min<size_t>(std::strlen(name), 8));
        BuildCmifReq(tls, 1u /*GetService*/, args, 2);
        ipc->SendSyncRequest(sm_h, kTlsVa);
        return ReadMoveHandle(tls);
    };

    const uint32_t hid_h = open_service("hid");
    const uint32_t am_h = open_service("appletOE");
    if (hid_h == 0 || am_h == 0) {
        std::fprintf(stderr, "FAIL: failed to open hid/appletOE handles\n");
        return 1;
    }

    // 1) Verify GetPlayerLedPattern (cmd=108) for all 8 players + Handheld
    constexpr uint32_t kExpectedLeds[8] = {0x1u, 0x3u, 0x7u, 0xFu, 0x9u, 0x5u, 0xDu, 0x6u};
    uint32_t* tls = reinterpret_cast<uint32_t*>(guest_ram.data() + kTlsVa);
    for (uint32_t nid = 0; nid < 8u; ++nid) {
        BuildCmifReq(tls, 108u, &nid, 1);
        ipc->SendSyncRequest(hid_h, kTlsVa);
        const uint32_t led = ReadSfcoWord(tls, 4);
        if (led != kExpectedLeds[nid]) {
            std::fprintf(stderr, "FAIL: LED pattern for P%u expected 0x%x, got 0x%x\n",
                         nid + 1, kExpectedLeds[nid], led);
            return 1;
        }
    }
    uint32_t hh_id = 0x20u;
    BuildCmifReq(tls, 108u, &hh_id, 1);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    if (ReadSfcoWord(tls, 4) != 0u) {
        std::fprintf(stderr, "FAIL: LED pattern for Handheld expected 0\n");
        return 1;
    }

    // 2) Acquire style update event handle for Player 2 (nid=1)
    uint32_t nid_p2 = 1u;
    BuildCmifReq(tls, 106u, &nid_p2, 1);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    const uint32_t p2_style_ev = ReadCopyHandle(tls);
    if (p2_style_ev == 0u) {
        std::fprintf(stderr, "FAIL: AcquireNpadStyleSetUpdateEventHandle(P2) returned 0\n");
        return 1;
    }

    // Verify P1 active and P2..P8 disconnected initially
    auto read_npad_style = [&](uint32_t idx) -> uint32_t {
        return ReadU32(guest_ram.data() + kHidVa + 0x9A00u + idx * 0x5000u);
    };
    auto read_npad_fullkey = [&](uint32_t idx, uint64_t* out_btn, int32_t* out_lx) {
        const uint8_t* lifo = guest_ram.data() + kHidVa + 0x9A00u + idx * 0x5000u + 0x28u;
        const int64_t tail = static_cast<int64_t>(ReadU64(lifo + 0x10u));
        const uint8_t* ent = lifo + 0x20u + static_cast<size_t>(tail) * 0x30u;
        *out_btn = ReadU64(ent + 0x10u);
        *out_lx = ReadI32(ent + 0x18u);
    };
    if (read_npad_style(0) != 1u || read_npad_style(1) != 0u) {
        std::fprintf(stderr, "FAIL: initial styles P1=%u P2=%u\n", read_npad_style(0), read_npad_style(1));
        return 1;
    }

    // 3) Hot-plug Controllers 2..8 (3 more standard users + 4 special pads) with distinct inputs!
    const uint32_t ds_btns[8] = {
        0x00002000u, // Circle -> A
        0x00004000u, // Cross  -> B
        0x00001000u, // Tri    -> X
        0x00008000u, // Square -> Y
        0x00000400u, // L1     -> L
        0x00000800u, // R1     -> R
        0x00000010u, // Up     -> Up
        0x00000040u, // Down   -> Down
    };
    for (uint32_t i = 1; i < 4; ++i) {
        auto s = MakePad(ds_btns[i], static_cast<uint8_t>(128 + (i + 1) * 15), 128, 128, 128, true);
        mariachii_host_set_mock_pad(i, static_cast<int32_t>(100 + i), platform::kPadPortStandard, &s, true);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        auto s = MakePad(ds_btns[4 + i], static_cast<uint8_t>(128 - (i + 1) * 15), 128, 128, 128, true);
        mariachii_host_set_mock_pad(4 + i, static_cast<int32_t>(100 + i), platform::kPadPortSpecial, &s, true);
    }

    // Force refresh past 500ms interval by re-initializing pads via SetSupportedNpadIdType + InitDualSense path,
    // or wait >500ms? Better: sleep 510ms once to test the real 500ms hot-plug timer end-to-end!
    signaled_events.clear();
    struct timespec req {0, 520'000'000L};
    nanosleep(&req, nullptr);
    ipc->TickVsync();

    for (uint32_t p = 0; p < 8u; ++p) {
        if (read_npad_style(p) != 1u) {
            std::fprintf(stderr, "FAIL: P%u expected style=1 after 8-pad hot-plug, got %u\n", p + 1, read_npad_style(p));
            return 1;
        }
        uint64_t btn = 0;
        int32_t lx = 0;
        read_npad_fullkey(p, &btn, &lx);
        if (btn == 0ull || lx == 0) {
            std::fprintf(stderr, "FAIL: P%u expected live btn/lx, got btn=0x%llx lx=%d\n",
                         p + 1, static_cast<unsigned long long>(btn), lx);
            return 1;
        }
        // Check adjacent players have distinct buttons (no cross-bleed!)
        if (p > 0) {
            uint64_t prev_btn = 0;
            int32_t prev_lx = 0;
            read_npad_fullkey(p - 1, &prev_btn, &prev_lx);
            if (btn == prev_btn) {
                std::fprintf(stderr, "FAIL: P%u buttons collided with P%u (0x%llx)\n",
                             p + 1, p, static_cast<unsigned long long>(btn));
                return 1;
            }
        }
    }
    bool p2_ev_fired = false;
    for (uint32_t ev : signaled_events) {
        if (ev == p2_style_ev) p2_ev_fired = true;
    }
    if (!p2_ev_fired) {
        std::fprintf(stderr, "FAIL: P2 style update event (0x%x) did not fire on hot-plug\n", p2_style_ev);
        return 1;
    }
    // Check live debug snapshot populated all 8 pads
    for (uint32_t p = 0; p < 8u; ++p) {
        if (!dbg.live_pads[p].connected || dbg.live_pads[p].npad_style != 1u) {
            std::fprintf(stderr, "FAIL: live_pads[%u] not populated\n", p);
            return 1;
        }
    }

    // 4) Test ControllerSupport applet (0x0C) with 8 players connected, then with 2 players, then Cancel!
    // Convert appletOE to domain
    BuildCmifReq(tls, 0u, nullptr, 0);
    tls[0] = 5u; // Control: ConvertCurrentObjectToDomain
    ipc->SendSyncRequest(am_h, kTlsVa);
    // OpenApplicationProxy (cmd=0) -> AmProxy
    BuildDomainReq(tls, 1u, 0u, nullptr, 0);
    ipc->SendSyncRequest(am_h, kTlsVa);
    const uint32_t am_proxy = ReadSfcoWord(tls, 4);
    // GetLibraryAppletCreator (cmd=11) -> AmLibraryAppletCreator
    BuildDomainReq(tls, am_proxy, 11u, nullptr, 0);
    ipc->SendSyncRequest(am_h, kTlsVa);
    const uint32_t creator = ReadSfcoWord(tls, 4);

    auto run_ctrl_support = [&](int8_t min_p, int8_t max_p, bool single,
                                uint8_t* out_cnt, uint32_t* out_sel, uint32_t* out_res) -> bool {
        uint32_t create_args[2] = {0x0Cu /*ControllerSupport*/, 0u};
        BuildDomainReq(tls, creator, 0u, create_args, 2);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t applet = ReadSfcoWord(tls, 4);
        if (applet == 0u) return false;

        // CreateStorage(0x430) for ControllerSupportArgNew
        uint32_t sz_args[2] = {0x430u, 0u};
        BuildDomainReq(tls, creator, 10u, sz_args, 2);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t st_obj = ReadSfcoWord(tls, 4);
        // Open storage -> accessor
        BuildDomainReq(tls, st_obj, 0u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t st_acc = ReadSfcoWord(tls, 4);
        // Write header bytes to guest_ram[kBufVa] and Write(offset=0)
        std::memset(guest_ram.data() + kBufVa, 0, 0x430u);
        guest_ram[kBufVa + 0] = static_cast<uint8_t>(min_p);
        guest_ram[kBufVa + 1] = static_cast<uint8_t>(max_p);
        guest_ram[kBufVa + 5] = single ? 1u : 0u;
        uint32_t wr_args[2] = {0u, 0u};
        BuildDomainReq(tls, st_acc, 10u, wr_args, 2, 0u, kBufVa, 0x430u);
        ipc->SendSyncRequest(am_h, kTlsVa);
        // PushInData(st_obj)
        BuildDomainReq(tls, applet, 100u, nullptr, 0, st_obj);
        ipc->SendSyncRequest(am_h, kTlsVa);
        // Start()
        BuildDomainReq(tls, applet, 10u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        // PopOutData() -> out_st
        BuildDomainReq(tls, applet, 101u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t out_st = ReadSfcoWord(tls, 4);
        // Open out_st -> accessor -> Read(offset=0, 12B)
        BuildDomainReq(tls, out_st, 0u, nullptr, 0);
        ipc->SendSyncRequest(am_h, kTlsVa);
        const uint32_t out_acc = ReadSfcoWord(tls, 4);
        std::memset(guest_ram.data() + kBufVa, 0xAA, 16);
        uint32_t rd_args[2] = {0u, 0u};
        BuildDomainReq(tls, out_acc, 11u, rd_args, 2, 0u, 0u, 0u, kBufVa, 12u);
        ipc->SendSyncRequest(am_h, kTlsVa);

        *out_cnt = guest_ram[kBufVa + 0];
        *out_sel = ReadU32(guest_ram.data() + kBufVa + 4);
        *out_res = ReadU32(guest_ram.data() + kBufVa + 8);
        return true;
    };

    uint8_t cnt = 0;
    uint32_t sel = 99, res = 99;
    // 8 players connected, ask for 1..8 -> 8 players, Success
    if (!run_ctrl_support(1, 8, false, &cnt, &sel, &res) || cnt != 8u || sel != 0u || res != 0u) {
        std::fprintf(stderr, "FAIL: ControllerSupport 8P got cnt=%u sel=%u res=%u\n", cnt, sel, res);
        return 1;
    }
    // 8 players connected, ask for max=4 -> clamped to 4, Success
    if (!run_ctrl_support(2, 4, false, &cnt, &sel, &res) || cnt != 4u || res != 0u) {
        std::fprintf(stderr, "FAIL: ControllerSupport max=4 got cnt=%u res=%u\n", cnt, res);
        return 1;
    }
    // 8 players connected, single_mode=true -> 1 player, Success
    if (!run_ctrl_support(1, 4, true, &cnt, &sel, &res) || cnt != 1u || res != 0u) {
        std::fprintf(stderr, "FAIL: ControllerSupport single got cnt=%u res=%u\n", cnt, res);
        return 1;
    }

    // Restrict game to SetSupportedNpadIdType({No1, No2}) -> only P1 & P2 active in HID shmem!
    uint32_t two_ids[2] = {0u, 1u};
    std::memcpy(guest_ram.data() + kBufVa, two_ids, sizeof(two_ids));
    BuildCmifReq(tls, 102u, nullptr, 0, kBufVa, sizeof(two_ids));
    ipc->SendSyncRequest(hid_h, kTlsVa);
    if (read_npad_style(0) != 1u || read_npad_style(1) != 1u || read_npad_style(2) != 0u) {
        std::fprintf(stderr, "FAIL: SetSupportedNpadIdType({P1,P2}) styles=(%u,%u,%u)\n",
                     read_npad_style(0), read_npad_style(1), read_npad_style(2));
        return 1;
    }

    // Disconnect P2..P8 so only P1 remains, then ask ControllerSupport for min=2, max=4 -> Cancel (2)!
    for (uint32_t i = 1; i < 8u; ++i) {
        auto d = MakePad(0u, 128, 128, 128, 128, false);
        mariachii_host_set_mock_pad(i, static_cast<int32_t>(100 + (i & 3u)),
                                    (i < 4u) ? platform::kPadPortStandard : platform::kPadPortSpecial, &d, true);
    }
    ipc->TickVsync();
    if (!run_ctrl_support(2, 4, false, &cnt, &sel, &res) || cnt != 1u || res != 2u) {
        std::fprintf(stderr, "FAIL: ControllerSupport insufficient players got cnt=%u res=%u\n", cnt, res);
        return 1;
    }

    ipc->Shutdown();
    mariachii_host_reset_mock_pads();
    std::printf("PASS: TestIpcHleEightPlayerHidAndControllerSupport\n");
    return 0;
}

// A button layout translates physical samples only. Pads driven through the
// debug server already name guest buttons and must reach the guest unchanged.
int TestButtonLayoutInputPaths() {
#define PAD_CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL: button layout:%d: %s\n", __LINE__, #x); return 1; } } while (0)
    constexpr uint32_t cross = 0x4000, circle = 0x2000, square = 0x8000, triangle = 0x1000;
    constexpr uint64_t a = 1, b = 2, x = 4, y = 8; // Guest pad bits.
    constexpr uint64_t hid_va = 0x10000;
    mariachii_host_reset_mock_pads();
    auto send = [](uint32_t player, uint32_t buttons) {
        const auto pad = MakePad(buttons, 128, 128, 128, 128);
        mariachii_host_set_mock_pad(player, static_cast<int32_t>(100 + player), platform::kPadPortStandard, &pad,
                                    true);
    };
    send(0, 0);
    send(1, 0);
    std::vector<uint8_t> ram(0x100000);
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    gpu::DebugControlState dbg{};
    ipc->SetDebugState(&dbg);
    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, hid_va, kernel::IpcHle::kHidShmemSize);
    // Release before every press. A new layout stays gated until the first pad is neutral.
    auto hold = [&](uint32_t first, uint32_t second) {
        for (const bool pressed : {false, true}) {
            send(0, pressed ? first : 0);
            send(1, pressed ? second : 0);
            ipc->TickVsync();
        }
    };
    auto guest = [&](uint32_t player) {
        const auto* lifo = ram.data() + hid_va + 0x9a00 + player * 0x5000 + 0x28;
        return ReadU64(lifo + 0x30 + ReadU64(lifo + 0x10) * 0x30);
    };
    auto remote = [&](uint32_t player, uint64_t buttons) {
        dbg.remote_pads[player].btns.store(buttons);
        dbg.remote_pads[player].until_ns.store(buttons ? UINT64_MAX : 0);
    };

    // The standard layout follows position: Cross is B, Circle is A, Square is Y, Triangle is X.
    hold(cross | square, circle | triangle);
    PAD_CHECK(guest(0) == (b | y) && guest(1) == (a | x));

    // The profile layout with A on Cross swaps A and B for every player. X and Y stay in place.
    ipc->SetUiRuntimeConfig(ui::PadMap::Default(false), 10, 0, nullptr);
    hold(cross | square, circle | triangle);
    PAD_CHECK(guest(0) == (a | y) && guest(1) == (b | x));
    PAD_CHECK(dbg.live_pads[0].raw_buttons == (cross | square) && dbg.live_pads[0].nx_buttons == (a | y));

    // A Quick Menu layout replaces it in the running session, in either direction.
    ui::sol::Preferences prefs;
    ipc->SetQuickPreferences(prefs, true);
    hold(cross, circle);
    PAD_CHECK(guest(0) == b && guest(1) == a);
    prefs.map = ui::PadMap::Default(false);
    ipc->SetQuickPreferences(prefs, true);
    hold(cross, circle);
    PAD_CHECK(guest(0) == a && guest(1) == b);

    // Injected pads keep the buttons they name, alone and beside a physical press.
    remote(0, a);
    remote(1, b);
    hold(0, 0);
    PAD_CHECK(guest(0) == a && guest(1) == b);
    hold(cross, circle);
    PAD_CHECK(guest(0) == a && guest(1) == b);
    hold(circle, cross);
    PAD_CHECK(guest(0) == (a | b) && guest(1) == (a | b));
    remote(0, 0);
    remote(1, 0);
    hold(0, 0);
    PAD_CHECK(guest(0) == 0 && guest(1) == 0);

    // The standard layout returns exactly.
    prefs = {};
    ipc->SetQuickPreferences(prefs, true);
    hold(cross | square, circle | triangle);
    PAD_CHECK(guest(0) == (b | y) && guest(1) == (a | x));

    ipc->Shutdown();
    mariachii_host_reset_mock_pads();
    std::printf("PASS: TestButtonLayoutInputPaths\n");
    return 0;
#undef PAD_CHECK
}

} // namespace

int RunMultiPadSelfTest() {
    if (TestMultiPadSetEightControllers() != 0) return 1;
    if (TestIpcHleEightPlayerHidAndControllerSupport() != 0) return 1;
    if (TestButtonLayoutInputPaths() != 0) return 1;
    return 0;
}

// Exercise the same IPC transport and response readers without a guest package or account.
int RunLocalContentSelfTest() {
    constexpr uint32_t unsupported = (1u << 9) | 11u;
    constexpr uint32_t no_purchase = (400u << 9) | 164u;
    constexpr uint32_t tls_va = 0x1000;
    std::vector<uint8_t> ram(0x10000);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    uint32_t sm = 0;
    std::memcpy(ram.data() + 0x2000, "sm:", 4);
    bool ok = ipc->ConnectToNamedPort(&sm, 0x2000) == 0 && sm != 0;
    auto request = [&](uint32_t handle, uint32_t object, uint32_t cmd, uint32_t result,
                       uint32_t offset = 0) {
        const uint32_t args[] = {offset, 1};
        if (object) BuildDomainReq(tls, object, cmd, args, 2);
        else BuildCmifReq(tls, cmd, args, 2);
        if (ipc->SendSyncRequest(handle, tls_va) || ReadSfcoWord(tls, 2) != result) {
            std::fprintf(stderr, "Unexpected local content reply for object %u command %u\n", object, cmd);
            ok = false;
        }
        if (result && (ReadCopyHandle(tls) || ReadMoveHandle(tls) || (object && tls[4]))) ok = false;
    };
    for (uint32_t root : {0u, 1u}) {
        uint32_t name[2]{};
        std::memcpy(name, "aoc:u", 5);
        BuildCmifReq(tls, 1, name, 2);
        ok &= !ipc->SendSyncRequest(sm, tls_va) && ReadSfcoWord(tls, 2) == 0;
        const uint32_t manager = ReadMoveHandle(tls);
        ok &= manager != 0;
        if (root) {
            BuildCmifReq(tls, 0, nullptr, 0);
            tls[0] = 5;
            ok &= !ipc->SendSyncRequest(manager, tls_va) && ReadSfcoWord(tls, 4) == root;
        }
        for (uint32_t cmd : {2u, 3u}) {
            request(manager, root, cmd, 0);
            ok &= ReadSfcoWord(tls, 4) == 0 && !ReadCopyHandle(tls);
        }
        request(manager, root, 3u, 0x280u, 1u);
        ipc->SetProgramId(0x0100000000020001ull);
        request(manager, root, 5u, 0);
        ok &= ReadSfcoWord(tls, 4) == 0x21000u && ReadSfcoWord(tls, 5) == 0x01000000u;
        request(manager, root, 50u, 0);
        ok &= !ReadCopyHandle(tls) && !ReadMoveHandle(tls);
        for (uint32_t cmd : {7u, 11u, 12u, 110u, 999u}) request(manager, root, cmd, unsupported);
        for (uint32_t create : {100u, 101u}) {
            request(manager, root, create, 0);
            const uint32_t child = root ? ReadSfcoWord(tls, 4) : 0;
            const uint32_t session = root ? manager : ReadMoveHandle(tls);
            ok &= root ? (tls[4] == 1 && child > 1) : session != 0;
            request(session, child, 0, 0);
            request(session, child, 1, 0);
            request(session, child, 2, 0);
            ok &= ReadCopyHandle(tls) != 0;
            for (uint32_t cmd : {3u, 4u}) request(session, child, cmd, no_purchase);
            for (uint32_t cmd : {5u, 7u, 100u, 999u}) request(session, child, cmd, unsupported);
        }
        if (root) request(manager, 999999u, 2, 0xE401);
        std::memset(tls, 0, 256);
        tls[0] = 16u + 7u;
        ok &= !ipc->SendSyncRequest(manager, tls_va) && tls[2] == unsupported;
    }

    // Verify local addon data storages bundled inside the active NUP archive
    // can be enumerated, prepared, and mounted while non-existent indices remain unsupported.
    {
        constexpr uint64_t kProgTid = 0x0400000000020001ull;
        constexpr uint64_t kAddonTid = 0x0100000000021003ull;
        struct DirRec {
            std::string name;
            std::vector<uint32_t> kids;
        };
        struct FileRec {
            std::string name;
            std::string data;
        };
        struct PkgRec {
            uint64_t tid;
            uint32_t rdir, edir, rfdir, ver;
            uint8_t kind, flags;
        };
        std::vector<DirRec> dirs = {
            {"", {}}, {"exefs", {}}, {"romfs", {}},
            {"", {}}, {"romfs", {}},
        };
        std::vector<FileRec> files = {
            {"main", "NSO0"},
            {"main.npdm", "META"},
            {"addon.bin", "ADDON_DATA_OK"},
        };
        const uint32_t dc = static_cast<uint32_t>(dirs.size());
        dirs[0].kids = {1u, 2u};
        dirs[1].kids = {dc + 0u, dc + 1u};
        dirs[3].kids = {4u};
        dirs[4].kids = {dc + 2u};
        const std::vector<PkgRec> pkgs = {
            {kProgTid, 0u, 1u, 2u, 0u, loader::NupArchive::kPkgBase, 0u},
            {kAddonTid, 3u, UINT32_MAX, 4u, 0u, loader::NupArchive::kPkgAddon, 0u},
        };
        std::string pool;
        auto add_str = [&](const std::string& s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(pool.size());
            pool.append(s);
            return {o, static_cast<uint32_t>(s.size())};
        };
        std::vector<std::pair<uint32_t, uint32_t>> dnames, fnames;
        for (const auto& d : dirs) dnames.push_back(add_str(d.name));
        for (const auto& f : files) fnames.push_back(add_str(f.name));
        std::vector<uint32_t> kids_flat;
        std::vector<std::pair<uint32_t, uint32_t>> dir_kid_spans;
        for (const auto& d : dirs) {
            dir_kid_spans.push_back({static_cast<uint32_t>(kids_flat.size()), static_cast<uint32_t>(d.kids.size())});
            kids_flat.insert(kids_flat.end(), d.kids.begin(), d.kids.end());
        }
        auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
        const uint64_t toc_off = 0x80ull;
        const uint64_t fixed_sz = 0x30ull + pkgs.size() * 0x40ull + dirs.size() * 0x18ull + files.size() * 0x50ull;
        const uint64_t pool_off = fixed_sz + kids_flat.size() * 4ull;
        const uint64_t toc_size = pool_off + pool.size();
        const uint64_t blob_off = align16(toc_off + toc_size);
        std::vector<uint64_t> foffs;
        uint64_t cur = blob_off;
        for (const auto& f : files) {
            foffs.push_back(cur);
            cur = align16(cur + f.data.size());
        }
        std::vector<uint8_t> img(static_cast<size_t>(cur), 0u);
        std::memcpy(img.data(), "NUP\x01", 4);
        const uint16_t hsz = 0x80u, hver = 1u;
        const uint32_t pcnt = static_cast<uint32_t>(pkgs.size());
        std::memcpy(img.data() + 0x04, &hsz, 2);
        std::memcpy(img.data() + 0x06, &hver, 2);
        std::memcpy(img.data() + 0x08, &toc_off, 8);
        std::memcpy(img.data() + 0x10, &toc_size, 8);
        std::memcpy(img.data() + 0x38, &blob_off, 8);
        std::memcpy(img.data() + 0x40, &cur, 8);
        std::memcpy(img.data() + 0x48, &pcnt, 4);
        uint8_t* t = img.data() + toc_off;
        const uint32_t tmagic = 0x01434F54u;
        const uint64_t dcnt64 = dirs.size(), fcnt64 = files.size(), psz64 = pool.size();
        std::memcpy(t + 0x00, &tmagic, 4);
        std::memcpy(t + 0x04, &pcnt, 4);
        std::memcpy(t + 0x08, &dcnt64, 8);
        std::memcpy(t + 0x10, &fcnt64, 8);
        std::memcpy(t + 0x18, &pool_off, 8);
        std::memcpy(t + 0x20, &psz64, 8);
        size_t pos = 0x30u;
        for (const auto& p : pkgs) {
            std::memcpy(t + pos + 0x00, &p.tid, 8);
            std::memcpy(t + pos + 0x08, &p.rdir, 4);
            std::memcpy(t + pos + 0x0C, &p.edir, 4);
            std::memcpy(t + pos + 0x10, &p.rfdir, 4);
            std::memcpy(t + pos + 0x14, &p.ver, 4);
            t[pos + 0x18] = p.kind;
            t[pos + 0x19] = p.flags;
            pos += 0x40u;
        }
        for (size_t i = 0; i < dirs.size(); ++i) {
            std::memcpy(t + pos + 0x00, &dnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &dnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &dir_kid_spans[i].first, 4);
            std::memcpy(t + pos + 0x0C, &dir_kid_spans[i].second, 4);
            pos += 0x18u;
        }
        for (size_t i = 0; i < files.size(); ++i) {
            const uint64_t sz = files[i].data.size();
            std::memcpy(t + pos + 0x00, &fnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &fnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &sz, 8);
            std::memcpy(t + pos + 0x10, &foffs[i], 8);
            std::memcpy(t + pos + 0x18, &sz, 8);
            t[pos + 0x40] = 0u;
            pos += 0x50u;
            std::memcpy(img.data() + foffs[i], files[i].data.data(), files[i].data.size());
        }
        std::memcpy(t + pos, kids_flat.data(), kids_flat.size() * 4u);
        std::memcpy(t + pool_off, pool.data(), pool.size());

        const std::string tmp_nup = "/tmp/mariachii_aoc_test_" + std::to_string(::getpid()) + ".nup";
        FILE* fp = std::fopen(tmp_nup.c_str(), "wb");
        ok &= (fp != nullptr);
        if (fp) {
            std::fwrite(img.data(), 1, img.size(), fp);
            std::fclose(fp);
        }
        loader::NupArchive nup;
        ok &= nup.Open(tmp_nup.c_str());
        if (nup.IsOpen()) {
            ipc->SetProgramId(kProgTid);
            ipc->MountNupArchive(&nup);
            uint32_t name[2]{};
            std::memcpy(name, "aoc:u", 5);
            BuildCmifReq(tls, 1, name, 2);
            ok &= !ipc->SendSyncRequest(sm, tls_va) && ReadSfcoWord(tls, 2) == 0;
            const uint32_t aoc = ReadMoveHandle(tls);
            ok &= (aoc != 0);
            BuildCmifReq(tls, 0, nullptr, 0);
            tls[0] = 5;
            ok &= !ipc->SendSyncRequest(aoc, tls_va) && ReadSfcoWord(tls, 4) == 1u;
            request(aoc, 1u, 2u, 0u);
            ok &= (ReadSfcoWord(tls, 4) == 1u);
            constexpr uint32_t list_dst = 0x3000;
            std::memset(ram.data() + list_dst, 0, 16);
            const uint32_t list_args[] = {0u, 4u};
            BuildDomainReq(tls, 1u, 3u, list_args, 2u, 0u, 0, 0, list_dst, 16);
            ok &= !ipc->SendSyncRequest(aoc, tls_va) && ReadSfcoWord(tls, 2) == 0 &&
                  ReadSfcoWord(tls, 4) == 1u && ReadU32(ram.data() + list_dst) == 3u;
            request(aoc, 1u, 5u, 0u);
            ok &= (ReadSfcoWord(tls, 4) == 0x21000u && ReadSfcoWord(tls, 5) == 0x01000000u);
            request(aoc, 1u, 7u, 0u, 3u);
            request(aoc, 1u, 7u, unsupported, 9u);
            request(aoc, 1u, 11u, 0u, 0x21003u);
            request(aoc, 1u, 12u, 0u, 0x21003u);
            request(aoc, 1u, 110u, unsupported);
            ipc->MountNupArchive(nullptr);
            nup.Close();
        }
        ::unlink(tmp_nup.c_str());
    }
    ipc->Shutdown();
    if (!ok) std::fprintf(stderr, "FAIL: local inventory and purchase event state\n");
    return ok ? 0 : 1;
}

// Exercise the guest IPC interface, including the distinction between the
// system setting and the application's negotiated launch language.
int RunGameLanguageSelfTest() {
    constexpr uint32_t tls_va = 0x1000, dest = 0x100000;
    std::vector<uint8_t> ram(dest + 0x1000);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    bool ok = true;
    auto check = [&](bool passed, const char* name) {
        if (!passed) std::fprintf(stderr, "Game language test failed: %s\n", name);
        ok &= passed;
    };
    auto send = [&](uint32_t handle) {
        check(ipc->SendSyncRequest(handle, tls_va) == 0 && ReadSfcoWord(tls, 2) == 0, "IPC reply");
        return ReadSfcoWord(tls, 4);
    };
    uint32_t sm = 0;
    std::memcpy(ram.data() + 0x2000, "sm:", 4);
    check(!ipc->ConnectToNamedPort(&sm, 0x2000) && sm, "service manager");
    auto open = [&](const char* name) {
        uint32_t args[2]{};
        std::memcpy(args, name, std::strlen(name));
        BuildCmifReq(tls, 1, args, 2);
        send(sm);
        return ReadMoveHandle(tls);
    };
    const auto settings = open("set"), sys = open("set:sys"), app = open("appletOE");
    auto domain = [&](uint32_t handle) {
        BuildCmifReq(tls, 0, nullptr, 0);
        tls[0] = 5;
        return send(handle);
    };
    const auto root = domain(app);
    BuildDomainReq(tls, root, 0, nullptr, 0);
    const auto proxy = send(app);
    BuildDomainReq(tls, proxy, 20, nullptr, 0);
    const auto functions = send(app);
    check(root && proxy && functions, "application functions");
    auto matches = [&](uint32_t handle, const char* expected) {
        const uint32_t words[] = {send(handle), ReadSfcoWord(tls, 5)};
        char code[8]{};
        std::memcpy(code, expected, std::strlen(expected));
        check(std::memcmp(words, code, sizeof(code)) == 0, expected);
    };
    auto desired = [&](uint32_t mask, const char* expected) {
        ipc->SetSupportedLanguages(mask);
        BuildDomainReq(tls, functions, 21, nullptr, 0);
        matches(app, expected);
    };

    desired(0, "en-US");
    constexpr const char* codes[] = {
        "en-US", "en-GB", "ja", "fr", "de", "es-419", "es", "it", "nl",
        "fr-CA", "pt", "ru", "ko", "zh-Hant", "zh-Hans", "pt-BR", "pl", "th",
    };
    for (unsigned slot = 0; slot < std::size(codes); ++slot) {
        ipc->SetSystemLanguage(slot);
        desired(0, codes[slot]);
        desired(1u | (1u << slot), codes[slot]);
        desired(1u, "en-US");
        BuildCmifReq(tls, 0, nullptr, 0);
        matches(settings, codes[slot]);
        std::memset(tls, 0, 256);
        tls[0] = 16;
        check(!ipc->SendSyncRequest(settings, tls_va) && tls[2] == 0 &&
              std::strncmp(reinterpret_cast<const char*>(tls + 3), codes[slot], 8) == 0, "TIPC language");
    }
    ipc->SetSystemLanguage(9);
    const uint32_t attempted_change[] = {'j' | ('a' << 8), 0};
    BuildCmifReq(tls, 0, attempted_change, 2);
    check(!ipc->SendSyncRequest(sys, tls_va) && ReadSfcoWord(tls, 2) != 0, "system setter unavailable");
    desired(1u | (1u << 3), "fr");
    desired(1u | (1u << 1), "en-US");
    desired((1u << 1) | (1u << 4), "en-GB");
    desired((1u << 2) | (1u << 4), "ja");
    desired(1u << 31, "fr-CA");
    ipc->SetSystemLanguage(6);
    desired(1u | (1u << 5), "es-419");
    ipc->SetSystemLanguage(10);
    desired(1u | (1u << 15), "pt-BR");
    ipc->SetSystemLanguage(999);
    desired(0, "en-US");

    // IDs for settings conversion are not application-mask bit indices.
    for (uint32_t cmd : {3u, 6u}) {
        BuildCmifReq(tls, cmd, nullptr, 0);
        check(send(settings) == (cmd == 3 ? 15u : 18u), "available count");
    }
    const uint32_t id = 13;
    BuildCmifReq(tls, 2, &id, 1);
    matches(settings, "fr-CA");
    const auto set_root = domain(settings);
    std::memset(ram.data() + dest, 0xff, 256);
    BuildDomainReq(tls, set_root, 5, nullptr, 0, 0, 0, 0, dest, 256);
    check(send(settings) == 18 && !std::memcmp(ram.data() + dest, "ja\0", 3) &&
          !std::memcmp(ram.data() + dest + 17 * 8, "pt-BR\0", 6) && ram[dest + 18 * 8] == 0xff,
          "modern language list in receive buffer");
    std::memset(ram.data() + dest, 0xff, 32);
    BuildDomainReq(tls, set_root, 1, nullptr, 0);
    const uint32_t c = 2 + tls[1];
    tls[1] |= 3u << 10;
    tls[c] = dest;
    tls[c + 1] = 19u << 16;
    check(send(settings) == 2 && !std::memcmp(ram.data() + dest + 8, "en-US\0", 6) &&
          ram[dest + 16] == 0xff, "legacy list does not write partial codes");
    ipc->Shutdown();
    return ok ? 0 : 1;
}

// Adapted from the PR #17 storage tests. Use real CMIF requests, the HID ticker
// and a mock physical pad, without a fake dialog or timing-dependent sleeps.
int RunKeyboardSelfTest() {
#define KB_CHECK(x) do { if (!(x)) { std::fprintf(stderr, "keyboard:%d: %s\n", __LINE__, #x); return 1; } } while (0)
    using Buffer = std::vector<uint8_t>;
    using Keyboard = ui::JardinKeyboard;
    constexpr uint64_t tls_va = 0x80000, buf_va = 0x90000, hid_va = 0x10000;
    Buffer ram(0x100000);
    auto* tls = reinterpret_cast<uint32_t*>(ram.data() + tls_va);
    mariachii_host_reset_mock_pads();
    auto pad = MakePad(0, 128, 128, 128, 128);
    auto send = [&] { mariachii_host_set_mock_pad(0, 100, platform::kPadPortStandard, &pad, true); };
    send();
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(ram.data(), nullptr, nullptr, nullptr, nullptr);
    std::vector<uint32_t> signals;
    ipc->SetEventSignaler([](void* c, uint32_t h) { static_cast<std::vector<uint32_t>*>(c)->push_back(h); },
                          &signals);
    ipc->SetEventClearer([](void* c, uint32_t h) { std::erase(*static_cast<std::vector<uint32_t>*>(c), h); });
    auto signaled = [&](uint32_t h) { return std::find(signals.begin(), signals.end(), h) != signals.end(); };
    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, hid_va, kernel::IpcHle::kHidShmemSize);
    std::memcpy(ram.data() + buf_va, "sm:", 4);
    uint32_t sm = 0;
    KB_CHECK(!ipc->ConnectToNamedPort(&sm, buf_va));
    uint32_t name[2];
    std::memcpy(name, "appletOE", 8);
    BuildCmifReq(tls, 1, name, 2);
    ipc->SendSyncRequest(sm, tls_va);
    const auto am = ReadMoveHandle(tls);
    BuildCmifReq(tls, 0, nullptr, 0);
    tls[0] = 5;
    ipc->SendSyncRequest(am, tls_va);
    auto call = [&](uint32_t obj, uint32_t cmd, const uint32_t* args = nullptr, uint32_t n = 0, uint32_t in = 0) {
        BuildDomainReq(tls, obj, cmd, args, n, in);
        ipc->SendSyncRequest(am, tls_va);
        return ReadSfcoWord(tls, 4);
    };
    const auto creator = call(call(1, 0), 11);
    auto result = [&] { return ReadSfcoWord(tls, 2); };
    const uint32_t zero[]{0u, 0u};
    auto storage = [&](const Buffer& data) {
        const uint32_t size[]{static_cast<uint32_t>(data.size()), 0u};
        const auto obj = call(creator, 10, size, 2);
        const auto acc = call(obj, 0);
        std::memcpy(ram.data() + buf_va, data.data(), data.size());
        BuildDomainReq(tls, acc, 10, zero, 2, 0, buf_va, data.size());
        ipc->SendSyncRequest(am, tls_va);
        return obj;
    };
    auto pop = [&](uint32_t app, uint32_t cmd) {
        const auto obj = call(app, cmd);
        if (result() != 0) return Buffer{};
        const auto acc = call(obj, 0);
        const auto size = call(acc, 0);
        if (size > 4096) return Buffer{};
        BuildDomainReq(tls, acc, 11, zero, 2, 0, 0, 0, buf_va, size);
        ipc->SendSyncRequest(am, tls_va);
        return Buffer(ram.begin() + buf_va, ram.begin() + buf_va + size);
    };
    auto start = [&](uint32_t mode, Buffer config, Buffer work = {}) {
        const uint32_t args[]{0x11u, mode};
        const auto app = call(creator, 0, args, 2);
        call(app, 100, nullptr, 0, storage(Buffer(0x20)));
        call(app, 100, nullptr, 0, storage(config));
        if (!work.empty()) call(app, 100, nullptr, 0, storage(work));
        call(app, 10);
        ipc->TickVsync();
        return app;
    };
    auto put = [](Buffer& data, size_t off, uint32_t v) { std::memcpy(data.data() + off, &v, 4); };
    auto full = [&](bool nx2, bool check, bool no_cancel = false) {
        Buffer config(nx2 ? 0x530 : 0x4c8), work(64);
        put(config, 0x20, 1);
        std::memcpy(config.data() + 0x24, u"Name", 8);
        put(config, 0x3ac, 12);
        put(config, 0x3b0, 2);
        put(config, nx2 ? 0x3bc : 0x3c0, 16);
        put(config, nx2 ? 0x3c0 : 0x3c4, 2);
        config[nx2 ? 0x3aa : 0x3bd] = nx2;
        config[nx2 ? 0x48d : 0x3d0] = check;
        config[nx2 ? 0x48e : 0x4b5] = no_cancel;
        std::memcpy(work.data() + 16, u"Ñu", 4);
        return start(0, config, work);
    };
    auto hold = [&](uint32_t b, uint8_t rx = 128) {
        pad.buttons = b;
        pad.right_x = rx;
        send();
        ipc->TickVsync();
    };
    auto key = [&](uint32_t b) { hold(b); hold(0); };
    auto guest_buttons = [&] {
        const auto* lifo = ram.data() + hid_va + 0x9a00 + 0x28;
        return ReadU64(lifo + 0x30 + ReadU64(lifo + 0x10) * 0x30);
    };
    Keyboard view;
    auto visible = [&] { return ipc->Keyboard().Snapshot(view); };
    auto push = [&](uint32_t app, Buffer b) { call(app, 103, nullptr, 0, storage(b)); };
    constexpr uint32_t cross = 0x4000, circle = 0x2000, square = 0x8000, done = 0x200, shift = 0x100;
    uint32_t app = full(true, true, true);
    KB_CHECK(visible() && view.maximum == 12 && view.minimum == 2 && view.hint == u"Name" && view.text == u"Ñu");
    key(cross);
    key(square);
    key(done);
    KB_CHECK(visible() && view.text == u"Ñ" && pop(app, 104).empty());
    key(circle);
    key(done);
    auto check = pop(app, 104);
    KB_CHECK(check.size() >= 12 && ReadU64(check.data()) == 4 && !std::memcmp(check.data() + 8, "Ñq", 4));
    Buffer verdict(0x7d8);
    verdict[0] = 1;
    std::memcpy(verdict.data() + 4, "Try again", 9);
    push(app, verdict);
    KB_CHECK(visible() && view.prompt == Keyboard::Prompt::Error && view.message == u"Try again");
    hold(0);
    key(circle);
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    verdict[0] = 2;
    std::memcpy(verdict.data() + 4, "Use this?", 9);
    push(app, verdict);
    KB_CHECK(visible() && view.prompt == Keyboard::Prompt::Confirm && view.message == u"Use this?");
    KB_CHECK(!call(app, 1) && pop(app, 101).empty() && result() == 0x480);
    hold(0);
    key(cross);
    KB_CHECK(visible() && view.text == u"Ñq" && view.prompt == Keyboard::Prompt::Editing);
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, verdict);
    hold(0);
    key(circle);
    auto out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && !ReadU32(out.data()) && !std::memcmp(out.data() + 4, "Ñq", 4));
    KB_CHECK(pop(app, 101).empty() && result() == 0x480 && !visible());
    for (const auto exit_cmd : {20u, 25u}) {
        app = full(true, true);
        key(done);
        KB_CHECK(!pop(app, 104).empty());
        call(app, 30);
        KB_CHECK(!call(app, 1));
        call(app, exit_cmd);
        call(app, exit_cmd);
        push(app, Buffer(0x7d8));
        out = pop(app, 101);
        KB_CHECK(out.size() == 0x7d8 && ReadU32(out.data()) == 1 && ReadU32(out.data() + 4) == 0);
        KB_CHECK(pop(app, 101).empty() && !visible());
    }
    app = full(false, false);
    key(done);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && !ReadU32(out.data()) && !std::memcmp(out.data() + 4, u"Ñu", 6));
    app = full(true, false);
    key(cross);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && ReadU32(out.data()) == 1);
    app = full(true, true);
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, Buffer(0x7d8));
    KB_CHECK(call(app, 1) && pop(app, 101).size() == 0x7d8);
    // Match gameplay A and B after swapping the face buttons, including
    // confirmation and input suppression until the selecting button is up.
    ipc->SetUiRuntimeConfig(ui::PadMap::Default(false), 10, 0, nullptr);
    app = full(true, true);
    KB_CHECK(visible() && view.Source(Keyboard::Shortcut::Select) == 0 &&
             view.Source(Keyboard::Shortcut::Back) == 1);
    key(cross);
    KB_CHECK(visible() && view.text == u"Ñuq");
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, verdict);
    hold(0);
    key(circle);
    KB_CHECK(visible() && view.prompt == Keyboard::Prompt::Editing && view.text == u"Ñuq");
    key(done);
    KB_CHECK(!pop(app, 104).empty());
    push(app, verdict);
    hold(0);
    hold(cross);
    KB_CHECK(!visible() && guest_buttons() == 0);
    hold(cross);
    KB_CHECK(guest_buttons() == 0);
    hold(0);
    hold(cross);
    KB_CHECK(guest_buttons() == 1);
    hold(0);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && !ReadU32(out.data()) && !std::memcmp(out.data() + 4, "Ñuq", 5));
    // Both actions moved off their original buttons. Cancel must stay
    // captured until release, just like confirmation.
    ui::PadMap custom;
    custom.Assign(2, 1); // Square selects.
    custom.Assign(3, 0); // Triangle cancels.
    constexpr uint32_t triangle = 0x1000;
    ipc->SetUiRuntimeConfig(custom, 10, 0, nullptr);
    app = full(true, false);
    key(square);
    KB_CHECK(visible() && view.text == u"Ñuq");
    hold(triangle);
    KB_CHECK(!visible() && guest_buttons() == 0);
    hold(triangle);
    KB_CHECK(guest_buttons() == 0);
    hold(0);
    hold(triangle);
    KB_CHECK(guest_buttons() == 2);
    hold(0);
    out = pop(app, 101);
    KB_CHECK(out.size() == 0x7d8 && ReadU32(out.data()) == 1);
    ipc->SetUiRuntimeConfig({}, 10, 0, nullptr);
    for (const bool modern : {false, true}) {
        app = start(modern ? 3 : 1, Buffer(8));
        call(app, 106);
        const auto event = ReadCopyHandle(tls);
        KB_CHECK(event && !signaled(event) && !visible() && !call(app, 1));
        if (modern) {
            push(app, {13, 0, 0, 0, 1});
            push(app, {14, 0, 0, 0, 1});
        }
        const size_t len = modern ? 0x4e8 : 0x4a0;
        const size_t appear = 4 + (modern ? 0x18 : 0x20);
        Buffer calc(4 + len);
        put(calc, 0, 10);
        put(calc, 8, len);
        put(calc, 12, 1 | 4 | 0x20);
        put(calc, appear + 0x20, 2);
        calc[4 + (modern ? 0x484 : 0x45c)] = modern;
        push(app, Buffer(calc.begin(), calc.end() - 1));
        KB_CHECK(!visible());
        push(app, calc);
        KB_CHECK(visible() && view.maximum == 2 && signaled(event));
        while (!pop(app, 104).empty()) {}
        KB_CHECK(!signaled(event));
        hold(0);
        key(shift);
        key(shift);
        hold(circle);
        KB_CHECK(guest_buttons() == 0 && visible() && view.text == u"Q" && view.shift == Keyboard::Shift::Locked);
        hold(0);
        key(circle);
        key(circle);
        KB_CHECK(visible() && view.text == u"QQ" && signaled(event));
        const size_t end = 8 + (modern ? 0x7d4 : 0x3ec);
        for (unsigned n = 1; n <= 2; ++n) {
            out = pop(app, 104);
            KB_CHECK(out.size() == end + 16 + modern && ReadU32(out.data()) == 3);
            KB_CHECK(ReadU32(out.data() + 4) == (modern ? 15 : 2) && ReadU32(out.data() + end) == n);
            KB_CHECK(ReadU32(out.data() + end + 12) == n && signaled(event) == (n == 1));
        }
        KB_CHECK(pop(app, 104).empty());
        hold(0, 0);
        hold(0);
        out = pop(app, 104);
        KB_CHECK(out.size() == end + 8 + modern && ReadU32(out.data() + 4) == (modern ? 16 : 3));
        KB_CHECK(ReadU32(out.data() + end + 4) == 1);
        key(square);
        KB_CHECK(pop(app, 104).size() == end + 16 + modern);
        hold(done);
        KB_CHECK(!visible() && guest_buttons() == 0 && !call(app, 1));
        hold(done);
        KB_CHECK(guest_buttons() == 0);
        hold(0);
        hold(circle);
        KB_CHECK(guest_buttons() == 1);
        hold(0);
        out = pop(app, 104);
        KB_CHECK(out.size() == end + 4 && ReadU32(out.data() + 4) == (modern ? 9 : 5));
        KB_CHECK(ReadU32(out.data() + end) == 1 && out[8] == 'Q');
        while (!pop(app, 104).empty()) {}
        put(calc, 12, 4);
        put(calc, appear + 0x20, 24);
        push(app, calc);
        KB_CHECK(visible() && view.maximum == 24);
        while (!pop(app, 104).empty()) {}
        hold(0);
        key(cross);
        out = pop(app, 104);
        KB_CHECK(out.size() == 8 && ReadU32(out.data() + 4) == 6 && !visible() && !call(app, 1));
        push(app, {4, 0, 0, 0});
        KB_CHECK(call(app, 1) && pop(app, 101).empty() && !signaled(event));
    }
    ipc->Shutdown();
    mariachii_host_reset_mock_pads();
    std::puts("PASS: keyboard full-screen, validation, cancellation, live UTF-8/UTF-16 and HID isolation");
    return 0;
#undef KB_CHECK
}

int RunBatchCIpcSelfTest() {
#define BC_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "batch-c-ipc-self-test FAIL at line %d: %s\n", __LINE__, #cond);  \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

    std::vector<uint8_t> fastmem(8u * 1024u * 1024u, 0u);
    constexpr uint64_t tls_va = 0x100000ull;
    auto* tls = reinterpret_cast<uint32_t*>(fastmem.data() + tls_va);
    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(fastmem.data(), nullptr);
    ipc->SetProgramId(0x0400000000001234ull);
    uint32_t last_signaled_ev = 0u;
    ipc->SetEventSignaler(
        [](void* ctx, uint32_t h) { *static_cast<uint32_t*>(ctx) = h; },
        &last_signaled_ev);

    auto read_cmif_resp = [](const uint32_t* t, bool is_domain, uint64_t* out_rc,
                             uint32_t* out_move, uint32_t* out_copy_cnt, uint32_t* out_copies,
                             uint32_t* out_dom_obj, uint32_t* out_words, uint32_t max_words) {
        uint32_t w = 2u;
        uint32_t move_h = 0u, ncopy = 0u;
        if ((t[1] >> 31) & 1u) {
            const uint32_t sh = t[w++];
            if (sh & 1u) w += 2u;
            ncopy = (sh >> 1) & 0xFu;
            const uint32_t nmove = (sh >> 5) & 0xFu;
            for (uint32_t i = 0; i < ncopy; ++i) {
                if (out_copies && i < 8u) out_copies[i] = t[w];
                ++w;
            }
            if (nmove > 0u) move_h = t[w];
            w += nmove;
        }
        while ((w & 3u) != 0u) ++w;
        uint32_t num_dom = 0u;
        if (is_domain) {
            num_dom = t[w] & 0xFFu;
            w += 4u;
        }
        const uint64_t r = static_cast<uint64_t>(t[w + 2u]) |
                           (static_cast<uint64_t>(t[w + 3u]) << 32);
        w += 4u;
        if (out_rc) *out_rc = r;
        if (out_move) *out_move = move_h;
        if (out_copy_cnt) *out_copy_cnt = ncopy;
        if (out_words && max_words > 0u) {
            for (uint32_t i = 0; i < max_words; ++i) out_words[i] = t[w + i];
        }
        if (out_dom_obj) {
            *out_dom_obj = (num_dom > 0u) ? t[w] : 0u;
        }
    };

    auto open_svc = [&](uint32_t sm_h, const char* name, bool tipc, uint64_t* out_rc, uint32_t* out_h) {
        std::memset(tls, 0, 256);
        uint32_t name_w[2]{};
        std::memcpy(name_w, name, std::strlen(name) < 8 ? std::strlen(name) : 8);
        if (tipc) {
            tls[0] = 16u + 1u; // TIPC cmd 1 (GetService)
            tls[1] = 2u;
            tls[2] = name_w[0];
            tls[3] = name_w[1];
            ipc->SendSyncRequest(sm_h, tls_va);
            uint32_t w = 2u;
            uint32_t mh = 0u;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[w++];
                if (sh & 1u) w += 2u;
                const uint32_t nc = (sh >> 1) & 0xFu;
                const uint32_t nm = (sh >> 5) & 0xFu;
                w += nc;
                if (nm > 0u) mh = tls[w];
                w += nm;
            }
            if (out_rc) *out_rc = tls[w];
            if (out_h) *out_h = mh;
        } else {
            BuildCmifReq(tls, 1u, name_w, 2u);
            ipc->SendSyncRequest(sm_h, tls_va);
            read_cmif_resp(tls, false, out_rc, out_h, nullptr, nullptr, nullptr, nullptr, 0u);
        }
    };

    // 1. sm::GetService (CMIF & TIPC) refuses bsd:s / bsd:a with ResultNotAllowed (0x1015), allows bsd:u.
    const uint64_t sm_name_va = 0x101000ull;
    std::memcpy(fastmem.data() + sm_name_va, "sm:", 4);
    uint32_t sm_h = 0u;
    BC_CHECK(ipc->ConnectToNamedPort(&sm_h, sm_name_va) == 0ull && sm_h != 0u);
    for (bool tipc : {false, true}) {
        uint64_t rc = 0;
        uint32_t h = 0;
        open_svc(sm_h, "bsd:s", tipc, &rc, &h);
        BC_CHECK(rc == 0x1015ull && h == 0u);
        if (tipc) {
            // TIPC sm::GetService must always include the 1 move-handle descriptor (null handle on error).
            BC_CHECK(((tls[1] >> 31) & 1u) == 1u && ((tls[2] >> 5) & 0xFu) == 1u && tls[3] == 0u);
        }
        open_svc(sm_h, "bsd:a", tipc, &rc, &h);
        BC_CHECK(rc == 0x1015ull && h == 0u);
        if (tipc) {
            BC_CHECK(((tls[1] >> 31) & 1u) == 1u && ((tls[2] >> 5) & 0xFu) == 1u && tls[3] == 0u);
        }
    }
    uint64_t rc = 0;
    uint32_t bsd_h = 0;
    open_svc(sm_h, "bsd:u", false, &rc, &bsd_h);
    BC_CHECK(rc == 0ull && bsd_h != 0u);

    // 2. bsd:u Switch 2 commands: 41 (6 copy event handles), 39 (NoSfEventFd >= 1), 2 + 20 (SO_TYPE/SO_PROTOCOL), 42/43.
    {
        uint32_t copies[8]{}, ncopy = 0u, outw[10]{};
        BuildCmifReq(tls, 41u, nullptr, 0u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        read_cmif_resp(tls, false, &rc, nullptr, &ncopy, copies, nullptr, outw, 2u);
        BC_CHECK(rc == 0ull && ncopy == 6u && outw[0] == 0u && outw[1] == 0u);
        BC_CHECK(copies[0] != 0u && copies[0] == copies[1] && copies[2] != copies[0] && copies[2] == copies[3]);

        const uint32_t nosf_args[4] = {0u, 0u, 0u, 0u};
        BuildCmifReq(tls, 39u, nosf_args, 4u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, outw, 2u);
        BC_CHECK(rc == 0ull && outw[0] >= 1u && outw[1] == 0u);

        const uint32_t sock_args[3] = {2u, 2u, 17u}; // AF_INET, SOCK_DGRAM, IPPROTO_UDP
        BuildCmifReq(tls, 2u, sock_args, 3u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, outw, 2u);
        const uint32_t sock_fd = outw[0];
        BC_CHECK(rc == 0ull && sock_fd >= 1u);

        // cmd 20 GetSockOpt(fd, SOL_SOCKET=0xFFFF, SO_TYPE=0x1008 & SO_PROTOCOL=0x1029)
        const uint64_t opt_va = 0x200000ull;
        for (uint32_t opt : {0x1008u, 0x1029u}) {
            std::memset(fastmem.data() + opt_va, 0, 8);
            std::memset(tls, 0, 256);
            tls[0] = 4u | (1u << 24); // num_b = 1
            tls[2] = 4u;
            tls[3] = static_cast<uint32_t>(opt_va);
            tls[4] = 0u;
            uint32_t w = 8u;
            tls[w++] = 0x49434653u;
            tls[w++] = 0u;
            tls[w++] = 20u;
            tls[w++] = 0u;
            tls[w++] = sock_fd;
            tls[w++] = 0xFFFFu;
            tls[w++] = opt;
            tls[1] = ((w - 5u) + 4u) & 0x3FFu;
            ipc->SendSyncRequest(bsd_h, tls_va);
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, outw, 3u);
            BC_CHECK(rc == 0ull && outw[0] == 0u && outw[1] == 0u && outw[2] == 4u);
            const uint32_t val = ReadU32(fastmem.data() + opt_va);
            BC_CHECK(val == (opt == 0x1008u ? 2u : 17u));
        }

        // cmd 42/43 SendMMsgNoMem / RecvMMsgNoMem offline -> {-1, ENOTCONN=57, 0..0}
        const uint64_t req_va = 0x201000ull;
        std::memcpy(fastmem.data() + req_va, &sock_fd, 4);
        for (uint32_t nomem_cmd : {42u, 43u}) {
            BuildCmifReq(tls, nomem_cmd, nullptr, 0u, req_va, 0x140u);
            ipc->SendSyncRequest(bsd_h, tls_va);
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, outw, 9u);
            BC_CHECK(rc == 0ull && outw[0] == 0xFFFFFFFFu && outw[1] == 57u);
        }
    }

    // 3. acc:u0 -> AccManager(101) -> LoadNetworkServiceLicenseKindAsync(170) -> AccLicenseAsync
    {
        uint32_t acc_h = 0;
        open_svc(sm_h, "acc:u0", false, &rc, &acc_h);
        BC_CHECK(rc == 0ull && acc_h != 0u);
        std::memset(tls, 0, 256);
        tls[0] = 5u; // Control: ConvertCurrentObjectToDomain
        tls[4] = 0x49434653u;
        tls[6] = 0u;
        tls[1] = 8u;
        ipc->SendSyncRequest(acc_h, tls_va);
        uint32_t root_obj = 0u;
        read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, &root_obj, 1u);
        BC_CHECK(rc == 0ull && root_obj != 0u);

        BuildDomainReq(tls, root_obj, 101u, nullptr, 0u);
        ipc->SendSyncRequest(acc_h, tls_va);
        uint32_t mgr_obj = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &mgr_obj, nullptr, 0u);
        BC_CHECK(rc == 0ull && mgr_obj != 0u);

        BuildDomainReq(tls, mgr_obj, 170u, nullptr, 0u);
        ipc->SendSyncRequest(acc_h, tls_va);
        uint32_t lic_obj = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &lic_obj, nullptr, 0u);
        BC_CHECK(rc == 0ull && lic_obj != 0u);

        uint32_t copies[8]{}, ncopy = 0u, outw[4]{};
        last_signaled_ev = 0u;
        BuildDomainReq(tls, lic_obj, 0u, nullptr, 0u); // GetSystemEvent
        ipc->SendSyncRequest(acc_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, &ncopy, copies, nullptr, nullptr, 0u);
        BC_CHECK(rc == 0ull && ncopy == 1u && copies[0] != 0u && last_signaled_ev == copies[0]);

        BuildDomainReq(tls, lic_obj, 2u, nullptr, 0u); // HasDone
        ipc->SendSyncRequest(acc_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, outw, 2u);
        BC_CHECK(rc == 0ull && outw[0] == 1u);

        BuildDomainReq(tls, lic_obj, 3u, nullptr, 0u); // GetResult -> NSA registration required
        ipc->SendSyncRequest(acc_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
        BC_CHECK(rc == ((200ull << 9) | 124ull));

        BuildDomainReq(tls, lic_obj, 4u, nullptr, 0u); // GetNetworkServiceLicenseKind -> 0
        ipc->SendSyncRequest(acc_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, outw, 2u);
        BC_CHECK(rc == 0ull && outw[0] == 0u);
    }

    // 4. nvdrv: ioctl trailing-byte zeroing, GetCharacteristics3 (0xB8=0x3, 0xBC=0x7),
    //    zeroed syncpoint (0,0) EventWait, and NVMAP_IOC_FREE unmapping owned GPU VAs.
    {
        uint32_t nv_h = 0;
        open_svc(sm_h, "nvdrv", false, &rc, &nv_h);
        BC_CHECK(rc == 0ull && nv_h != 0u);

        auto nv_open = [&](const char* path) -> uint32_t {
            const uint64_t pva = 0x210000ull;
            std::memset(fastmem.data() + pva, 0, 64);
            std::memcpy(fastmem.data() + pva, path, std::strlen(path) + 1);
            BuildCmifReq(tls, 0u, nullptr, 0u, pva, std::strlen(path) + 1);
            ipc->SendSyncRequest(nv_h, tls_va);
            uint32_t outw[2]{};
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, outw, 2u);
            BC_CHECK(rc == 0ull && outw[1] == 0u);
            return outw[0];
        };

        auto nv_ioctl = [&](uint32_t cmd, uint32_t fd, uint32_t ioctl_id,
                            uint64_t in_va, uint64_t in_sz, uint64_t out_va, uint64_t out_sz,
                            uint64_t inl_out_va = 0, uint64_t inl_out_sz = 0) -> uint32_t {
            std::memset(tls, 0, 256);
            const uint32_t num_a = (in_va && in_sz) ? 1u : 0u;
            const uint32_t num_b = ((out_va && out_sz) ? 1u : 0u) + ((inl_out_va && inl_out_sz) ? 1u : 0u);
            tls[0] = 4u | (num_a << 20) | (num_b << 24);
            uint32_t w = 2u;
            if (num_a) {
                tls[w++] = static_cast<uint32_t>(in_sz);
                tls[w++] = static_cast<uint32_t>(in_va);
                tls[w++] = 0u;
            }
            if (out_va && out_sz) {
                tls[w++] = static_cast<uint32_t>(out_sz);
                tls[w++] = static_cast<uint32_t>(out_va);
                tls[w++] = 0u;
            }
            if (inl_out_va && inl_out_sz) {
                tls[w++] = static_cast<uint32_t>(inl_out_sz);
                tls[w++] = static_cast<uint32_t>(inl_out_va);
                tls[w++] = 0u;
            }
            const uint32_t raw_start = w;
            while ((w & 3u) != 0u) ++w;
            tls[w++] = 0x49434653u;
            tls[w++] = 0u;
            tls[w++] = cmd;
            tls[w++] = 0u;
            tls[w++] = fd;
            tls[w++] = ioctl_id;
            tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
            ipc->SendSyncRequest(nv_h, tls_va);
            uint32_t outw[2]{};
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, outw, 2u);
            BC_CHECK(rc == 0ull);
            return outw[0];
        };

        const uint32_t ctrl_gpu_fd = nv_open("/dev/nvhost-ctrl-gpu");
        const uint64_t in_va = 0x220000ull, out_va = 0x221000ull, inl_va = 0x222000ull;
        const uint64_t req_bsz = 0xD8ull;
        std::memset(fastmem.data() + in_va, 0, 16);
        std::memcpy(fastmem.data() + in_va, &req_bsz, 8);
        std::memset(fastmem.data() + out_va, 0xCC, 0x100);
        std::memset(fastmem.data() + inl_va, 0xDD, 0x100);
        BC_CHECK(nv_ioctl(12u, ctrl_gpu_fd, 0xC0104705u, in_va, 16u, out_va, 0x100u, inl_va, 0x100u) == 0u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x40u) == 0x806u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x64u) == 0xC76Fu);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x98u) == 1u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0xB4u) == 64u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0xB8u) == 0x3u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0xBCu) == 0x7u);
        BC_CHECK(fastmem[out_va + 0xF8u] == 0u && fastmem[inl_va + 0xF8u] == 0u);

        // Switch 2 NVN2 0xD0 layout: preserve big_page_size, gpfifo_class=0xC56F, and zero gr_compbit_store_base_hw at 0x98.
        const uint64_t req_bsz_d0 = 0xD0ull;
        std::memset(fastmem.data() + in_va, 0, 16);
        std::memcpy(fastmem.data() + in_va, &req_bsz_d0, 8);
        std::memset(fastmem.data() + out_va, 0xCC, 0x100);
        std::memset(fastmem.data() + inl_va, 0xDD, 0x100);
        BC_CHECK(nv_ioctl(12u, ctrl_gpu_fd, 0xC0104705u, in_va, 16u, out_va, 0x100u, inl_va, 0x100u) == 0u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x28u) == 0x20000u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x34u) == 0x30000u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x40u) == 0x808u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x44u) == 0x80u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x64u) == 0xC56Fu);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0x98u) == 0u);
        BC_CHECK(ReadU32(fastmem.data() + inl_va + 0xB4u) == 64u);

        const uint32_t ctrl_fd = nv_open("/dev/nvhost-ctrl");
        std::memset(fastmem.data() + in_va, 0, 16);
        std::memset(fastmem.data() + out_va, 0xAA, 16);
        BC_CHECK(nv_ioctl(1u, ctrl_fd, 0xC010001Du, in_va, 16u, out_va, 16u) == 0u);

        // Classic syncpt events: a wait on an unreached GPU syncpoint arms an event slot and returns Timeout
        // at once with the event id; the QueryEvent handle of that slot fires when the syncpoint completes.
        {
            auto nv_query_event = [&](uint32_t event_id) -> uint32_t {
                const uint32_t qargs[2] = {ctrl_fd, event_id};
                BuildCmifReq(tls, 4u, qargs, 2u);
                ipc->SendSyncRequest(nv_h, tls_va);
                uint32_t outw[2]{}, ncopy = 0u, copies[8]{};
                read_cmif_resp(tls, false, &rc, nullptr, &ncopy, copies, nullptr, outw, 2u);
                return (rc == 0ull && outw[0] == 0u && ncopy == 1u) ? copies[0] : 0u;
            };
            auto ctrl_u32 = [&](uint32_t ioctl_id, uint32_t arg) -> uint32_t {
                std::memcpy(fastmem.data() + in_va, &arg, 4);
                return nv_ioctl(1u, ctrl_fd, ioctl_id, in_va, 4u, out_va, 4u);
            };
            auto ctrl_wait = [&](uint32_t ioctl_id, uint32_t sp, uint32_t thresh, uint32_t value) -> uint32_t {
                const uint32_t req[4] = {sp, thresh, 100u, value};
                std::memcpy(fastmem.data() + in_va, req, 16);
                return nv_ioctl(1u, ctrl_fd, ioctl_id, in_va, 16u, out_va, 16u);
            };
            constexpr uint32_t kSp = 5u, kSlot = 3u, kValid = 0x10000000u;
            BC_CHECK(ctrl_u32(0xC004001Fu, kSlot) == 0u); // ALLOC_EVENT
            const uint32_t ev = nv_query_event(kValid | kSlot);
            BC_CHECK(ev != 0u);

            // WAIT_EVENT_EX arms the caller's slot and reports its legacy event id.
            last_signaled_ev = 0u;
            BC_CHECK(ctrl_wait(0xC010001Eu, kSp, 7u, kSlot) == 0x5u);
            BC_CHECK(ReadU32(fastmem.data() + out_va + 12u) == (kSlot | (kSp << 4)));
            ipc->TestAdvanceGpuSyncpt(kSp, 6u);
            BC_CHECK(last_signaled_ev == 0u);
            ipc->TestAdvanceGpuSyncpt(kSp, 7u);
            BC_CHECK(last_signaled_ev == ev);
            BC_CHECK(nv_query_event(kSlot | (kSp << 4)) == ev); // both event id spellings name one event

            // A reached threshold succeeds and reports the syncpoint value.
            BC_CHECK(ctrl_wait(0xC010001Eu, kSp, 7u, kSlot) == 0u);
            BC_CHECK(ReadU32(fastmem.data() + out_va + 12u) == 7u);

            // CLEAR_EVENT_WAIT and FREE_EVENT disarm a pending wait.
            last_signaled_ev = 0u;
            BC_CHECK(ctrl_wait(0xC010001Eu, kSp, 9u, kSlot) == 0x5u);
            BC_CHECK(ctrl_u32(0xC004001Cu, kValid | kSlot) == 0u);
            ipc->TestAdvanceGpuSyncpt(kSp, 9u);
            BC_CHECK(last_signaled_ev == 0u);
            BC_CHECK(ctrl_wait(0xC010001Eu, kSp, 11u, kSlot) == 0x5u);
            BC_CHECK(ctrl_u32(0xC0040020u, kSlot) == 0u);
            ipc->TestAdvanceGpuSyncpt(kSp, 11u);
            BC_CHECK(last_signaled_ev == 0u);

            // WAIT_EVENT picks the slot itself and reports it in the current event id format.
            BC_CHECK(ctrl_wait(0xC010001Du, 6u, 2u, 0u) == 0x5u);
            const uint32_t picked = ReadU32(fastmem.data() + out_va + 12u);
            BC_CHECK((picked & kValid) != 0u && ((picked >> 16) & 0xFFFu) == 6u && (picked & 0xFFFFu) < 64u);
            const uint32_t picked_ev = nv_query_event(picked);
            BC_CHECK(picked_ev != 0u && picked_ev != ev);
            ipc->TestAdvanceGpuSyncpt(6u, 2u);
            BC_CHECK(last_signaled_ev == picked_ev);

            // FREE_EVENT_BATCH takes a 64-bit slot mask.
            last_signaled_ev = 0u;
            BC_CHECK(ctrl_wait(0xC010001Du, 6u, 4u, 0u) == 0x5u);
            const uint64_t all_slots = ~0ull;
            std::memcpy(fastmem.data() + in_va, &all_slots, 8);
            BC_CHECK(nv_ioctl(1u, ctrl_fd, 0x40080021u, in_va, 8u, 0ull, 0ull) == 0u);
            ipc->TestAdvanceGpuSyncpt(6u, 4u);
            BC_CHECK(last_signaled_ev == 0u);
            BC_CHECK(ctrl_u32(0xC004001Fu, 64u) == 0x4u); // slot out of range
        }

        const uint32_t nvmap_fd = nv_open("/dev/nvmap");
        const uint32_t as_fd = nv_open("/dev/nvhost-as-gpu");

        // AllocAsEx (0x4109): Switch 2 NVN2 (0xD0) with big_ps=0 + va_split=0 keeps va_end
        // unchanged for 0x410B shim_addr (ve - 256 MiB <= ve) while exposing 2 contiguous VA
        // regions via 0x4108 (small + big below shim) AND honoring partial 24B inline copy.
        {
            const uint32_t as_nvn2_fd = nv_open("/dev/nvhost-as-gpu");
            std::memset(fastmem.data() + in_va, 0, 48);
            const uint32_t flags_nvn2 = 5u;
            const uint64_t vs2 = 0x8000000ull, ve2 = 0xC000000000ull;
            std::memcpy(fastmem.data() + in_va + 0, &flags_nvn2, 4);
            std::memcpy(fastmem.data() + in_va + 16, &vs2, 8);
            std::memcpy(fastmem.data() + in_va + 24, &ve2, 8);
            BC_CHECK(nv_ioctl(1u, as_nvn2_fd, 0x40284109u, in_va, 40u, out_va, 40u) == 0u);

            std::memset(fastmem.data() + out_va, 0, 32);
            BC_CHECK(nv_ioctl(1u, as_nvn2_fd, 0x8010410Bu, in_va, 16u, out_va, 16u) == 0u);
            const uint64_t shim_va = ReadU64(fastmem.data() + out_va);
            BC_CHECK(shim_va == 0xBFF0000000ull && ReadU32(fastmem.data() + out_va + 8u) == 0x1000u);

            // Full 48B query returns 2 non-overlapping regions covering [vs2, shim_va).
            std::memset(fastmem.data() + in_va, 0, 16);
            std::memset(fastmem.data() + out_va, 0, 80);
            std::memset(fastmem.data() + inl_va, 0, 80);
            BC_CHECK(nv_ioctl(12u, as_nvn2_fd, 0xC0404108u, in_va, 16u, out_va, 80u, inl_va, 80u) == 0u);
            BC_CHECK(ReadU32(fastmem.data() + out_va + 8u) == 48u);
            const uint64_t r0_off = ReadU64(fastmem.data() + inl_va + 0u);
            const uint32_t r0_ps = ReadU32(fastmem.data() + inl_va + 8u);
            const uint64_t r0_pg = ReadU64(fastmem.data() + inl_va + 16u);
            const uint64_t r1_off = ReadU64(fastmem.data() + inl_va + 24u);
            const uint32_t r1_ps = ReadU32(fastmem.data() + inl_va + 32u);
            const uint64_t r1_pg = ReadU64(fastmem.data() + inl_va + 40u);
            BC_CHECK(r0_off == vs2 && r0_ps == 0x1000u && r1_ps == 0x20000u);
            BC_CHECK(r0_off + r0_pg * r0_ps == r1_off && r1_off + r1_pg * r1_ps == shim_va);

            // Partial 24B inline copy must copy Region 0 instead of dropping all bytes.
            std::memset(fastmem.data() + inl_va, 0xEE, 48);
            BC_CHECK(nv_ioctl(12u, as_nvn2_fd, 0xC0404108u, in_va, 16u, out_va, 40u, inl_va, 24u) == 0u);
            BC_CHECK(ReadU64(fastmem.data() + inl_va + 0u) == vs2);
            BC_CHECK(ReadU32(fastmem.data() + inl_va + 8u) == 0x1000u);
            BC_CHECK(ReadU64(fastmem.data() + inl_va + 16u) == r0_pg);
        }

        // AllocAsEx (0x4109): explicit big_page_size=0x20000 exposes both small + big VA regions via 0x4108.
        {
            std::memset(fastmem.data() + in_va, 0, 48);
            const uint32_t big_ps = 0x20000u;
            const uint64_t vs = 0x1000000ull, ve = 0x100000000ull;
            std::memcpy(fastmem.data() + in_va + 8, &big_ps, 4);
            std::memcpy(fastmem.data() + in_va + 16, &vs, 8);
            std::memcpy(fastmem.data() + in_va + 24, &ve, 8);
            BC_CHECK(nv_ioctl(1u, as_fd, 0x40284109u, in_va, 40u, out_va, 40u) == 0u);

            std::memset(fastmem.data() + in_va, 0, 16);
            std::memset(fastmem.data() + out_va, 0, 80);
            std::memset(fastmem.data() + inl_va, 0, 80);
            BC_CHECK(nv_ioctl(12u, as_fd, 0xC0104108u, in_va, 16u, out_va, 80u, inl_va, 80u) == 0u);
            BC_CHECK(ReadU32(fastmem.data() + out_va + 8u) == 48u);
            BC_CHECK(ReadU32(fastmem.data() + inl_va + 8u) == 0x1000u);
            BC_CHECK(ReadU32(fastmem.data() + inl_va + 32u) == 0x20000u);
        }
        const uint32_t alloc_sz = 0x20000u;
        std::memset(fastmem.data() + in_va, 0, 32);
        std::memcpy(fastmem.data() + in_va, &alloc_sz, 4);
        BC_CHECK(nv_ioctl(1u, nvmap_fd, 0xC0080101u, in_va, 8u, out_va, 8u) == 0u);
        const uint32_t nv_handle = ReadU32(fastmem.data() + out_va + 4u);
        BC_CHECK(nv_handle != 0u);

        const uint64_t backing_cpu = 0x300000ull;
        std::memset(fastmem.data() + in_va, 0, 32);
        std::memcpy(fastmem.data() + in_va + 0, &nv_handle, 4);
        std::memcpy(fastmem.data() + in_va + 24, &backing_cpu, 8);
        BC_CHECK(nv_ioctl(1u, nvmap_fd, 0xC0200104u, in_va, 32u, out_va, 32u) == 0u);

        const uint64_t map_gva = 0x50000000ull;
        const uint32_t map_flags = 1u; // fixed VA
        const uint64_t map_sz = 0x20000ull;
        std::memset(fastmem.data() + in_va, 0, 40);
        std::memcpy(fastmem.data() + in_va + 0, &map_flags, 4);
        std::memcpy(fastmem.data() + in_va + 8, &nv_handle, 4);
        std::memcpy(fastmem.data() + in_va + 24, &map_sz, 8);
        std::memcpy(fastmem.data() + in_va + 32, &map_gva, 8);
        BC_CHECK(nv_ioctl(1u, as_fd, 0xC0284106u, in_va, 40u, out_va, 40u) == 0u);
        BC_CHECK(ipc->TestTranslateGpuVa(map_gva) == backing_cpu);

        const uint64_t epoch_before = ipc->TestGpuTlbEpoch();
        std::memset(fastmem.data() + in_va, 0, 24);
        std::memcpy(fastmem.data() + in_va, &nv_handle, 4);
        BC_CHECK(nv_ioctl(1u, nvmap_fd, 0xC0180105u, in_va, 24u, out_va, 24u) == 0u);
        BC_CHECK(ipc->TestTranslateGpuVa(map_gva) == 0ull);
        BC_CHECK(ipc->TestGpuTlbEpoch() > epoch_before);

        // 0x4106 MODIFY (flags & 0x100) maps at gpu_va + buf_ofs without shrinking nv_as_mappings_[gpu_va],
        // and 0x4103 FREE_SPACE unmaps & trims live mappings cleanly.
        {
            const uint32_t sz_mod = 0x40000u;
            std::memset(fastmem.data() + in_va, 0, 32);
            std::memcpy(fastmem.data() + in_va, &sz_mod, 4);
            BC_CHECK(nv_ioctl(1u, nvmap_fd, 0xC0080101u, in_va, 8u, out_va, 8u) == 0u);
            const uint32_t h_mod = ReadU32(fastmem.data() + out_va + 4u);
            const uint64_t cpu_mod = 0x340000ull;
            std::memset(fastmem.data() + in_va, 0, 32);
            std::memcpy(fastmem.data() + in_va + 0, &h_mod, 4);
            std::memcpy(fastmem.data() + in_va + 24, &cpu_mod, 8);
            BC_CHECK(nv_ioctl(1u, nvmap_fd, 0xC0200104u, in_va, 32u, out_va, 32u) == 0u);

            const uint64_t gva_mod = 0x52000000ull;
            const uint32_t fl_fix = 1u;
            const uint64_t full_sz = 0x40000ull;
            std::memset(fastmem.data() + in_va, 0, 40);
            std::memcpy(fastmem.data() + in_va + 0, &fl_fix, 4);
            std::memcpy(fastmem.data() + in_va + 8, &h_mod, 4);
            std::memcpy(fastmem.data() + in_va + 24, &full_sz, 8);
            std::memcpy(fastmem.data() + in_va + 32, &gva_mod, 8);
            BC_CHECK(nv_ioctl(1u, as_fd, 0xC0284106u, in_va, 40u, out_va, 40u) == 0u);

            // MODIFY middle 0x10000 at buf_ofs=0x10000: must map gva_mod+0x10000 -> cpu_mod+0x10000
            // and keep full 0x40000 mapping intact on both ends.
            const uint32_t fl_mod = 0x101u;
            const uint64_t sub_ofs = 0x10000ull, sub_sz = 0x10000ull;
            std::memset(fastmem.data() + in_va, 0, 40);
            std::memcpy(fastmem.data() + in_va + 0, &fl_mod, 4);
            std::memcpy(fastmem.data() + in_va + 8, &h_mod, 4);
            std::memcpy(fastmem.data() + in_va + 16, &sub_ofs, 8);
            std::memcpy(fastmem.data() + in_va + 24, &sub_sz, 8);
            std::memcpy(fastmem.data() + in_va + 32, &gva_mod, 8);
            BC_CHECK(nv_ioctl(1u, as_fd, 0xC0284106u, in_va, 40u, out_va, 40u) == 0u);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod) == cpu_mod);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod + 0x10000ull) == cpu_mod + 0x10000ull);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod + 0x30000ull) == cpu_mod + 0x30000ull);

            // FREE_SPACE (0x4103) of [gva_mod+0x20000, gva_mod+0x40000) unmaps upper half only.
            const uint64_t free_off = gva_mod + 0x20000ull;
            const uint32_t free_pgs = 0x20u, free_ps = 0x1000u;
            std::memset(fastmem.data() + in_va, 0, 16);
            std::memcpy(fastmem.data() + in_va + 0, &free_off, 8);
            std::memcpy(fastmem.data() + in_va + 8, &free_pgs, 4);
            std::memcpy(fastmem.data() + in_va + 12, &free_ps, 4);
            BC_CHECK(nv_ioctl(1u, as_fd, 0xC0104103u, in_va, 16u, out_va, 16u) == 0u);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod) == cpu_mod);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod + 0x20000ull) == 0ull);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod + 0x30000ull) == 0ull);

            // UNMAP_BUFFER (0x4105) clears remaining lower half.
            std::memset(fastmem.data() + in_va, 0, 8);
            std::memcpy(fastmem.data() + in_va, &gva_mod, 8);
            BC_CHECK(nv_ioctl(1u, as_fd, 0xC0084105u, in_va, 8u, out_va, 8u) == 0u);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod) == 0ull);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_mod + 0x10000ull) == 0ull);
        }
    }

    // 5. nx2:gsv (via appletOE -> AmSelfController cmd 2000) bounds (991/911/426)
    //    + GameChat native_imgs_ primary/alias GMMU mapping (429/426/427/112)
    //    + Nx2Video 311 refusing native_imgs_ IDs.
    uint32_t am_h = 0u, am_proxy = 0u;
    {
        open_svc(sm_h, "appletOE", false, &rc, &am_h);
        BC_CHECK(rc == 0ull && am_h != 0u);
        std::memset(tls, 0, 256);
        tls[0] = 5u;
        tls[4] = 0x49434653u;
        tls[6] = 0u;
        tls[1] = 8u;
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t am_root = 0u;
        read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, &am_root, 1u);
        BC_CHECK(rc == 0ull && am_root != 0u);

        BuildDomainReq(tls, am_root, 0u, nullptr, 0u); // OpenApplicationProxy
        ipc->SendSyncRequest(am_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &am_proxy, nullptr, 0u);
        BC_CHECK(rc == 0ull && am_proxy != 0u);

        BuildDomainReq(tls, am_proxy, 1u, nullptr, 0u); // GetSelfController
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t self_ctrl = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &self_ctrl, nullptr, 0u);
        BC_CHECK(rc == 0ull && self_ctrl != 0u);

        BuildDomainReq(tls, self_ctrl, 2000u, nullptr, 0u); // GetNx2GraphicsSystemSession -> copy handle
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t copies[8]{}, ncopy = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, &ncopy, copies, nullptr, nullptr, 0u);
        const uint32_t gsv_h = (ncopy >= 1u) ? copies[0] : 0u;
        BC_CHECK(rc == 0ull && gsv_h != 0u);

        auto tipc_call = [&](uint32_t h, uint32_t cmd, const uint32_t* a, uint32_t n,
                             uint32_t* out_rc32, uint32_t* out_words, uint32_t max_out,
                             uint32_t* out_move = nullptr) {
            std::memset(tls, 0, 256);
            tls[0] = 16u + cmd;
            tls[1] = n;
            for (uint32_t i = 0; i < n; ++i) tls[2u + i] = a[i];
            ipc->SendSyncRequest(h, tls_va);
            uint32_t w = 2u;
            uint32_t mh = 0u;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[w++];
                if (sh & 1u) w += 2u;
                const uint32_t nc = (sh >> 1) & 0xFu;
                const uint32_t nm = (sh >> 5) & 0xFu;
                if (nc > 0u) mh = tls[w];
                w += nc;
                if (nm > 0u) mh = tls[w];
                w += nm;
            }
            if (out_rc32) *out_rc32 = tls[w];
            if (out_words) {
                for (uint32_t i = 0; i < max_out; ++i) out_words[i] = tls[w + 1u + i];
            }
            if (out_move) *out_move = mh;
        };

        uint32_t pref[18]{};
        pref[2] = (127u) | (127u << 16);
        pref[16] = 200u;
        uint32_t trc = 0u, tw[40]{};
        tipc_call(gsv_h, 991u, pref, 17u, &trc, tw, 4u);
        BC_CHECK(trc == 0x1c226fu);
        tipc_call(gsv_h, 911u, pref, 18u, &trc, tw, 1u);
        BC_CHECK(trc == 0x1c226fu);

        const uint32_t cm_small[3] = {0u, 0x1000u, 0u};
        tipc_call(gsv_h, 111u, cm_small, 3u, &trc, tw, 1u);
        const uint32_t small_mem = tw[0];
        BC_CHECK(trc == 0u && small_mem != 0u);
        const uint32_t bind_small[5] = {small_mem, 0x400000u, 0u, 0x1000u, 0u};
        tipc_call(gsv_h, 114u, bind_small, 5u, &trc, tw, 0u);
        BC_CHECK(trc == 0u);
        pref[16] = 1u;
        pref[17] = small_mem;
        tipc_call(gsv_h, 911u, pref, 18u, &trc, tw, 1u);
        const uint32_t oob_dec_img = tw[0];
        BC_CHECK(trc == 0u && oob_dec_img != 0u);
        tipc_call(gsv_h, 426u, &oob_dec_img, 1u, &trc, tw, 37u);
        BC_CHECK(trc == 0x1c226fu);

        const uint32_t cm_cam[3] = {0u, 0x100000u, 0u};
        tipc_call(gsv_h, 111u, cm_cam, 3u, &trc, tw, 1u);
        const uint32_t cam_mem = tw[0];
        const uint32_t bind_cam[5] = {cam_mem, 0x500000u, 0u, 0x100000u, 0u};
        tipc_call(gsv_h, 114u, bind_cam, 5u, &trc, tw, 0u);
        uint32_t npref[18]{};
        npref[1] = 2u;
        npref[2] = (63u) | (63u << 16);
        npref[4] = 4u;
        npref[5] = 4u;
        npref[6] = 1u;
        npref[16] = 1u;
        npref[17] = cam_mem;
        tipc_call(gsv_h, 429u, npref, 18u, &trc, tw, 1u);
        const uint32_t cam_img = tw[0];
        BC_CHECK(trc == 0u && cam_img != 0u);

        tipc_call(gsv_h, 426u, &cam_img, 1u, &trc, tw, 37u);
        const uint64_t gva1 = static_cast<uint64_t>(tw[0]) | (static_cast<uint64_t>(tw[1]) << 32);
        BC_CHECK(trc == 0u && gva1 == 0x500000ull && ipc->TestTranslateGpuVa(gva1) == 0x500000ull);

        tipc_call(gsv_h, 426u, &cam_img, 1u, &trc, tw, 37u);
        const uint64_t gva2 = static_cast<uint64_t>(tw[0]) | (static_cast<uint64_t>(tw[1]) << 32);
        BC_CHECK(trc == 0u && gva2 != 0ull && gva2 != gva1 && ipc->TestTranslateGpuVa(gva2) == 0x500000ull);

        uint32_t vdec_h = 0u;
        tipc_call(gsv_h, 902u, nullptr, 0u, &trc, tw, 0u, &vdec_h);
        BC_CHECK(trc == 0u && vdec_h != 0u);
        tipc_call(vdec_h, 311u, &cam_img, 1u, &trc, tw, 4u);
        BC_CHECK(trc == 0x1c226fu);

        const uint32_t unmap_alias[4] = {cam_img, 0u, static_cast<uint32_t>(gva2), static_cast<uint32_t>(gva2 >> 32)};
        tipc_call(gsv_h, 427u, unmap_alias, 4u, &trc, tw, 0u);
        BC_CHECK(trc == 0u && ipc->TestTranslateGpuVa(gva2) == 0ull);
        tipc_call(gsv_h, 112u, &cam_mem, 1u, &trc, tw, 0u);
        BC_CHECK(trc == 0u && ipc->TestTranslateGpuVa(gva1) == 0ull);

        // 5b. nx2:gpu cmd=101 implicit identity fallback MUST NEVER override explicit cmd=211 maps
        //     (nor must cmd=102 destroying an overlapping CPU buffer clobber explicit GPU VAs),
        //     and TLB spans + CompactGpuMaps() must preserve strict explicit-over-implicit priority.
        uint32_t gpu_h = 0u;
        tipc_call(gsv_h, 497u, nullptr, 0u, &trc, tw, 0u, &gpu_h);
        BC_CHECK(trc == 0u && gpu_h != 0u);

        auto gpu_reg101 = [&](uint64_t start, uint64_t sz, uint32_t* out_h) -> int {
            const uint64_t last = start + sz - 1ull;
            const uint32_t args[4] = {
                static_cast<uint32_t>(start), static_cast<uint32_t>(start >> 32),
                static_cast<uint32_t>(last), static_cast<uint32_t>(last >> 32),
            };
            uint32_t r = 1u, outw[4]{};
            tipc_call(gpu_h, 101u, args, 4u, &r, outw, 1u);
            BC_CHECK(r == 0u && outw[0] != 0u);
            *out_h = outw[0];
            return 0;
        };
        auto gpu_map211 = [&](uint64_t gva, uint64_t sz, uint32_t h, uint64_t ofs) -> int {
            const uint64_t last = gva + sz - 1ull;
            uint32_t args[16]{};
            args[0] = 1u;
            args[1] = static_cast<uint32_t>(gva);
            args[2] = static_cast<uint32_t>(gva >> 32);
            args[3] = static_cast<uint32_t>(last);
            args[4] = static_cast<uint32_t>(last >> 32);
            args[5] = h;
            args[6] = static_cast<uint32_t>(ofs);
            args[7] = static_cast<uint32_t>(ofs >> 32);
            args[10] = 6u;
            uint32_t r = 1u, outw[4]{};
            tipc_call(gpu_h, 211u, args, 16u, &r, outw, 1u);
            BC_CHECK(r == 0u);
            return 0;
        };
        auto gpu_unmap213 = [&](uint64_t gva, uint64_t sz, uint64_t* out_unmapped = nullptr) -> int {
            const uint64_t last = gva + sz - 1ull;
            uint32_t args[7]{};
            args[0] = 1u;
            args[1] = static_cast<uint32_t>(gva);
            args[2] = static_cast<uint32_t>(gva >> 32);
            args[3] = static_cast<uint32_t>(last);
            args[4] = static_cast<uint32_t>(last >> 32);
            uint32_t r = 1u, outw[2]{};
            tipc_call(gpu_h, 213u, args, 7u, &r, outw, 2u);
            BC_CHECK(r == 0u);
            if (out_unmapped != nullptr) {
                *out_unmapped = static_cast<uint64_t>(outw[0]) | (static_cast<uint64_t>(outw[1]) << 32);
            }
            return 0;
        };
        auto gpu_destroy102 = [&](uint32_t h) -> int {
            const uint32_t args[2] = {h, 0u};
            uint32_t r = 1u;
            tipc_call(gpu_h, 102u, args, 2u, &r, nullptr, 0u);
            BC_CHECK(r == 0u);
            return 0;
        };

        uint32_t h_cmdbuf = 0u, h_bss = 0u, h_bss2 = 0u;
        BC_CHECK(gpu_reg101(0x09907000ull, 0x80000ull, &h_cmdbuf) == 0);
        BC_CHECK(gpu_map211(0x576a0000ull, 0x80000ull, h_cmdbuf, 0ull) == 0);
        // Register a 32 MiB CPU BSS range overlapping GPU VA 0x576a0000..0x57720000.
        BC_CHECK(gpu_reg101(0x570b1000ull, 0x2000000ull, &h_bss) == 0);
        // Probe implicit prefix first to exercise TLB span clipping around explicit 0x576a0000.
        uint64_t contig = 0ull;
        BC_CHECK(ipc->TestTranslateGpuVaSpanIpc(0x57600000ull, &contig) == 0x57600000ull);
        BC_CHECK(contig == 0xa0000ull); // Clipped strictly before 0x576a0000!
        BC_CHECK(ipc->TestTranslateGpuVa(0x576f6a00ull) == 0x0995da00ull);
        BC_CHECK(ipc->TestTranslateGpuVaSpanIpc(0x576f6a00ull, &contig) == 0x0995da00ull);
        BC_CHECK(contig == 0x29600ull);
        BC_CHECK(ipc->TestTranslateGpuVa(0x57721000ull) == 0x57721000ull);

        // Compaction must preserve explicit map over implicit fallback and keep surrounding pieces.
        BC_CHECK(ipc->TestCompactGpuMaps() > 0u);
        BC_CHECK(ipc->TestTranslateGpuVa(0x57600000ull) == 0x57600000ull);
        BC_CHECK(ipc->TestTranslateGpuVa(0x576f6a00ull) == 0x0995da00ull);
        BC_CHECK(ipc->TestTranslateGpuVa(0x57721000ull) == 0x57721000ull);

        // Destroying h_bss (cmd=102) must clear implicit parts without touching explicit 0x576a0000.
        BC_CHECK(gpu_destroy102(h_bss) == 0);
        BC_CHECK(ipc->TestTranslateGpuVa(0x57600000ull) == 0ull);
        BC_CHECK(ipc->TestTranslateGpuVa(0x57721000ull) == 0ull);
        BC_CHECK(ipc->TestTranslateGpuVa(0x576f6a00ull) == 0x0995da00ull);

        // Re-register overlapping BSS, then explicit unmap (cmd=213) must stay unmapped.
        BC_CHECK(gpu_reg101(0x570b1000ull, 0x2000000ull, &h_bss2) == 0);
        BC_CHECK(gpu_unmap213(0x576a0000ull, 0x80000ull) == 0);
        BC_CHECK(ipc->TestTranslateGpuVa(0x576f6a00ull) == 0ull);
        BC_CHECK(ipc->TestTranslateGpuVa(0x57600000ull) == 0x57600000ull);
        BC_CHECK(ipc->TestCompactGpuMaps() > 0u);
        BC_CHECK(ipc->TestTranslateGpuVa(0x576f6a00ull) == 0ull);
        BC_CHECK(gpu_destroy102(h_bss2) == 0);
        BC_CHECK(gpu_destroy102(h_cmdbuf) == 0);

        // Older explicit tombstone MUST NOT override a newer cmd=101 implicit registration
        // (consistent before AND after CompactGpuMaps), and OnCpuMemoryUnmap on a superseded
        // CPU backing C1 MUST NOT tombstone a newer live mapping G -> C2!
        {
            uint32_t h_old = 0u, h_new = 0u, h_imp = 0u;
            const uint64_t gva_reuse = 0x58000000ull;
            const uint64_t cpu_c1 = 0x14000000ull;
            const uint64_t cpu_c2 = 0x15000000ull;
            BC_CHECK(gpu_reg101(cpu_c1, 0x20000ull, &h_old) == 0);
            BC_CHECK(gpu_map211(gva_reuse, 0x20000ull, h_old, 0ull) == 0);
            BC_CHECK(gpu_reg101(cpu_c2, 0x20000ull, &h_new) == 0);
            BC_CHECK(gpu_map211(gva_reuse, 0x20000ull, h_new, 0ull) == 0);
            // Unmapping superseded C1 must preserve live gva_reuse -> C2!
            ipc->OnCpuMemoryUnmap(cpu_c1, 0x20000ull);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_reuse) == cpu_c2);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_reuse + 0x10000ull) == cpu_c2 + 0x10000ull);
            // Explicitly unmap gva_reuse (tombstone), then register a NEWER cmd=101 at gva_reuse:
            // must resolve to gva_reuse both before and after CompactGpuMaps().
            BC_CHECK(gpu_unmap213(gva_reuse, 0x20000ull) == 0);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_reuse) == 0ull);
            BC_CHECK(gpu_reg101(gva_reuse, 0x20000ull, &h_imp) == 0);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_reuse) == gva_reuse);
            BC_CHECK(ipc->TestCompactGpuMaps() > 0u);
            BC_CHECK(ipc->TestTranslateGpuVa(gva_reuse) == gva_reuse);
            BC_CHECK(gpu_destroy102(h_imp) == 0);
            BC_CHECK(gpu_destroy102(h_new) == 0);
            BC_CHECK(gpu_destroy102(h_old) == 0);
        }

        // Regression test: nx2:gpu:sub cmd=213 (NormalUnmapGpuMemory4K) must return the exact
        // u64 count of explicitly unmapped bytes so guest AddressSpace::mapped_bytes drains to 0
        // on device teardown without underflowing on double-unmaps or implicit-only gaps.
        {
            uint32_t h_a = 0u, h_b = 0u;
            const uint64_t cpu_a = 0x16001000ull;
            const uint64_t cpu_b = 0x16005000ull;
            BC_CHECK(gpu_reg101(cpu_a, 0x2000ull, &h_a) == 0);
            BC_CHECK(gpu_map211(cpu_a, 0x2000ull, h_a, 0ull) == 0);
            BC_CHECK(gpu_reg101(cpu_b, 0xe000ull, &h_b) == 0);
            BC_CHECK(gpu_map211(cpu_b, 0xe000ull, h_b, 0ull) == 0);
            uint64_t unmapped_a = 0ull, unmapped_b = 0ull, unmapped_dup = 999ull, unmapped_part = 0ull;
            BC_CHECK(gpu_unmap213(cpu_a, 0x2000ull, &unmapped_a) == 0);
            BC_CHECK(unmapped_a == 0x2000ull);
            BC_CHECK(gpu_unmap213(cpu_a, 0x2000ull, &unmapped_dup) == 0);
            BC_CHECK(unmapped_dup == 0ull);
            // Partial unmap spanning mapped [cpu_b, cpu_b + 0x4000) + unmapped [cpu_b + 0xe000, cpu_b + 0x10000):
            BC_CHECK(gpu_unmap213(cpu_b + 0xa000ull, 0x6000ull, &unmapped_part) == 0);
            BC_CHECK(unmapped_part == 0x4000ull);
            BC_CHECK(gpu_unmap213(cpu_b, 0xa000ull, &unmapped_b) == 0);
            BC_CHECK(unmapped_b == 0xa000ull);
            BC_CHECK(unmapped_a + unmapped_part + unmapped_b == 0x10000ull);
            BC_CHECK(gpu_destroy102(h_a) == 0);
            BC_CHECK(gpu_destroy102(h_b) == 0);
        }

        // An explicit unmap can conceal only part of an older explicit
        // mapping. Registering a new identity range must not make the
        // surviving suffix depend on which side populated a TLB first.
        auto check_window = [&](uint64_t base, uint64_t page, uint64_t size, unsigned copies, bool reverse) -> int {
            const uint64_t backing = base + (1ull << 32);
            uint32_t h = 0, identity = 0;
            BC_CHECK(gpu_reg101(backing, size + page, &h) == 0);
            for (unsigned i = 0; i < copies; ++i) BC_CHECK(gpu_map211(base, size, h, page) == 0);
            BC_CHECK(gpu_unmap213(base, page) == 0);
            BC_CHECK(gpu_reg101(base, size, &identity) == 0);
            BC_CHECK(ipc->TestGpuMapOverflow() == (copies > 512u));
            for (int phase = 0; phase < 2; ++phase) {
                for (unsigned j = 0; j < 2; ++j) {
                    const bool suffix = reverse != (j != 0);
                    const uint64_t addr = base + (suffix ? page : 0);
                    const uint64_t expect = suffix ? backing + 2 * page : base;
                    uint64_t span = 0;
                    BC_CHECK(ipc->TestTranslateGpuVaSpanIpc(addr, &span) == expect);
                    BC_CHECK(suffix ? (span >= page && span <= size - page) : span == page);
                    BC_CHECK(ipc->TestTranslateGpuVa(addr + page - 1) == expect + page - 1);
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        BC_CHECK(ipc->TestGpuWorkerSpan(addr + 17, &span, lane) == expect + 17);
                        BC_CHECK(suffix ? (span >= page - 17 && span <= size - page - 17) : span == page - 17);
                    }
                }
                if (!phase) BC_CHECK(ipc->TestCompactGpuMaps() != 0);
                BC_CHECK(!ipc->TestGpuMapOverflow());
            }
            return 0;
        };
        uint64_t window = 2ull << 32;
        for (uint64_t page : {4096u, 16384u, 65536u}) {
            for (bool reverse : {false, true}) {
                BC_CHECK(check_window(window, page, page * 2, 1, reverse) == 0);
                window += 1u << 22;
                BC_CHECK(check_window(window - page, page, 2 * page, 1, reverse) == 0);
                window += 1u << 22;
            }
        }
        // More than 128 buckets uses the big-map list. Fill it to exercise
        // the fallback lookup and check that compaction restores the index.
        BC_CHECK(check_window(4ull << 32, 4096, 129ull << 21, 1, true) == 0);
        BC_CHECK(check_window(6ull << 32, 4096, 129ull << 21, 513, false) == 0);

        // Independent page model. Explicit mappings survive later implicit
        // registrations. Unmapping clears both until a subsequent write.
        constexpr unsigned kPages = 96;
        unsigned observations = 0;
        for (uint64_t page : {4096u, 16384u, 65536u}) {
            constexpr uint64_t g = (10ull << 32) - 65536u;
            constexpr uint64_t cpu[] = {11ull << 32, 12ull << 32};
            uint32_t ids[2]{};
            for (unsigned i = 0; i < 2; ++i) BC_CHECK(gpu_reg101(cpu[i], kPages * page, &ids[i]) == 0);
            for (unsigned seed = 0; seed < 32; ++seed) {
                BC_CHECK(gpu_unmap213(g, kPages * page) == 0);
                ipc->TestCompactGpuMaps();
                uint64_t model[kPages]{};
                bool mapped[kPages]{};
                uint32_t rng = 0x67183u + seed * 0x9e3779b9u;
                auto next = [&](unsigned n) {
                    rng = rng * 1664525u + 1013904223u;
                    return (rng >> 8) % n;
                };
                for (unsigned op = 0; op < 384; ++op) {
                    const unsigned action = next(6), first = next(kPages - 16), len = 1 + next(16);
                    const unsigned offset = next(kPages - len);
                    const uint64_t addr = g + first * page;
                    if (action <= 2) {
                        const unsigned source = next(2);
                        BC_CHECK(gpu_map211(addr, len * page, ids[source], offset * page) == 0);
                        for (unsigned j = 0; j < len; ++j) {
                            model[first + j] = cpu[source] + (offset + j) * page;
                            mapped[first + j] = true;
                        }
                    } else if (action == 3) {
                        BC_CHECK(gpu_unmap213(addr, len * page) == 0);
                        for (unsigned j = first; j < first + len; ++j) {
                            model[j] = 0;
                            mapped[j] = false;
                        }
                    } else if (action == 4) {
                        uint32_t h = 0;
                        BC_CHECK(gpu_reg101(addr, len * page, &h) == 0);
                        for (unsigned j = first; j < first + len; ++j)
                            if (!mapped[j]) model[j] = g + j * page;
                    } else {
                        const uint64_t lo = cpu[next(2)] + offset * page;
                        ipc->OnCpuMemoryUnmap(lo, len * page);
                        for (unsigned j = 0; j < kPages; ++j) {
                            if (model[j] >= lo && model[j] < lo + len * page) {
                                model[j] = 0;
                                mapped[j] = false;
                            }
                        }
                    }
                    for (unsigned pass = 0; pass <= static_cast<unsigned>(op % 11 == 0); ++pass) {
                        if (pass) ipc->TestCompactGpuMaps();
                        for (unsigned j = 0; j < kPages; ++j) {
                            const unsigned i = (op + pass) % 2 ? kPages - 1 - j : j;
                            const uint64_t va = g + i * page;
                            uint64_t span = 0;
                            BC_CHECK(ipc->TestTranslateGpuVa(va) == model[i]);
                            BC_CHECK(ipc->TestTranslateGpuVaSpanIpc(va, &span) == model[i]);
                            BC_CHECK(ipc->TestTranslateGpuVa(va + page - 1) == (model[i] ? model[i] + page - 1 : 0));
                            ++observations;
                            if (!model[i]) {
                                BC_CHECK(span == 0);
                                continue;
                            }
                            unsigned run = 1;
                            while (i + run < kPages && model[i + run] == model[i] + run * page) ++run;
                            BC_CHECK(span >= page && span <= run * page);
                        }
                    }
                }
            }
        }
        BC_CHECK(observations == 3861504u);

        // hid JCMS 3110..3114: invalid tmem handle rejected cleanly; 3111..3114 succeed.
        {
            uint32_t hid_h = 0u;
            open_svc(sm_h, "hid", false, &rc, &hid_h);
            BC_CHECK(rc == 0ull && hid_h != 0u);
            const uint32_t jcms_args[4] = {0u, 0u, 0x4000u, 0u};
            BuildCmifReq(tls, 3110u, jcms_args, 4u);
            ipc->SendSyncRequest(hid_h, tls_va);
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
            BC_CHECK(rc == 0xE401ull);
            for (uint32_t jcmd : {3111u, 3112u, 3113u, 3114u}) {
                BuildCmifReq(tls, jcmd, jcms_args, 2u);
                ipc->SendSyncRequest(hid_h, tls_va);
                read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
                BC_CHECK(rc == 0ull);
            }
        }
    }

    // 5c. audout:u 6-channel (5.1) vs stereo pacing:
    //     OpenAudioOut(48000, 0xcafe0006) must honor channel_count=6 (ignoring upper 16-bit padding),
    //     compute frames_total = data_sz / 12 (12288 B = 1024 frames = 21.33 ms, NOT 3072 frames = 64 ms),
    //     and release after 4x256 PumpAudOut grains while rejecting invalid channel counts.
    {
        uint32_t audout_u = 0u;
        open_svc(sm_h, "audout:u", false, &rc, &audout_u);
        BC_CHECK(rc == 0ull && audout_u != 0u);

        // Invalid channel count (4) must return ResultInvalidChannelCount.
        {
            const uint32_t args[4] = {48000u, 4u, 0u, 0u};
            BuildCmifReq(tls, 1u, args, 4u);
            ipc->SendSyncRequest(audout_u, tls_va);
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
            BC_CHECK(rc != 0ull);
        }

        auto run_audout_pacing_case = [&](uint32_t req_ch_word, uint32_t expect_ch,
                                          uint32_t expect_grains) -> int {
            const uint64_t name_out_va = 0x181000ull;
            const uint64_t desc_va = 0x182000ull;
            const uint64_t samples_va = 0x184000ull;
            const uint64_t rel_out_va = 0x183000ull;
            const uint64_t data_sz = 12288ull;
            std::memset(fastmem.data() + samples_va, 0x11, data_sz);
            // OpenAudioOut(cmd=1): in_params={48000, req_ch_word}, B recv buf for DeviceOut name.
            std::memset(tls, 0, 0x100);
            tls[0] = 4u | (1u << 24); // num_b = 1
            tls[1] = 16u;             // raw_words = 16 (pad + SFCI + cmd + args)
            tls[2] = 0x100u;
            tls[3] = static_cast<uint32_t>(name_out_va);
            tls[4] = static_cast<uint32_t>(((name_out_va >> 32) & 0xFu) << 28);
            const uint32_t raw_off = 8u; // 16-byte aligned (32 bytes)
            tls[raw_off + 0] = 0x49434653u; // SFCI
            tls[raw_off + 2] = 1u;          // OpenAudioOut
            tls[raw_off + 4] = 48000u;
            tls[raw_off + 5] = req_ch_word;
            ipc->SendSyncRequest(audout_u, tls_va);
            uint32_t aud_s = 0u;
            uint32_t cfg[4]{};
            read_cmif_resp(tls, false, &rc, &aud_s, nullptr, nullptr, nullptr, cfg, 4u);
            BC_CHECK(rc == 0ull && aud_s != 0u);
            BC_CHECK(cfg[0] == 48000u && cfg[1] == expect_ch && cfg[2] == 2u && cfg[3] == 1u);
            BC_CHECK(ipc->TestAudOutChannels() == expect_ch);

            // Start(cmd=1)
            BuildCmifReq(tls, 1u, nullptr, 0u);
            ipc->SendSyncRequest(aud_s, tls_va);
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
            BC_CHECK(rc == 0ull);

            // AppendAudioOutBufferAuto(cmd=7) with 12288-byte buffer.
            uint64_t buf_desc[5] = {0ull, samples_va, data_sz, data_sz, 0ull};
            std::memcpy(fastmem.data() + desc_va, buf_desc, sizeof(buf_desc));
            std::memset(tls, 0, 0x100);
            tls[0] = 4u | (1u << 20); // num_a = 1
            tls[1] = 16u;
            tls[2] = 0x28u;
            tls[3] = static_cast<uint32_t>(desc_va);
            tls[4] = static_cast<uint32_t>(((desc_va >> 32) & 0xFu) << 28);
            tls[raw_off + 0] = 0x49434653u;
            tls[raw_off + 2] = 7u;
            tls[raw_off + 4] = 0x11223344u;
            tls[raw_off + 5] = 0x00000001u;
            ipc->SendSyncRequest(aud_s, tls_va);
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
            BC_CHECK(rc == 0ull);

            auto poll_released = [&](uint32_t* out_cnt, uint64_t* out_ptr) {
                std::memset(fastmem.data() + rel_out_va, 0, 64u);
                std::memset(tls, 0, 0x100);
                tls[0] = 4u | (1u << 24); // num_b = 1
                tls[1] = 16u;
                tls[2] = 64u;
                tls[3] = static_cast<uint32_t>(rel_out_va);
                tls[4] = static_cast<uint32_t>(((rel_out_va >> 32) & 0xFu) << 28);
                tls[raw_off + 0] = 0x49434653u;
                tls[raw_off + 2] = 8u; // GetReleasedAudioOutBuffersAuto
                ipc->SendSyncRequest(aud_s, tls_va);
                uint32_t cnt = 0xFFFFFFFFu;
                read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, &cnt, 1u);
                *out_cnt = cnt;
                std::memcpy(out_ptr, fastmem.data() + rel_out_va, 8u);
            };

            // Pump expect_grains - 1 grains: buffer must NOT be released yet.
            for (uint32_t g = 0u; g + 1u < expect_grains; ++g) ipc->TestPumpAudOut(256u);
            uint32_t rel_cnt = 99u;
            uint64_t rel_ptr = 0ull;
            poll_released(&rel_cnt, &rel_ptr);
            BC_CHECK(rc == 0ull && rel_cnt == 0u);

            // Final 256-frame grain must release the buffer cleanly.
            ipc->TestPumpAudOut(256u);
            poll_released(&rel_cnt, &rel_ptr);
            BC_CHECK(rc == 0ull && rel_cnt == 1u && rel_ptr == 0x0000000111223344ull);

            // GetAudioOutPlayedSampleCount(cmd=10) must equal expect_grains * 256.
            BuildCmifReq(tls, 10u, nullptr, 0u);
            ipc->SendSyncRequest(aud_s, tls_va);
            uint32_t played_w[2]{};
            read_cmif_resp(tls, false, &rc, nullptr, nullptr, nullptr, nullptr, played_w, 2u);
            const uint64_t played = static_cast<uint64_t>(played_w[0]) | (static_cast<uint64_t>(played_w[1]) << 32);
            BC_CHECK(rc == 0ull && played == static_cast<uint64_t>(expect_grains) * 256ull);
            return 0;
        };

        // 6-channel (with upper 16-bit stack padding 0xcafe): 12288 / 12 = 1024 frames = 4x256 grains.
        BC_CHECK(run_audout_pacing_case(0xcafe0006u, 6u, 4u) == 0);
        // 2-channel stereo: 12288 / 4 = 3072 frames = 12x256 grains.
        BC_CHECK(run_audout_pacing_case(0x00000002u, 2u, 12u) == 0);
    }

    // 6. MiiEdit (0x0F): PushInData (32B CommonArguments + 0x100B input) + PopOutData (24B result=1 Cancel).
    {
        BuildDomainReq(tls, am_proxy, 11u, nullptr, 0u); // GetLibraryAppletCreator
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t creator = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &creator, nullptr, 0u);
        BC_CHECK(rc == 0ull && creator != 0u);

        const uint32_t create_args[2] = {0x12u, 0u}; // AppletId::MiiEdit, mode=AllForeground
        BuildDomainReq(tls, creator, 0u, create_args, 2u);
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t mii_acc = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &mii_acc, nullptr, 0u);
        BC_CHECK(rc == 0ull && mii_acc != 0u);

        BuildDomainReq(tls, mii_acc, 10u, nullptr, 0u); // Start
        ipc->SendSyncRequest(am_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
        BC_CHECK(rc == 0ull);

        BuildDomainReq(tls, mii_acc, 101u, nullptr, 0u); // PopOutData -> IStorage
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t out_st = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &out_st, nullptr, 0u);
        BC_CHECK(rc == 0ull && out_st != 0u);

        BuildDomainReq(tls, out_st, 0u, nullptr, 0u); // Open -> IStorageAccessor
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t st_acc = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &st_acc, nullptr, 0u);
        BC_CHECK(rc == 0ull && st_acc != 0u);

        const uint64_t mii_out_va = 0x230000ull;
        std::memset(fastmem.data() + mii_out_va, 0xFF, 32);
        const uint32_t read_off[2] = {0u, 0u};
        BuildDomainReq(tls, st_acc, 11u, read_off, 2u, 0u, 0ull, 0ull, mii_out_va, 24u); // Read
        ipc->SendSyncRequest(am_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
        BC_CHECK(rc == 0ull && ReadU32(fastmem.data() + mii_out_va) == 1u);

        // 7. AppletId::Nx2Web (0x32): PopOutData must return a full 0x1010B WebCommonReturnValue (not 16B).
        const uint32_t web_args[2] = {0x32u, 0u};
        BuildDomainReq(tls, creator, 0u, web_args, 2u);
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t web_acc = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &web_acc, nullptr, 0u);
        BC_CHECK(rc == 0ull && web_acc != 0u);

        BuildDomainReq(tls, web_acc, 10u, nullptr, 0u); // Start
        ipc->SendSyncRequest(am_h, tls_va);
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
        BC_CHECK(rc == 0ull);

        BuildDomainReq(tls, web_acc, 101u, nullptr, 0u); // PopOutData -> IStorage
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t web_st = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &web_st, nullptr, 0u);
        BC_CHECK(rc == 0ull && web_st != 0u);

        BuildDomainReq(tls, web_st, 0u, nullptr, 0u); // Open -> IStorageAccessor
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t web_st_acc = 0u;
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, &web_st_acc, nullptr, 0u);
        BC_CHECK(rc == 0ull && web_st_acc != 0u);

        BuildDomainReq(tls, web_st_acc, 0u, nullptr, 0u); // GetSize
        ipc->SendSyncRequest(am_h, tls_va);
        uint32_t sz_words[2]{};
        read_cmif_resp(tls, true, &rc, nullptr, nullptr, nullptr, nullptr, sz_words, 2u);
        const uint64_t web_sz = static_cast<uint64_t>(sz_words[0]) | (static_cast<uint64_t>(sz_words[1]) << 32);
        BC_CHECK(rc == 0ull && web_sz == 0x1010ull);
    }

    ipc->Shutdown();
    std::puts("PASS: Batch C NVDRV, sm/bsd/acc Switch 2, MiiEdit, and nx2:gsv/vdec IPC specs");
    return 0;
#undef BC_CHECK
}
