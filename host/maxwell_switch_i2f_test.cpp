// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Regression test for two Maxwell SM53 lowerings, built from small synthetic programs:
// - BRX through a c[1] jump table. The arm set is the table's targets (or, without the
//   table, the separators that can still belong to the switch), and arms that leave through
//   plain forward branches merge at that branch target even inside an open SSY scope.
// - I2F with a double-precision destination from 32-bit and 64-bit integers.

#include "shader/native/maxwell.h"

#include <spirv-tools/libspirv.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using mariachii::shader::CompileInput;
using mariachii::shader::ProgramIsa;
using mariachii::shader::ProgramStage;
using mariachii::shader::ProgramView;
using mariachii::shader::ShaderEnvContext;
using mariachii::shader::native::CompileMaxwellCompute;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (!(cond)) {                                    \
            ++g_failures;                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);            \
            std::fprintf(stderr, "\n");                   \
        }                                                 \
    } while (0)

// Instruction words. Branch displacements are relative to the following instruction.
constexpr uint64_t kSched = 0ull;
constexpr uint64_t kAlways = (7ull << 16) | 15ull;
constexpr uint64_t Rel24(int32_t from, int32_t to) {
    return (uint64_t(uint32_t(to - (from + 8))) & 0xFFFFFFull) << 20;
}
constexpr uint64_t LdcPointer(unsigned d) { return (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | d; }
constexpr uint64_t Ldg32(unsigned d, unsigned a, unsigned disp = 0) {
    return 0xEED4200000070000ull | (uint64_t(disp) << 20) | (uint64_t(a) << 8) | d;
}
constexpr uint64_t Stg32(unsigned a, unsigned disp, unsigned src) {
    return 0xEEDC200000070000ull | (uint64_t(disp) << 20) | (uint64_t(a) << 8) | src;
}
constexpr uint64_t MovImm(unsigned d, unsigned imm) { return (0x3898ull << 48) | (uint64_t(imm) << 20) | (7ull << 16) | d; }
constexpr uint64_t MovReg(unsigned d, unsigned src) { return 0x5C98078000070000ull | (uint64_t(src) << 20) | d; }
constexpr uint64_t AndImm(unsigned d, unsigned a, unsigned imm) {
    return 0x0400000000070000ull | (uint64_t(imm) << 20) | (uint64_t(a) << 8) | d;
}
constexpr uint64_t AddImm(unsigned d, unsigned a, uint32_t imm) {
    return 0x1C00000000070000ull | (uint64_t(imm) << 20) | (uint64_t(a) << 8) | d;
}
constexpr uint64_t SetP0NotEqualImm(unsigned a, unsigned imm) {
    return 0x366B038000070007ull | (uint64_t(imm) << 20) | (uint64_t(a) << 8);
}
constexpr uint64_t ClampMaxImm(unsigned d, unsigned a, unsigned imm) {
    return 0x3820038000070000ull | (uint64_t(imm) << 20) | (uint64_t(a) << 8) | d;
}
constexpr uint64_t ShlImm(unsigned d, unsigned a, unsigned imm) {
    return 0x3848000000070000ull | (uint64_t(imm) << 20) | (uint64_t(a) << 8) | d;
}
constexpr uint64_t LdcTable(unsigned d, unsigned a) { return 0xEF94001000070000ull | (uint64_t(a) << 8) | d; }
constexpr uint64_t Brx(unsigned a, int32_t from) { return (0xE250ull << 48) | Rel24(from, 0) | (uint64_t(a) << 8) | kAlways; }
constexpr uint64_t Bra(int32_t from, int32_t to) { return (0xE240ull << 48) | Rel24(from, to) | kAlways; }
constexpr uint64_t BraNotP0(int32_t from, int32_t to) { return (0xE240ull << 48) | Rel24(from, to) | (8ull << 16) | 15ull; }
constexpr uint64_t Pbk(int32_t from, int32_t to) { return (0xE2A0ull << 48) | Rel24(from, to) | kAlways; }
constexpr uint64_t Ssy(int32_t from, int32_t to) { return (0xE290ull << 48) | Rel24(from, to); }
constexpr uint64_t kBrk = (0xE340ull << 48) | kAlways;
constexpr uint64_t kSync = (0xF0F8ull << 48) | kAlways;
constexpr uint64_t kExit = (0xE300ull << 48) | kAlways;
// I2F Rd(:Rd+1) <- Rs(:Rs+1). format = float format [1:0], integer format [3:2], signed [5].
constexpr uint64_t I2f(unsigned d, unsigned src, unsigned format, unsigned round = 0) {
    return 0x5CB8000000070000ull | (uint64_t(round) << 39) | (uint64_t(src) << 20) | (uint64_t(format) << 8) | d;
}
constexpr unsigned kF64FromU64 = 0x0F, kF64FromS64 = 0x2F, kF64FromS32 = 0x2B;
// F2F.F32.F64 Rd <- Rs:Rs+1.
constexpr uint64_t NarrowDouble(unsigned d, unsigned src) { return 0x5CA8000000070E00ull | (uint64_t(src) << 20) | d; }

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    std::string err;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
        if (!err.empty()) err += '\n';
        err += msg ? msg : "";
    });
    const bool ok = tools.Validate(words);
    if (err_out) *err_out = err;
    return ok;
}

struct Scan {
    unsigned switches = 0;
    unsigned switch_targets = 0; // literal/label pairs of the last OpSwitch
    unsigned to_double_unsigned = 0;
    unsigned to_double_signed = 0;
    unsigned float_converts = 0;
};

Scan ScanSpirv(const std::vector<uint32_t>& words) {
    Scan out{};
    uint32_t f64 = 0;
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16, op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) break;
        const uint32_t* w = &words[i];
        if (op == 22u && wc == 3 && w[2] == 64u) f64 = w[1];      // OpTypeFloat 64
        else if (op == 251u && wc >= 3) {                          // OpSwitch
            ++out.switches;
            out.switch_targets = (wc - 3u) / 2u;
        } else if (op == 112u && wc == 4 && w[1] == f64) ++out.to_double_unsigned; // OpConvertUToF
        else if (op == 111u && wc == 4 && w[1] == f64) ++out.to_double_signed;     // OpConvertSToF
        else if (op == 115u) ++out.float_converts;                                 // OpFConvert
        i += wc;
    }
    return out;
}

struct Result {
    bool ok = false;
    std::string error;
    Scan scan{};
};

Result Compile(const char* name, const std::vector<uint64_t>& program, const std::vector<uint32_t>* table) {
    std::vector<uint8_t> bytes(program.size() * 8u);
    std::memcpy(bytes.data(), program.data(), bytes.size());
    ShaderEnvContext env{};
    env.is_maxwell_sass = true;
    env.workgroup_size[0] = 64u;
    if (table != nullptr) {
        env.cbuf_ptrs[0][1] = reinterpret_cast<const uint8_t*>(table->data());
        env.cbuf_sizes[0][1] = static_cast<uint32_t>(table->size() * 4u);
    }
    CompileInput in{};
    in.program = ProgramView{bytes.data(), bytes.size(), 0x100000ull, ProgramIsa::Maxwell, ProgramStage::Compute};
    in.env = &env;
    const auto out = CompileMaxwellCompute(in);
    Result res{};
    res.ok = out.ok && !out.spirv.empty();
    res.error = out.error;
    if (res.ok) {
        std::string err;
        if (!ValidateSpirv(out.spirv, &err)) {
            res.ok = false;
            res.error = "invalid SPIR-V: " + err;
        }
        res.scan = ScanSpirv(out.spirv);
    }
    std::printf("maxwell_switch_i2f_test: %-44s %s%s%s\n", name, res.ok ? "ok" : "rejected",
                res.error.empty() ? "" : ": ", res.error.c_str());
    return res;
}

// A two-entry switch whose arms leave through BRK sits in a block that a conditional branch
// skips. The block overwrites the pointer in R0 before the switch; the join after the block
// reads through R0 and is reachable only by the skipping branch, where R0 is still the
// constant-buffer pointer. Treating the join as a third arm would read through the overwritten
// register.
void TestJoinAfterSwitchIsNotAnArm() {
    const std::vector<uint64_t> program = {
        kSched,                    // 0x00
        LdcPointer(0),             // 0x08 R0:R1 = c[0][0]
        LdcPointer(6),             // 0x10 R6:R7 = c[0][0]
        Ldg32(2, 0),               // 0x18 R2 = [R0]
        kSched,                    // 0x20
        SetP0NotEqualImm(2, 1),    // 0x28
        Pbk(0x30, 0xB8),           // 0x30
        BraNotP0(0x38, 0xA8),      // 0x38 skip the block
        kSched,                    // 0x40
        MovImm(0, 0),              // 0x48 R0 is no longer the pointer
        ClampMaxImm(3, 2, 1),      // 0x50 two table entries
        ShlImm(3, 3, 2),           // 0x58
        kSched,                    // 0x60
        LdcTable(3, 3),            // 0x68 R3 = c[1][R3]
        Brx(3, 0x70),              // 0x70
        MovImm(4, 1),              // 0x78 arm 0
        kSched,                    // 0x80
        kBrk,                      // 0x88
        MovImm(4, 2),              // 0x90 arm 1
        kBrk,                      // 0x98
        kSched,                    // 0xA0
        Ldg32(4, 0),               // 0xA8 join of the skipping branch
        kBrk,                      // 0xB0
        Stg32(6, 4, 4),            // 0xB8 [R6 + 4] = R4
        kSched,                    // 0xC0
        kExit,                     // 0xC8
    };
    const std::vector<uint32_t> table = {0x78u, 0x90u};
    for (const bool with_table : {true, false}) {
        const auto res = Compile(with_table ? "BRK arms in a skipped block (jump table)" : "BRK arms in a skipped block (no table)",
                                 program, with_table ? &table : nullptr);
        CHECK(res.ok, "switch followed by a join must compile: %s", res.error.c_str());
        CHECK(res.scan.switches == 1u, "expected one OpSwitch, got %u", res.scan.switches);
        CHECK(res.scan.switch_targets == 3u, "expected two arms and the merge, got %u targets", res.scan.switch_targets);
    }
}

// A switch without an index clamp or a jump table: every BRK inside the PBK scope separates an
// arm and the last arm falls through to the scope's target.
void TestScannedArmsInsideBreakScope() {
    const std::vector<uint64_t> program = {
        kSched,             // 0x00
        LdcPointer(0),      // 0x08 R0:R1 = c[0][0]
        Ldg32(2, 0),        // 0x10 R2 = [R0]
        Pbk(0x18, 0x68),    // 0x18
        kSched,             // 0x20
        Brx(2, 0x28),       // 0x28
        MovImm(4, 1),       // 0x30 arm 0
        kBrk,               // 0x38
        kSched,             // 0x40
        MovImm(4, 2),       // 0x48 arm 1
        kBrk,               // 0x50
        MovImm(4, 3),       // 0x58 arm 2 falls through
        kSched,             // 0x60
        Stg32(0, 4, 4),     // 0x68 [R0 + 4] = R4
        kExit,              // 0x70
    };
    const auto res = Compile("BRK arms found by scanning", program, nullptr);
    CHECK(res.ok, "scanned switch must compile: %s", res.error.c_str());
    CHECK(res.scan.switches == 1u, "expected one OpSwitch, got %u", res.scan.switches);
    CHECK(res.scan.switch_targets == 4u, "expected three arms and the merge, got %u targets", res.scan.switch_targets);
}

// A four-entry switch whose arms leave through plain forward branches to a common target,
// inside an SSY scope whose own target lies beyond the block that holds the switch. The merge is
// the branch target, not the scope's.
void TestArmsMergingInsideOpenScope() {
    const std::vector<uint64_t> program = {
        kSched,                    // 0x00
        LdcPointer(0),             // 0x08 R0:R1 = c[0][0]
        Ldg32(2, 0),               // 0x10 R2 = [R0]
        SetP0NotEqualImm(2, 1),    // 0x18
        kSched,                    // 0x20
        Ssy(0x28, 0xD8),           // 0x28
        MovImm(4, 0),              // 0x30
        BraNotP0(0x38, 0xD0),      // 0x38 skip the block
        kSched,                    // 0x40
        AndImm(3, 2, 3),           // 0x48
        ClampMaxImm(3, 3, 3),      // 0x50 four table entries
        ShlImm(3, 3, 2),           // 0x58
        kSched,                    // 0x60
        LdcTable(3, 3),            // 0x68 R3 = c[1][R3]
        Brx(3, 0x70),              // 0x70
        MovImm(4, 1),              // 0x78 arm 0
        kSched,                    // 0x80
        Bra(0x88, 0xC8),           // 0x88
        MovImm(4, 2),              // 0x90 arm 1
        Bra(0x98, 0xC8),           // 0x98
        kSched,                    // 0xA0
        MovImm(4, 3),              // 0xA8 arm 2
        Bra(0xB0, 0xC8),           // 0xB0
        MovImm(4, 4),              // 0xB8 arm 3 falls through
        kSched,                    // 0xC0
        MovReg(5, 4),              // 0xC8 merge of the arms
        kSync,                     // 0xD0 join of the skipping branch
        Stg32(0, 4, 4),            // 0xD8 [R0 + 4] = R4
        kSched,                    // 0xE0
        kExit,                     // 0xE8
    };
    const std::vector<uint32_t> table = {0x78u, 0x90u, 0xA8u, 0xB8u};
    for (const bool with_table : {true, false}) {
        const auto res = Compile(with_table ? "branch-merged arms in an SSY scope (jump table)" : "branch-merged arms in an SSY scope (no table)",
                                 program, with_table ? &table : nullptr);
        CHECK(res.ok, "switch merging inside an open scope must compile: %s", res.error.c_str());
        CHECK(res.scan.switches == 1u, "expected one OpSwitch, got %u", res.scan.switches);
        CHECK(res.scan.switch_targets == 5u, "expected four arms and the merge, got %u targets", res.scan.switch_targets);
    }
}

// The same four-entry switch in the body of a loop that an SSY scope encloses: the scope's
// target lies beyond the loop, so only the branch target can be the merge.
void TestArmsMergingInsideLoop() {
    const std::vector<uint64_t> program = {
        kSched,                    // 0x00
        LdcPointer(0),             // 0x08 R0:R1 = c[0][0]
        Ldg32(2, 0),               // 0x10 R2 = [R0]
        Ssy(0x18, 0xD0),           // 0x18
        kSched,                    // 0x20
        AndImm(3, 2, 3),           // 0x28 loop head
        ClampMaxImm(3, 3, 3),      // 0x30 four table entries
        ShlImm(3, 3, 2),           // 0x38
        kSched,                    // 0x40
        LdcTable(3, 3),            // 0x48 R3 = c[1][R3]
        Brx(3, 0x50),              // 0x50
        MovImm(4, 1),              // 0x58 arm 0
        kSched,                    // 0x60
        Bra(0x68, 0xA8),           // 0x68
        MovImm(4, 2),              // 0x70 arm 1
        Bra(0x78, 0xA8),           // 0x78
        kSched,                    // 0x80
        MovImm(4, 3),              // 0x88 arm 2
        Bra(0x90, 0xA8),           // 0x90
        MovImm(4, 4),              // 0x98 arm 3 falls through
        kSched,                    // 0xA0
        AddImm(2, 2, 0xFFFFFFFFu), // 0xA8 merge of the arms
        SetP0NotEqualImm(2, 1),    // 0xB0
        BraNotP0(0xB8, 0x28),      // 0xB8 loop latch
        kSched,                    // 0xC0
        kSync,                     // 0xC8
        Stg32(0, 4, 4),            // 0xD0 [R0 + 4] = R4
        kExit,                     // 0xD8
    };
    const std::vector<uint32_t> table = {0x58u, 0x70u, 0x88u, 0x98u};
    for (const bool with_table : {true, false}) {
        const auto res = Compile(with_table ? "branch-merged arms in a loop (jump table)" : "branch-merged arms in a loop (no table)",
                                 program, with_table ? &table : nullptr);
        CHECK(res.ok, "switch merging inside a loop must compile: %s", res.error.c_str());
        CHECK(res.scan.switches == 1u, "expected one OpSwitch, got %u", res.scan.switches);
        CHECK(res.scan.switch_targets == 5u, "expected four arms and the merge, got %u targets", res.scan.switch_targets);
    }
}

std::vector<uint64_t> ConvertProgram(uint64_t convert) {
    return {
        kSched,             // 0x00
        LdcPointer(0),      // 0x08 R0:R1 = c[0][0]
        Ldg32(2, 0),        // 0x10 R2 = [R0]
        Ldg32(3, 0, 4),     // 0x18 R3 = [R0 + 4]
        kSched,             // 0x20
        convert,            // 0x28 R4:R5 = double(R2[:R3])
        NarrowDouble(6, 4), // 0x30 R6 = float(R4:R5)
        Stg32(0, 8, 6),     // 0x38 [R0 + 8] = R6
        kSched,             // 0x40
        kExit,              // 0x48
    };
}

void TestIntegerToDouble() {
    {
        const auto res = Compile("I2F U64 -> F64", ConvertProgram(I2f(4, 2, kF64FromU64)), nullptr);
        CHECK(res.ok, "U64 -> F64 must compile: %s", res.error.c_str());
        CHECK(res.scan.to_double_unsigned == 1u && res.scan.to_double_signed == 0u,
              "U64 -> F64 must be one unsigned conversion to a 64-bit float (u=%u s=%u)",
              res.scan.to_double_unsigned, res.scan.to_double_signed);
    }
    {
        const auto res = Compile("I2F S64 -> F64", ConvertProgram(I2f(4, 2, kF64FromS64)), nullptr);
        CHECK(res.ok, "S64 -> F64 must compile: %s", res.error.c_str());
        CHECK(res.scan.to_double_signed == 1u && res.scan.to_double_unsigned == 0u,
              "S64 -> F64 must be one signed conversion to a 64-bit float (u=%u s=%u)",
              res.scan.to_double_unsigned, res.scan.to_double_signed);
    }
    {
        // Exact for every input, so the double must not pass through a 32-bit float: the only
        // float-to-float conversion left in the module is the program's own narrowing F2F.
        const auto res = Compile("I2F S32 -> F64", ConvertProgram(I2f(4, 2, kF64FromS32)), nullptr);
        CHECK(res.ok, "S32 -> F64 must compile: %s", res.error.c_str());
        CHECK(res.scan.to_double_signed == 1u, "S32 -> F64 must convert straight to a 64-bit float (s=%u)",
              res.scan.to_double_signed);
        CHECK(res.scan.float_converts == 1u, "S32 -> F64 must not widen from a 32-bit float (OpFConvert=%u)",
              res.scan.float_converts);
    }
    for (unsigned round = 1; round <= 3; ++round) {
        // The directed modes of the inexact 64-bit conversion are not lowered; they must be
        // refused by name rather than rounded to nearest.
        const auto res = Compile("I2F U64 -> F64, directed rounding", ConvertProgram(I2f(4, 2, kF64FromU64, round)), nullptr);
        CHECK(!res.ok && res.error.find("I2F F64 rounding") != std::string::npos,
              "directed U64 -> F64 (mode %u) must be rejected as unsupported, got: %s", round, res.error.c_str());
    }
}

} // namespace

int main() {
    TestScannedArmsInsideBreakScope();
    TestJoinAfterSwitchIsNotAnArm();
    TestArmsMergingInsideOpenScope();
    TestArmsMergingInsideLoop();
    TestIntegerToDouble();
    if (g_failures != 0) {
        std::fprintf(stderr, "maxwell_switch_i2f_test: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("maxwell_switch_i2f_test: PASS\n");
    return 0;
}
