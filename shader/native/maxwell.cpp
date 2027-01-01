// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "shader/native/maxwell_internal.h"

namespace mariachii::shader::native {
namespace maxwell_detail {
namespace {

struct Pattern53 {
    uint64_t mask;
    uint64_t value;
    Op53 op;
};

consteval Pattern53 Pat(Op53 op, const char* bits) {
    uint64_t mask = 0, value = 0, bit = 1ull << 63;
    for (size_t i = 0; bits[i] != '\0'; ++i) {
        if (bits[i] == '0') {
            mask |= bit;
            bit >>= 1;
        } else if (bits[i] == '1') {
            mask |= bit;
            value |= bit;
            bit >>= 1;
        } else if (bits[i] == '-') {
            bit >>= 1;
        }
    }
    return {mask, value, op};
}

constexpr Pattern53 kOpTable[] = {
    Pat(Op53::AL2P, "1110 1111 1010 0---"),
    Pat(Op53::ALD, "1110 1111 1101 1---"),
    Pat(Op53::AST, "1110 1111 1111 0---"),
    Pat(Op53::BAR, "1111 0000 1010 1---"),
    Pat(Op53::BFE_cbuf, "0100 1100 0000 0---"),
    Pat(Op53::BFE_reg, "0101 1100 0000 0---"),
    Pat(Op53::BFI_cr, "0100 1011 1111 0---"),
    Pat(Op53::BFI_rc, "0101 0011 1111 0---"),
    Pat(Op53::BFI_reg, "0101 1011 1111 0---"),
    Pat(Op53::CS2R, "0101 0000 1100 1---"),
    Pat(Op53::CSET, "0101 0000 1001 1---"),
    Pat(Op53::CSETP, "0101 0000 1010 0---"),
    Pat(Op53::DADD_cbuf, "0100 1100 0111 0---"),
    Pat(Op53::DADD_reg, "0101 1100 0111 0---"),
    Pat(Op53::DEPBAR, "1111 0000 1111 0---"),
    Pat(Op53::DMNMX_cbuf, "0100 1100 0101 0---"),
    Pat(Op53::DMNMX_reg, "0101 1100 0101 0---"),
    Pat(Op53::DMUL_cbuf, "0100 1100 1000 0---"),
    Pat(Op53::DMUL_reg, "0101 1100 1000 0---"),
    Pat(Op53::F2F_cbuf, "0100 1100 1010 1---"),
    Pat(Op53::F2F_reg, "0101 1100 1010 1---"),
    Pat(Op53::F2I_cbuf, "0100 1100 1011 0---"),
    Pat(Op53::F2I_reg, "0101 1100 1011 0---"),
    Pat(Op53::FADD_cbuf, "0100 1100 0101 1---"),
    Pat(Op53::FADD_reg, "0101 1100 0101 1---"),
    Pat(Op53::FLO_cbuf, "0100 1100 0011 0---"),
    Pat(Op53::FLO_reg, "0101 1100 0011 0---"),
    Pat(Op53::FMNMX_cbuf, "0100 1100 0110 0---"),
    Pat(Op53::FMNMX_reg, "0101 1100 0110 0---"),
    Pat(Op53::FMUL_cbuf, "0100 1100 0110 1---"),
    Pat(Op53::FMUL_reg, "0101 1100 0110 1---"),
    Pat(Op53::FSWZADD, "0101 0000 1111 1---"),
    Pat(Op53::HADD2_reg, "0101 1101 0001 0---"),
    Pat(Op53::HFMA2_reg, "0101 1101 0000 0---"),
    Pat(Op53::HMUL2_reg, "0101 1101 0000 1---"),
    Pat(Op53::HSET2_reg, "0101 1101 0001 1---"),
    Pat(Op53::HSETP2_reg, "0101 1101 0010 0---"),
    Pat(Op53::I2F_cbuf, "0100 1100 1011 1---"),
    Pat(Op53::I2F_reg, "0101 1100 1011 1---"),
    Pat(Op53::I2I_cbuf, "0100 1100 1110 0---"),
    Pat(Op53::I2I_reg, "0101 1100 1110 0---"),
    Pat(Op53::IADD_cbuf, "0100 1100 0001 0---"),
    Pat(Op53::IADD_reg, "0101 1100 0001 0---"),
    Pat(Op53::IMNMX_cbuf, "0100 1100 0010 0---"),
    Pat(Op53::IMNMX_reg, "0101 1100 0010 0---"),
    Pat(Op53::ISBERD, "1110 1111 1101 0---"),
    Pat(Op53::ISCADD_cbuf, "0100 1100 0001 1---"),
    Pat(Op53::ISCADD_reg, "0101 1100 0001 1---"),
    Pat(Op53::LDC, "1110 1111 1001 0---"),
    Pat(Op53::LDG, "1110 1110 1101 0---"),
    Pat(Op53::LDL, "1110 1111 0100 0---"),
    Pat(Op53::LDS, "1110 1111 0100 1---"),
    Pat(Op53::LEA_hi_reg, "0101 1011 1101 1---"),
    Pat(Op53::LEA_lo_reg, "0101 1011 1101 0---"),
    Pat(Op53::LOP3_reg, "0101 1011 1110 0---"),
    Pat(Op53::LOP_cbuf, "0100 1100 0100 0---"),
    Pat(Op53::LOP_reg, "0101 1100 0100 0---"),
    Pat(Op53::MEMBAR, "1110 1111 1001 1---"),
    Pat(Op53::MOV_cbuf, "0100 1100 1001 1---"),
    Pat(Op53::MOV_reg, "0101 1100 1001 1---"),
    Pat(Op53::MUFU, "0101 0000 1000 0---"),
    Pat(Op53::NOP, "0101 0000 1011 0---"),
    Pat(Op53::OUT_cbuf, "1110 1011 1110 0---"),
    Pat(Op53::OUT_reg, "1111 1011 1110 0---"),
    Pat(Op53::P2R_cbuf, "0100 1100 1110 1---"),
    Pat(Op53::P2R_imm, "0011 1000 1110 1---"),
    Pat(Op53::P2R_reg, "0101 1100 1110 1---"),
    Pat(Op53::PIXLD, "1110 1111 1110 1---"),
    Pat(Op53::POPC_cbuf, "0100 1100 0000 1---"),
    Pat(Op53::POPC_reg, "0101 1100 0000 1---"),
    Pat(Op53::PSET, "0101 0000 1000 1---"),
    Pat(Op53::PSETP, "0101 0000 1001 0---"),
    Pat(Op53::R2P_cbuf, "0100 1100 1111 0---"),
    Pat(Op53::R2P_reg, "0101 1100 1111 0---"),
    Pat(Op53::RED, "1110 1011 1111 1---"),
    Pat(Op53::RRO_cbuf, "0100 1100 1001 0---"),
    Pat(Op53::RRO_reg, "0101 1100 1001 0---"),
    Pat(Op53::S2R, "1111 0000 1100 1---"),
    Pat(Op53::SEL_cbuf, "0100 1100 1010 0---"),
    Pat(Op53::SEL_reg, "0101 1100 1010 0---"),
    Pat(Op53::SHFL, "1110 1111 0001 0---"),
    Pat(Op53::SHF_l_reg, "0101 1011 1111 1---"),
    Pat(Op53::SHF_r_reg, "0101 1100 1111 1---"),
    Pat(Op53::SHL_cbuf, "0100 1100 0100 1---"),
    Pat(Op53::SHL_reg, "0101 1100 0100 1---"),
    Pat(Op53::SHR_cbuf, "0100 1100 0010 1---"),
    Pat(Op53::SHR_reg, "0101 1100 0010 1---"),
    Pat(Op53::STG, "1110 1110 1101 1---"),
    Pat(Op53::STL, "1110 1111 0101 0---"),
    Pat(Op53::STS, "1110 1111 0101 1---"),
    Pat(Op53::SYNC, "1111 0000 1111 1---"),
    Pat(Op53::TMML, "1101 1111 0101 1---"),
    Pat(Op53::TMML_b, "1101 1111 0110 0---"),
    Pat(Op53::TXQ, "1101 1111 0100 1---"),
    Pat(Op53::TXQ_b, "1101 1111 0101 0---"),
    Pat(Op53::VOTE, "0101 0000 1101 1---"),
    Pat(Op53::VOTE_vtg, "0101 0000 1110 0---"),
    Pat(Op53::VSETP, "0101 0000 1111 0---"),
    Pat(Op53::ATOM_cas, "1110 1110 1111 ----"),
    Pat(Op53::BFE_imm, "0011 100- 0000 0---"),
    Pat(Op53::BFI_imm, "0011 011- 1111 0---"),
    Pat(Op53::BPT, "1110 0011 1010 ----"),
    Pat(Op53::BRA, "1110 0010 0100 ----"),
    Pat(Op53::BRK, "1110 0011 0100 ----"),
    Pat(Op53::BRX, "1110 0010 0101 ----"),
    Pat(Op53::CAL, "1110 0010 0110 ----"),
    Pat(Op53::CONT, "1110 0011 0101 ----"),
    Pat(Op53::DADD_imm, "0011 100- 0111 0---"),
    Pat(Op53::DFMA_cr, "0100 1011 0111 ----"),
    Pat(Op53::DFMA_rc, "0101 0011 0111 ----"),
    Pat(Op53::DFMA_reg, "0101 1011 0111 ----"),
    Pat(Op53::DMNMX_imm, "0011 100- 0101 0---"),
    Pat(Op53::DMUL_imm, "0011 100- 1000 0---"),
    Pat(Op53::DSETP_cbuf, "0100 1011 1000 ----"),
    Pat(Op53::DSETP_reg, "0101 1011 1000 ----"),
    Pat(Op53::EXIT, "1110 0011 0000 ----"),
    Pat(Op53::F2F_imm, "0011 100- 1010 1---"),
    Pat(Op53::F2I_imm, "0011 100- 1011 0---"),
    Pat(Op53::FADD_imm, "0011 100- 0101 1---"),
    Pat(Op53::FCMP_cr, "0100 1011 1010 ----"),
    Pat(Op53::FCMP_rc, "0101 0011 1010 ----"),
    Pat(Op53::FCMP_reg, "0101 1011 1010 ----"),
    Pat(Op53::FLO_imm, "0011 100- 0011 0---"),
    Pat(Op53::FMNMX_imm, "0011 100- 0110 0---"),
    Pat(Op53::FMUL_imm, "0011 100- 0110 1---"),
    Pat(Op53::FSETP_cbuf, "0100 1011 1011 ----"),
    Pat(Op53::FSETP_reg, "0101 1011 1011 ----"),
    Pat(Op53::I2F_imm, "0011 100- 1011 1---"),
    Pat(Op53::I2I_imm, "0011 100- 1110 0---"),
    Pat(Op53::IADD3_cbuf, "0100 1100 1100 ----"),
    Pat(Op53::IADD3_reg, "0101 1100 1100 ----"),
    Pat(Op53::IADD_imm, "0011 100- 0001 0---"),
    Pat(Op53::ICMP_cr, "0100 1011 0100 ----"),
    Pat(Op53::ICMP_rc, "0101 0011 0100 ----"),
    Pat(Op53::ICMP_reg, "0101 1011 0100 ----"),
    Pat(Op53::IMNMX_imm, "0011 100- 0010 0---"),
    Pat(Op53::ISCADD_imm, "0011 100- 0001 1---"),
    Pat(Op53::ISETP_cbuf, "0100 1011 0110 ----"),
    Pat(Op53::ISETP_reg, "0101 1011 0110 ----"),
    Pat(Op53::ISET_cbuf, "0100 1011 0101 ----"),
    Pat(Op53::ISET_reg, "0101 1011 0101 ----"),
    Pat(Op53::JCAL, "1110 0010 0010 ----"),
    Pat(Op53::JMP, "1110 0010 0001 ----"),
    Pat(Op53::JMX, "1110 0010 0000 ----"),
    Pat(Op53::KIL, "1110 0011 0011 ----"),
    Pat(Op53::LEA_lo_cbuf, "0100 1011 1101 ----"),
    Pat(Op53::LEA_lo_imm, "0011 011- 1101 0---"),
    Pat(Op53::LONGJMP, "1110 0011 0001 ----"),
    Pat(Op53::LOP_imm, "0011 100- 0100 0---"),
    Pat(Op53::MOV32I, "0000 0001 0000 ----"),
    Pat(Op53::MOV_imm, "0011 100- 1001 1---"),
    Pat(Op53::OUT_imm, "1111 011- 1110 0---"),
    Pat(Op53::PBK, "1110 0010 1010 ----"),
    Pat(Op53::PCNT, "1110 0010 1011 ----"),
    Pat(Op53::PEXIT, "1110 0010 0011 ----"),
    Pat(Op53::PLONGJMP, "1110 0010 1000 ----"),
    Pat(Op53::POPC_imm, "0011 100- 0000 1---"),
    Pat(Op53::PRET, "1110 0010 0111 ----"),
    Pat(Op53::PRMT_cr, "0100 1011 1100 ----"),
    Pat(Op53::PRMT_rc, "0101 0011 1100 ----"),
    Pat(Op53::PRMT_reg, "0101 1011 1100 ----"),
    Pat(Op53::R2P_imm, "0011 100- 1111 0---"),
    Pat(Op53::RAM, "1110 0011 1000 ----"),
    Pat(Op53::RET, "1110 0011 0010 ----"),
    Pat(Op53::RRO_imm, "0011 100- 1001 0---"),
    Pat(Op53::SAM, "1110 0011 0111 ----"),
    Pat(Op53::SEL_imm, "0011 100- 1010 0---"),
    Pat(Op53::SHF_l_imm, "0011 011- 1111 1---"),
    Pat(Op53::SHF_r_imm, "0011 100- 1111 1---"),
    Pat(Op53::SHL_imm, "0011 100- 0100 1---"),
    Pat(Op53::SHR_imm, "0011 100- 0010 1---"),
    Pat(Op53::SSY, "1110 0010 1001 ----"),
    Pat(Op53::DFMA_imm, "0011 011- 0111 ----"),
    Pat(Op53::DSETP_imm, "0011 011- 1000 ----"),
    Pat(Op53::FCMP_imm, "0011 011- 1010 ----"),
    Pat(Op53::FSETP_imm, "0011 011- 1011 ----"),
    Pat(Op53::IADD3_imm, "0011 100- 1100 ----"),
    Pat(Op53::ICMP_imm, "0011 011- 0100 ----"),
    Pat(Op53::ISETP_imm, "0011 011- 0110 ----"),
    Pat(Op53::ISET_imm, "0011 011- 0101 ----"),
    Pat(Op53::PRMT_imm, "0011 011- 1100 ----"),
    Pat(Op53::SULD, "1110 1011 000- ----"),
    Pat(Op53::SURED, "1110 1011 010- ----"),
    Pat(Op53::SUST, "1110 1011 001- ----"),
    Pat(Op53::TEX_b, "1101 1110 10-- ----"),
    Pat(Op53::TLD4_b, "1101 1110 11-- ----"),
    Pat(Op53::TXD, "1101 1110 00-- ----"),
    Pat(Op53::TXD_b, "1101 1110 01-- ----"),
    Pat(Op53::XMAD_reg, "0101 1011 00-- ----"),
    Pat(Op53::DSET_cbuf, "0100 1001 0--- ----"),
    Pat(Op53::DSET_reg, "0101 1001 0--- ----"),
    Pat(Op53::FFMA_cr, "0100 1001 1--- ----"),
    Pat(Op53::FFMA_rc, "0101 0001 1--- ----"),
    Pat(Op53::FFMA_reg, "0101 1001 1--- ----"),
    Pat(Op53::SUATOM, "1110 1010 0--- ----"),
    Pat(Op53::XMAD_imm, "0011 011- 00-- ----"),
    Pat(Op53::XMAD_rc, "0101 0001 0--- ----"),
    Pat(Op53::ATOM, "1110 1101 ---- ----"),
    Pat(Op53::ATOMS, "1110 1100 ---- ----"),
    Pat(Op53::ATOMS_cas, "1110 1110 ---- ----"),
    Pat(Op53::DSET_imm, "0011 001- 0--- ----"),
    Pat(Op53::FFMA_imm, "0011 001- 1--- ----"),
    Pat(Op53::FMUL32I, "0001 1110 ---- ----"),
    Pat(Op53::FSET_cbuf, "0100 1000 ---- ----"),
    Pat(Op53::FSET_reg, "0101 1000 ---- ----"),
    Pat(Op53::HADD2_cbuf, "0111 101- 1--- ----"),
    Pat(Op53::HADD2_imm, "0111 101- 0--- ----"),
    Pat(Op53::HMUL2_cbuf, "0111 100- 1--- ----"),
    Pat(Op53::HMUL2_imm, "0111 100- 0--- ----"),
    Pat(Op53::HSET2_cbuf, "0111 110- 1--- ----"),
    Pat(Op53::HSET2_imm, "0111 110- 0--- ----"),
    Pat(Op53::HSETP2_cbuf, "0111 111- 1--- ----"),
    Pat(Op53::HSETP2_imm, "0111 111- 0--- ----"),
    Pat(Op53::IADD32I, "0001 110- ---- ----"),
    Pat(Op53::LOP3_cbuf, "0000 001- ---- ----"),
    Pat(Op53::XMAD_cr, "0100 111- ---- ----"),
    Pat(Op53::FADD32I, "0000 10-- ---- ----"),
    Pat(Op53::FFMA32I, "0000 11-- ---- ----"),
    Pat(Op53::FSET_imm, "0011 000- ---- ----"),
    Pat(Op53::HADD2_32I, "0010 110- ---- ----"),
    Pat(Op53::HFMA2_32I, "0010 100- ---- ----"),
    Pat(Op53::HMUL2_32I, "0010 101- ---- ----"),
    Pat(Op53::IPA, "1110 0000 ---- ----"),
    Pat(Op53::HFMA2_cr, "0111 0--- 1--- ----"),
    Pat(Op53::HFMA2_imm, "0111 0--- 0--- ----"),
    Pat(Op53::HFMA2_rc, "0110 0--- 1--- ----"),
    Pat(Op53::ISCADD32I, "0001 01-- ---- ----"),
    Pat(Op53::LEA_hi_cbuf, "0001 10-- ---- ----"),
    Pat(Op53::LOP32I, "0000 01-- ---- ----"),
    Pat(Op53::LOP3_imm, "0011 11-- ---- ----"),
    Pat(Op53::TEXS, "1101 -00- ---- ----"),
    Pat(Op53::TLD4, "1100 10-- ---- ----"),
    Pat(Op53::TLDS, "1101 -01- ---- ----"),
    Pat(Op53::TEX, "1100 0--- ---- ----"),
    Pat(Op53::TLD, "1101 1100 ---- ----"),
    Pat(Op53::TLD_b, "1101 1101 ---- ----"),
    Pat(Op53::TLD4S, "1101 1111 -0-- ----"),
    Pat(Op53::VMAD, "0101 1111 ---- ----"),
    Pat(Op53::VMNMX, "0011 101- ---- ----"),
};

Op53 Decode53(uint64_t raw) {
    for (const auto& p : kOpTable) {
        if ((raw & p.mask) == p.value) return p.op;
    }
    return Op53::Invalid;
}

constexpr uint32_t AlignPc53(uint32_t pc) {
    return (pc & 31u) == 0u ? pc + 8u : pc;
}

constexpr uint32_t StepPc53(uint32_t pc) {
    const uint32_t nxt = pc + 8u;
    return (nxt & 31u) == 0u ? nxt + 8u : nxt;
}



uint32_t HalfImm32(Insn53 ins) {
    return (ins.U<20, 9>() << 6) | (ins.Bit<29>() ? 0x8000u : 0u) |
           (ins.U<30, 9>() << 22) | (ins.Bit<56>() ? 0x80000000u : 0u);
}

} // namespace

// -----------------------------------------------------------------------------
// Constant buffer & handle tracking
// -----------------------------------------------------------------------------
Value MaxwellTranslator::Ubo(unsigned bank, unsigned offset, Id relative) {
    if ((Stage() == ProgramStage::Vertex || Stage() == ProgramStage::VertexA) &&
        input_.env && input_.env->has_hle_draw_params && (!relative || m.Known(relative))) {
        const uint32_t eff = (relative ? (offset + m.Bits(relative)) & 65535u : offset) & ~3u;
        if (bank == input_.env->hle_cb_bank) {
            if (input_.env->hle_bv_off != UINT32_MAX && eff == (input_.env->hle_bv_off & ~3u))
                return {StateId(Builtin::BaseVertex)};
            if (input_.env->hle_bi_off != UINT32_MAX && eff == (input_.env->hle_bi_off & ~3u))
                return {StateId(Builtin::BaseInstance)};
        }
    }
    if (bank >= uniforms.size() || offset >= 65536u) {
        Reject("constant range");
        return {zero};
    }
    auto& var = uniforms[bank];
    if (!var) {
        var = m.Variable(Storage::Uniform, m.Buffer(m.Vector(m.U32, 4), 4096, 16));
        Resource u{};
        u.var = var;
        u.spec.cbuf_index = bank;
        bindings.push_back(u);
    }
    const bool dynamic = relative && !m.Known(relative);
    if (!dynamic && relative) offset = (offset + m.Bits(relative)) & 65535u;

    const unsigned key = (bank << 16) | (offset & ~3u);
    auto& cached = uniform_words[((key >> 2) ^ (bank * 37u)) % uniform_words.size()];
    if (!dynamic && cached.value && cached.label == m.current && cached.key == key)
        return {cached.value, key};
    Id vector = K(offset >> 4), lane = K((offset >> 2) & 3u);
    if (dynamic) {
        const auto pos = And(Plus(K(offset), relative), K(65535u));
        vector = Shr(pos, K(4));
        lane = And(Shr(pos, K(2)), K(3));
    }
    const Id ptr = m.Access(Storage::Uniform, m.U32, var, zero, vector, lane);
    const Id load = m.Expr(m.U32, Op::OpLoad, ptr);
    constant_ranges.push_back({load, bank, dynamic ? 65536u : (offset & ~15u) + 16u,
                               dynamic ? Value::None : key});
    if (!dynamic) cached = {m.current, load, key};
    return {load, dynamic ? Value::None : key};
}

Value MaxwellTranslator::PackedCbuf() {
    const unsigned bank = ins.CbufBank();
    const unsigned off = ins.CbufOffset();
    const bool unaligned = (off & 4u) != 0;
    const Id lo = unaligned ? zero : Ubo(bank, off).id;
    const Id hi = Ubo(bank, (off & ~7u) | 4u).id;
    return {Pair(lo, hi)};
}

// -----------------------------------------------------------------------------
// CFG Construction & Structurization
// -----------------------------------------------------------------------------
bool MaxwellTranslator::BuildCfg() {
    if (code_size_ < 16u) {
        Reject("empty code");
        return false;
    }
    using Stack = std::vector<std::pair<TokenKind, uint32_t>>;
    struct Work { uint32_t pc; Stack stack; };

    std::unordered_map<uint32_t, CfgNode> node_map;
    std::vector<Work> work;
    work.push_back({8u, {}});

    while (!work.empty()) {
        auto [cur_pc, stk] = std::move(work.back());
        work.pop_back();
        cur_pc = AlignPc53(cur_pc);
        if (node_map.find(cur_pc) != node_map.end()) continue;
        if (cur_pc + 8u > code_size_) {
            pc = cur_pc;
            Reject("branch out of bounds");
            return false;
        }
        uint64_t raw = 0;
        std::memcpy(&raw, code_ + cur_pc, 8);
        const Insn53 in{raw};
        const Op53 decoded = Decode53(raw);
        if (decoded == Op53::Invalid) {
            pc = cur_pc;
            op_ = decoded;
            Reject("unknown SM53 instruction");
            return false;
        }
        CfgNode node{};
        node.pc = cur_pc;
        node.raw = raw;
        node.op = decoded;
        node.reachable = true;

        const uint32_t next_pc = StepPc53(cur_pc);
        auto rel_target = [&]() {
            return AlignPc53(static_cast<uint32_t>(int32_t(cur_pc + 8u) + in.I<20, 24>()));
        };
        auto abs_target = [&]() { return AlignPc53(in.U<20, 32>()); };
        auto pop_token = [&](TokenKind kind, uint32_t& tgt, Stack& out_stk) -> bool {
            for (size_t i = stk.size(); i-- > 0;) {
                if (stk[i].first == kind) {
                    tgt = stk[i].second;
                    out_stk = stk;
                    out_stk.erase(out_stk.begin() + ptrdiff_t(i), out_stk.end());
                    return true;
                }
            }
            return false;
        };

        switch (decoded) {
        case Op53::SSY:
        case Op53::PBK:
        case Op53::PCNT:
        case Op53::PEXIT:
        case Op53::PLONGJMP:
        case Op53::PRET: {
            const TokenKind tk =
                decoded == Op53::SSY ? TokenKind::Ssy :
                decoded == Op53::PBK ? TokenKind::Pbk :
                decoded == Op53::PCNT ? TokenKind::Pcnt :
                decoded == Op53::PEXIT ? TokenKind::Pexit :
                decoded == Op53::PLONGJMP ? TokenKind::Plongjmp : TokenKind::Pret;
            Stack nstk = stk;
            nstk.push_back({tk, rel_target()});
            node.kind = CfgNode::Kind::Fall;
            node.target_pc = next_pc;
            work.push_back({next_pc, std::move(nstk)});
            break;
        }
        case Op53::SYNC:
        case Op53::BRK:
        case Op53::CONT:
        case Op53::LONGJMP: {
            const TokenKind tk =
                decoded == Op53::SYNC ? TokenKind::Ssy :
                decoded == Op53::BRK ? TokenKind::Pbk :
                decoded == Op53::CONT ? TokenKind::Pcnt : TokenKind::Plongjmp;
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            uint32_t tgt = 0;
            Stack nstk;
            if (!pop_token(tk, tgt, nstk)) {
                pc = cur_pc;
                Reject("missing reconvergence token");
                return false;
            }
            node.target_pc = tgt;
            if (in.BranchAlways()) {
                node.kind = CfgNode::Kind::Jump;
                work.push_back({tgt, std::move(nstk)});
            } else {
                node.kind = CfgNode::Kind::Branch;
                work.push_back({tgt, std::move(nstk)});
                work.push_back({next_pc, stk});
            }
            break;
        }
        case Op53::BRA:
        case Op53::JMP: {
            if (in.Bit<5>()) {
                pc = cur_pc;
                Reject("cbuf branch target");
                return false;
            }
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            const uint32_t tgt = (decoded == Op53::JMP) ? abs_target() : rel_target();
            node.target_pc = tgt;
            if (in.BranchAlways()) {
                node.kind = CfgNode::Kind::Jump;
                work.push_back({tgt, stk});
            } else {
                node.kind = CfgNode::Kind::Branch;
                work.push_back({tgt, stk});
                work.push_back({next_pc, stk});
            }
            break;
        }
        case Op53::EXIT: {
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            uint32_t tgt = 0;
            Stack nstk;
            if (pop_token(TokenKind::Pexit, tgt, nstk)) {
                node.target_pc = tgt;
                if (in.BranchAlways()) {
                    node.kind = CfgNode::Kind::Jump;
                    work.push_back({tgt, std::move(nstk)});
                } else {
                    node.kind = CfgNode::Kind::Branch;
                    work.push_back({tgt, std::move(nstk)});
                    work.push_back({next_pc, stk});
                }
                break;
            }
            if (in.BranchAlways()) {
                node.kind = CfgNode::Kind::Exit;
            } else {
                node.kind = CfgNode::Kind::CondExit;
                work.push_back({next_pc, stk});
            }
            break;
        }
        case Op53::BRX: {
            if (in.Bit<5>()) {
                pc = cur_pc;
                Reject("cbuf branch target");
                return false;
            }
            if (in.BranchNever()) {
                node.kind = CfgNode::Kind::Fall;
                node.target_pc = next_pc;
                work.push_back({next_pc, stk});
                break;
            }
            if (!in.BranchAlways()) {
                pc = cur_pc;
                Reject("conditional BRX");
                return false;
            }
            SwitchInfo sw{};
            sw.base_pc = static_cast<uint32_t>(int32_t(cur_pc + 8u) + in.I<20, 24>());
            auto add_arm = [&](uint32_t target) {
                target = AlignPc53(target);
                if (target <= cur_pc || target >= code_size_) return;
                if (sw.bounded && target > sw.stop_pc) return;
                if (std::find(sw.arm_pcs.begin(), sw.arm_pcs.end(), target) == sw.arm_pcs.end()) {
                    sw.arm_pcs.push_back(target);
                }
            };
            // Arm starts guessed from separators are dropped once the jump table names every arm,
            // and none may lie at or past the join of a branch taken around the switch from before it.
            bool table_exact = false;
            uint32_t outer_join = code_size_;
            auto add_sep = [&](uint32_t target) {
                if (!table_exact && AlignPc53(target) < outer_join) add_arm(target);
            };
            const auto prev_pc = [](uint32_t p) -> uint32_t {
                if (p <= 8u) return 0u;
                uint32_t q = p - 8u;
                if ((q & 31u) == 0u) q = (q >= 8u) ? (q - 8u) : 0u;
                return q;
            };
            // An arm is entered through the BRX alone, so the instruction before it never falls through.
            const auto arm_entry = [&](uint32_t target) {
                uint64_t pr = 0;
                std::memcpy(&pr, code_ + prev_pc(target), 8);
                const Op53 pop = Decode53(pr);
                return (pop == Op53::BRX || pop == Op53::BRA || pop == Op53::JMP || pop == Op53::BRK ||
                        pop == Op53::SYNC || pop == Op53::CONT || pop == Op53::EXIT || pop == Op53::RET) &&
                       Insn53{pr}.BranchAlways();
            };

            // Track innermost enclosing PBK/SSY token as potential reconvergence point.
            TokenKind stop_tok = TokenKind::Pbk;
            Stack stop_stk;
            bool have_tok = false;
            uint32_t tok_pc = 0;
            for (size_t i = stk.size(); i-- > 0;) {
                if (stk[i].first == TokenKind::Pbk || stk[i].first == TokenKind::Ssy) {
                    const uint32_t cand = AlignPc53(stk[i].second);
                    if (cand > cur_pc && cand <= code_size_) {
                        // Verify a matching BRK/SYNC actually appears within (cur_pc, cand).
                        const Op53 close_op = (stk[i].first == TokenKind::Pbk) ? Op53::BRK : Op53::SYNC;
                        bool saw_close = false;
                        for (uint32_t sp = next_pc; sp < cand && sp + 8u <= code_size_; sp = StepPc53(sp)) {
                            uint64_t sr = 0;
                            std::memcpy(&sr, code_ + sp, 8);
                            const Op53 sop = Decode53(sr);
                            if (sop == Op53::SSY || sop == Op53::PBK) {
                                const Insn53 sin{sr};
                                const uint32_t safter = AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                                if (safter > sp && safter < cand) { sp = safter - 8u; continue; }
                            }
                            if (sop == close_op && Insn53{sr}.BranchAlways()) {
                                saw_close = true;
                                break;
                            }
                        }
                        if (saw_close) {
                            have_tok = true;
                            tok_pc = cand;
                            stop_tok = stk[i].first;
                            stop_stk = stk;
                            stop_stk.erase(stop_stk.begin() + ptrdiff_t(i), stop_stk.end());
                            break;
                        }
                    }
                }
            }
            if (have_tok) {
                sw.bounded = true;
                sw.stop_pc = tok_pc;
            }

            // Inspect optional compiler c[bank] jump table from preceding IMNMX/SHL/LDC pattern.
            uint32_t table_max_pc = 0, num_entries = 0;
            if (input_.env != nullptr) {
                const uint32_t brx_reg = in.A();
                uint32_t walk = prev_pc(cur_pc);
                bool found_ldc = false, found_shl = false, found_imnmx = false;
                uint32_t ldc_reg = 0, shl_reg = 0, cbank = 0, coff = 0;
                for (unsigned steps = 0; walk >= 8u && steps < 24u; ++steps, walk = prev_pc(walk)) {
                    uint64_t wr = 0;
                    std::memcpy(&wr, code_ + walk, 8);
                    const Insn53 win{wr};
                    const Op53 wop = Decode53(wr);
                    if (!found_ldc) {
                        if (wop == Op53::LDC && win.D() == brx_reg && win.U<48, 3>() == 4u && win.U<44, 2>() == 0u) {
                            cbank = win.U<36, 5>();
                            coff = static_cast<uint32_t>(win.I<20, 16>());
                            ldc_reg = win.A();
                            found_ldc = true;
                        }
                    } else if (!found_shl) {
                        if (wop == Op53::SHL_imm && win.D() == ldc_reg) {
                            shl_reg = win.A();
                            found_shl = true;
                        }
                    } else if (!found_imnmx) {
                        if (wop == Op53::IMNMX_imm && win.D() == shl_reg && !win.Bit<56>()) {
                            num_entries = win.U<20, 19>() + 1u;
                            found_imnmx = true;
                            break;
                        }
                    }
                }
                if (found_imnmx && cbank < 18u && num_entries > 0u && num_entries <= MaxArms) {
                    const unsigned env_stage = Stage() == ProgramStage::Fragment ? 1u :
                                               Stage() == ProgramStage::Geometry ? 2u :
                                               Stage() == ProgramStage::TessControl ? 3u :
                                               Stage() == ProgramStage::TessEvaluation ? 4u : 0u;
                    const uint8_t* cb_ptr = input_.env->cbuf_ptrs[env_stage][cbank];
                    const uint32_t cb_sz = input_.env->cbuf_sizes[env_stage][cbank];
                    if (cb_ptr != nullptr) {
                        uint32_t entries = 0;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eo = uint64_t(coff) + uint64_t(ei) * 4u;
                            if (eo + 4u > cb_sz) break;
                            uint32_t ent = 0;
                            std::memcpy(&ent, cb_ptr + eo, 4);
                            const uint32_t tgt = AlignPc53(sw.base_pc + ent);
                            if (tgt > cur_pc && tgt < code_size_) {
                                table_max_pc = std::max(table_max_pc, tgt);
                                if (!sw.bounded || tgt < sw.stop_pc) {
                                    add_arm(tgt);
                                    entries += arm_entry(tgt) ? 1u : 0u;
                                }
                            }
                        }
                        table_exact = entries == num_entries;
                    }
                }
            }

            // Arms that all leave through one plain forward branch reconverge at its target even
            // while an outer SSY/PBK scope stays open around the switch. The target is taken as the
            // merge when the jump table places every arm below it, or when the index clamp gives
            // the arm count and every arm but the last ends in that branch.
            if (have_tok) {
                uint32_t merge = 0, reach = next_pc, joins = 0;
                bool local = true;
                for (uint32_t sp = next_pc; local && sp < tok_pc && sp + 8u <= code_size_;) {
                    if (merge != 0u && sp >= merge) break;
                    uint64_t sr = 0;
                    std::memcpy(&sr, code_ + sp, 8);
                    const Insn53 sin{sr};
                    const Op53 sop = Decode53(sr);
                    const uint32_t snext = StepPc53(sp);
                    const uint32_t to = AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                    if (sop == Op53::SSY || sop == Op53::PBK) {
                        if (to > sp && to < tok_pc) {
                            local = merge == 0u || to <= merge;
                            sp = to;
                            continue;
                        }
                    } else if ((sop == Op53::BRK || sop == Op53::SYNC) && sin.BranchAlways()) {
                        local = false;
                    } else if (sop == Op53::BRA && !sin.BranchNever()) {
                        // A branch whose successor is still a pending branch target skips an else block.
                        const bool joins_here = sin.BranchAlways() && snext > reach;
                        if (to <= sp) {
                            local = !sin.BranchAlways();
                        } else if (to >= tok_pc || (merge != 0u && to > merge)) {
                            local = false;
                        } else if (merge == 0u && joins_here && to >= reach && to > table_max_pc) {
                            merge = to;
                            joins = 1u;
                        } else if (merge != 0u && joins_here && to == merge) {
                            ++joins;
                        } else if (merge == 0u || to < merge) {
                            reach = std::max(reach, to);
                        }
                    }
                    sp = snext;
                }
                const bool counted = num_entries >= 3u && joins + 1u == num_entries;
                if (local && merge != 0u && (table_exact || counted)) {
                    sw.stop_pc = merge;
                    have_tok = false;
                    stop_stk = stk;
                }
            }
            if (!table_exact) {
                add_arm(next_pc);
                for (uint32_t sp = 8u; sp < cur_pc; sp = StepPc53(sp)) {
                    uint64_t sr = 0;
                    std::memcpy(&sr, code_ + sp, 8);
                    const Insn53 sin{sr};
                    if (Decode53(sr) != Op53::BRA || sin.BranchNever()) continue;
                    const uint32_t to = AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                    if (to > cur_pc) outer_join = std::min(outer_join, to);
                }
            }

            // Scan structured arm separators within (cur_pc, stop_pc) (or up to exit/BRA).
            const uint32_t scan_end = sw.bounded ? sw.stop_pc : code_size_;
            uint32_t extent = next_pc;
            for (uint32_t sp = next_pc; sp < scan_end && sp + 8u <= code_size_; ) {
                uint64_t sr = 0;
                std::memcpy(&sr, code_ + sp, 8);
                const Insn53 sin{sr};
                const Op53 sop = Decode53(sr);
                const uint32_t snext = StepPc53(sp);
                if (sop == Op53::SSY || sop == Op53::PBK) {
                    const uint32_t safter = AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                    if (safter > sp && safter < scan_end) {
                        sp = safter;
                        continue;
                    }
                }
                if (sop == Op53::EXIT && sin.BranchAlways()) {
                    sw.exits_only = true;
                    if (sw.bounded && snext < sw.stop_pc) add_sep(snext);
                    else if (!sw.bounded && snext <= table_max_pc) add_sep(snext);
                    else if (!sw.bounded) break;
                    sp = snext;
                    continue;
                }
                if ((sop == Op53::BRK && stop_tok == TokenKind::Pbk && have_tok && sin.BranchAlways()) ||
                    (sop == Op53::SYNC && stop_tok == TokenKind::Ssy && have_tok && sin.BranchAlways())) {
                    if (snext < sw.stop_pc) add_sep(snext);
                    sp = snext;
                    continue;
                }
                if (sop == Op53::BRA || sop == Op53::JMP) {
                    const uint32_t to = (sop == Op53::JMP)
                        ? AlignPc53(sin.U<20, 32>())
                        : AlignPc53(static_cast<uint32_t>(int32_t(sp + 8u) + sin.I<20, 24>()));
                    if (!sw.bounded && to > sp && to < code_size_) extent = std::max(extent, to);
                    if (!sw.bounded && sop == Op53::BRA && sin.BranchAlways() && to >= extent && to > table_max_pc && to <= code_size_) {
                        sw.bounded = true;
                        sw.stop_pc = to;
                        stop_stk = stk;
                        if (snext < sw.stop_pc) add_sep(snext);
                        break;
                    }
                    if (sw.bounded && to == sw.stop_pc && snext < sw.stop_pc) {
                        add_sep(snext);
                    }
                }
                sp = snext;
            }
            if (!sw.bounded && !sw.exits_only) {
                pc = cur_pc;
                Reject("open jump table");
                return false;
            }
            if (sw.arm_pcs.size() > MaxArms) {
                pc = cur_pc;
                Reject("indexed branch fanout");
                return false;
            }
            std::sort(sw.arm_pcs.begin(), sw.arm_pcs.end());
            node.kind = CfgNode::Kind::IndexedBranch;
            node.target_pc = sw.bounded ? sw.stop_pc : 0u;
            for (const uint32_t ap : sw.arm_pcs) {
                work.push_back({ap, stk});
            }
            if (sw.bounded && sw.stop_pc < code_size_) {
                work.push_back({sw.stop_pc, stop_stk});
            }
            switches_[cur_pc] = std::move(sw);
            break;
        }
        case Op53::CAL:
        case Op53::JCAL: {
            const uint32_t tgt = (decoded == Op53::JCAL) ? abs_target() : rel_target();
            node.kind = CfgNode::Kind::Call;
            node.target_pc = tgt;
            work.push_back({tgt, {}});
            work.push_back({next_pc, stk});
            break;
        }
        case Op53::RET:
            node.kind = CfgNode::Kind::Ret;
            if (!in.BranchAlways()) work.push_back({next_pc, stk});
            break;
        default:
            node.kind = CfgNode::Kind::Fall;
            node.target_pc = next_pc;
            work.push_back({next_pc, stk});
            break;
        }
        node_map.emplace(cur_pc, node);
    }

    uint32_t max_pc = 8u;
    for (const auto& kv : node_map) max_pc = std::max(max_pc, kv.first);
    const uint32_t end_pc = StepPc53(max_pc);

    nodes_.clear();
    pc_to_idx_.clear();
    for (uint32_t p = 8u; p < end_pc; p = StepPc53(p)) {
        const uint32_t idx = uint32_t(nodes_.size());
        pc_to_idx_[p] = idx;
        auto it = node_map.find(p);
        if (it != node_map.end()) {
            nodes_.push_back(it->second);
        } else {
            nodes_.push_back({p, 0, Op53::NOP, CfgNode::Kind::Fall, StepPc53(p), UINT32_MAX, false});
        }
    }
    pc_to_idx_[end_pc] = uint32_t(nodes_.size());

    for (auto& n : nodes_) {
        if (!n.reachable) continue;
        if (n.op == Op53::ATOMS || n.op == Op53::ATOMS_cas) {
            const Insn53 in{n.raw};
            wide_shared |= in.U<28, 2>() == 2u;
        }
        if (n.kind == CfgNode::Kind::IndexedBranch) {
            auto sit = switches_.find(n.pc);
            if (sit == switches_.end()) {
                pc = n.pc;
                Reject("missing switch info");
                return false;
            }
            auto& sw = sit->second;
            if (sw.bounded) {
                auto it = pc_to_idx_.find(sw.stop_pc);
                if (it == pc_to_idx_.end()) {
                    pc = n.pc;
                    Reject("unresolved switch merge");
                    return false;
                }
                sw.stop_idx = it->second;
                n.target_idx = sw.stop_idx;
            } else {
                sw.stop_idx = uint32_t(nodes_.size());
                n.target_idx = sw.stop_idx;
            }
            sw.arm_idxs.clear();
            sw.arm_idxs.reserve(sw.arm_pcs.size());
            for (const uint32_t ap : sw.arm_pcs) {
                auto ait = pc_to_idx_.find(ap);
                if (ait == pc_to_idx_.end()) {
                    pc = n.pc;
                    Reject("unresolved switch arm");
                    return false;
                }
                sw.arm_idxs.push_back(ait->second);
            }
        } else if (n.kind == CfgNode::Kind::Branch || n.kind == CfgNode::Kind::Jump ||
            n.kind == CfgNode::Kind::Call) {
            auto it = pc_to_idx_.find(n.target_pc);
            if (it == pc_to_idx_.end()) {
                pc = n.pc;
                Reject("unresolved branch target");
                return false;
            }
            n.target_idx = it->second;
        }
    }
    return true;
}

void MaxwellTranslator::Plan() {
    const uint32_t n = uint32_t(nodes_.size());
    latches_.assign(n, 0u);
    bool has_edges = false;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& nd = nodes_[i];
        if (!nd.reachable) continue;
        if (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump) {
            has_edges = true;
            if (nd.target_idx <= i) {
                latches_[nd.target_idx] = std::max(latches_[nd.target_idx], i);
            }
        } else if (nd.kind == CfgNode::Kind::IndexedBranch) {
            has_edges = true;
        }
    }
    if (!has_edges) return;

    postdom_.assign(n + 1u, n);
    uint32_t steps = n * 8u + 64u;
    for (uint32_t i = n; i-- > 0;) {
        const auto& nd = nodes_[i];
        uint32_t lhs = i + 1u;
        if (nd.reachable && nd.kind == CfgNode::Kind::IndexedBranch) {
            auto sit = switches_.find(nd.pc);
            if (sit != switches_.end() && sit->second.bounded && sit->second.stop_idx > i) {
                lhs = sit->second.stop_idx;
            }
        } else if (nd.reachable && (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump)) {
            uint32_t rhs = nd.target_idx;
            if (rhs > i) {
                if (nd.kind == CfgNode::Kind::Jump) lhs = rhs;
                while (lhs != rhs) {
                    if (!steps-- || std::min(lhs, rhs) >= postdom_.size()) {
                        Reject("branch graph size");
                        return;
                    }
                    if (lhs < rhs) lhs = postdom_[lhs];
                    else rhs = postdom_[rhs];
                }
            }
        }
        postdom_[i] = lhs;
    }
}

Id MaxwellTranslator::BranchTest(const CfgNode& node) {
    const Insn53 in{node.raw};
    if (in.BranchAlways()) return m.True;
    if (in.BranchNever()) return m.False;
    return Combine(Predicate(in.Guard()), 0, EvalFlowTestExact(in.FlowTest()));
}

void MaxwellTranslator::Join(Id lhs, const RegState& a, Id rhs, const RegState& b, Id use_right) {
    auto merge = [&](Id type, Id x, Id y, Id initial) {
        if (x == y) return x;
        if (!x) x = initial;
        if (!y) y = initial;
        return x == y ? x : m.Expr(type, Op::OpPhi, x, lhs, y, rhs);
    };
    bool lift_overflow = false;
    const auto lift = [&](auto&& self, uint32_t source, bool right, unsigned depth) -> uint32_t {
        if (source == Value::None || !(source & Choice)) return source;
        if (depth >= 31u) { lift_overflow = true; return Value::None; }
        const auto choice = base_choices[source & ~Choice];
        const auto yes = self(self, choice.yes, right, depth + 1);
        const auto no = self(self, choice.no, right, depth + 1);
        if (lift_overflow) return Value::None;
        const Id cond = right ? merge(m.Bool, m.False, choice.condition, m.False)
                              : merge(m.Bool, choice.condition, m.False, m.False);
        return SelectBase(cond, {one, yes}, {one, no});
    };
    for (size_t i = 0; i < regs.r.size(); ++i) {
        auto x = a.r[i], y = b.r[i];
        const auto id = merge(m.U32, x.id, y.id, zero);
        if (x.source == y.source && x.condition == y.condition && x.secondary == y.secondary) {
            regs.r[i] = {id, x.source, x.secondary, x.condition};
        } else if (use_right && x.secondary == Value::None && y.secondary == Value::None &&
                   !(x.source & Indirect) && !(y.source & Indirect)) {
            lift_overflow = false;
            x.source = lift(lift, x.source, false, 0);
            y.source = lift_overflow ? Value::None : lift(lift, y.source, true, 0);
            regs.r[i] = lift_overflow ? Value{id} : Value{id, SelectBase(use_right, y, x)};
        } else {
            regs.r[i] = {id};
        }
    }
    for (size_t i = 0; i < regs.p.size(); ++i)
        regs.p[i] = merge(m.Bool, a.p[i], b.p[i], m.False);
    regs.z = merge(m.Bool, a.z, b.z, m.False);
    regs.s = merge(m.Bool, a.s, b.s, m.False);
    regs.c = merge(m.Bool, a.c, b.c, m.False);
    regs.o = merge(m.Bool, a.o, b.o, m.False);
    std::array<SpillTag, RegState::kMaxSpillTags> merged_spills{};
    uint8_t merged_spill_count = 0;
    for (uint8_t i = 0; i < a.spill_count; ++i) {
        const auto& ea = a.spills[i];
        for (uint8_t j = 0; j < b.spill_count; ++j) {
            const auto& eb = b.spills[j];
            if (ea.space != eb.space || ea.base != eb.base || ea.offset != eb.offset) continue;
            uint32_t merged_src = Value::None;
            if (ea.source == eb.source) {
                merged_src = ea.source;
            } else if (use_right && !(ea.source & Indirect) && !(eb.source & Indirect)) {
                lift_overflow = false;
                const uint32_t lx = lift(lift, ea.source, false, 0);
                const uint32_t ly = lift_overflow ? Value::None : lift(lift, eb.source, true, 0);
                if (!lift_overflow) merged_src = SelectBase(use_right, {one, ly}, {one, lx});
            }
            if (merged_src != Value::None && merged_spill_count < RegState::kMaxSpillTags) {
                merged_spills[merged_spill_count++] = {ea.space, ea.base, ea.offset, merged_src};
            }
            break;
        }
    }
    regs.spills = merged_spills;
    regs.spill_count = merged_spill_count;
}

void MaxwellTranslator::Return(Id condition) {
    if (condition == m.False) return;
    if (condition == m.True) {
        terminated = true;
        Epilogue();
        m.Emit(Op::OpReturn);
        return;
    }
    const Id yes = m.Fresh(), resume = m.Fresh();
    m.Emit(Op::OpSelectionMerge, resume, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, condition, yes, resume);
    m.Emit(Op::OpLabel, yes);
    Epilogue();
    m.Emit(Op::OpReturn);
    m.Emit(Op::OpLabel, resume);
}

void MaxwellTranslator::Escape(uint32_t target_idx, const CfgNode& node) {
    const Id cond = BranchTest(node);
    if (cond == m.False) return;
    exits_.push_back({m.current, target_idx, regs});
    if (cond == m.True) {
        m.Emit(Op::OpBranch, enclosing_.leave);
        terminated = true;
        return;
    }
    const Id next = m.Fresh();
    m.Emit(Op::OpSelectionMerge, next, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, cond, enclosing_.leave, next);
    m.Emit(Op::OpLabel, next);
}

uint32_t MaxwellTranslator::Common(uint32_t x, uint32_t y) const {
    while (x != y) {
        auto& lower = x < y ? x : y;
        if (lower >= postdom_.size() || postdom_[lower] <= lower) return UINT32_MAX;
        lower = postdom_[lower];
    }
    return x;
}

uint32_t MaxwellTranslator::CollectExits(size_t start, uint32_t end, unsigned depth) {
    const auto count = exits_.size() - start;
    if (count > MaxArms) { Reject("loop exit count"); return end; }
    const auto paths = std::span(exits_).subspan(start);
    Id pairs[MaxArms * 2]{};
    uint32_t targets[MaxArms]{};
    uint32_t join = end;
    size_t unique = 0;
    for (size_t i = 0; i < count; ++i) {
        pairs[2 * i + 1] = paths[i].label;
        const auto dest = paths[i].target_idx;
        if (std::find(targets, targets + unique, dest) == targets + unique) targets[unique++] = dest;
        join = Common(join, dest);
        if (join > nodes_.size()) { Reject("loop exit convergence"); return end; }
    }
    const auto merge = [&](Id type, Id initial, auto extract) {
        bool diff = false;
        for (size_t i = 0; i < count; ++i) {
            const Id id = extract(paths[i]);
            pairs[2 * i] = id ? id : initial;
            diff |= pairs[2 * i] != pairs[0];
        }
        return diff ? m.Phi(type, std::span(pairs, count * 2)) : pairs[0];
    };
    for (size_t r = 0; r < regs.r.size(); ++r) {
        const Value first = paths[0].state.r[r];
        bool same = true, set = false;
        const Id id = merge(m.U32, zero, [&](const ExitPath& p) {
            const Value v = p.state.r[r];
            same &= first.source == v.source && first.secondary == v.secondary && first.condition == v.condition;
            set |= v.id != 0;
            return v.id;
        });
        regs.r[r] = same ? first : Value{};
        regs.r[r].id = set ? id : 0;
    }
    for (size_t p = 0; p < regs.p.size(); ++p)
        regs.p[p] = merge(m.Bool, m.False, [&](const ExitPath& ep) { return ep.state.p[p]; });
    regs.z = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.z; });
    regs.s = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.s; });
    regs.c = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.c; });
    regs.o = merge(m.Bool, m.False, [](const ExitPath& ep) { return ep.state.o; });
    regs.spill_count = 0;
    for (uint8_t i = 0; i < paths[0].state.spill_count; ++i) {
        const auto& e0 = paths[0].state.spills[i];
        bool all_same = true;
        for (size_t k = 1; k < count && all_same; ++k) {
            bool found = false;
            for (uint8_t j = 0; j < paths[k].state.spill_count; ++j) {
                const auto& ek = paths[k].state.spills[j];
                if (ek.space == e0.space && ek.base == e0.base && ek.offset == e0.offset && ek.source == e0.source) {
                    found = true;
                    break;
                }
            }
            all_same = found;
        }
        if (all_same && regs.spill_count < RegState::kMaxSpillTags) regs.spills[regs.spill_count++] = e0;
    }
    const Id address = merge(m.U32, zero, [&](const ExitPath& ep) { return K(ep.target_idx); });
    if (enclosing_.leave) join = std::min(join, enclosing_.end);
    exits_.resize(start);
    if (unique > 1u) ExitArms(address, std::span(targets, unique), join, depth + 1u);
    return join;
}

void MaxwellTranslator::ExitArms(Id address, std::span<const uint32_t> targets,
                                 uint32_t stop, unsigned depth) {
    const auto arm = [&] {
        if (enclosing_.leave && targets.front() > enclosing_.end) {
            exits_.push_back({m.current, targets.front(), regs});
            m.Emit(Op::OpBranch, enclosing_.leave);
            terminated = true;
        } else {
            Region(targets.front(), stop, depth + 1u);
        }
    };
    if (targets.size() == 1u) {
        arm();
        return;
    }
    const auto match = m.Compare(Op::OpIEqual, address, K(targets.front()));
    const Id lhs = m.Fresh(), rhs = m.Fresh(), join = m.Fresh();
    const auto index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, match, lhs, rhs);
    m.Emit(Op::OpLabel, lhs);
    arm();
    if (Failed()) return;
    const Id l_exit = terminated ? 0 : m.current;
    if (l_exit) m.Emit(Op::OpBranch, join);
    std::swap(saved_[index], regs);
    terminated = false;
    m.Emit(Op::OpLabel, rhs);
    ExitArms(address, targets.subspan(1), stop, depth + 1u);
    if (Failed()) return;
    const Id r_exit = terminated ? 0 : m.current;
    if (r_exit) m.Emit(Op::OpBranch, join);
    m.Emit(Op::OpLabel, join);
    if (l_exit && r_exit) Join(l_exit, saved_[index], r_exit, regs);
    else if (l_exit) regs = saved_[index];
    else if (!r_exit) m.Emit(Op::OpUnreachable);
    terminated = !l_exit && !r_exit;
    saved_.pop_back();
}

uint32_t MaxwellTranslator::Selection(uint32_t at, uint32_t target, uint32_t end, unsigned depth) {
    const Id test = BranchTest(nodes_[at]);
    if (test == m.True) return target;
    if (test == m.False || target == at + 1u) return at + 1u;
    if (postdom_.empty() || at >= postdom_.size()) { Reject("unknown join"); return end; }
    uint32_t stop = postdom_[at];
    if (stop > end && enclosing_.leave && end == enclosing_.end) stop = end;
    if (stop > end || stop < target) { Reject("nonlocal selection"); return end; }
    const Id rhs = m.Fresh(), lhs = m.Fresh(), join = m.Fresh();
    const size_t index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, test, rhs, lhs);
    m.Emit(Op::OpLabel, lhs);
    Region(at + 1u, stop, depth + 1u);
    if (Failed()) return end;
    const Id l_exit = terminated ? 0 : m.current;
    if (l_exit) m.Emit(Op::OpBranch, join);
    std::swap(saved_[index], regs);
    terminated = false;
    m.Emit(Op::OpLabel, rhs);
    if (stop > target) Region(target, stop, depth + 1u);
    if (Failed()) return end;
    const Id r_exit = terminated ? 0 : m.current;
    if (r_exit) m.Emit(Op::OpBranch, join);
    m.Emit(Op::OpLabel, join);
    if (l_exit && r_exit) Join(l_exit, saved_[index], r_exit, regs, test);
    else if (l_exit) regs = saved_[index];
    else if (!r_exit) m.Emit(Op::OpUnreachable);
    terminated = !l_exit && !r_exit;
    saved_.pop_back();
    return stop;
}

uint32_t MaxwellTranslator::IndexedBranch(uint32_t at, uint32_t end, unsigned depth) {
    const auto& nd = nodes_[at];
    auto sit = switches_.find(nd.pc);
    if (sit == switches_.end()) {
        Reject("missing switch info");
        return end;
    }
    const auto& sw = sit->second;
    const uint32_t stop_idx = sw.bounded ? sw.stop_idx : end;
    if (stop_idx > end) {
        Reject("nonlocal switch merge");
        return end;
    }
    const Id raw_dst = sw.base_pc ? Plus(K(sw.base_pc), Read(ins.A()).id) : Read(ins.A()).id;
    const Id is_sched = m.Compare(Op::OpIEqual, And(raw_dst, K(31u)), zero);
    const Id dst_pc = m.Select(is_sched, Plus(raw_dst, K(8u)), raw_dst);

    std::array<Id, MaxArms * 2> cases{};
    std::array<uint32_t, MaxArms> case_idxs{};
    unsigned used = 0;
    auto add_case = [&](uint32_t target_pc, uint32_t target_idx) {
        for (unsigned j = 0; j < used; j += 2) {
            if (cases[j] == target_pc) return;
        }
        if (used == cases.size()) {
            Reject("indexed branch fanout");
            return;
        }
        cases[used] = target_pc;
        cases[used + 1] = m.Fresh();
        case_idxs[used / 2] = target_idx;
        used += 2;
    };
    for (size_t i = 0; i < sw.arm_pcs.size(); ++i) {
        add_case(sw.arm_pcs[i], sw.arm_idxs[i]);
    }
    if (sw.bounded && sw.stop_pc != 0u) {
        add_case(sw.stop_pc, stop_idx);
    }
    if (Failed() || used == 0u) return end;

    const Id merge = m.Fresh(), unknown = m.Fresh();
    const size_t saved_base = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Switch(dst_pc, unknown, std::span(cases).first(used));
    m.Emit(Op::OpLabel, unknown);
    m.Emit(Op::OpUnreachable);

    std::array<Id, MaxArms> labels{};
    unsigned tails = 0;
    for (unsigned i = 0; i < used; i += 2) {
        const uint32_t arm_idx = case_idxs[i / 2];
        regs = saved_[saved_base];
        terminated = false;
        m.Emit(Op::OpLabel, cases[i + 1]);
        if (arm_idx < stop_idx) {
            Region(arm_idx, stop_idx, depth + 1u);
        }
        if (Failed()) return end;
        if (terminated) continue;
        labels[tails++] = m.current;
        saved_.push_back(regs);
        m.Emit(Op::OpBranch, merge);
    }
    m.Emit(Op::OpLabel, merge);
    const size_t start = exits_.size();
    for (unsigned i = 0; i < tails; ++i) {
        exits_.push_back({labels[i], stop_idx, saved_[saved_base + 1u + i]});
    }
    saved_.resize(saved_base);
    terminated = (tails == 0u);
    if (terminated) m.Emit(Op::OpUnreachable);
    else CollectExits(start, stop_idx, depth);
    return stop_idx;
}

bool MaxwellTranslator::EarlierArm(uint32_t at, uint32_t first, unsigned depth) {
    if (first == at || latches_.empty() || latches_[first] != at) return false;
    bool leaves = false;
    for (uint32_t i = first; i < at; ++i) {
        const auto& nd = nodes_[i];
        if (!nd.reachable) continue;
        if (nd.kind != CfgNode::Kind::Branch && nd.kind != CfgNode::Kind::Jump) continue;
        if (nd.target_idx <= i || nd.target_idx > at + 1u) return false;
        if (nd.target_idx == at + 1u && nd.kind == CfgNode::Kind::Jump) {
            leaves = true;
            break;
        }
        return false;
    }
    if (!leaves) return false;
    const Id test = BranchTest(nodes_[at]);
    if (test == m.False) return true;
    const Id start = m.Fresh(), merge = m.Fresh(), before = m.current;
    const auto index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpSelectionMerge, merge, spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional, test, start, merge);
    m.Emit(Op::OpLabel, start);
    Region(first, at + 1u, depth + 1u, true);
    if (Failed()) return false;
    const Id tail = m.current;
    if (!terminated) m.Emit(Op::OpBranch, merge);
    m.Emit(Op::OpLabel, merge);
    if (terminated) regs = saved_[index];
    else Join(before, saved_[index], tail, regs);
    saved_.pop_back();
    terminated = false;
    return true;
}

void MaxwellTranslator::Loop(uint32_t first, uint32_t last, unsigned depth) {
    std::bitset<256> mask;
    bool writes_local = false;
    bool writes_shared = false;
    for (uint32_t i = first; i < last; ++i) {
        const auto& nd = nodes_[i];
        if (!nd.reachable) continue;
        if (nd.op == Op53::STL) writes_local = true;
        if (nd.op == Op53::STS || nd.op == Op53::BAR || nd.op == Op53::ATOMS || nd.op == Op53::ATOMS_cas)
            writes_shared = true;
        if (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump) {
            if (nd.target_idx < first) mask.set();
            continue;
        }
        if (nd.kind == CfgNode::Kind::Call) {
            mask.set();
            writes_local = true;
            writes_shared = true;
            continue;
        }
        const Insn53 in{nd.raw};
        const uint32_t d = in.D();
        if (d < 255u) {
            mask.set(d);
            if (nd.op == Op53::LDG || nd.op == Op53::LDL || nd.op == Op53::LDS ||
                nd.op == Op53::ALD || nd.op == Op53::LDC || nd.op == Op53::DADD_reg ||
                nd.op == Op53::DADD_cbuf || nd.op == Op53::DADD_imm ||
                nd.op == Op53::DMUL_reg || nd.op == Op53::DMUL_cbuf || nd.op == Op53::DMUL_imm ||
                nd.op == Op53::DFMA_reg || nd.op == Op53::DFMA_rc || nd.op == Op53::DFMA_cr || nd.op == Op53::DFMA_imm ||
                nd.op == Op53::DMNMX_reg || nd.op == Op53::DMNMX_cbuf || nd.op == Op53::DMNMX_imm ||
                nd.op == Op53::F2F_reg || nd.op == Op53::F2F_cbuf || nd.op == Op53::F2F_imm ||
                nd.op == Op53::F2I_reg || nd.op == Op53::F2I_cbuf ||
                nd.op == Op53::I2F_reg || nd.op == Op53::I2F_cbuf || nd.op == Op53::I2F_imm ||
                nd.op == Op53::ATOM || nd.op == Op53::ATOMS ||
                nd.op == Op53::TEX || nd.op == Op53::TEX_b || nd.op == Op53::TEXS ||
                nd.op == Op53::TLD || nd.op == Op53::TLD_b || nd.op == Op53::TLDS ||
                nd.op == Op53::TLD4 || nd.op == Op53::TLD4_b || nd.op == Op53::TLD4S ||
                nd.op == Op53::TXD || nd.op == Op53::TXD_b ||
                nd.op == Op53::TXQ || nd.op == Op53::TXQ_b ||
                nd.op == Op53::TMML || nd.op == Op53::TMML_b || nd.op == Op53::SULD) {
                for (unsigned j = 1; j < 4u && d + j < 255u; ++j) mask.set(d + j);
            }
        }
        if (nd.op == Op53::TEXS || nd.op == Op53::TLDS || nd.op == Op53::TLD4S) {
            const uint32_t db = in.U<28, 8>();
            if (db < 255u) {
                mask.set(db);
                if (db + 1u < 255u) mask.set(db + 1u);
            }
        }
    }
    if (writes_local) ClearSpillSpace(1u);
    if (writes_shared) ClearSpillSpace(2u);
    const Id prev = m.current, loop = m.Fresh(), latch = m.Fresh(), leave = m.Fresh(), body = m.Fresh();
    m.Emit(Op::OpBranch, loop);
    m.Emit(Op::OpLabel, loop);
    for (unsigned i = 0; i < 255u; ++i) {
        if (!mask[i]) continue;
        auto& r = regs.r[i];
        r.id = m.LoopPhi(m.U32, r.id ? r.id : zero, prev, zero, latch);
    }
    for (auto& p : regs.p) p = m.LoopPhi(m.Bool, p ? p : m.False, prev, m.False, latch);
    regs.z = m.LoopPhi(m.Bool, regs.z, prev, m.False, latch);
    regs.s = m.LoopPhi(m.Bool, regs.s, prev, m.False, latch);
    regs.c = m.LoopPhi(m.Bool, regs.c, prev, m.False, latch);
    regs.o = m.LoopPhi(m.Bool, regs.o, prev, m.False, latch);

    const auto index = saved_.size();
    saved_.push_back(regs);
    m.Emit(Op::OpLoopMerge, leave, latch, spv::LoopControlMask::MaskNone);
    m.Emit(Op::OpBranch, body);
    m.Emit(Op::OpLabel, body);
    const auto outer = enclosing_;
    const auto first_exit = exits_.size();
    enclosing_ = {last, leave};
    Region(first, last, depth + 1u, true);
    enclosing_ = outer;
    if (Failed()) return;
    if (terminated) { Reject("control leaves loop"); return; }
    const auto& latch_node = nodes_[last];
    pc = latch_node.pc;
    op_ = latch_node.op;
    ins.raw = latch_node.raw;
    ++out.native_insns;
    const Id again = BranchTest(latch_node);
    if (exits_.size() != first_exit) exits_.push_back({m.current, last + 1u, regs});
    m.Emit(Op::OpBranchConditional, again, latch, leave);
    const auto& header = saved_[index];
    for (unsigned i = 0; i < 255u; ++i) {
        if (mask[i]) m.ClosePhi(header.r[i].id, regs.r[i].id);
        else if (regs.r[i].id != header.r[i].id) { Reject("untracked loop output"); return; }
    }
    for (unsigned i = 0; i < regs.p.size(); ++i) m.ClosePhi(header.p[i], regs.p[i]);
    m.ClosePhi(header.z, regs.z);
    m.ClosePhi(header.s, regs.s);
    m.ClosePhi(header.c, regs.c);
    m.ClosePhi(header.o, regs.o);
    saved_.pop_back();
    m.Emit(Op::OpLabel, latch);
    m.Emit(Op::OpBranch, loop);
    m.Emit(Op::OpLabel, leave);
    if (exits_.size() != first_exit) {
        const uint32_t join_idx = CollectExits(first_exit, last + 1u, depth);
        pc = join_idx; // used by Region to advance to join_idx
    } else {
        pc = last + 1u;
        if (again == m.True) {
            m.Emit(Op::OpUnreachable);
            terminated = true;
        }
    }
}

void MaxwellTranslator::Call(uint32_t at, unsigned depth) {
    const uint32_t target = nodes_[at].target_idx;
    if (target <= at || target >= nodes_.size()) {
        Reject("invalid call target");
        return;
    }
    for (uint32_t i = target; i < uint32_t(nodes_.size()); ++i) {
        if (!nodes_[i].reachable || nodes_[i].kind != CfgNode::Kind::Ret) continue;
        const auto caller = enclosing_;
        enclosing_ = {};
        Region(target, i, depth + 1u);
        enclosing_ = caller;
        if (Failed()) return;
        if (!Insn53{nodes_[i].raw}.BranchAlways()) { Reject("conditional return"); return; }
        ++out.native_insns;
        return;
    }
    Reject("unterminated call");
}

void MaxwellTranslator::Region(uint32_t first, uint32_t end, unsigned depth, bool loop_body) {
    if (depth > 128u) { Reject("control flow depth"); return; }
    for (uint32_t idx = first; idx < end && !Failed() && !terminated;) {
        const auto last = latches_.empty() ? 0u : latches_[idx];
        if (last && !(loop_body && idx == first)) {
            if (last >= end) { Reject("crossing loop"); return; }
            Loop(idx, last, depth);
            idx = pc;
            if (idx > end) { Reject("enclosing loop join"); return; }
            continue;
        }
        const auto& nd = nodes_[idx];
        if (!nd.reachable) {
            ++idx;
            continue;
        }
        pc = nd.pc;
        op_ = nd.op;
        ins.raw = nd.raw;
        ++out.native_insns;
        if (m.IdBound() >= 0x1fffff || m.CodeSize() >= (1u << 24)) {
            Reject("module size");
            return;
        }
        if (nd.kind == CfgNode::Kind::Branch || nd.kind == CfgNode::Kind::Jump) {
            const uint32_t target = nd.target_idx;
            if (enclosing_.leave && target > enclosing_.end) {
                Escape(target, nd);
                ++idx;
                continue;
            }
            if (target < idx && EarlierArm(idx, target, depth)) {
                ++idx;
                continue;
            }
            if (target < idx || target > end || target == idx) {
                Reject("nonlocal branch");
                return;
            }
            idx = Selection(idx, target, end, depth);
            continue;
        }
        if (nd.kind == CfgNode::Kind::IndexedBranch) {
            idx = IndexedBranch(idx, end, depth);
            continue;
        }
        if (nd.kind == CfgNode::Kind::Call) {
            Call(idx, depth);
            ++idx;
            continue;
        }
        Step(nd);
        ++idx;
    }
}


void MaxwellTranslator::Step(const CfgNode& node) {
    if (node.kind == CfgNode::Kind::Exit) {
        Return(m.True);
        return;
    }
    if (node.kind == CfgNode::Kind::CondExit) {
        Return(BranchTest(node));
        return;
    }
    guard = Predicate(ins.Guard());
    guard_key = (ins.Guard() & 8u) ? (Predicate(ins.Guard() & 7u) | 0x80000000u) : guard;
    if (guard == m.False) return;

    switch (op_) {
    case Op53::NOP:
    case Op53::DEPBAR:
    case Op53::SSY:
    case Op53::PBK:
    case Op53::PCNT:
    case Op53::PEXIT:
    case Op53::PLONGJMP:
    case Op53::PRET:
    case Op53::RAM:
    case Op53::SAM:
        break;
    case Op53::KIL: Discard(); break;

    case Op53::MOV_reg: Dest(Read(ins.Reg20())); break;
    case Op53::MOV_cbuf: Dest(Ubo(ins.CbufBank(), ins.CbufOffset())); break;
    case Op53::MOV_imm: Dest(Imm20U()); break;
    case Op53::MOV32I: Dest(Imm32U()); break;

    case Op53::SEL_reg: { const auto a = Read(ins.A()), b = Read(ins.Reg20()); const Id p = Predicate(ins.U<39, 4>()); Dest({m.Select(p, a.id, b.id), SelectBase(p, a, b)}); break; }
    case Op53::SEL_cbuf: { const auto a = Read(ins.A()), b = Ubo(ins.CbufBank(), ins.CbufOffset()); const Id p = Predicate(ins.U<39, 4>()); Dest({m.Select(p, a.id, b.id), SelectBase(p, a, b)}); break; }
    case Op53::SEL_imm: { const auto a = Read(ins.A()); const Value b{Imm20U()}; const Id p = Predicate(ins.U<39, 4>()); Dest({m.Select(p, a.id, b.id), SelectBase(p, a, b)}); break; }

    case Op53::S2R: Dest(SystemRegister(ins.Reg20())); break;
    case Op53::P2R_imm: {
        const uint32_t mask = Imm20Bits();
        const bool pr = !ins.Bit<40>();
        const unsigned count = pr ? 7u : 4u, off = ins.U<41, 2>() * 8u;
        Id val = And(Read(ins.A()).id, K(~(mask << off)));
        for (unsigned i = 0; i < count; ++i) {
            if (!(mask & (1u << i))) continue;
            const Id b = pr ? Predicate(i) : (i == 0 ? regs.z : i == 1 ? regs.s : i == 2 ? regs.c : regs.o);
            val = Or(val, m.Select(b, K(1u << (i + off)), zero));
        }
        Dest(val);
        break;
    }
    case Op53::R2P_reg:
    case Op53::R2P_cbuf:
    case Op53::R2P_imm: {
        const Id mask = (op_ == Op53::R2P_reg) ? Read(ins.Reg20()).id :
                          (op_ == Op53::R2P_cbuf) ? Ubo(ins.CbufBank(), ins.CbufOffset()).id : Imm20U();
        const Id src = Read(ins.A()).id;
        const bool pr = !ins.Bit<40>();
        const unsigned count = pr ? 7u : 4u, off = ins.U<41, 2>() * 8u;
        for (unsigned i = 0; i < count; ++i) {
            const Id bit = Test(And(src, K(1u << (off + i))));
            const Id en = Test(And(mask, K(1u << i)));
            if (pr) SetPred(i, m.Select(en, bit, Predicate(i)));
            else {
                Id& fl = (i == 0) ? regs.z : (i == 1) ? regs.s : (i == 2) ? regs.c : regs.o;
                fl = m.Select(guard, m.Select(en, bit, fl), fl);
            }
        }
        break;
    }
    case Op53::PSET: {
        const Id r1 = Combine(Predicate(ins.U<12, 4>()), ins.U<24, 2>(), Predicate(ins.U<29, 4>()));
        const Id r2 = Combine(r1, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
        const Id res = m.Select(r2, K(ins.Bit<44>() ? 0x3f800000u : UINT32_MAX), zero);
        Dest(res);
        if (ins.Bit<47>()) {
            const Id iz = m.Compare(Op::OpIEqual, res, zero);
            SetCC(iz, ins.Bit<44>() ? m.False : Inv(iz), m.False, m.False);
        }
        break;
    }
    case Op53::PSETP: {
        const Id pa = Predicate(ins.U<12, 4>()), pb = Predicate(ins.U<29, 4>()), pc_p = Predicate(ins.U<39, 4>());
        const unsigned b1 = ins.U<24, 2>(), b2 = ins.U<45, 2>();
        SetPred(ins.U<3, 3>(), Combine(Combine(pa, b1, pb), b2, pc_p));
        SetPred(ins.U<0, 3>(), Combine(Combine(Inv(pa), b1, pb), b2, pc_p));
        break;
    }
    case Op53::CSET: {
        const Id res = m.Select(Combine(EvalFlowTestExact(ins.U<8, 5>()), ins.U<45, 2>(), Predicate(ins.U<39, 4>())),
                                K(ins.Bit<44>() ? 0x3f800000u : UINT32_MAX), zero);
        Dest(res);
        if (ins.Bit<47>()) {
            const Id iz = m.Compare(Op::OpIEqual, res, zero);
            SetCC(iz, ins.Bit<44>() ? m.False : Inv(iz), m.False, m.False);
        }
        break;
    }
    case Op53::CSETP: {
        const Id cc_t = EvalFlowTestExact(ins.U<8, 5>());
        const Id rhs = Predicate(ins.U<39, 4>());
        const unsigned bop = ins.U<45, 2>();
        SetPred(ins.U<3, 3>(), Combine(cc_t, bop, rhs));
        SetPred(ins.U<0, 3>(), Combine(Inv(cc_t), bop, rhs));
        break;
    }

    // Float32
    case Op53::FADD_reg: ExecFadd(ToF(Read(ins.Reg20()).id), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<44>(), ins.U<39, 2>(), ins.Bit<46>(), ins.Bit<48>(), ins.Bit<49>(), ins.Bit<45>()); break;
    case Op53::FADD_cbuf: ExecFadd(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<44>(), ins.U<39, 2>(), ins.Bit<46>(), ins.Bit<48>(), ins.Bit<49>(), ins.Bit<45>()); break;
    case Op53::FADD_imm: ExecFadd(Imm20F(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<44>(), ins.U<39, 2>(), ins.Bit<46>(), ins.Bit<48>(), ins.Bit<49>(), ins.Bit<45>()); break;
    case Op53::FADD32I: ExecFadd(Imm32F(), false, ins.Bit<52>(), ins.Bit<55>(), 0u, ins.Bit<54>(), ins.Bit<56>(), ins.Bit<57>(), ins.Bit<53>()); break;

    case Op53::FMUL_reg: ExecFmul(ToF(Read(ins.Reg20()).id), ins.U<44, 2>(), ins.U<39, 2>(), ins.U<41, 3>(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<48>()); break;
    case Op53::FMUL_cbuf: ExecFmul(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ins.U<44, 2>(), ins.U<39, 2>(), ins.U<41, 3>(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<48>()); break;
    case Op53::FMUL_imm: ExecFmul(Imm20F(), ins.U<44, 2>(), ins.U<39, 2>(), ins.U<41, 3>(), ins.Bit<50>(), ins.Bit<47>(), ins.Bit<48>()); break;
    case Op53::FMUL32I: ExecFmul(Imm32F(), ins.U<53, 2>(), 0u, 0u, ins.Bit<55>(), ins.Bit<52>(), false); break;

    case Op53::FFMA_reg: ExecFfma(ToF(Read(ins.Reg20()).id), ToF(Read(ins.Reg39()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA_rc: ExecFfma(ToF(Read(ins.Reg39()).id), ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA_cr: ExecFfma(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ToF(Read(ins.Reg39()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA_imm: ExecFfma(Imm20F(), ToF(Read(ins.Reg39()).id), false, ins.Bit<48>(), ins.Bit<49>(), ins.Bit<50>(), ins.Bit<47>(), ins.U<53, 2>(), ins.U<51, 2>()); break;
    case Op53::FFMA32I: ExecFfma(Imm32F(), ToF(Read(ins.D()).id), ins.Bit<56>(), false, ins.Bit<57>(), ins.Bit<55>(), ins.Bit<52>(), ins.U<53, 2>(), 0u); break;

    case Op53::FMNMX_reg: ExecFmnmx(ToF(Read(ins.Reg20()).id)); break;
    case Op53::FMNMX_cbuf: ExecFmnmx(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FMNMX_imm: ExecFmnmx(Imm20F()); break;

    case Op53::FSET_reg: ExecFset(ToF(Read(ins.Reg20()).id)); break;
    case Op53::FSET_cbuf: ExecFset(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FSET_imm: ExecFset(Imm20F()); break;

    case Op53::FSETP_reg: ExecFsetp(ToF(Read(ins.Reg20()).id)); break;
    case Op53::FSETP_cbuf: ExecFsetp(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FSETP_imm: ExecFsetp(Imm20F()); break;

    case Op53::FCMP_reg: ExecFcmp(Read(ins.Reg20()).id, ToF(Read(ins.Reg39()).id)); break;
    case Op53::FCMP_rc: ExecFcmp(Read(ins.Reg39()).id, ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id)); break;
    case Op53::FCMP_cr: ExecFcmp(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ToF(Read(ins.Reg39()).id)); break;
    case Op53::FCMP_imm: ExecFcmp(ToU(Imm20F()), ToF(Read(ins.Reg39()).id)); break;

    case Op53::MUFU: ExecMufu(); break;
    case Op53::RRO_reg: Dest(ToU(AbsNegF32(ToF(Read(ins.Reg20()).id), ins.Bit<49>(), ins.Bit<45>()))); break;
    case Op53::RRO_cbuf: Dest(ToU(AbsNegF32(ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id), ins.Bit<49>(), ins.Bit<45>()))); break;
    case Op53::FSWZADD: ExecFswzadd(); break;

    // Half16x2
    case Op53::HADD2_reg: ExecHadd2(ins.U<49, 2>(), ins.Bit<39>(), ins.Bit<32>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), ins.Bit<30>(), ins.Bit<31>(), ins.U<28, 2>(), Read(ins.Reg20()).id); break;
    case Op53::HADD2_cbuf: ExecHadd2(ins.U<49, 2>(), ins.Bit<39>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), ins.Bit<54>(), ins.Bit<56>(), 1u, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::HADD2_imm: ExecHadd2(ins.U<49, 2>(), ins.Bit<39>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), false, false, 0u, K(HalfImm32(ins))); break;
    case Op53::HADD2_32I: ExecHadd2(0u, ins.Bit<55>(), ins.Bit<52>(), false, ins.Bit<56>(), ins.U<53, 2>(), false, false, 0u, Imm32U()); break;

    case Op53::HMUL2_reg: ExecHmul2(ins.U<49, 2>(), ins.Bit<32>(), ins.Bit<44>(), false, ins.U<47, 2>(), ins.Bit<30>(), ins.Bit<31>(), ins.U<28, 2>(), Read(ins.Reg20()).id, ins.U<39, 2>()); break;
    case Op53::HMUL2_cbuf: ExecHmul2(ins.U<49, 2>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), ins.Bit<54>(), false, 1u, Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.U<39, 2>()); break;
    case Op53::HMUL2_imm: ExecHmul2(ins.U<49, 2>(), ins.Bit<52>(), ins.Bit<44>(), ins.Bit<43>(), ins.U<47, 2>(), false, false, 0u, K(HalfImm32(ins)), ins.U<39, 2>()); break;
    case Op53::HMUL2_32I: ExecHmul2(0u, ins.Bit<52>(), false, false, ins.U<53, 2>(), false, false, 0u, Imm32U(), ins.U<55, 2>()); break;

    case Op53::HFMA2_reg: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), ins.Bit<31>(), ins.Bit<30>(), ins.U<28, 2>(), ins.U<35, 2>(), Read(ins.Reg20()).id, Read(ins.Reg39()).id, ins.Bit<32>(), ins.U<37, 2>()); break;
    case Op53::HFMA2_rc: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), ins.Bit<56>(), ins.Bit<51>(), ins.U<53, 2>(), 1u, Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<52>(), ins.U<57, 2>()); break;
    case Op53::HFMA2_cr: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), ins.Bit<56>(), ins.Bit<51>(), 1u, ins.U<53, 2>(), Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id, ins.Bit<52>(), ins.U<57, 2>()); break;
    case Op53::HFMA2_imm: ExecHfma2(ins.U<49, 2>(), ins.U<47, 2>(), false, ins.Bit<51>(), 0u, ins.U<53, 2>(), K(HalfImm32(ins)), Read(ins.Reg39()).id, ins.Bit<52>(), ins.U<57, 2>()); break;
    case Op53::HFMA2_32I: ExecHfma2(0u, ins.U<53, 2>(), false, ins.Bit<52>(), 0u, 0u, Imm32U(), Read(ins.D()).id, false, ins.U<55, 2>()); break;

    case Op53::HSET2_reg: ExecHset2(Read(ins.Reg20()).id, ins.Bit<49>(), ins.Bit<50>(), ins.Bit<31>(), ins.Bit<30>(), ins.U<35, 4>(), ins.U<28, 2>()); break;
    case Op53::HSET2_cbuf: ExecHset2(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<53>(), ins.Bit<54>(), ins.Bit<56>(), false, ins.U<49, 4>(), 1u); break;
    case Op53::HSET2_imm: ExecHset2(K(HalfImm32(ins)), ins.Bit<53>(), ins.Bit<54>(), false, false, ins.U<49, 4>(), 0u); break;

    case Op53::HSETP2_reg: ExecHsetp2(Read(ins.Reg20()).id, ins.Bit<31>(), ins.Bit<30>(), ins.U<28, 2>(), ins.U<35, 4>(), ins.Bit<49>()); break;
    case Op53::HSETP2_cbuf: ExecHsetp2(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<56>(), ins.Bit<54>(), 1u, ins.U<49, 4>(), ins.Bit<53>()); break;
    case Op53::HSETP2_imm: ExecHsetp2(K(HalfImm32(ins)), false, false, 0u, ins.U<49, 4>(), ins.Bit<53>()); break;

    // Double
    case Op53::DADD_reg: ExecDadd(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DADD_cbuf: ExecDadd(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DADD_imm: ExecDadd(Imm20D()); break;
    case Op53::DMUL_reg: ExecDmul(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DMUL_cbuf: ExecDmul(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DMUL_imm: ExecDmul(Imm20D()); break;
    case Op53::DFMA_reg: ExecDfma(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id)), m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id))); break;
    case Op53::DFMA_rc: ExecDfma(m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id)), m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DFMA_cr: ExecDfma(m.Cast(m.F64(), PackedCbuf().id), m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id))); break;
    case Op53::DFMA_imm: ExecDfma(Imm20D(), m.Cast(m.F64(), Pair(Read(ins.Reg39()).id, Read(ins.Reg39() + 1u).id))); break;
    case Op53::DMNMX_reg: ExecDmnmx(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DMNMX_cbuf: ExecDmnmx(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DMNMX_imm: ExecDmnmx(Imm20D()); break;
    case Op53::DSET_reg: ExecDset(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DSET_cbuf: ExecDset(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DSET_imm: ExecDset(Imm20D()); break;
    case Op53::DSETP_reg: ExecDsetp(m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id))); break;
    case Op53::DSETP_cbuf: ExecDsetp(m.Cast(m.F64(), PackedCbuf().id)); break;
    case Op53::DSETP_imm: ExecDsetp(Imm20D()); break;

    // Conversions
    case Op53::F2F_reg:
    case Op53::F2F_cbuf:
    case Op53::F2F_imm: {
        const unsigned sf = ins.U<10, 2>(), df = ins.U<8, 2>();
        Id sa = 0;
        if (op_ == Op53::F2F_reg) {
            sa = sf == 1u ? HalfWord(Read(ins.Reg20()).id, ins.Bit<41>()) :
                 sf == 3u ? m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id)) :
                            ToF(Read(ins.Reg20()).id);
        } else if (op_ == Op53::F2F_cbuf) {
            sa = sf == 1u ? HalfWord(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<41>()) :
                 sf == 3u ? m.Cast(m.F64(), PackedCbuf().id) :
                            ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id);
        } else {
            sa = sf == 1u ? HalfWord(K((ins.U<20, 16>() << 16) | ins.U<20, 16>()), !ins.Bit<41>()) :
                 sf == 3u ? Imm20D() : Imm20F();
        }
        ExecF2f(sa, sf, df, ins.Bit<49>(), ins.Bit<45>(), ins.Bit<44>(), ins.Bit<50>(), ins.U<39, 4>());
        break;
    }
    case Op53::F2I_reg: {
        const unsigned sf = ins.U<10, 2>();
        const Id sa = sf == 1u ? HalfWord(Read(ins.Reg20()).id, ins.Bit<41>()) :
                      sf == 3u ? m.Cast(m.F64(), Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id)) :
                                 ToF(Read(ins.Reg20()).id);
        ExecF2i(sa, sf);
        break;
    }
    case Op53::F2I_cbuf: {
        const unsigned sf = ins.U<10, 2>();
        const Id sa = sf == 1u ? HalfWord(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<41>()) :
                      sf == 3u ? m.Cast(m.F64(), PackedCbuf().id) :
                                 ToF(Ubo(ins.CbufBank(), ins.CbufOffset()).id);
        ExecF2i(sa, sf);
        break;
    }
    case Op53::I2F_reg: {
        const bool is64 = ins.U<10, 2>() == 3u;
        ExecI2f(is64 ? Pair(Read(ins.Reg20()).id, Read(ins.Reg20() + 1u).id) : Read(ins.Reg20()).id, is64);
        break;
    }
    case Op53::I2F_cbuf: {
        const bool is64 = ins.U<10, 2>() == 3u;
        ExecI2f(is64 ? PackedCbuf().id : Ubo(ins.CbufBank(), ins.CbufOffset()).id, is64);
        break;
    }
    case Op53::I2F_imm: {
        const bool is64 = ins.U<10, 2>() == 3u;
        ExecI2f(is64 ? Pair(zero, Imm20U()) : Imm20U(), is64);
        break;
    }
    case Op53::I2I_reg: ExecI2i(Read(ins.Reg20()).id); break;
    case Op53::I2I_cbuf: ExecI2i(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::I2I_imm: ExecI2i(Imm20U()); break;

    // Integer / Logic / Shift / Bitfield / Video
    case Op53::IADD_reg: { const bool po = ins.U<48, 2>() == 3u; Value b = Read(ins.Reg20()); if (!po && ins.Bit<48>()) b = {Neg(b.id)}; ExecIadd(b, ins.Bit<49>(), po, ins.Bit<50>(), ins.Bit<43>(), ins.Bit<47>()); break; }
    case Op53::IADD_cbuf: { const bool po = ins.U<48, 2>() == 3u; Value b = Ubo(ins.CbufBank(), ins.CbufOffset()); if (!po && ins.Bit<48>()) b = {Neg(b.id)}; ExecIadd(b, ins.Bit<49>(), po, ins.Bit<50>(), ins.Bit<43>(), ins.Bit<47>()); break; }
    case Op53::IADD_imm: { const bool po = ins.U<48, 2>() == 3u; Value b{Imm20U()}; if (!po && ins.Bit<48>()) b = {Neg(b.id)}; ExecIadd(b, ins.Bit<49>(), po, ins.Bit<50>(), ins.Bit<43>(), ins.Bit<47>()); break; }
    case Op53::IADD32I: { const bool po = ins.U<55, 2>() == 3u; ExecIadd({Imm32U()}, !po && ins.Bit<56>(), po, ins.Bit<54>(), ins.Bit<53>(), ins.Bit<52>()); break; }

    case Op53::IADD3_reg: {
        auto half = [&](Id v, unsigned h) -> Id {
            if (h == 1u) return m.Expr(m.U32, Op::OpBitFieldUExtract, v, zero, K(16));
            if (h == 2u) return m.Expr(m.U32, Op::OpBitFieldUExtract, v, K(16), K(16));
            return v;
        };
        const unsigned ha = ins.U<35, 2>(), hb = ins.U<33, 2>(), hc = ins.U<31, 2>();
        const Value b = Read(ins.Reg20()), c = Read(ins.Reg39());
        ExecIadd3(half(Read(ins.A()).id, ha), {half(b.id, hb), hb ? Value::None : b.source},
                  {half(c.id, hc), hc ? Value::None : c.source}, ins.U<37, 2>());
        break;
    }
    case Op53::IADD3_cbuf: ExecIadd3(Read(ins.A()).id, Ubo(ins.CbufBank(), ins.CbufOffset()), Read(ins.Reg39()), 0u); break;
    case Op53::IADD3_imm: ExecIadd3(Read(ins.A()).id, {Imm20U()}, Read(ins.Reg39()), 0u); break;

    case Op53::ISCADD_reg: ExecIscadd(Read(ins.Reg20()), ins.Bit<47>(), ins.Bit<49>(), ins.Bit<48>(), ins.U<39, 5>()); break;
    case Op53::ISCADD_cbuf: ExecIscadd(Ubo(ins.CbufBank(), ins.CbufOffset()), ins.Bit<47>(), ins.Bit<49>(), ins.Bit<48>(), ins.U<39, 5>()); break;
    case Op53::ISCADD_imm: ExecIscadd({Imm20U()}, ins.Bit<47>(), ins.Bit<49>(), ins.Bit<48>(), ins.U<39, 5>()); break;
    case Op53::ISCADD32I: ExecIscadd({Imm32U()}, ins.Bit<52>(), false, false, ins.U<53, 5>()); break;

    case Op53::XMAD_reg: ExecXmad(Read(ins.Reg20()), Read(ins.Reg39()), ins.U<50, 3>(), ins.Bit<35>(), ins.Bit<36>(), ins.Bit<37>(), ins.Bit<38>()); break;
    case Op53::XMAD_rc: ExecXmad(Read(ins.Reg39()), Ubo(ins.CbufBank(), ins.CbufOffset()), ins.U<50, 2>(), ins.Bit<52>(), false, false, ins.Bit<54>()); break;
    case Op53::XMAD_cr: ExecXmad(Ubo(ins.CbufBank(), ins.CbufOffset()), Read(ins.Reg39()), ins.U<50, 2>(), ins.Bit<52>(), ins.Bit<55>(), ins.Bit<56>(), ins.Bit<54>()); break;
    case Op53::XMAD_imm: ExecXmad({K(ins.U<20, 16>())}, Read(ins.Reg39()), ins.U<50, 3>(), false, ins.Bit<36>(), ins.Bit<37>(), ins.Bit<38>()); break;

    case Op53::IMNMX_reg: ExecImnmx(Read(ins.Reg20()).id); break;
    case Op53::IMNMX_cbuf: ExecImnmx(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::IMNMX_imm: ExecImnmx(Imm20U()); break;

    case Op53::ISET_reg: ExecIset(Read(ins.Reg20()).id); break;
    case Op53::ISET_cbuf: ExecIset(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::ISET_imm: ExecIset(Imm20U()); break;

    case Op53::ISETP_reg: ExecIsetp(Read(ins.Reg20()).id); break;
    case Op53::ISETP_cbuf: ExecIsetp(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::ISETP_imm: ExecIsetp(Imm20U()); break;

    case Op53::ICMP_reg: ExecIcmp(Read(ins.Reg20()).id, Read(ins.Reg39()).id); break;
    case Op53::ICMP_rc: ExecIcmp(Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::ICMP_cr: ExecIcmp(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id); break;
    case Op53::ICMP_imm: ExecIcmp(Imm20U(), Read(ins.Reg39()).id); break;

    case Op53::LEA_lo_reg: ExecLeaLo(Read(ins.Reg20())); break;
    case Op53::LEA_lo_cbuf: ExecLeaLo(Ubo(ins.CbufBank(), ins.CbufOffset())); break;
    case Op53::LEA_lo_imm: ExecLeaLo({Imm20U()}); break;
    case Op53::LEA_hi_reg: ExecLeaHi(Read(ins.Reg20()), Read(ins.Reg39()).id, ins.U<28, 5>(), ins.Bit<37>(), ins.Bit<38>()); break;
    case Op53::LEA_hi_cbuf: ExecLeaHi(Ubo(ins.CbufBank(), ins.CbufOffset()), Read(ins.Reg39()).id, ins.U<51, 5>(), ins.Bit<56>(), ins.Bit<57>()); break;

    case Op53::LOP_reg: ExecLop(Read(ins.Reg20()).id, ins.Bit<43>(), ins.Bit<47>(), ins.Bit<39>(), ins.Bit<40>(), ins.U<41, 2>(), int(ins.U<44, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP_cbuf: ExecLop(Ubo(ins.CbufBank(), ins.CbufOffset()).id, ins.Bit<43>(), ins.Bit<47>(), ins.Bit<39>(), ins.Bit<40>(), ins.U<41, 2>(), int(ins.U<44, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP_imm: ExecLop(Imm20U(), ins.Bit<43>(), ins.Bit<47>(), ins.Bit<39>(), ins.Bit<40>(), ins.U<41, 2>(), int(ins.U<44, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP32I: ExecLop(Imm32U(), ins.Bit<57>(), ins.Bit<52>(), ins.Bit<55>(), ins.Bit<56>(), ins.U<53, 2>(), -1, 7u); break;

    case Op53::LOP3_reg: ExecLop3(Read(ins.Reg20()).id, Read(ins.Reg39()).id, ins.U<28, 8>(), int(ins.U<36, 2>()), ins.U<48, 3>()); break;
    case Op53::LOP3_cbuf: ExecLop3(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id, ins.U<48, 8>(), -1, 7u); break;
    case Op53::LOP3_imm: ExecLop3(Imm20U(), Read(ins.Reg39()).id, ins.U<48, 8>(), -1, 7u); break;

    case Op53::SHL_reg: ExecShl(Read(ins.Reg20()).id); break;
    case Op53::SHL_cbuf: ExecShl(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::SHL_imm: ExecShl(Imm20U()); break;

    case Op53::SHR_reg: ExecShr(Read(ins.Reg20()).id); break;
    case Op53::SHR_cbuf: ExecShr(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::SHR_imm: ExecShr(Imm20U()); break;

    case Op53::SHF_l_reg: ExecShf(Read(ins.Reg20()).id, Read(ins.Reg39()).id, false); break;
    case Op53::SHF_l_imm: ExecShf(Imm20U(), Read(ins.Reg39()).id, false); break;
    case Op53::SHF_r_reg: ExecShf(Read(ins.Reg20()).id, Read(ins.Reg39()).id, true); break;
    case Op53::SHF_r_imm: ExecShf(Imm20U(), Read(ins.Reg39()).id, true); break;

    case Op53::BFE_reg: ExecBfe(Read(ins.Reg20()).id); break;
    case Op53::BFE_cbuf: ExecBfe(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::BFE_imm: ExecBfe(Imm20U()); break;

    case Op53::BFI_reg: ExecBfi(Read(ins.Reg20()).id, Read(ins.Reg39()).id); break;
    case Op53::BFI_rc: ExecBfi(Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::BFI_cr: ExecBfi(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id); break;
    case Op53::BFI_imm: ExecBfi(Imm20U(), Read(ins.Reg39()).id); break;

    case Op53::FLO_reg: ExecFlo(Read(ins.Reg20()).id); break;
    case Op53::FLO_cbuf: ExecFlo(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::FLO_imm: ExecFlo(Imm20U()); break;

    case Op53::POPC_reg: { const Id s = Read(ins.Reg20()).id; Dest(m.Unary(Op::OpBitCount, ins.Bit<40>() ? Not(s) : s)); break; }
    case Op53::POPC_cbuf: { const Id s = Ubo(ins.CbufBank(), ins.CbufOffset()).id; Dest(m.Unary(Op::OpBitCount, ins.Bit<40>() ? Not(s) : s)); break; }
    case Op53::POPC_imm: { const Id s = Imm20U(); Dest(m.Unary(Op::OpBitCount, ins.Bit<40>() ? Not(s) : s)); break; }

    case Op53::PRMT_reg: ExecPrmt(Read(ins.Reg20()).id, Read(ins.Reg39()).id); break;
    case Op53::PRMT_rc: ExecPrmt(Read(ins.Reg39()).id, Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::PRMT_cr: ExecPrmt(Ubo(ins.CbufBank(), ins.CbufOffset()).id, Read(ins.Reg39()).id); break;
    case Op53::PRMT_imm: ExecPrmt(Imm20U(), Read(ins.Reg39()).id); break;

    case Op53::VMAD: ExecVmad(); break;
    case Op53::VMNMX: ExecVmnmx(); break;
    case Op53::VSETP: ExecVsetp(); break;

    // Attributes / GS / Fragment
    case Op53::AL2P:
        if (ins.U<47, 2>() != 0u) Reject("AL2P size");
        else Dest(Plus(Read(ins.A()).id, K(uint32_t(ins.I<20, 11>()))));
        break;
    case Op53::ALD: ExecAldAst(false); break;
    case Op53::AST: ExecAldAst(true); break;
    case Op53::IPA: ExecIpa(); break;
    case Op53::ISBERD: ExecIsberd(); break;
    case Op53::OUT_reg: ExecOut(Read(ins.Reg20()).id); break;
    case Op53::OUT_cbuf: ExecOut(Ubo(ins.CbufBank(), ins.CbufOffset()).id); break;
    case Op53::OUT_imm: ExecOut(Imm20U()); break;
    case Op53::PIXLD: ExecPixld(); break;

    // Memory / Atomics
    case Op53::LDC: ExecLdc(); break;
    case Op53::LDG: ExecMemory(false, Storage::StorageBuffer); break;
    case Op53::STG: ExecMemory(true, Storage::StorageBuffer); break;
    case Op53::LDL: ExecMemory(false, Storage::Function); break;
    case Op53::STL: ExecMemory(true, Storage::Function); break;
    case Op53::LDS: ExecMemory(false, Storage::Workgroup); break;
    case Op53::STS: ExecMemory(true, Storage::Workgroup); break;
    case Op53::ATOM: ExecAtom(false, false, false); break;
    case Op53::ATOM_cas: ExecAtom(false, true, false); break;
    case Op53::ATOMS: ExecAtom(true, false, false); break;
    case Op53::ATOMS_cas: ExecAtom(true, true, false); break;
    case Op53::RED: ExecAtom(false, false, true); break;

    // Texture / Surface
    case Op53::TEXS: ExecTexs(); break;
    case Op53::TLDS: ExecTlds(); break;
    case Op53::TLD4S: ExecTld4s(); break;
    case Op53::TEX: ExecTex(false); break;
    case Op53::TEX_b: ExecTex(true); break;
    case Op53::TLD: ExecTld(false); break;
    case Op53::TLD_b: ExecTld(true); break;
    case Op53::TLD4: ExecTld4(false); break;
    case Op53::TLD4_b: ExecTld4(true); break;
    case Op53::TXD: ExecTxd(false); break;
    case Op53::TXD_b: ExecTxd(true); break;
    case Op53::TXQ: ExecTxq(false); break;
    case Op53::TXQ_b: ExecTxq(true); break;
    case Op53::TMML: ExecTmml(false); break;
    case Op53::TMML_b: ExecTmml(true); break;
    case Op53::SULD: ExecSurface(false); break;
    case Op53::SUST: ExecSurface(true); break;
    case Op53::SUATOM: ExecSurfaceAtomic(false); break;
    case Op53::SURED: ExecSurfaceAtomic(true); break;

    // Warp / Barriers
    case Op53::SHFL: ExecShfl(); break;
    case Op53::VOTE: ExecVote(); break;
    case Op53::VOTE_vtg: break;
    case Op53::BAR: ExecBar(); break;
    case Op53::MEMBAR: ExecMembar(); break;

    default:
        Reject("unimplemented SM53 instruction");
        break;
    }
}

Switch2SpirvOutput MaxwellTranslator::RunGraphics() {
    auto view = input_.program;
    if (!view.Valid() || view.isa != ProgramIsa::Maxwell || !input_.abi.Compatible()) {
        Reject("graphics source or layout");
        return std::move(out);
    }
    std::memcpy(io.header.data(), view.bytes, 80);
    code_ = view.bytes + 80;
    code_size_ = Word(std::min<size_t>(view.size - 80u, 1u << 20));

    Model model;
    switch (Stage()) {
    case ProgramStage::Fragment:
        model = Model::Fragment;
        m.Execution(Mode::OriginUpperLeft);
        std::copy_n(io.header.begin() + 6, 8, link_.interpolation.begin());
        break;
    case ProgramStage::Vertex:
    case ProgramStage::VertexA:
        model = Model::Vertex;
        break;
    case ProgramStage::Geometry:
        model = Model::Geometry;
        GeometryModes();
        break;
    case ProgramStage::TessControl:
        model = Model::TessellationControl;
        TessModes();
        break;
    case ProgramStage::TessEvaluation:
        model = Model::TessellationEvaluation;
        TessModes();
        break;
    default:
        Reject("graphics stage");
        return std::move(out);
    }
    if (model == Model::Vertex && link_.raster_source && input_.env && !input_.env->topology) {
        const float size = input_.env->point_size;
        io.point = m.Builtin(Builtin::PointSize, m.F32, Storage::Output);
        m.InitialStore(io.point, m.Real(size > 0.0f ? size : 1.0f));
    }

    if (!Failed() && BuildCfg()) {
        Plan();
        if (!Failed()) Region(0, Word(nodes_.size()), 0);
        if (!Failed() && !terminated) Reject("incomplete graphics control flow");
    }
    if (!Failed() && link_.raster_source && Stage() != ProgramStage::Fragment &&
        input_.env && input_.env->has_xfb) {
        Feedback();
    }
    if (model == Model::Fragment) {
        for (unsigned i = 0; i < io.centroid.size(); ++i) {
            if (io.centroid[i]) {
                m.Decorate(io.interpolants[i], io.sample_id ? Decoration::Sample : Decoration::Centroid);
            }
        }
    }
    if (!Failed()) FinishResources();
    if (!Failed()) {
        if (link_.producer && link_.raster_source && Stage() != ProgramStage::Fragment) {
            link_.producer->fill(0);
            for (unsigned i = 0; i < io.varying_out.size(); ++i)
                if (io.varying_out[i]) (*link_.producer)[i / 32u] |= 1u << (i % 32u);
        }
        out.spirv = m.Assemble(model);
        out.ok = true;
    }
    return std::move(out);
}

Switch2SpirvOutput MaxwellTranslator::RunCompute() {
    const auto& view = input_.program;
    if (!view.Valid() || view.isa != ProgramIsa::Maxwell ||
        view.stage != ProgramStage::Compute || !input_.abi.Compatible()) {
        Reject("compute source or layout");
        return std::move(out);
    }
    constexpr uint32_t fallback[]{64u, 1u, 1u};
    const auto* wg = input_.env ? input_.env->workgroup_size : fallback;
    uint32_t lanes = 1u;
    for (unsigned i = 0; i < 3u; ++i) {
        if (!wg[i] || wg[i] > 1024u / lanes) {
            Reject("invalid local size");
            return std::move(out);
        }
        lanes *= wg[i];
    }
    m.Execution(Mode::LocalSize, wg[0], wg[1], wg[2]);
    code_ = view.bytes;
    code_size_ = Word(std::min<size_t>(view.size, 1u << 20));

    if (BuildCfg()) {
        Plan();
        if (!Failed()) Region(0, Word(nodes_.size()), 0);
        if (!Failed() && !terminated) Reject("incomplete compute control flow");
    }
    if (!Failed()) FinishResources();
    if (!Failed()) {
        out.spirv = m.Assemble(Model::GLCompute);
        out.ok = true;
    }
    return std::move(out);
}


} // namespace maxwell_detail

using maxwell_detail::MaxwellTranslator;

Switch2SpirvOutput CompileMaxwellStage(const CompileInput& source, const StageLink& link) {
    return MaxwellTranslator(source, link).RunGraphics();
}

Switch2SpirvOutput CompileMaxwellCompute(const CompileInput& source) {
    return MaxwellTranslator(source, {}).RunCompute();
}

} // namespace mariachii::shader::native
