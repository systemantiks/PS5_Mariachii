// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "shader/native/maxwell_internal.h"

namespace mariachii::shader::native::maxwell_detail {

// -----------------------------------------------------------------------------
// Float / Half / Double / Conversion Helpers
// -----------------------------------------------------------------------------
Id MaxwellTranslator::Flush(Id v) {
    if (m.Flushed(v) == v) return v;
    const Id bits = ToU(v);
    if (const Id cached = m.Flushed(bits)) return ToF(cached);
    const Id tiny = m.Compare(Op::OpULessThan, And(bits, K(0x7fffffffu)), K(0x00800000u));
    const Id result = m.Select(tiny, And(bits, K(0x80000000u)), bits);
    m.MarkFlushed(bits, result);
    return ToF(result);
}

Id MaxwellTranslator::ClampUnit(Id v) {
    const auto nan = m.Expr(m.Bool, Op::OpIsNan, v);
    const Id z = m.Real(0.0f);
    return m.Select(nan, z, m.Ext(m.F32, GLSLstd450FClamp, v, z, m.Real(1.0f)));
}

Id MaxwellTranslator::Ordered(Id a, Id b, unsigned cmp) {
    switch (cmp) {
    case 0: return m.False;
    case 7: return Inv(Ordered(a, b, 8u));
    case 8: return Combine(m.Expr(m.Bool, Op::OpIsNan, a), 1, m.Expr(m.Bool, Op::OpIsNan, b));
    case 15: return m.True;
    default: break;
    }
    if (m.Known(b) && !(m.Bits(b) & 0x7fffffffu) && m.Type(a) == m.F32) {
        const Id bits = ToU(a);
        const Id mag = And(bits, K(0x7fffffffu));
        const Id neg = m.Compare(Op::OpSLessThan, ToI(bits), ToI(zero));
        const Id nan = m.Compare(Op::OpUGreaterThan, mag, K(0x7f800000u));
        const Id nz = Test(mag);
        Id answer;
        switch (cmp & 7u) {
        case 1: answer = Combine(neg, 0, nz); break;
        case 2: answer = Inv(nz); break;
        case 3: answer = Combine(neg, 1, Inv(nz)); break;
        case 4: answer = Combine(Inv(neg), 0, nz); break;
        case 5: answer = nz; break;
        default: answer = Inv(Combine(neg, 0, nz)); break;
        }
        return m.Select(nan, (cmp & 8u) ? m.True : m.False, answer);
    }
    constexpr Op ops[2][6]{
        {Op::OpFOrdLessThan, Op::OpFOrdEqual, Op::OpFOrdLessThanEqual,
         Op::OpFOrdGreaterThan, Op::OpFOrdNotEqual, Op::OpFOrdGreaterThanEqual},
        {Op::OpFUnordLessThan, Op::OpFUnordEqual, Op::OpFUnordLessThanEqual,
         Op::OpFUnordGreaterThan, Op::OpFUnordNotEqual, Op::OpFUnordGreaterThanEqual}
    };
    return m.Compare(ops[cmp >> 3][(cmp & 7u) - 1u], a, b);
}

Id MaxwellTranslator::HalfWord(Id bits, bool high) {
    const auto halves = m.Cast(m.Vector(m.F16(), 2), bits);
    return m.Expr(m.F32, Op::OpFConvert, m.Extract(m.F16(), halves, high ? 1u : 0u));
}

Id MaxwellTranslator::PackHalf(Id low, Id high, unsigned round) {
    if (!round) {
        const auto pair = m.Expr(m.Vector(m.F32, 2), Op::OpCompositeConstruct, low, high);
        return ToU(m.Expr(m.Vector(m.F16(), 2), Op::OpFConvert, pair));
    }
    auto encode = [&](Id value) {
        const Id bits = ToU(value);
        const Id mag = And(bits, K(0x7fffffffu));
        const Id sign = And(Shr(bits, K(16)), K(0x8000u));
        const Id normal = m.Compare(Op::OpUGreaterThanEqual, mag, K(0x38800000u));
        const Id biased = Minus(Shr(mag, K(13)), K(112u << 10));
        const Id exponent = Shr(mag, K(23));
        const Id shift = m.Ext(m.U32, GLSLstd450UMin, Minus(K(126), exponent), K(24));
        const Id mantissa = Or(And(mag, K(0x7fffffu)), K(0x800000u));
        const Id denorm = Shr(mantissa, shift);
        Id magnitude = m.Ext(m.U32, GLSLstd450UMin, m.Select(normal, biased, denorm), K(0x7bffu));
        if (round != 3u) {
            const Id lost = And(m.Select(normal, mag, mantissa),
                                m.Select(normal, K(8191), Minus(Shl(one, shift), one)));
            const Id beyond = m.Compare(Op::OpUGreaterThan, mag, K(0x477fe000u));
            const Id up = round == 1u ? Test(sign) : Inv(Test(sign));
            const Id inexact = Combine(beyond, 1, Combine(Test(mag), 0, Test(lost)));
            magnitude = Plus(magnitude, Flag(Combine(up, 0, inexact)));
        }
        const Id inf = K(0x7f800000u);
        const Id result = Or(sign, m.Select(m.Compare(Op::OpIEqual, mag, inf), K(0x7c00u), magnitude));
        return m.Select(m.Compare(Op::OpUGreaterThan, mag, inf), K(0x7fffu), result);
    };
    return Or(encode(low), Shl(encode(high), K(16)));
}

Id MaxwellTranslator::RoundIntegral(Id v, unsigned round) {
    constexpr GLSLstd450 ops[]{GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
    return m.Ext(m.F32, ops[round & 3u], v);
}

Id MaxwellTranslator::Directed(Id exact, unsigned round, Id tail) {
    const Id value = m.Precise(m.Expr(m.F32, Op::OpFConvert, exact));
    if (!round) return value;
    const Id back = m.Precise(m.Expr(m.F64(), Op::OpFConvert, value));
    const Id negative = m.Compare(Op::OpSLessThan, ToI(value), ToI(zero));
    Id high = m.Compare(Op::OpFOrdGreaterThan, back, exact);
    Id low = m.Compare(Op::OpFOrdLessThan, back, exact);
    if (tail) {
        const Id tie = m.Compare(Op::OpFOrdEqual, back, exact);
        const Id z = m.Bits64(m.F64(), 0);
        high = m.Select(tie, m.Compare(Op::OpFOrdLessThan, tail, z), high);
        low = m.Select(tie, m.Compare(Op::OpFOrdGreaterThan, tail, z), low);
    }
    const Id step = m.Select(negative, K(UINT32_MAX), one);
    const Id adjustment = round == 1u ? m.Select(high, Neg(step), zero) :
                          round == 2u ? m.Select(low, step, zero) :
                          m.Select(m.Select(negative, low, high), K(UINT32_MAX), zero);
    return ToF(Plus(ToU(value), adjustment));
}

Id MaxwellTranslator::DirectedSum(Id lhs, Id rhs, unsigned round) {
    const auto diff = [&](Id x, Id y) { return m.Precise(m.Binary(Op::OpFSub, x, y)); };
    const Id sum = m.Precise(m.Binary(Op::OpFAdd, lhs, rhs));
    const Id b = diff(sum, lhs);
    const Id a = diff(sum, b);
    const Id tail = m.Precise(m.Binary(Op::OpFAdd, diff(lhs, a), diff(rhs, b)));
    const Id rounded = Directed(sum, round, tail);
    if (round != 1u) return rounded;
    const Id z = m.Bits64(m.F64(), 0);
    const Id both = Or(ToU(m.Expr(m.F32, Op::OpFConvert, lhs)), ToU(m.Expr(m.F32, Op::OpFConvert, rhs)));
    const Id signed_zero = And(both, K(0x80000000u));
    return m.Select(m.Compare(Op::OpFOrdEqual, sum, z), ToF(signed_zero), rounded);
}

Id MaxwellTranslator::FromInteger(Id bits, bool sign, unsigned round) {
    if (round) {
        const auto mag = sign ? ToU(m.Ext(m.S32, GLSLstd450SAbs, ToI(bits))) : bits;
        const auto msb = ToU(m.Ext(m.S32, GLSLstd450FindUMsb, mag));
        const auto shift = ToU(m.Ext(m.S32, GLSLstd450SMax, ToI(Minus(msb, K(23))), ToI(zero)));
        const auto clean = And(mag, Shl(K(UINT32_MAX), shift));
        const auto sign_bit = sign ? And(bits, K(0x80000000u)) : zero;
        Id result = ToU(m.Expr(m.F32, Op::OpConvertUToF, clean));
        if (round != 3u) {
            const auto away = round == 1u ? Test(sign_bit) : Inv(Test(sign_bit));
            result = Plus(result, Flag(Combine(away, 0, m.Compare(Op::OpINotEqual, mag, clean))));
        }
        return ToF(Or(result, sign_bit));
    }
    return sign ? m.Expr(m.F32, Op::OpConvertSToF, ToI(bits)) : m.Expr(m.F32, Op::OpConvertUToF, bits);
}

Id MaxwellTranslator::ToInteger(Id v, bool sign, unsigned width, unsigned round, bool nan_zero) {
    const Id value = RoundIntegral(v, round);
    const auto top = width - unsigned(sign);
    const auto limit = uint64_t(1) << top;
    const auto lo = sign ? uint32_t(0 - limit) : 0u;
    const auto hi = uint32_t(limit - 1u);
    const Id low = m.Compare(Op::OpFOrdLessThanEqual, value, m.Real(sign ? -float(limit) : 0.0f));
    const Id high = m.Compare(Op::OpFOrdGreaterThanEqual, value, m.Real(float(limit)));
    const Id nan = m.Expr(m.Bool, Op::OpIsNan, value);
    const Id safe = m.Select(Combine(Combine(low, 1, high), 1, nan), m.Real(0.0f), value);
    const Id raw = sign ? ToU(m.Expr(m.S32, Op::OpConvertFToS, safe)) : m.Expr(m.U32, Op::OpConvertFToU, safe);
    return m.Select(nan, K(nan_zero ? 0u : (1u << (width - 1u))),
                    m.Select(low, K(lo), m.Select(high, K(hi), raw)));
}


// -----------------------------------------------------------------------------
// Float32 / Half16x2 / Float64 / Conversion Translators
// -----------------------------------------------------------------------------
void MaxwellTranslator::ExecFadd(Id src_b, bool sat, bool cc, bool ftz, unsigned round,
                                 bool abs_a, bool neg_a, bool abs_b, bool neg_b) {
    if (cc) { Reject("FADD CC"); return; }
    Id a = AbsNegF32(ToF(Read(ins.A()).id), abs_a, neg_a);
    Id b = AbsNegF32(src_b, abs_b, neg_b);
    if (ftz) { a = Flush(a); b = Flush(b); }
    Id res = round ? DirectedSum(m.Precise(m.Expr(m.F64(), Op::OpFConvert, a)),
                                 m.Precise(m.Expr(m.F64(), Op::OpFConvert, b)), round)
                   : m.Precise(m.Binary(Op::OpFAdd, a, b));
    if (ftz) res = Flush(res);
    if (sat) res = ClampUnit(res);
    Dest(ToU(res));
}

void MaxwellTranslator::ExecFmul(Id src_b, unsigned fmz, unsigned round, unsigned scale,
                                 bool sat, bool cc, bool neg_b) {
    if (cc || fmz == 3u || scale == 7u) { Reject("FMUL mode"); return; }
    static constexpr float kScales[]{1.0f, 0.5f, 0.25f, 0.125f, 8.0f, 4.0f, 2.0f};
    const bool ftz = fmz != 0u;
    Id a = ToF(Read(ins.A()).id), b = AbsNegF32(src_b, false, neg_b);
    if (ftz) { a = Flush(a); b = Flush(b); }
    if (scale == 0u && (round == 0u || round == 3u) && !io.w.empty() && !io.numerators.empty()) {
        const Id xa = ToF(Read(ins.A()).id), xb = AbsNegF32(src_b, false, neg_b);
        for (auto [w, cen] : io.w) {
            if (xa != w && xb != w) continue;
            for (auto term : io.numerators) {
                if (term.id != (xa == w ? xb : xa) || term.centroid != cen) continue;
                Id res = ftz ? Flush(term.interpolated) : term.interpolated;
                if (sat) res = ClampUnit(res);
                Dest(ToU(res));
                return;
            }
        }
    }
    if (scale) a = m.Precise(m.Binary(Op::OpFMul, a, m.Real(kScales[scale])));
    if (fmz == 2u) {
        const auto tiny = [&](Id v) { return m.Compare(Op::OpULessThan, And(ToU(v), K(0x7fffffffu)), K(0x00800000u)); };
        const Id az = Combine(tiny(a), 1, tiny(b));
        a = m.Select(az, m.Real(0.0f), a);
        b = m.Select(az, m.Real(0.0f), b);
    }
    Id res = round ? Directed(m.Precise(m.Binary(Op::OpFMul, m.Precise(m.Expr(m.F64(), Op::OpFConvert, a)),
                                                 m.Precise(m.Expr(m.F64(), Op::OpFConvert, b)))), round)
                   : m.Precise(m.Binary(Op::OpFMul, a, b));
    if (ftz) res = Flush(res);
    if (sat) res = ClampUnit(res);
    Dest(ToU(res));
}

void MaxwellTranslator::ExecFfma(Id src_b, Id src_c, bool neg_a, bool neg_b, bool neg_c,
                                 bool sat, bool cc, unsigned fmz, unsigned round) {
    if (cc || fmz == 3u) { Reject("FFMA mode"); return; }
    const bool ftz = fmz != 0u;
    Id a = AbsNegF32(ToF(Read(ins.A()).id), false, neg_a);
    Id b = AbsNegF32(src_b, false, neg_b);
    Id c = AbsNegF32(src_c, false, neg_c);
    if (ftz) { a = Flush(a); b = Flush(b); c = Flush(c); }
    if (fmz == 2u) {
        const auto tiny = [&](Id v) { return m.Compare(Op::OpULessThan, And(ToU(v), K(0x7fffffffu)), K(0x00800000u)); };
        const Id az = Combine(tiny(a), 1, tiny(b));
        a = m.Select(az, m.Real(0.0f), a);
        b = m.Select(az, m.Real(0.0f), b);
    }
    Id res = round ? DirectedSum(m.Precise(m.Binary(Op::OpFMul, m.Precise(m.Expr(m.F64(), Op::OpFConvert, a)),
                                                    m.Precise(m.Expr(m.F64(), Op::OpFConvert, b)))),
                                 m.Precise(m.Expr(m.F64(), Op::OpFConvert, c)), round)
                   : m.Precise(m.Ext(m.F32, GLSLstd450Fma, a, b, c));
    if (ftz) res = Flush(res);
    if (sat) res = ClampUnit(res);
    Dest(ToU(res));
}

void MaxwellTranslator::ExecFmnmx(Id src_b) {
    if (ins.Bit<47>()) { Reject("FMNMX CC"); return; }
    Id a = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<46>(), ins.Bit<48>());
    Id b = AbsNegF32(src_b, ins.Bit<49>(), ins.Bit<45>());
    if (ins.Bit<44>()) { a = Flush(a); b = Flush(b); }
    const Id pred = Predicate(ins.U<39, 4>());
    const Id lo = pred == m.False ? a : m.Ext(m.F32, GLSLstd450NMin, a, b);
    const Id hi = pred == m.True ? b : m.Ext(m.F32, GLSLstd450NMax, a, b);
    Dest(ToU(m.Select(pred, lo, hi)));
}

void MaxwellTranslator::ExecFset(Id src_b) {
    Id a = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<54>(), ins.Bit<43>());
    Id b = AbsNegF32(src_b, ins.Bit<44>(), ins.Bit<53>());
    if (ins.Bit<55>()) { a = Flush(a); b = Flush(b); }
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id test = Combine(cmp, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
    const Id res = m.Select(test, K(ins.Bit<52>() ? 0x3f800000u : UINT32_MAX), zero);
    Dest(res);
    if (ins.Bit<47>()) {
        const Id iz = m.Compare(Op::OpIEqual, res, zero);
        SetCC(iz, ins.Bit<52>() ? m.False : Inv(iz), m.False, m.False);
    }
}

void MaxwellTranslator::ExecFsetp(Id src_b) {
    Id a = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<7>(), ins.Bit<43>());
    Id b = AbsNegF32(src_b, ins.Bit<44>(), ins.Bit<6>());
    if (ins.Bit<47>()) { a = Flush(a); b = Flush(b); }
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(cmp, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(cmp), bop, rhs));
}

void MaxwellTranslator::ExecFcmp(Id src_a_bits, Id operand_f) {
    Id op = operand_f;
    if (ins.Bit<47>()) op = Flush(op);
    const Id cmp = Ordered(op, m.Real(0.0f), ins.U<48, 4>());
    Dest(m.Select(cmp, Read(ins.A()).id, src_a_bits));
}

void MaxwellTranslator::ExecMufu() {
    Id v = AbsNegF32(ToF(Read(ins.A()).id), ins.Bit<46>(), ins.Bit<48>());
    Id y;
    switch (ins.U<20, 4>()) {
    case 0: y = m.Ext(m.F32, GLSLstd450Cos, v); break;
    case 1: y = m.Ext(m.F32, GLSLstd450Sin, v); break;
    case 2: y = m.Ext(m.F32, GLSLstd450Exp2, v); break;
    case 3: y = m.Ext(m.F32, GLSLstd450Log2, v); break;
    case 4:
        y = m.Binary(Op::OpFDiv, m.Real(1.0f), v);
        for (auto [key, cen] : io.inv_w) if (key == v) io.w.emplace_back(y, cen);
        break;
    case 5: y = m.Ext(m.F32, GLSLstd450InverseSqrt, v); break;
    case 8: y = m.Ext(m.F32, GLSLstd450Sqrt, v); break;
    default: Reject("MUFU op"); return;
    }
    if (ins.Bit<50>()) y = ClampUnit(y);
    Dest(ToU(y));
}

void MaxwellTranslator::ExecFswzadd() {
    if (ins.Bit<47>()) { Reject("FSWZADD CC"); return; }
    m.Require(Capability::GroupNonUniform);
    const Id lane = And(StateId(Builtin::SubgroupLocalInvocationId), K(3));
    const Id mode = And(Shr(K(ins.U<28, 8>()), Shl(lane, one)), K(3));
    // 0: -a + -b, 1: +a + -b, 2: -a + +b, 3: 0 + -b
    Id a = ToF(Read(ins.A()).id), b = ToF(Read(ins.Reg20()).id);
    if (ins.Bit<44>()) { a = Flush(a); b = Flush(b); }
    const Id neg_a = m.Compare(Op::OpIEqual, And(mode, one), zero); // modes 0, 2 negate a; 3 zeroes a
    const Id zero_a = m.Compare(Op::OpIEqual, mode, K(3));
    const Id neg_b = m.Compare(Op::OpINotEqual, mode, K(2));       // modes 0, 1, 3 negate b
    const Id ma = m.Select(zero_a, m.Real(0.0f), m.Select(neg_a, m.Unary(Op::OpFNegate, a), a));
    const Id mb = m.Select(neg_b, m.Unary(Op::OpFNegate, b), b);
    Id sum = m.Precise(m.Binary(Op::OpFAdd, ma, mb));
    if (ins.Bit<44>()) sum = Flush(sum);
    Dest(ToU(sum));
}


void MaxwellTranslator::ExecHadd2(unsigned merge, bool ftz, bool sat, bool abs_a, bool neg_a,
                                  unsigned swiz_a, bool abs_b, bool neg_b, unsigned swiz_b, Id src_b) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, swiz_a);
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, abs_a, neg_a); ra = AbsNegF32(ra, abs_a, neg_a);
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    Id l = m.Precise(m.Binary(Op::OpFAdd, la, lb));
    Id r = m.Precise(m.Binary(Op::OpFAdd, ra, rb));
    if (ftz) { l = Flush(l); r = Flush(r); }
    if (sat) { l = ClampUnit(l); r = ClampUnit(r); }
    if (merge == 1u) { Dest(ToU(l)); return; }
    const Id packed = PackHalf(l, r, 0);
    if (merge == 0u) Dest(packed);
    else if (merge == 2u) Dest(Or(And(Read(ins.D()).id, K(0xffff0000u)), And(packed, K(0xffffu))));
    else Dest(Or(And(Read(ins.D()).id, K(0xffffu)), And(packed, K(0xffff0000u))));
}

void MaxwellTranslator::ExecHmul2(unsigned merge, bool sat, bool abs_a, bool neg_a, unsigned swiz_a,
                                  bool abs_b, bool neg_b, unsigned swiz_b, Id src_b, unsigned prec) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, swiz_a);
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, abs_a, neg_a); ra = AbsNegF32(ra, abs_a, neg_a);
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    const bool ftz = prec != 0u;
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    auto mul = [&](Id x, Id y) {
        if (prec == 2u && !sat) {
            const Id z = Combine(m.Compare(Op::OpFOrdEqual, x, m.Real(0.0f)), 1,
                                 m.Compare(Op::OpFOrdEqual, y, m.Real(0.0f)));
            return m.Select(z, m.Real(0.0f), m.Precise(m.Binary(Op::OpFMul, x, y)));
        }
        return m.Precise(m.Binary(Op::OpFMul, x, y));
    };
    Id l = mul(la, lb), r = mul(ra, rb);
    if (ftz) { l = Flush(l); r = Flush(r); }
    if (sat) { l = ClampUnit(l); r = ClampUnit(r); }
    if (merge == 1u) { Dest(ToU(l)); return; }
    const Id packed = PackHalf(l, r, 0);
    if (merge == 0u) Dest(packed);
    else if (merge == 2u) Dest(Or(And(Read(ins.D()).id, K(0xffff0000u)), And(packed, K(0xffffu))));
    else Dest(Or(And(Read(ins.D()).id, K(0xffffu)), And(packed, K(0xffff0000u))));
}

void MaxwellTranslator::ExecHfma2(unsigned merge, unsigned swiz_a, bool neg_b, bool neg_c,
                                  unsigned swiz_b, unsigned swiz_c, Id src_b, Id src_c, bool sat, unsigned prec) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, swiz_a);
    auto [lb, rb] = extract(src_b, swiz_b);
    auto [lc, rc] = extract(src_c, swiz_c);
    lb = AbsNegF32(lb, false, neg_b); rb = AbsNegF32(rb, false, neg_b);
    lc = AbsNegF32(lc, false, neg_c); rc = AbsNegF32(rc, false, neg_c);
    const bool ftz = prec != 0u;
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); lc = Flush(lc); rc = Flush(rc); }
    auto fma = [&](Id x, Id y, Id z) {
        if (prec == 2u && !sat) {
            const Id az = Combine(m.Compare(Op::OpFOrdEqual, x, m.Real(0.0f)), 1,
                                  m.Compare(Op::OpFOrdEqual, y, m.Real(0.0f)));
            return m.Select(az, z, m.Precise(m.Ext(m.F32, GLSLstd450Fma, x, y, z)));
        }
        return m.Precise(m.Ext(m.F32, GLSLstd450Fma, x, y, z));
    };
    Id l = fma(la, lb, lc), r = fma(ra, rb, rc);
    if (ftz) { l = Flush(l); r = Flush(r); }
    if (sat) { l = ClampUnit(l); r = ClampUnit(r); }
    if (merge == 1u) { Dest(ToU(l)); return; }
    const Id packed = PackHalf(l, r, 0);
    if (merge == 0u) Dest(packed);
    else if (merge == 2u) Dest(Or(And(Read(ins.D()).id, K(0xffff0000u)), And(packed, K(0xffffu))));
    else Dest(Or(And(Read(ins.D()).id, K(0xffffu)), And(packed, K(0xffff0000u))));
}

void MaxwellTranslator::ExecHset2(Id src_b, bool bf, bool ftz, bool neg_b, bool abs_b,
                                  unsigned cmp, unsigned swiz_b) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, ins.U<47, 2>());
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, ins.Bit<44>(), ins.Bit<43>()); ra = AbsNegF32(ra, ins.Bit<44>(), ins.Bit<43>());
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    if (ftz) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    const Id pred = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    const Id tl = Combine(Ordered(la, lb, cmp), bop, pred);
    const Id tr = Combine(Ordered(ra, rb, cmp), bop, pred);
    const uint32_t tv = bf ? 0x3c00u : 0xffffu;
    Dest(Or(m.Select(tl, K(tv), zero), m.Select(tr, K(tv << 16), zero)));
}

void MaxwellTranslator::ExecHsetp2(Id src_b, bool neg_b, bool abs_b, unsigned swiz_b,
                                   unsigned cmp, bool h_and) {
    auto extract = [&](Id bits, unsigned swiz) -> std::pair<Id, Id> {
        if (swiz == 1u) { const Id f = ToF(bits); return {f, f}; }
        if (swiz == 2u) { const Id f = HalfWord(bits, false); return {f, f}; }
        if (swiz == 3u) { const Id f = HalfWord(bits, true); return {f, f}; }
        return {HalfWord(bits, false), HalfWord(bits, true)};
    };
    auto [la, ra] = extract(Read(ins.A()).id, ins.U<47, 2>());
    auto [lb, rb] = extract(src_b, swiz_b);
    la = AbsNegF32(la, ins.Bit<44>(), ins.Bit<43>()); ra = AbsNegF32(ra, ins.Bit<44>(), ins.Bit<43>());
    lb = AbsNegF32(lb, abs_b, neg_b); rb = AbsNegF32(rb, abs_b, neg_b);
    if (ins.Bit<6>()) { la = Flush(la); ra = Flush(ra); lb = Flush(lb); rb = Flush(rb); }
    const Id pred = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    const Id tl = Combine(Ordered(la, lb, cmp), bop, pred);
    const Id tr = Combine(Ordered(ra, rb, cmp), bop, pred);
    if (h_and) {
        const Id r = Combine(tl, 0, tr);
        SetPred(ins.U<3, 3>(), r);
        SetPred(ins.U<0, 3>(), Inv(r));
    } else {
        SetPred(ins.U<3, 3>(), tl);
        SetPred(ins.U<0, 3>(), tr);
    }
}

void MaxwellTranslator::ExecDadd(Id src_b) {
    if (ins.Bit<47>() || ins.U<39, 2>()) { Reject("DADD mode"); return; }
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<46>(), ins.Bit<48>());
    const Id b = AbsNegF64(src_b, ins.Bit<49>(), ins.Bit<45>());
    const Id bits = m.Cast(m.U64(), m.Precise(m.Binary(Op::OpFAdd, a, b)));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDmul(Id src_b) {
    if (ins.Bit<47>() || ins.U<39, 2>()) { Reject("DMUL mode"); return; }
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<46>(), ins.Bit<48>());
    const Id b = AbsNegF64(src_b, ins.Bit<49>(), ins.Bit<45>());
    const Id bits = m.Cast(m.U64(), m.Precise(m.Binary(Op::OpFMul, a, b)));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDfma(Id src_b, Id src_c) {
    if (ins.Bit<47>() || ins.U<51, 2>()) { Reject("DFMA mode"); return; }
    const Id a = m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id));
    const Id b = AbsNegF64(src_b, false, ins.Bit<48>());
    const Id c = AbsNegF64(src_c, false, ins.Bit<49>());
    const Id bits = m.Cast(m.U64(), m.Precise(m.Ext(m.F64(), GLSLstd450Fma, a, b, c)));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDmnmx(Id src_b) {
    if (ins.Bit<47>()) { Reject("DMNMX CC"); return; }
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<46>(), ins.Bit<48>());
    const Id b = AbsNegF64(src_b, ins.Bit<49>(), ins.Bit<45>());
    const Id pred = Predicate(ins.U<39, 4>());
    const Id lo = m.Ext(m.F64(), GLSLstd450NMin, a, b);
    const Id hi = m.Ext(m.F64(), GLSLstd450NMax, a, b);
    const Id bits = m.Cast(m.U64(), m.Select(pred, lo, hi));
    Dest(Half(bits, 0));
    Write(ins.D() + 1u, {Half(bits, 1)});
}

void MaxwellTranslator::ExecDset(Id src_b) {
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<54>(), ins.Bit<43>());
    const Id b = AbsNegF64(src_b, ins.Bit<44>(), ins.Bit<53>());
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id test = Combine(cmp, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
    const Id res = m.Select(test, K(ins.Bit<52>() ? 0x3f800000u : UINT32_MAX), zero);
    Dest(res);
    if (ins.Bit<47>()) {
        const Id iz = m.Compare(Op::OpIEqual, res, zero);
        SetCC(iz, ins.Bit<52>() ? m.False : Inv(iz), m.False, m.False);
    }
}

void MaxwellTranslator::ExecDsetp(Id src_b) {
    const Id a = AbsNegF64(m.Cast(m.F64(), Pair(Read(ins.A()).id, Read(ins.A() + 1u).id)), ins.Bit<7>(), ins.Bit<43>());
    const Id b = AbsNegF64(src_b, ins.Bit<44>(), ins.Bit<6>());
    const Id cmp = Ordered(a, b, ins.U<48, 4>());
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(cmp, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(cmp), bop, rhs));
}

void MaxwellTranslator::ExecF2f(Id src_a, unsigned src_fmt, unsigned dst_fmt,
                                bool abs, bool neg, bool ftz, bool sat, unsigned round_op) {
    if (ins.Bit<47>() || src_fmt == 0u || dst_fmt == 0u) { Reject("F2F mode"); return; }
    Id v = (src_fmt == 3u) ? AbsNegF64(src_a, abs, neg) : AbsNegF32(src_a, abs, neg);
    if (ftz && src_fmt != 3u && dst_fmt != 3u) v = Flush(v);
    if (src_fmt == 3u && dst_fmt == 2u) {
        Id res = Directed(v, round_op & 3u);
        if (ftz) res = Flush(res);
        if (sat) res = ClampUnit(res);
        Dest(ToU(res));
        return;
    }
    if (src_fmt != 3u && dst_fmt == 3u) {
        const Id d = m.Expr(m.F64(), Op::OpFConvert, v);
        const Id bits = m.Cast(m.U64(), d);
        Dest(Half(bits, 0));
        Write(ins.D() + 1u, {Half(bits, 1)});
        return;
    }
    if (src_fmt == dst_fmt && (round_op & 8u)) {
        if (src_fmt == 3u) {
            constexpr GLSLstd450 ops[]{GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
            const Id bits = m.Cast(m.U64(), m.Ext(m.F64(), ops[round_op & 3u], v));
            Dest(Half(bits, 0));
            Write(ins.D() + 1u, {Half(bits, 1)});
            return;
        }
        v = RoundIntegral(v, round_op & 3u);
    } else if (src_fmt == dst_fmt && src_fmt == 3u) {
        const Id bits = m.Cast(m.U64(), m.Binary(Op::OpFAdd, v, m.Bits64(m.F64(), 0)));
        Dest(Half(bits, 0));
        Write(ins.D() + 1u, {Half(bits, 1)});
        return;
    }
    if (sat) v = ClampUnit(v);
    if (dst_fmt == 1u) Dest(PackHalf(v, m.Real(0.0f), round_op & 3u));
    else Dest(ToU(v));
}

void MaxwellTranslator::ExecF2i(Id src_a, unsigned src_fmt) {
    if (ins.Bit<47>() || src_fmt == 0u) { Reject("F2I mode"); return; }
    const unsigned dst_fmt = ins.U<8, 2>();
    const unsigned width = 8u << dst_fmt;
    const bool sign = ins.Bit<12>();
    const unsigned round = ins.U<39, 2>();
    const bool ftz = ins.Bit<44>();
    const bool abs = ins.Bit<45>();
    const bool neg = ins.Bit<49>();
    if (src_fmt == 3u) {
        const Id d = AbsNegF64(src_a, abs, neg);
        constexpr GLSLstd450 ops[]{GLSLstd450RoundEven, GLSLstd450Floor, GLSLstd450Ceil, GLSLstd450Trunc};
        const Id rounded = m.Ext(m.F64(), ops[round], d);
        const Id f32 = m.Expr(m.F32, Op::OpFConvert, rounded);
        if (width == 64u) {
            const Id nan = m.Expr(m.Bool, Op::OpIsNan, rounded);
            const Id u64 = m.U64();
            const Id low = Ordered(rounded, m.Bits64(m.F64(), sign ? 0xc3e0000000000000ull : 0ull), 3u);
            const Id high = Ordered(rounded, m.Bits64(m.F64(), sign ? 0x43e0000000000000ull : 0x43f0000000000000ull), 6u);
            const Id safe = m.Select(Combine(Combine(low, 1, high), 1, nan), m.Bits64(m.F64(), 0), rounded);
            const Id raw = sign ? m.Cast(u64, m.Expr(m.S64(), Op::OpConvertFToS, safe))
                                : m.Expr(u64, Op::OpConvertFToU, safe);
            const uint64_t top = 1ull << 63;
            const Id clipped = m.Select(low, m.Bits64(u64, sign ? top : 0ull),
                                        m.Select(high, m.Bits64(u64, sign ? top - 1ull : UINT64_MAX), raw));
            const Id res = m.Select(nan, m.Bits64(u64, 0ull), clipped);
            Dest(Half(res, 0));
            Write(ins.D() + 1u, {Half(res, 1)});
        } else {
            Dest(ToInteger(f32, sign, width, 3u, false));
        }
        return;
    }
    Id f = AbsNegF32(src_a, abs, neg);
    if (ftz && src_fmt == 2u && width < 64u) f = Flush(f);
    if (width == 64u) {
        const Id rounded = RoundIntegral(f, round);
        const Id nan = m.Expr(m.Bool, Op::OpIsNan, rounded);
        const float limit = sign ? 0x1p63f : 0x1p64f;
        const Id low = Ordered(rounded, m.Real(sign ? -limit : 0.0f), 3u);
        const Id high = Ordered(rounded, m.Real(limit), 6u);
        const Id safe = m.Select(Combine(Combine(low, 1, high), 1, nan), m.Real(0.0f), rounded);
        const Id u64 = m.U64();
        const Id raw = sign ? m.Cast(u64, m.Expr(m.S64(), Op::OpConvertFToS, safe))
                            : m.Expr(u64, Op::OpConvertFToU, safe);
        const uint64_t top = 1ull << 63;
        const Id clipped = m.Select(low, m.Bits64(u64, sign ? top : 0ull),
                                    m.Select(high, m.Bits64(u64, sign ? top - 1ull : UINT64_MAX), raw));
        const Id res = m.Select(nan, m.Bits64(u64, sign ? top : 0ull), clipped);
        Dest(Half(res, 0));
        Write(ins.D() + 1u, {Half(res, 1)});
        return;
    }
    const bool nan_zero = (width == 32u && input_.env && input_.env->f2i_nan_indefinite) ? false : true;
    Dest(ToInteger(f, sign, width, round, nan_zero));
}

void MaxwellTranslator::ExecI2f(Id src, bool is64) {
    if (ins.Bit<47>()) { Reject("I2F CC"); return; }
    const unsigned float_fmt = ins.U<8, 2>(), int_fmt = ins.U<10, 2>();
    const bool sign = ins.Bit<13>(), neg = ins.Bit<45>(), abs = ins.Bit<49>();
    const unsigned round = ins.U<39, 2>(), sel = ins.U<41, 2>();
    if (float_fmt == 0u) { Reject("I2F format"); return; }
    const auto wide = [&](Id value) {
        const Id d = m.Cast(m.U64(), value);
        Dest(Half(d, 0));
        Write(ins.D() + 1u, {Half(d, 1)});
    };
    if (is64 && float_fmt == 3u) {
        // binary64 keeps 53 significant bits, so a 64-bit source rounds. Only the default
        // nearest-even mode is lowered; the directed modes need their own exact sequence.
        if (round) { Reject("I2F F64 rounding"); return; }
        const Id d = sign ? m.Expr(m.F64(), Op::OpConvertSToF, m.Cast(m.S64(), src))
                          : m.Expr(m.F64(), Op::OpConvertUToF, src);
        wide(AbsNegF64(d, abs && sign, neg));
        return;
    }
    if (is64) {
        const Id lo = Half(src, 0), hi = Half(src, 1);
        Id res;
        if (!round) {
            res = sign ? m.Expr(m.F32, Op::OpConvertSToF, m.Cast(m.S64(), src))
                       : m.Expr(m.F32, Op::OpConvertUToF, src);
        } else {
            const Id upper = sign ? m.Expr(m.F64(), Op::OpConvertSToF, ToI(hi))
                                  : m.Expr(m.F64(), Op::OpConvertUToF, hi);
            const Id shifted = m.Binary(Op::OpFMul, upper, m.Bits64(m.F64(), uint64_t(1055u) << 52));
            res = DirectedSum(shifted, m.Expr(m.F64(), Op::OpConvertUToF, lo), round);
        }
        if (neg) res = m.Unary(Op::OpFNegate, res);
        Dest(float_fmt == 1u ? PackHalf(res, m.Real(0.0f), round) : ToU(res));
        return;
    }
    const unsigned bits = 8u << int_fmt;
    Id w = src;
    if (bits < 32u) {
        w = m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract, w, K(sel * 8u), K(bits));
    }
    if (abs && sign) w = ToU(m.Ext(m.S32, GLSLstd450SAbs, ToI(w)));
    if (float_fmt == 3u) {
        // Every 32-bit integer is exact in binary64: no rounding mode applies and no
        // single-precision intermediate may be used.
        const Id d = (sign && !abs) ? m.Expr(m.F64(), Op::OpConvertSToF, ToI(w))
                                    : m.Expr(m.F64(), Op::OpConvertUToF, w);
        wide(AbsNegF64(d, false, neg));
        return;
    }
    Id f = FromInteger(w, sign, round);
    if (neg) f = m.Unary(Op::OpFNegate, f);
    Dest(float_fmt == 1u ? PackHalf(f, m.Real(0.0f), round) : ToU(f));
}

void MaxwellTranslator::ExecI2i(Id src_a) {
    const unsigned dst_fmt = ins.U<8, 2>(), src_fmt = ins.U<10, 2>();
    const bool dst_sign = ins.Bit<12>(), src_sign = ins.Bit<13>();
    const unsigned sel = ins.U<41, 3>();
    if (dst_fmt > 2u || src_fmt > 2u) { Reject("I2I 64-bit"); return; }
    const unsigned sbits = 8u << src_fmt, dbits = 8u << dst_fmt;
    Id v = (sbits < 32u) ? m.Expr(m.U32, src_sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                                  src_a, K(sel * 8u), K(sbits))
                         : src_a;
    if (ins.Bit<49>()) v = ToU(m.Ext(m.S32, GLSLstd450SAbs, ToI(v)));
    if (ins.Bit<45>()) v = Neg(v);
    Id res;
    if (ins.Bit<50>()) {
        const uint32_t dmin = (dst_sign && src_sign) ? (dbits == 8u ? 0xffffff80u : dbits == 16u ? 0xffff8000u : 0x80000000u) : 0u;
        const uint32_t dmax = dst_sign ? (dbits == 8u ? 0x7fu : dbits == 16u ? 0x7fffu : 0x7fffffffu)
                                       : (dbits == 8u ? 0xffu : dbits == 16u ? 0xffffu : 0xffffffffu);
        if (!dst_sign && src_sign) v = ToU(m.Ext(m.S32, GLSLstd450SMax, ToI(v), ToI(zero)));
        res = (dst_sign && src_sign)
                  ? ToU(m.Ext(m.S32, GLSLstd450SClamp, ToI(v), ToI(K(dmin)), ToI(K(dmax))))
                  : m.Ext(m.U32, GLSLstd450UClamp, v, K(dmin), K(dmax));
    } else {
        res = (dbits < 32u) ? m.Expr(m.U32, Op::OpBitFieldUExtract, v, zero, K(dbits)) : v;
    }
    Dest(res);
    if (ins.Bit<47>()) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)), m.False, m.False);
    }
}

// -----------------------------------------------------------------------------
// Integer / Logic / Shift / Bitfield / Video / Warp Translators
// -----------------------------------------------------------------------------
void MaxwellTranslator::ExecIadd(Value op_b, bool neg_a, bool po, bool sat, bool x, bool cc) {
    if (sat) { Reject("IADD SAT"); return; }
    const Value a = Read(ins.A());
    const Id va = neg_a ? Neg(a.id) : a.id;
    const Id vb = op_b.id;
    const Id carry_in = x ? Flag(regs.c ? regs.c : m.False) : (po ? one : zero);
    const Id sum1 = Plus(va, vb);
    const Id sum = Plus(sum1, carry_in);
    if (cc) {
        const Id z = m.Compare(Op::OpIEqual, sum, zero);
        const Id s = m.Compare(Op::OpSLessThan, ToI(sum), ToI(zero));
        const Id c1 = m.Compare(Op::OpULessThan, sum1, va);
        const Id c2 = m.Compare(Op::OpULessThan, sum, sum1);
        const Id c = Combine(c1, 1, c2);
        const Id o = m.Compare(Op::OpSLessThan, ToI(And(Xor(va, sum), Xor(vb, sum))), ToI(zero));
        SetCC(z, s, c, o);
    }
    uint32_t src = Value::None;
    if (!neg_a) {
        if (op_b.Tagged() && !a.Tagged()) src = op_b.source;
        else if (a.Tagged() && !op_b.Tagged()) src = a.source;
        else if (op_b.Tagged()) src = op_b.source;
    } else if (op_b.Tagged()) {
        src = op_b.source;
    }
    Dest({sum, src});
}

void MaxwellTranslator::ExecIadd3(Id op_a, Value op_b, Value op_c, unsigned shift) {
    const bool cc = ins.Bit<47>(), x = ins.Bit<48>();
    if (x && shift == 1u) { Reject("IADD3 X+RS"); return; }
    const Id va = ins.Bit<51>() ? Neg(op_a) : op_a;
    const Id vb = ins.Bit<50>() ? Neg(op_b.id) : op_b.id;
    const Id vc = ins.Bit<49>() ? Neg(op_c.id) : op_c.id;
    Id lhs1 = Plus(va, vb);
    if (x) lhs1 = Plus(lhs1, Flag(regs.c ? regs.c : m.False));
    Id lhs2 = lhs1;
    if (shift == 1u) {
        const Id carry = m.Compare(Op::OpULessThan, lhs1, va);
        lhs2 = Plus(Shr(lhs1, K(16)), m.Select(carry, K(0x10000u), zero));
    } else if (shift == 2u) {
        lhs2 = Shl(lhs1, K(16));
    }
    const Id sum = Plus(lhs2, vc);
    if (cc) {
        const Id z = m.Compare(Op::OpIEqual, sum, zero);
        const Id s = m.Compare(Op::OpSLessThan, ToI(sum), ToI(zero));
        const Id c = m.Compare(Op::OpULessThan, sum, lhs2);
        const Id o1 = m.Compare(Op::OpULessThan, lhs1, va);
        const Id o2 = m.Compare(Op::OpSLessThan, ToI(And(Xor(lhs2, sum), Xor(vc, sum))), ToI(zero));
        SetCC(z, s, c, Combine(o1, 1, o2));
    }
    const uint32_t src = (!ins.Bit<50>() && op_b.Tagged()) ? op_b.source
                       : (!ins.Bit<49>() && op_c.Tagged()) ? op_c.source : Value::None;
    Dest({sum, src});
}

void MaxwellTranslator::ExecIscadd(Value op_b, bool cc, bool neg_a, bool neg_b, unsigned scale) {
    const Value a = Read(ins.A());
    const bool po = neg_a && neg_b;
    Id va = a.id, vb = op_b.id;
    if (po) {
        vb = Plus(vb, one);
    } else {
        if (neg_a) va = Neg(va);
        if (neg_b) vb = Neg(vb);
    }
    const Id scaled = scale ? Shl(va, K(scale)) : va;
    const Id sum = Plus(scaled, vb);
    if (cc) {
        const Id z = m.Compare(Op::OpIEqual, sum, zero);
        const Id s = m.Compare(Op::OpSLessThan, ToI(sum), ToI(zero));
        const Id c = m.Compare(Op::OpULessThan, sum, scaled);
        const Id o = m.Compare(Op::OpSLessThan, ToI(And(Xor(scaled, sum), Xor(vb, sum))), ToI(zero));
        SetCC(z, s, c, o);
    }
    uint32_t src = Value::None;
    if (!neg_b && op_b.Tagged()) src = op_b.source;
    else if (!neg_a && scale == 0u && a.Tagged()) src = a.source;
    Dest({sum, src});
}

void MaxwellTranslator::ExecXmad(Value src_b, Value src_c, unsigned sel_mode, bool half_b,
                                 bool psl, bool mrg, bool x) {
    if (x || ins.Bit<47>() || sel_mode == 3u || sel_mode > 4u) { Reject("XMAD mode"); return; }
    const Value va = Read(ins.A());
    auto half = [&](Id w, bool hi, bool sign) {
        return m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                      w, K(hi ? 16u : 0u), K(16));
    };
    const Id op_a = half(va.id, ins.Bit<53>(), ins.Bit<48>());
    const Id op_b = half(src_b.id, half_b, ins.Bit<49>());
    Id prod = Times(op_a, op_b);
    if (psl) prod = Shl(prod, K(16));
    Id op_c = src_c.id;
    if (sel_mode == 1u) op_c = half(src_c.id, false, false);
    else if (sel_mode == 2u) op_c = half(src_c.id, true, false);
    else if (sel_mode == 4u) op_c = Plus(Shl(src_b.id, K(16)), src_c.id);
    Id res = Plus(prod, op_c);
    if (mrg) {
        res = m.Expr(m.U32, Op::OpBitFieldInsert, res, half(src_b.id, false, false), K(16), K(16));
    }
    uint32_t src = Value::None;
    if (sel_mode == 0u && src_c.Tagged()) src = src_c.source;
    else if (!psl && !mrg && !ins.Bit<53>() && !half_b) {
        if (m.Known(op_a) && m.Bits(op_a) == 1u && src_b.Tagged()) src = src_b.source;
        else if (m.Known(op_b) && m.Bits(op_b) == 1u && va.Tagged()) src = va.source;
    }
    Dest({res, src});
}

void MaxwellTranslator::ExecImnmx(Id op_b) {
    if (ins.Bit<47>() || ins.U<43, 2>()) { Reject("IMNMX mode"); return; }
    const bool sign = ins.Bit<48>();
    const Id pred = Predicate(ins.U<39, 4>());
    const Id a = Read(ins.A()).id;
    const Id lo = m.Ext(sign ? m.S32 : m.U32, sign ? GLSLstd450SMin : GLSLstd450UMin,
                        sign ? ToI(a) : a, sign ? ToI(op_b) : op_b);
    const Id hi = m.Ext(sign ? m.S32 : m.U32, sign ? GLSLstd450SMax : GLSLstd450UMax,
                        sign ? ToI(a) : a, sign ? ToI(op_b) : op_b);
    Dest(ToU(m.Select(pred, lo, hi)));
}

static Id IntCmp(Module& m, Id a, Id b, unsigned cmp, bool sign, Id zero) {
    const Id eq = m.Compare(Op::OpIEqual, a, b);
    const Id lt = sign ? m.Compare(Op::OpSLessThan, m.Cast(m.S32, a), m.Cast(m.S32, b))
                       : m.Compare(Op::OpULessThan, a, b);
    const Id gt = sign ? m.Compare(Op::OpSGreaterThan, m.Cast(m.S32, a), m.Cast(m.S32, b))
                       : m.Compare(Op::OpUGreaterThan, a, b);
    (void)zero;
    switch (cmp & 7u) {
    case 0: return m.False;
    case 1: return lt;
    case 2: return eq;
    case 3: return m.Unary(Op::OpLogicalNot, gt);
    case 4: return gt;
    case 5: return m.Unary(Op::OpLogicalNot, eq);
    case 6: return m.Unary(Op::OpLogicalNot, lt);
    default: return m.True;
    }
}

void MaxwellTranslator::ExecIset(Id src_b) {
    if (ins.Bit<43>() && ins.Bit<47>()) { Reject("ISET.CC+X"); return; }
    const Id a = Read(ins.A()).id;
    const bool sign = ins.Bit<48>();
    Id cmp = IntCmp(m, a, src_b, ins.U<49, 3>(), sign, zero);
    if (ins.Bit<43>()) {
        // Extended compare uses prior C and Z flags
        const Id cin = Flag(regs.c ? regs.c : m.False);
        const Id zf = regs.z ? regs.z : m.False;
        const Id inter = Plus(Plus(a, Not(src_b)), cin);
        const Id flip = sign ? m.False : m.Compare(Op::OpLogicalNotEqual,
                                                   m.Compare(Op::OpSLessThan, ToI(a), ToI(zero)),
                                                   m.Compare(Op::OpSLessThan, ToI(src_b), ToI(zero)));
        const Id iz = m.Compare(Op::OpIEqual, inter, zero);
        const Id lt0 = m.Compare(Op::OpSLessThan, ToI(inter), ToI(zero));
        const Id ge0 = m.Compare(Op::OpSGreaterThanEqual, ToI(inter), ToI(zero));
        const Id gt0 = m.Compare(Op::OpSGreaterThan, ToI(inter), ToI(zero));
        const Id le0 = m.Compare(Op::OpSLessThanEqual, ToI(inter), ToI(zero));
        switch (ins.U<49, 3>()) {
        case 0: cmp = m.False; break;
        case 1: cmp = m.Select(flip, ge0, lt0); break;
        case 2: cmp = Combine(iz, 0, zf); break;
        case 3: cmp = Combine(m.Select(flip, ge0, lt0), 1, Combine(iz, 0, zf)); break;
        case 4: cmp = Combine(m.Select(flip, le0, gt0), 1, Combine(iz, 0, Inv(zf))); break;
        case 5: cmp = Combine(Inv(iz), 1, Combine(iz, 0, Inv(zf))); break;
        case 6: cmp = Combine(m.Select(flip, lt0, ge0), 1, Combine(iz, 0, zf)); break;
        default: cmp = m.True; break;
        }
    }
    const Id test = Combine(cmp, ins.U<45, 2>(), Predicate(ins.U<39, 4>()));
    const Id res = m.Select(test, K(ins.Bit<44>() ? 0x3f800000u : UINT32_MAX), zero);
    Dest(res);
    if (ins.Bit<47>()) {
        const Id iz = m.Compare(Op::OpIEqual, res, zero);
        SetCC(iz, ins.Bit<44>() ? m.False : Inv(iz), m.False, m.False);
    }
}

void MaxwellTranslator::ExecIsetp(Id op_b) {
    const Id a = Read(ins.A()).id;
    const bool sign = ins.Bit<48>();
    Id cmp = IntCmp(m, a, op_b, ins.U<49, 3>(), sign, zero);
    if (ins.Bit<43>()) {
        const Id cin = Flag(regs.c ? regs.c : m.False);
        const Id zf = regs.z ? regs.z : m.False;
        const Id inter = Plus(Plus(a, Not(op_b)), cin);
        const Id flip = sign ? m.False : m.Compare(Op::OpLogicalNotEqual,
                                                   m.Compare(Op::OpSLessThan, ToI(a), ToI(zero)),
                                                   m.Compare(Op::OpSLessThan, ToI(op_b), ToI(zero)));
        const Id iz = m.Compare(Op::OpIEqual, inter, zero);
        const Id lt0 = m.Compare(Op::OpSLessThan, ToI(inter), ToI(zero));
        const Id ge0 = m.Compare(Op::OpSGreaterThanEqual, ToI(inter), ToI(zero));
        const Id gt0 = m.Compare(Op::OpSGreaterThan, ToI(inter), ToI(zero));
        const Id le0 = m.Compare(Op::OpSLessThanEqual, ToI(inter), ToI(zero));
        switch (ins.U<49, 3>()) {
        case 0: cmp = m.False; break;
        case 1: cmp = m.Select(flip, ge0, lt0); break;
        case 2: cmp = Combine(iz, 0, zf); break;
        case 3: cmp = Combine(m.Select(flip, ge0, lt0), 1, Combine(iz, 0, zf)); break;
        case 4: cmp = Combine(m.Select(flip, le0, gt0), 1, Combine(iz, 0, Inv(zf))); break;
        case 5: cmp = Combine(Inv(iz), 1, Combine(iz, 0, Inv(zf))); break;
        case 6: cmp = Combine(m.Select(flip, lt0, ge0), 1, Combine(iz, 0, zf)); break;
        default: cmp = m.True; break;
        }
    }
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(cmp, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(cmp), bop, rhs));
}

void MaxwellTranslator::ExecIcmp(Id src_a, Id operand) {
    const Id cmp = IntCmp(m, operand, zero, ins.U<49, 3>(), ins.Bit<48>(), zero);
    Dest(m.Select(cmp, Read(ins.A()).id, src_a));
}

void MaxwellTranslator::ExecLeaLo(Value base) {
    if (ins.Bit<46>() || ins.Bit<47>() || ins.U<48, 3>() != 7u) { Reject("LEA.LO mode"); return; }
    const Value a = Read(ins.A());
    const unsigned scale = ins.U<39, 5>();
    Id off = ins.Bit<45>() ? Neg(a.id) : a.id;
    if (scale) off = Shl(off, K(scale));
    const uint32_t src = base.Tagged() ? base.source : (!ins.Bit<45>() && !scale && a.Tagged() ? a.source : Value::None);
    Dest({Plus(base.id, off), src});
}

void MaxwellTranslator::ExecLeaHi(Value base, Id off_hi, unsigned scale, bool neg, bool x) {
    if (x || ins.Bit<47>() || ins.U<48, 3>() != 7u) { Reject("LEA.HI mode"); return; }
    Id off = Pair(Read(ins.A()).id, off_hi);
    if (neg) off = Neg(off);
    const Id shifted = Half(Shr(off, K(32u - scale)), 0);
    Dest({Plus(base.id, shifted), base.source});
}

void MaxwellTranslator::ExecLop(Id op_b, bool x, bool cc, bool inv_a, bool inv_b,
                                unsigned bit_op, int pred_op, unsigned dest_pred) {
    if (x) { Reject("LOP X"); return; }
    const Value va = Read(ins.A());
    const Id a = inv_a ? Not(va.id) : va.id;
    const Id b = inv_b ? Not(op_b) : op_b;
    Id res;
    switch (bit_op) {
    case 0: res = And(a, b); break;
    case 1: res = Or(a, b); break;
    case 2: res = Xor(a, b); break;
    default: res = b; break;
    }
    if (pred_op >= 0) SetPred(dest_pred, PredOp(res, unsigned(pred_op)));
    if (cc) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)),
              m.False, m.False);
    }
    Dest({res, (res == va.id) ? va.source : Value::None});
}

void MaxwellTranslator::ExecLop3(Id op_b, Id op_c, unsigned lut, int pred_op, unsigned dest_pred) {
    if (ins.Bit<47>()) { Reject("LOP3 CC"); return; }
    const Value va = Read(ins.A());
    const Id a = va.id, b = op_b, c = op_c;
    auto pair2 = [&](unsigned table) -> Id {
        switch (table) {
        case 0: return zero;
        case 1: return Not(Or(b, c));
        case 2: return And(Not(b), c);
        case 3: return Not(b);
        case 4: return And(b, Not(c));
        case 5: return Not(c);
        case 6: return Xor(b, c);
        case 7: return Not(And(b, c));
        case 8: return And(b, c);
        case 9: return Not(Xor(b, c));
        case 10: return c;
        case 11: return Or(Not(b), c);
        case 12: return b;
        case 13: return Or(b, Not(c));
        case 14: return Or(b, c);
        default: return K(UINT32_MAX);
        }
    };
    const Id lo = pair2(lut & 15u), hi = pair2(lut >> 4);
    const Id res = (lo == hi) ? lo : Xor(lo, And(a, Xor(lo, hi)));
    if (pred_op >= 0) SetPred(dest_pred, PredOp(res, unsigned(pred_op)));
    Dest({res, (res == va.id) ? va.source : Value::None});
}

void MaxwellTranslator::ExecShl(Id shift) {
    if (ins.Bit<43>() || ins.Bit<47>()) { Reject("SHL mode"); return; }
    const Value va = Read(ins.A());
    Id res;
    if (ins.Bit<39>()) {
        res = Shl(va.id, And(shift, K(31)));
    } else if (m.Known(shift)) {
        const uint32_t n = m.Bits(shift);
        res = n < 32u ? (n ? Shl(va.id, K(n)) : va.id) : zero;
        if (n == 4u && va.Tagged() && !(va.source & Indirect)) {
            Dest({res, PackedBase(va.source)});
            return;
        }
    } else {
        res = m.Select(m.Compare(Op::OpULessThan, shift, K(32)), Shl(va.id, shift), zero);
    }
    Dest(res);
}

void MaxwellTranslator::ExecShr(Id shift) {
    if (ins.Bit<43>() || ins.Bit<47>()) { Reject("SHR mode"); return; }
    Id base = Read(ins.A()).id;
    if (ins.Bit<40>()) base = m.Unary(Op::OpBitReverse, base);
    const bool wrap = ins.Bit<39>(), sign = ins.Bit<48>();
    const Id eff = wrap ? And(shift, K(31)) : shift;
    Id res = sign ? ToU(m.Binary(Op::OpShiftRightArithmetic, ToI(base), eff)) : Shr(base, eff);
    if (!wrap) {
        const Id fill = sign ? ToU(m.Binary(Op::OpShiftRightArithmetic, ToI(base), K(31))) : zero;
        res = m.Select(m.Compare(Op::OpULessThan, shift, K(32)), res, fill);
    }
    Dest(res);
}

void MaxwellTranslator::ExecShf(Id shift, Id hi, bool right) {
    const unsigned max_sh = ins.U<37, 2>();
    if (ins.Bit<47>() || ins.U<48, 2>() || max_sh == 1u) { Reject("SHF mode"); return; }
    const bool wrap = ins.Bit<50>(), wide = max_sh >= 2u, sign = max_sh == 3u;
    const Id lo = Read(ins.A()).id;
    const Id eff = wrap ? And(shift, K(wide ? 63u : 31u))
                        : m.Ext(m.U32, GLSLstd450UMin, shift, K(wide ? 63u : 32u));
    const Id bits = Pair(lo, hi);
    const Id shifted = right ? (sign ? m.Cast(m.U64(), m.Binary(Op::OpShiftRightArithmetic, m.Cast(m.S64(), bits), eff))
                                     : Shr(bits, eff))
                             : Shl(bits, eff);
    Dest(Half(shifted, right ? 0u : 1u));
}

void MaxwellTranslator::ExecBfe(Id src) {
    const Id off = m.Expr(m.U32, Op::OpBitFieldUExtract, src, zero, K(8));
    const Id cnt = m.Expr(m.U32, Op::OpBitFieldUExtract, src, K(8), K(8));
    const Id zc = m.Compare(Op::OpIEqual, cnt, zero);
    const Id rep = m.Compare(Op::OpUGreaterThanEqual, off, K(32));
    const Id safe_off = m.Select(rep, K(32), off);
    const Id rem = Minus(K(32), safe_off);
    const Id safe_cnt = m.Select(m.Compare(Op::OpUGreaterThan, cnt, rem), rem, cnt);
    Id base = Read(ins.A()).id;
    if (ins.Bit<40>()) base = m.Unary(Op::OpBitReverse, base);
    const bool sign = ins.Bit<48>();
    Id res = m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract, base, safe_off, safe_cnt);
    if (sign) {
        const Id fill = m.Select(m.Compare(Op::OpSLessThan, ToI(base), ToI(zero)), K(UINT32_MAX), zero);
        res = m.Select(rep, fill, res);
    }
    res = m.Select(zc, zero, res);
    Dest(res);
    if (ins.Bit<47>()) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)),
              m.False, m.False);
    }
}

void MaxwellTranslator::ExecBfi(Id src_a, Id base) {
    const Id off = m.Expr(m.U32, Op::OpBitFieldUExtract, src_a, zero, K(8));
    const Id cnt = m.Expr(m.U32, Op::OpBitFieldUExtract, src_a, K(8), K(8));
    const Id over = m.Compare(Op::OpUGreaterThanEqual, off, K(32));
    const Id rem = Minus(K(32), off);
    const Id safe_cnt = m.Select(m.Compare(Op::OpUGreaterThan, cnt, rem), rem, cnt);
    const Id raw = m.Expr(m.U32, Op::OpBitFieldInsert, base, Read(ins.A()).id, off, safe_cnt);
    const Id res = m.Select(over, base, raw);
    Dest(res);
    if (ins.Bit<47>()) {
        SetCC(m.Compare(Op::OpIEqual, res, zero), m.Compare(Op::OpSLessThan, ToI(res), ToI(zero)),
              m.False, m.False);
    }
}

void MaxwellTranslator::ExecFlo(Id src) {
    if (ins.Bit<47>()) { Reject("FLO CC"); return; }
    const Id v = ins.Bit<40>() ? Not(src) : src;
    Id res = ToU(m.Ext(m.S32, ins.Bit<48>() ? GLSLstd450FindSMsb : GLSLstd450FindUMsb,
                       ins.Bit<48>() ? ToI(v) : v));
    if (ins.Bit<41>()) {
        const Id nf = m.Compare(Op::OpIEqual, res, K(UINT32_MAX));
        res = m.Select(nf, res, Xor(res, K(31)));
    }
    Dest(res);
}

void MaxwellTranslator::ExecPrmt(Id selector, Id src_c) {
    if (ins.U<48, 3>()) { Reject("PRMT mode"); return; }
    const Id a = Read(ins.A()).id;
    Id res = zero;
    for (unsigned b = 0; b < 4u; ++b) {
        const Id nib = m.Expr(m.U32, Op::OpBitFieldUExtract, selector, K(b * 4u), K(4));
        const Id idx = And(nib, K(7));
        const Id src = m.Select(m.Compare(Op::OpULessThan, idx, K(4)), a, src_c);
        const Id off = Shl(And(idx, K(3)), K(3));
        const Id val = m.Expr(m.U32, Op::OpBitFieldUExtract, src, off, K(8));
        const Id sgn = m.Expr(m.U32, Op::OpBitFieldSExtract, src, Plus(off, K(7)), one);
        const Id rep = Test(And(nib, K(8)));
        res = m.Expr(m.U32, Op::OpBitFieldInsert, res, m.Select(rep, sgn, val), K(b * 8u), K(8));
    }
    Dest(res);
}

void MaxwellTranslator::ExecShfl() {
    if (guard != m.True) {
        const auto index = saved_.size();
        saved_.push_back(regs);
        const Id active = m.Fresh(), skip = m.current, join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, active, join);
        m.Emit(Op::OpLabel, active);
        guard = m.True;
        ExecShfl();
        const Id tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        Join(skip, saved_[index], tail, regs);
        saved_.pop_back();
        return;
    }
    m.Require(Capability::GroupNonUniform);
    const Id scope = K(Word(spv::Scope::Subgroup));
    const bool a_imm = ins.Bit<28>(), b_imm = ins.Bit<29>();
    const uint32_t imm_a = ins.U<20, 5>(), imm_b = ins.U<34, 13>();
    const unsigned mode = ins.U<30, 2>(), pred_dst = ins.U<48, 3>();
    const Id val = Read(ins.A()).id;
    if (Stage() == ProgramStage::Fragment && a_imm && b_imm && imm_b == ((28u << 8) | 3u)) {
        if (mode == 0u && imm_a <= 3u) {
            m.Require(Capability::GroupNonUniformQuad);
            Dest(m.Expr(m.U32, Op::OpGroupNonUniformQuadBroadcast, scope, val, K(imm_a)));
            SetPred(pred_dst, m.True);
            return;
        }
        if (mode == 3u && imm_a >= 1u && imm_a <= 3u) {
            m.Require(Capability::GroupNonUniformQuad);
            Dest(m.Expr(m.U32, Op::OpGroupNonUniformQuadSwap, scope, val, K(imm_a - 1u)));
            SetPred(pred_dst, m.True);
            return;
        }
    }
    m.Require(Capability::GroupNonUniformShuffle);
    const Id lane = SystemRegister(0);
    const Id right = a_imm ? K(imm_a) : And(Read(ins.Reg20()).id, K(31));
    const Id ctrl = b_imm ? K(imm_b) : Read(ins.Reg39()).id;
    const Id seg = And(Shr(ctrl, K(8)), K(31));
    const Id base = And(lane, seg);
    const Id limit = Or(base, And(And(ctrl, K(31)), Not(seg)));
    const Id target = mode == 0u ? Or(base, And(right, Not(seg))) :
                      mode == 1u ? Minus(lane, right) :
                      mode == 2u ? Plus(lane, right) : Xor(lane, right);
    const Id valid = mode == 1u ? Combine(m.Compare(Op::OpUGreaterThanEqual, lane, right), 0,
                                          m.Compare(Op::OpUGreaterThanEqual, target, limit))
                                : m.Compare(Op::OpULessThanEqual, target, limit);
    SetPred(pred_dst, valid);
    Dest(m.Expr(m.U32, Op::OpGroupNonUniformShuffle, scope, val, m.Select(valid, target, lane)));
}

void MaxwellTranslator::ExecVote() {
    if (guard != m.True) {
        const auto index = saved_.size();
        saved_.push_back(regs);
        const Id active = m.Fresh(), skip = m.current, join = m.Fresh();
        m.Emit(Op::OpSelectionMerge, join, spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional, guard, active, join);
        m.Emit(Op::OpLabel, active);
        guard = m.True;
        ExecVote();
        const Id tail = m.current;
        m.Emit(Op::OpBranch, join);
        m.Emit(Op::OpLabel, join);
        Join(skip, saved_[index], tail, regs);
        saved_.pop_back();
        return;
    }
    m.Require(Capability::GroupNonUniform);
    m.Require(Capability::GroupNonUniformBallot);
    m.Require(Capability::GroupNonUniformVote);
    const Id scope = K(Word(spv::Scope::Subgroup));
    const Id p = Predicate(ins.U<39, 4>());
    const Id ballot = m.Extract(m.U32, m.Expr(m.Vector(m.U32, 4), Op::OpGroupNonUniformBallot, scope, p), 0);
    Dest(ballot);
    const unsigned fn = ins.U<48, 2>();
    if (fn > 2u) { Reject("VOTE op"); return; }
    constexpr Op ops[]{Op::OpGroupNonUniformAll, Op::OpGroupNonUniformAny, Op::OpGroupNonUniformAllEqual};
    SetPred(ins.U<45, 3>(), m.Expr(m.Bool, ops[fn], scope, p));
}

void MaxwellTranslator::ExecBar() {
    if (guard != m.True || (ins.raw & 0x0000009b00000000ull) != 0x0000008000000000ull ||
        !ins.Bit<43>() || !ins.Bit<44>() || ins.U<8, 8>() || ins.U<20, 12>()) {
        Reject("BAR mode");
        return;
    }
    m.Emit(Op::OpControlBarrier, K(2), K(2), K(0x108u));
    ClearSpillSpace(2u);
}

void MaxwellTranslator::ExecMembar() {
    const unsigned scope = ins.U<8, 2>();
    const bool wg_scope_ok = (Stage() == ProgramStage::Compute || Stage() == ProgramStage::TessControl);
    const bool use_dev = (scope != 0u) || !wg_scope_ok;
    if (use_dev) has_device_barrier = true;
    m.Emit(Op::OpMemoryBarrier, K(use_dev ? 1u : 2u), K(use_dev ? (wg_scope_ok ? 0x948u : 0x848u) : 0x108u));
}

static Id ExtractVideo(Module& m, Id val, unsigned width, unsigned sel, bool sign, Id k_u32) {
    (void)k_u32;
    if (width == 2u) return val;
    const unsigned bits = (width == 1u) ? 16u : 8u;
    return m.Expr(m.U32, sign ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                  val, m.Constant(sel * bits), m.Constant(bits));
}

void MaxwellTranslator::ExecVmad() {
    if (ins.Bit<47>() || ins.Bit<55>() || ins.U<51, 2>() || ins.Bit<53>() || ins.Bit<54>()) {
        Reject("VMAD mode");
        return;
    }
    const bool b_reg = ins.Bit<50>();
    const Id sa = Read(ins.A()).id;
    const Id sb = b_reg ? Read(ins.Reg20()).id : K(ins.U<20, 16>());
    const Id sc = Read(ins.Reg39()).id;
    const Id oa = ExtractVideo(m, sa, ins.U<37, 2>(), ins.U<36, 2>(), ins.Bit<48>(), m.U32);
    const Id ob = ExtractVideo(m, sb, b_reg ? ins.U<29, 2>() : 1u, b_reg ? ins.U<28, 2>() : 0u,
                               ins.Bit<49>(), m.U32);
    Dest(Plus(Times(oa, ob), sc));
}

void MaxwellTranslator::ExecVmnmx() {
    if (ins.Bit<47>() || ins.Bit<55>()) {
        Reject("VMNMX mode");
        return;
    }
    const unsigned op = ins.U<51, 3>();
    if (op != 4u && op != 5u && op != 6u) {
        Reject("VMNMX op");
        return;
    }
    const auto extract = [&](Id val, unsigned width, unsigned sel, bool is_signed) -> Id {
        if (width == 3u) return val;
        const unsigned bits = (width == 2u) ? 16u : 8u;
        const unsigned shift = sel * bits;
        if (shift >= 32u) return zero;
        return m.Expr(m.U32, is_signed ? Op::OpBitFieldSExtract : Op::OpBitFieldUExtract,
                      val, m.Constant(shift), m.Constant(bits));
    };
    const bool b_reg = ins.Bit<50>();
    const bool a_sign = ins.Bit<48>();
    const bool b_sign = ins.Bit<49>();
    const bool dst_sign = ins.Bit<54>();
    const bool take_max = ins.Bit<56>();
    const Id sa = Read(ins.A()).id;
    const Id sb = b_reg ? Read(ins.Reg20()).id : K(ins.U<20, 16>());
    const Id sc = Read(ins.Reg39()).id;
    const Id oa = extract(sa, ins.U<37, 2>(), ins.U<36, 2>(), a_sign);
    const Id ob = extract(sb, b_reg ? ins.U<29, 2>() : 2u, b_reg ? ins.U<28, 2>() : 0u, b_sign);
    const Id cmp1 = m.Compare(take_max ? (b_sign ? Op::OpSGreaterThan : Op::OpUGreaterThan)
                                       : (b_sign ? Op::OpSLessThan : Op::OpULessThan),
                              oa, ob);
    const Id lhs = m.Select(cmp1, oa, ob);
    if (op == 4u) {
        Dest(Plus(lhs, sc));
        return;
    }
    const bool op2_max = (op == 6u);
    const Id cmp2 = m.Compare(op2_max ? (dst_sign ? Op::OpSGreaterThan : Op::OpUGreaterThan)
                                      : (dst_sign ? Op::OpSLessThan : Op::OpULessThan),
                              lhs, sc);
    Dest(m.Select(cmp2, lhs, sc));
}

void MaxwellTranslator::ExecVsetp() {
    const bool b_reg = ins.Bit<50>();
    const Id sa = Read(ins.A()).id;
    const Id sb = b_reg ? Read(ins.Reg20()).id : K(ins.U<20, 16>());
    const Id oa = ExtractVideo(m, sa, ins.U<37, 2>(), ins.U<36, 2>(), ins.Bit<48>(), m.U32);
    const Id ob = ExtractVideo(m, sb, b_reg ? ins.U<29, 2>() : 1u, b_reg ? ins.U<28, 2>() : 0u,
                               ins.Bit<49>(), m.U32);
    const unsigned vcmp = ins.U<43, 5>();
    unsigned cmp = 0u;
    if (vcmp <= 3u) cmp = vcmp;
    else if (vcmp >= 16u && vcmp <= 19u) cmp = vcmp - 12u;
    else { Reject("VSETP compare"); return; }
    const Id res = IntCmp(m, oa, ob, cmp, ins.Bit<49>(), zero);
    const Id rhs = Predicate(ins.U<39, 4>());
    const unsigned bop = ins.U<45, 2>();
    SetPred(ins.U<3, 3>(), Combine(res, bop, rhs));
    SetPred(ins.U<0, 3>(), Combine(Inv(res), bop, rhs));
}


} // namespace mariachii::shader::native::maxwell_detail
