"""lower_fp8_convert: an E4M3FN vector widened to f32, or narrowed from it, as the v6e converts on a machine that
states FP8_B11_KEY (it has no E4M3FN convert): widened by the Misc unit's E4M3B11FNUZ unpack of its bits
(misc.unpack_b11), a multiply by 16 and selects for its -0 and NaN; narrowed by integer arithmetic to nearest even.
Every other convert stays as it is, for fp8_to_zvfp8, which refuses it on a machine whose isa has no Zvfofp8min."""

from ...passes.utils.ir_utils import walk
from ...passes.utils.vcix import bitcast, from_unit, unit_vector
from .pytorchsim_tpu import MiscUnpackB11Op
from ...passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

FP8_B11_KEY = "tpu_vpu_fp8_b11"

MARKERS = ("arith.extf", "arith.truncf")


def converts(subtarget):
    """Whether `subtarget` states FP8_B11_KEY: its 8-bit float converts are this rule's."""
    return bool(int(subtarget.cp.get(FP8_B11_KEY, 0)))


def run(module, *, subtarget, **_):
    """Each rank-1 E4M3FN -> f32 extf and f32 -> E4M3FN truncf, replaced where it stands, when the machine
    states FP8_B11_KEY."""
    if not converts(subtarget):
        return module
    for op in [o for o in walk(module.operation) if o.name in MARKERS]:
        if _is_e4m3fn_f32(op.operands[0].type, op.results[0].type):
            _widen(op)
        elif _is_e4m3fn_f32(op.results[0].type, op.operands[0].type):
            _narrow(op)
    return module


def _is_e4m3fn_f32(narrow, wide):
    """Are `narrow` and `wide` rank-1 vectors of one length, of E4M3FN and of f32?"""
    from mlir.ir import F32Type, Float8E4M3FNType, VectorType
    try:
        n, w = VectorType(narrow), VectorType(wide)
        Float8E4M3FNType(n.element_type)
    except (TypeError, ValueError):
        return False
    return n.rank == 1 and w.rank == 1 and n.shape == w.shape and isinstance(w.element_type, F32Type)


def _splat(vt, value):
    """An arith.constant of `vt` holding `value` everywhere: an int for an integer element (two's complement
    above 2^31), a float for a float one."""
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, FloatAttr, IntegerAttr, IntegerType
    elt = vt.element_type
    if isinstance(elt, IntegerType):
        bits = IntegerType(elt).width
        attr = IntegerAttr.get(elt, value - (1 << bits) if value >= 1 << (bits - 1) else value)
    else:
        attr = FloatAttr.get(elt, value)
    return arith.ConstantOp(vt, DenseElementsAttr.get_splat(vt, attr)).result


def _widen(op):
    """`op` as the v6e's widening: the bytes put first in a word vector through misc.unpack_b11 (y), then
    y * 16, -0 where y is a NaN (0x80), and a NaN where |y| > 29 (0x7F, 0xFF)."""
    from mlir.dialects import arith, vector
    from mlir.ir import DenseI64ArrayAttr, F32Type, IntegerType, InsertionPoint, Operation, VectorType
    x = op.operands[0]
    n = VectorType(x.type).shape[0]
    u = unit_vector(n)
    i8, i32, i64 = (IntegerType.get_signless(b) for b in (8, 32, 64))
    vi, vf = VectorType.get([n], i32), VectorType.get([n], F32Type.get())
    with InsertionPoint(op), op.location:
        b = vector.BitCastOp(VectorType.get([n], i8), x).result
        first = Operation.create("vector.shuffle", results=[VectorType.get([4 * u], i8)], operands=[b, b],
                                 attributes={"mask": DenseI64ArrayAttr.get(list(range(n)) + [-1] * (4 * u - n))})
        words = vector.BitCastOp(VectorType.get([u], i32), first.results[0]).result
        vl = arith.ConstantOp(i64, n).result
        y = from_unit(MiscUnpackB11Op(VectorType.get([u], i32), words, vl).result, n)
        yf = bitcast(y, vf)
        mag = bitcast(arith.AndIOp(y, _splat(vi, 0x7FFFFFFF)).result, vf)
        nan = arith.CmpFOp(arith.CmpFPredicate.UNE, yf, yf).result
        z = arith.MulFOp(yf, _splat(vf, 16.0)).result
        big = arith.CmpFOp(arith.CmpFPredicate.OGT, mag, _splat(vf, 29.0)).result
        z = arith.SelectOp(nan, _splat(vf, -0.0), z).result
        z = arith.SelectOp(big, _splat(vf, float("nan")), z).result
    op.results[0].replace_all_uses_with(z)
    op.erase()


def _narrow(op):
    """`op` as the v6e's narrowing on the f32 bits a: below 2^-6, |a| + 2^14 rounds it to a subnormal code;
    else |a| rebiased, rounded to nearest even and shifted; a NaN, or |a| past 464, the NaN code; the sign."""
    from mlir.dialects import arith, vector
    from mlir.ir import F32Type, InsertionPoint, IntegerType, VectorType
    x = op.operands[0]
    n = VectorType(x.type).shape[0]
    i8, i32 = IntegerType.get_signless(8), IntegerType.get_signless(32)
    vi, vf = VectorType.get([n], i32), VectorType.get([n], F32Type.get())
    with InsertionPoint(op), op.location:
        a = bitcast(x, vi)
        m = arith.AndIOp(a, _splat(vi, 0x7FFFFFFF)).result
        high = arith.ShRUIOp(a, _splat(vi, 20)).result
        sign = arith.AndIOp(a, _splat(vi, 0x80000000)).result
        nan = arith.CmpFOp(arith.CmpFPredicate.UNE, x, x).result
        sub = arith.AddFOp(bitcast(m, vf), _splat(vf, 16384.0)).result
        lsb = arith.AndIOp(high, _splat(vi, 1)).result
        normal = arith.AddIOp(m, _splat(vi, 0xC407FFFF)).result
        small = arith.CmpIOp(arith.CmpIPredicate.slt, m, _splat(vi, 0x3C800000)).result
        big = arith.CmpIOp(arith.CmpIPredicate.sge, m, _splat(vi, 0x43E80001)).result
        sub = arith.AddIOp(bitcast(sub, vi), _splat(vi, 0xB9800000)).result
        normal = arith.ShRUIOp(arith.AddIOp(normal, lsb).result, _splat(vi, 20)).result
        code = arith.SelectOp(small, sub, normal).result
        code = arith.SelectOp(big, _splat(vi, 127), code).result
        code = arith.SelectOp(nan, _splat(vi, 127), code).result
        code = arith.OrIOp(code, arith.ShRUIOp(sign, _splat(vi, 24)).result).result
        q = arith.TruncIOp(VectorType.get([n], i8), code).result
        got = vector.BitCastOp(op.results[0].type, q).result
    op.results[0].replace_all_uses_with(got)
    op.erase()
