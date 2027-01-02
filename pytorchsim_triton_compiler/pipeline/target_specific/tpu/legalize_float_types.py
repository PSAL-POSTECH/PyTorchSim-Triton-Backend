"""tpu-legalize-float-types, the target's first pass: every convert to or from an 8-bit float as explicit ops, each
dot's 8-bit float operands named on it for lower_dot, then every fp8 left in a type retyped to i8. The vector unit
only converts fp8: arithmetic on it is refused. A bf16 vector subtracted from a scalar and a minimum or maximum of
bf16 that carries a NaN are computed in f32, and a test of bf16 for one value is a test of its bits."""
import math
import struct

from ....support import fp8
from ....support.fp8 import Fp8Refused
from ....support.ir_utils import producer
from ....support.math_ops import EXTREMES, FUNCTIONS

# The isa extension of the official fp8 converts (Zvfofp8min); without it the v6e's E4M3FN rules hold.
FP8_EXTENSION = "zvfofp8min"
# The attributes a dot carries for its fp8 A and B: "e4m3" or "e5m2".
FP8_OPERAND_ATTRS = ("a_fp8", "b_fp8")
_FORMATS = {"e8": "e4m3", "e8alt": "e5m2"}


def run(module, *, subtarget, **_):
    """Lower in place every fp8 op in `module`, the tests of bf16 for one value, each bf16 subtraction from a scalar
    and each extreme of bf16 that carries a NaN."""
    from ....support.ir_utils import walk
    _compare_bf16_bits(module)
    _subtract_from_scalars_in_f32(module)
    _extremes_in_f32(module)
    if not any(fp8.has_fp8(o) for o in walk(module.operation)):
        return module
    _name_dot_operands(module)
    _rewrite_converts(module, FP8_EXTENSION in subtarget.isa)
    fp8.rewrite_constants(module)
    fp8.verify_no_fp8_arithmetic(module)
    fp8.rewrite_storage(module)
    for op in walk(module.operation, "vector.bitcast"):
        if op.operands[0].type == op.results[0].type:
            op.results[0].replace_all_uses_with(op.operands[0])
            op.erase()
    return module


def _compare_bf16_bits(module):
    """Each test of bf16 values, widened for it, for being one constant that is neither zero nor a NaN, as the test for
    its bits: those alone are equal to it, and a register holds twice as many of them."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.ir_utils import name_of, producer, walk
    from ....support.vcix import bitcast
    tests = {arith.CmpFPredicate.OEQ: arith.CmpIPredicate.eq, arith.CmpFPredicate.UNE: arith.CmpIPredicate.ne}
    for op in [o for o in walk(module.operation) if o.name == "arith.cmpf"]:
        test = tests.get(arith.CmpFPredicate(ir.IntegerAttr(op.attributes["predicate"]).value))
        wide, value = producer(op.operands[0]), _splat_value(op.operands[1])
        if (None in (test, value) or name_of(wide) != "arith.extf"
                or not isinstance(wide.operands[0].type, ir.VectorType)
                or not isinstance(ir.VectorType(wide.results[0].type).element_type, ir.F32Type)):
            continue
        x = wide.operands[0]
        vt = ir.VectorType(x.type)
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        if not isinstance(vt.element_type, ir.BF16Type) or bits & 0xFFFF or not value or math.isnan(value):
            continue
        with ir.InsertionPoint(op), op.location:
            vi = ir.VectorType.get(vt.shape, ir.IntegerType.get_signless(16))
            same = arith.CmpIOp(test, bitcast(x, vi), _splat(vi, bits >> 16)).result
        op.results[0].replace_all_uses_with(same)
        op.erase()


def _extremes_in_f32(module):
    """Each minimum and maximum of bf16 vectors that carries a NaN (pytorchsim.math's: tl.PropagateNan.ALL) computed
    in f32. The Misc unit's, which lower_math puts an extreme on, take f32 alone, and the vector unit's vfmin and vfmax
    drop a NaN, which llc makes up with a compare and a merge of each operand. An extreme of values widened from bf16
    is one of them, a bf16 value: an operand that another extreme here made is taken in f32, so a chain of them is
    widened at its leaves and narrowed at its end alone."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.ir_utils import walk
    wide = {}                   # the narrowed result of an extreme made here -> its f32 value
    for op in [o for o in walk(module.operation) if o.name in EXTREMES.values()]:
        ty = op.results[0].type
        if not isinstance(ty, ir.VectorType) or not isinstance(ir.VectorType(ty).element_type, ir.BF16Type):
            continue
        f32 = ir.VectorType.get(ir.VectorType(ty).shape, ir.F32Type.get())
        with ir.InsertionPoint(op), op.location:
            args = [wide[v] if v in wide else arith.ExtFOp(f32, v).result for v in op.operands]
            got = ir.Operation.create(op.name, results=[f32], operands=args, loc=op.location).results[0]
            narrow = arith.TruncFOp(ty, got).result
        op.results[0].replace_all_uses_with(narrow)
        op.erase()
        wide[narrow] = got
    for narrow in wide:
        if not list(narrow.uses):
            narrow.owner.erase()


def _splat_value(v):
    """The float that every element of the constant `v` is, None of any other value."""
    import mlir.ir as ir
    from ....support.ir_utils import name_of, producer
    made = producer(v)
    if name_of(made) == "vector.broadcast":
        made = producer(made.operands[0])
    if name_of(made) != "arith.constant":
        return None
    value = made.attributes["value"]
    if isinstance(value, ir.DenseElementsAttr) and value.is_splat:
        value = value.get_splat_value()
    return ir.FloatAttr(value).value if isinstance(value, ir.FloatAttr) else None


def _subtract_from_scalars_in_f32(module):
    """Each bf16 subtraction of a vector, or of an element of a fused dot's body, from a scalar as one on f32 between
    casts, which rounds to the same bf16. llc makes one instruction of it, vfrsub.vf, and QEMU and gem5 have no bf16
    form of that one."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.ir_utils import FUSED_DOT_OP, name_of, op_of, producer, walk
    for op in walk(module.operation, "arith.subf"):
        ty, scalar = op.results[0].type, op.operands[0]
        if isinstance(ty, ir.VectorType):
            f32 = ir.VectorType.get(ir.VectorType(ty).shape, ir.F32Type.get())
            of_bf16 = isinstance(ir.VectorType(ty).element_type, ir.BF16Type)
            from_scalar = name_of(producer(scalar)) in ("arith.constant", "vector.broadcast")
        else:
            f32 = ir.F32Type.get()
            of_bf16 = isinstance(ty, ir.BF16Type) and name_of(op_of(op.parent)) == FUSED_DOT_OP
            from_scalar = (scalar.owner if isinstance(scalar, ir.BlockArgument)
                           else op_of(scalar.owner).block) != op.block
        if not of_bf16 or not from_scalar:
            continue
        with ir.InsertionPoint(op), op.location:
            wide = arith.SubFOp(*(arith.ExtFOp(f32, v).result for v in op.operands)).result
            op.results[0].replace_all_uses_with(arith.TruncFOp(ty, wide).result)
        op.erase()


def _name_dot_operands(module):
    """Each dot's 8-bit float A and B named by its format (FP8_OPERAND_ATTRS), which the retype to i8 loses."""
    import mlir.ir as ir
    from ....support.ir_utils import DOT_OPS, walk
    for op in walk(module.operation, *DOT_OPS):
        for name, v in zip(FP8_OPERAND_ATTRS, op.operands[:2]):
            sew = fp8.get_fp8_sew(ir.ShapedType(v.type).element_type)
            if sew is not None:
                op.attributes[name] = ir.StringAttr.get(_FORMATS[sew])


def _rewrite_converts(module, official):
    """Every extf/truncf across an fp8, through f32 (bf16 and f16 on its either side): with Zvfofp8min, its
    instructions (fp8 <-> bf16, f32 -> fp8); without, the v6e's E4M3FN rules (_widen_e4m3, _narrow_e4m3), and an
    E5M2 convert refused. An f64 one and a scalar one are refused."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.ir_utils import walk
    todo = [o for o in walk(module.operation) if o.name in ("arith.truncf", "arith.extf")
            and (fp8.holds_fp8(o.results[0].type) or fp8.holds_fp8(o.operands[0].type))]
    for op in todo:
        res, src = op.results[0], op.operands[0]
        narrow = res if fp8.holds_fp8(res.type) else src
        got = fp8.get_fp8_vector(narrow)
        if got is None:
            raise Fp8Refused(f"a scalar fp8 convert: the vector unit converts fp8 vectors: {op}")
        n, sew = got
        wide = ir.VectorType((src if narrow is res else res).type).element_type
        if fp8.is_a(wide, ir.F64Type):
            raise Fp8Refused(f"an f64 <-> fp8 convert: the vector unit has none: {op}")
        if not official and sew != "e8":
            raise Fp8Refused(f"an E5M2 convert on a machine whose isa does not name {FP8_EXTENSION}: the v6e "
                             f"converts E4M3FN alone: {op}")
        f32, bf16 = (ir.VectorType.get([n], t) for t in (ir.F32Type.get(), ir.BF16Type.get()))
        i8 = ir.VectorType.get([n], ir.IntegerType.get_signless(8))
        with ir.InsertionPoint(op), op.location:
            if narrow is src:
                bits = _as_i8(src, i8)
                if official:
                    half = _convert(bf16, bits, sew)
                    new = half if res.type == bf16 else _from_f32(arith.ExtFOp(f32, half).result, res.type)
                else:
                    new = _from_f32(_widen_e4m3(bits, f32), res.type)
            else:
                if official and fp8.is_a(wide, ir.BF16Type):
                    bits = _convert(i8, src, sew)
                else:
                    x = src if fp8.is_a(wide, ir.F32Type) else arith.ExtFOp(f32, src).result
                    bits = _convert(i8, x, sew) if official else _narrow_e4m3(x, i8)
                new = _from_i8(bits, res.type)
        res.replace_all_uses_with(new)
        op.erase()


def _convert(ty, x, sew):
    from .pytorchsim_tpu import Fp8ConvertOp
    return Fp8ConvertOp(ty, x, e5m2=(sew == "e8alt") or None).result


def _as_i8(v, i8):
    from mlir.dialects import vector
    return vector.BitCastOp(i8, v).result


def _from_i8(v, ty):
    from mlir.dialects import vector
    return vector.BitCastOp(ty, v).result


def _from_f32(x, ty):
    """The f32 vector `x` as `ty`: itself, or truncf to bf16 or f16, exact for any fp8 value."""
    from mlir.dialects import arith
    return x if x.type == ty else arith.TruncFOp(ty, x).result


def _splat(vt, value):
    """`value` broadcast to `vt` from a scalar constant -- an int for an integer element (two's complement above
    2^31), a float for a float one -- so tpu-legalize-vectors, cutting the vector, cuts it too."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
    elt = vt.element_type
    if isinstance(elt, ir.IntegerType):
        bits = ir.IntegerType(elt).width
        attr = ir.IntegerAttr.get(elt, value - (1 << bits) if value >= 1 << (bits - 1) else value)
    else:
        attr = ir.FloatAttr.get(elt, value)
    return vector.BroadcastOp(vt, arith.ConstantOp(elt, attr).result).result


def _is_nan(mag):
    """Whether the f32 of the bits `mag`, its sign cleared, is a NaN: one compare. llc makes two and an OR of their
    masks of an f32 compared with itself."""
    from mlir.dialects import arith
    return arith.CmpIOp(arith.CmpIPredicate.ugt, mag, _splat(mag.type, 0x7F800000)).result


def _widen_e4m3(bits, f32):
    """E4M3FN bytes as the v6e widens them: the Misc unit's E4M3B11FNUZ unpack (y), then y * 16, -0 where y is a
    NaN (0x80), and a NaN where |y| > 29 (0x7F, 0xFF)."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.vcix import bitcast
    from .pytorchsim_tpu import MiscUnpackB11Op
    vi = ir.VectorType.get(ir.VectorType(f32).shape, ir.IntegerType.get_signless(32))
    y = MiscUnpackB11Op(f32, bits).result
    mag = arith.AndIOp(bitcast(y, vi), _splat(vi, 0x7FFFFFFF)).result
    nan = _is_nan(mag)
    z = arith.MulFOp(y, _splat(f32, 16.0)).result
    big = arith.CmpFOp(arith.CmpFPredicate.OGT, bitcast(mag, f32), _splat(f32, 29.0)).result
    z = arith.SelectOp(nan, _splat(f32, -0.0), z).result
    return arith.SelectOp(big, _splat(f32, float("nan")), z).result


def _narrow_e4m3(x, i8):
    """The E4M3FN bytes of the f32 vector `x`, those the v6e narrows it to: rounded to nearest even, past 464 or a NaN the
    NaN code. The adder rounds: beside 2^20 times the power of two under a value m, which for a subnormal code is 2^-6, only
    three bits of m's fraction are left, as an integer in the sum's low bits. The code is that integer with eight times the
    exponent, so the low byte of the sum's bits and the added power's bits >> 20, but for 104, which the power's own low bits
    bring (an even number: a tie stays one). 480 is the NaN code's own value. The sign goes over it, unless x has none: of a
    NaN x then, the sign is not kept."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.vcix import bitcast
    vf = ir.VectorType(x.type)
    vi = ir.VectorType.get(vf.shape, ir.IntegerType.get_signless(32))
    a, signed = bitcast(x, vi), not _is_never_negative(x)
    m = arith.AndIOp(a, _splat(vi, 0x7FFFFFFF)).result if signed else a
    m = arith.MinUIOp(m, _splat(vi, 0x43F00000)).result
    power = arith.MaxUIOp(arith.AndIOp(m, _splat(vi, 0x7F800000)).result, _splat(vi, 0x3C800000)).result
    power = arith.AddIOp(power, _splat(vi, (20 << 23) + 256 - 104)).result
    rounded = arith.AddFOp(bitcast(m, vf), bitcast(power, vf)).result
    code = arith.AddIOp(bitcast(rounded, vi), arith.ShRUIOp(power, _splat(vi, 20)).result).result
    if signed:
        sign = arith.AndIOp(arith.ShRUIOp(a, _splat(vi, 24)).result, _splat(vi, 0x80)).result
        code = arith.AddIOp(code, sign).result
    return arith.TruncIOp(i8, code).result


def _is_never_negative(v):
    """Whether no element of `v` but a NaN has its sign set, by the op that makes it."""
    op = producer(v)
    return op is not None and op.name in ("math.absf", "math.exp", "math.exp2", FUNCTIONS["math.exp"])
