"""host-legalize-float-types, the target's first pass: every bf16 and 8-bit float value and scratchpad tile is f32,
holding a value of its format. A convert to one is a rounding to it by QEMU's integer routines (softfloat f32_to_f8,
the misc unit's bf16_of) that stays f32, a bf16 op's result is rounded so, and a convert from one is the value itself;
DRAM keeps its width, and host-lower-transfer converts at the copies (widen, narrow)."""
from mlir.dialects import arith
from mlir.ir import (
    DenseElementsAttr, F32Type, FloatAttr, InsertionPoint, IntegerAttr, IntegerType, MemRefType, VectorType)

from ....support import fp8
from ....support.bank_layout import in_scratchpad
from ....support.ir_utils import walk

EQ, NE, SLT, SGT, UGE = 0, 1, 2, 4, 9
E4M3 = dict(mant=3, expmask=0xF, off=0x78, sd=20, scale=2.0 ** -9, nar_sd=16, hidden=0x80, nar_off=0x79, exp_max=0x0E,
            sig_ovf=0x0F, ovf=0x7F, nan=0x7F)
E5M2 = dict(mant=2, expmask=0x1F, off=0x70, sd=21, scale=2.0 ** -16, nar_sd=17, hidden=0x40, nar_off=0x71, exp_max=0x1D,
            sig_ovf=0x08, ovf=0x7C, nan=0x7E)
KINDS = {"bf16": None, "f8E5M2": E5M2, "f8E4M3FN": E4M3}


def _elem(ty):
    try:
        return VectorType(ty).element_type
    except (TypeError, ValueError):
        return ty


def _vector(ty):
    try:
        VectorType(ty)
        return True
    except (TypeError, ValueError):
        return False


def _fk(ty, n):
    """The float constant `n` of `ty` (scalar or vector)."""
    one = FloatAttr.get(_elem(ty), n)
    return arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, one) if _vector(ty) else one).result


def _like(ty, elem):
    try:
        return VectorType.get(list(VectorType(ty).shape), elem)
    except (TypeError, ValueError):
        return elem


def _kind(ty):
    """The name of the narrow float `ty` (or its elements) is, else None."""
    name = str(_elem(ty))
    return name if name in KINDS else None


def _int(ty):
    return IntegerType.get_signless(ty)


def _k(like, n):
    """The integer constant `n` of the type (scalar or vector) of `like`."""
    ty = like.type
    if _vector(ty):
        return arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, IntegerAttr.get(_elem(ty), n))).result
    return arith.ConstantOp(ty, IntegerAttr.get(ty, n)).result


def _sel(c, a, b):
    return arith.SelectOp(c, a, b).result


def _ne(a, n):
    return arith.CmpIOp(NE, a, _k(a, n)).result


def _eq(a, n):
    return arith.CmpIOp(EQ, a, _k(a, n)).result


def _shr(a, n):
    return arith.ShRUIOp(a, _k(a, n)).result


def _and(a, n):
    return arith.AndIOp(a, _k(a, n)).result


def bf16_bits(u):
    """The bf16 (in the low 16 bits) of the f32 whose bits are the i32 `u`: to nearest even, a NaN kept quiet
    (Coprocessor examples/tpu/misc.hpp bf16_of)."""
    high = _shr(u, 16)
    rne = _shr(arith.AddIOp(arith.AddIOp(u, _k(u, 0x7FFF)).result, _and(high, 1)).result, 16)
    nan = arith.AndIOp(_eq(_and(u, 0x7F800000), 0x7F800000), _ne(_and(u, 0x007FFFFF), 0)).result
    return _sel(nan, arith.OrIOp(high, _k(u, 0x40)).result, rne)


def f8_bits(u, p):
    """The fp8 (in the low 8 bits) of the f32 whose bits are the i32 `u`, rounded once to nearest even
    (softfloat f32_to_f8.c)."""
    e, frac, sgn = _and(_shr(u, 23), 0xFF), _and(u, 0x7FFFFF), _and(_shr(u, 24), 0x80)
    jam = _sel(_ne(_and(frac, (1 << p["nar_sd"]) - 1), 0), _k(u, 1), _k(u, 0))
    sig0 = arith.OrIOp(_shr(frac, p["nar_sd"]), jam).result
    sig1 = arith.OrIOp(sig0, _k(u, p["hidden"])).result
    ex = arith.SubIOp(e, _k(u, p["nar_off"])).result
    tiny = arith.CmpIOp(SLT, ex, _k(u, 0)).result
    dist = arith.SubIOp(_k(u, 0), ex).result
    d = _sel(arith.CmpIOp(SGT, dist, _k(u, 31)).result, _k(u, 31), dist)
    d = _sel(arith.CmpIOp(SLT, d, _k(u, 1)).result, _k(u, 1), d)
    back = arith.ShLIOp(sig1, arith.SubIOp(_k(u, 32), d).result).result
    jammed = arith.OrIOp(arith.ShRUIOp(sig1, d).result, _sel(_ne(back, 0), _k(u, 1), _k(u, 0))).result
    sig2, ex2 = _sel(tiny, jammed, sig1), _sel(tiny, _k(u, 0), ex)
    r0 = _shr(arith.AddIOp(sig2, _k(u, 8)).result, 4)
    r = _sel(_eq(_and(sig2, 0xF), 8), _and(r0, 0x7FFFFFFE), r0)
    over = arith.OrIOp(arith.CmpIOp(SGT, ex2, _k(u, p["exp_max"])).result,
                       arith.AndIOp(_eq(ex2, p["exp_max"]), arith.CmpIOp(UGE, r, _k(u, p["sig_ovf"])).result).result).result
    ex3 = _sel(_eq(r, 0), _k(u, 0), ex2)
    val = arith.AddIOp(arith.AddIOp(sgn, arith.ShLIOp(ex3, _k(u, p["mant"])).result).result, r).result
    signed_over = arith.OrIOp(sgn, _k(u, p["ovf"])).result
    special = _sel(_ne(frac, 0), _k(u, p["nan"]), signed_over)
    zero = _eq(arith.OrIOp(e, sig0).result, 0)
    got = _sel(_eq(e, 255), special, _sel(zero, sgn, _sel(over, signed_over, val)))
    return arith.TruncIOp(_like(u.type, _int(8)), got).result


def widen(x):
    """The f32 value (scalar or vector) of the narrow float `x`, exactly (fp8: softfloat f8_to_f32.c, bf16: its bits
    are the f32's upper half)."""
    kind = _kind(x.type)
    bits = arith.BitcastOp(_like(x.type, _int(16 if kind == "bf16" else 8)), x).result
    return from_bits(bits, kind)


def from_bits(bits, kind):
    """The f32 value of the narrow float `kind` whose bits are the integer `bits` (scalar or vector), exactly."""
    t = _like(bits.type, _int(32))
    b = arith.ExtUIOp(t, bits).result
    f32 = _like(bits.type, F32Type.get())
    if kind == "bf16":
        return arith.BitcastOp(f32, arith.ShLIOp(b, _k(b, 16)).result).result
    p = KINDS[kind]
    ex, fr = _and(_shr(b, p["mant"]), p["expmask"]), _and(b, (1 << p["mant"]) - 1)
    sign = arith.ShLIOp(_and(b, 0x80), _k(b, 24)).result
    normal = arith.OrIOp(sign, arith.OrIOp(arith.ShLIOp(arith.AddIOp(ex, _k(b, p["off"])).result, _k(b, 23)).result,
                                           arith.ShLIOp(fr, _k(b, p["sd"])).result).result).result
    sub = arith.OrIOp(sign, arith.BitcastOp(t, arith.MulFOp(arith.SIToFPOp(f32, fr).result, _fk(f32, p["scale"])).result).result).result
    got = _sel(_eq(ex, 0), sub, normal)
    nan = _k(b, 0x7FC00000)
    if p is E4M3:
        got = _sel(_eq(_and(b, 0x7F), 0x7F), nan, got)
    else:
        top = _eq(ex, 31)
        got = _sel(arith.AndIOp(top, _ne(fr, 0)).result, nan, _sel(arith.AndIOp(top, _eq(fr, 0)).result,
                                                                  arith.OrIOp(sign, _k(b, 0x7F800000)).result, got))
    return arith.BitcastOp(f32, got).result


def to_bits(x, kind):
    """The bits (an integer of the format's width, scalar or vector) of the f32 `x` rounded once to the narrow float
    `kind`, as QEMU's convert gives them."""
    u = arith.BitcastOp(_like(x.type, _int(32)), x).result
    return arith.TruncIOp(_like(x.type, _int(16)), bf16_bits(u)).result if kind == "bf16" else f8_bits(u, KINDS[kind])


def _round(x, kind):
    """The f32 `x` rounded to the narrow float `kind`, kept f32."""
    return from_bits(to_bits(x, kind), kind)


def _f32(x):
    """`x` (f16, f32, f64, or a narrow float that is f32 already) as f32."""
    name = str(_elem(x.type))
    if name in ("f32",) or name in KINDS:
        return x
    f32 = _like(x.type, F32Type.get())
    return (arith.TruncFOp if name == "f64" else arith.ExtFOp)(f32, x).result


def _cast(op, kind_in, kind_out):
    """An extf from a narrow float as its value (through f32 to f16 or f64), a truncf to one as the rounding to it;
    `kind_in`, `kind_out` the narrow floats its operand and result were before any was rewritten."""
    src, res = op.operands[0], op.results[0]
    with InsertionPoint(op), op.location:
        if op.name == "arith.extf" and kind_in:
            name = str(_elem(res.type))
            got = src if kind_out or name == "f32" else (
                arith.TruncFOp if name == "f16" else arith.ExtFOp)(_like(res.type, _elem_f(name)), src).result
        elif op.name == "arith.truncf" and kind_out:
            got = _round(_f32(src), kind_out)
        else:
            return
    res.replace_all_uses_with(got)
    op.erase()


def _elem_f(name):
    import mlir.ir as ir
    return {"f16": ir.F16Type, "f64": ir.F64Type}[name].get()


def _bitcast(op, kind_in, kind_out):
    """A bitcast between a narrow float and its bits: the bits of the f32 value, or the f32 value of the bits."""
    src, res = op.operands[0], op.results[0]
    if kind_in == kind_out:
        return
    if list(getattr(src.type, "shape", [])) != list(getattr(res.type, "shape", [])):
        raise NotImplementedError(f"a bitcast of a narrow float that changes the vector's length: {op}")
    with InsertionPoint(op), op.location:
        got = to_bits(src, kind_in) if kind_in else from_bits(src, kind_out)
    res.replace_all_uses_with(got)
    op.erase()


_CONVERTS = ("arith.extf", "arith.truncf")
_EXACT = ("arith.negf", "arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf", "arith.select",
          "arith.cmpf", "arith.constant", "arith.bitcast", "arith.extf", "arith.truncf")


_VECTOR_MATH = ("vector.reduction", "vector.multi_reduction", "vector.fma")


def _rounded(op, kinds):
    """A bf16 op's narrow results (`kinds`), computed on f32, rounded to bf16 again where they are read."""
    for r, kind in zip(op.results, kinds):
        if not kind:
            continue
        uses = [(u.owner, u.operand_number) for u in r.uses]
        with InsertionPoint.after(op), op.location:
            got = _round(r, kind)
        for owner, k in uses:
            owner.operands[k] = got


def _constant(op, kind):
    """A narrow float constant as the f32 one of its value; an 8-bit float one only zero, whose elements the bindings
    do not read."""
    res = op.results[0]
    f32 = _like(res.type, F32Type.get())
    attr = op.attributes["value"]
    with InsertionPoint(op), op.location:
        if kind != "bf16":
            if not fp8.is_zero(attr):
                raise fp8.Fp8Refused(f"a non-zero fp8 constant would be rounded by the compiler: {op}")
            one = FloatAttr.get(F32Type.get(), 0.0)
            value = DenseElementsAttr.get_splat(f32, one) if _vector(f32) else one
        elif _vector(f32):
            dense = DenseElementsAttr(attr)
            value = (DenseElementsAttr.get_splat(f32, FloatAttr.get(F32Type.get(), FloatAttr(
                dense.get_splat_value()).value)) if dense.is_splat else
                DenseElementsAttr.get([float(x) for x in dense], type=f32))
        else:
            value = FloatAttr.get(F32Type.get(), FloatAttr(attr).value)
        got = arith.ConstantOp(f32, value).result
    res.replace_all_uses_with(got)
    op.erase()


def retyped(ty):
    """`ty` with its narrow float element as f32: a value's type, or a scratchpad memref's; a DRAM memref keeps it."""
    if not _kind(ty) and not (_vector(ty) and _kind(VectorType(ty).element_type)):
        try:
            mt = MemRefType(ty)
        except (TypeError, ValueError):
            return ty
        if not in_scratchpad(ty) or not _kind(mt.element_type):
            return ty
        return MemRefType.get(list(mt.shape), F32Type.get(), mt.layout, mt.memory_space)
    return _like(ty, F32Type.get())


def run(module, **_):
    """Arithmetic on an 8-bit float refused; then every narrow float convert, bitcast, constant and bf16 op as f32 ops,
    each by the narrow floats it read and made before any was rewritten, then every value and scratchpad tile of a
    narrow float retyped to f32."""
    for op in walk(module.operation):
        if (op.name.split(".")[0] in ("arith", "math") and op.name not in _CONVERTS + fp8.CARRIERS
                and fp8.has_fp8(op)):
            raise fp8.Fp8ArithmeticRefused(f"{op.name} on an 8-bit float: fp8 is converted, not computed on; widen "
                                           f"it first: {op}")
    work = [(op, [_kind(v.type) for v in op.operands], [_kind(r.type) for r in op.results])
            for op in walk(module.operation)]
    for op, kind_in, kind_out in [w for w in work if any(w[1] + w[2])]:
        if op.name in _CONVERTS:
            _cast(op, kind_in[0], kind_out[0])
        elif op.name in ("arith.bitcast", "vector.bitcast"):
            _bitcast(op, kind_in[0], kind_out[0])
        elif op.name == "arith.constant":
            _constant(op, kind_out[0])
        elif (op.name.split(".")[0] in ("arith", "math") and op.name not in _EXACT) or op.name in _VECTOR_MATH:
            _rounded(op, kind_out)
    for op in walk(module.operation):
        for r in op.results:
            r.set_type(retyped(r.type))
        for region in op.regions:
            for block in region.blocks:
                for a in block.arguments:
                    a.set_type(retyped(a.type))
    return module
