"""convert-widen-lowp: a bf16 or fp8 value is widened to f32 where a cast or an op reads it and narrowed where one makes it,
by QEMU's integer routines (softfloat f8_to_f32 / f32_to_f8, the misc unit's bf16_of). Memory keeps its width; fp8
left in a type is i8, as riscv's fp8_to_zvfp8 has it."""
from mlir.dialects import arith
from mlir.ir import (
    DenseElementsAttr, F32Type, FloatAttr, InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation,
    RankedTensorType, StringAttr, TypeAttr, VectorType)

from ...passes import forbidden_ops, pass_name
from ...passes.conversion import fp8_to_zvfp8 as fp8
from ...passes.utils.ir_utils import walk
from ...targets.host import spad

NAME = pass_name(__name__)

EQ, NE, SLT, SGT, UGE = 0, 1, 2, 4, 9
ARITH = ("arith.addf", "arith.subf", "arith.mulf", "arith.divf", "arith.remf", "arith.negf", "arith.maximumf",
         "arith.minimumf", "arith.maxnumf", "arith.minnumf", "arith.cmpf", "arith.select")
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
    t = _like(x.type, _int(32))
    b = arith.ExtUIOp(t, bits).result
    f32 = _like(x.type, F32Type.get())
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


def narrow(x, kind):
    """The narrow float `kind` of the f32 value `x`, as the bits QEMU's convert gives, as a value of that float type."""
    u = arith.BitcastOp(_like(x.type, _int(32)), x).result
    bits = (arith.TruncIOp(_like(x.type, _int(16)), bf16_bits(u)).result if kind == "bf16"
            else f8_bits(u, KINDS[kind]))
    return arith.BitcastOp(_like(x.type, _narrow_type(kind)), bits).result


def _narrow_type(kind):
    import mlir.ir as ir
    return {"bf16": ir.BF16Type, "f8E5M2": ir.Float8E5M2Type, "f8E4M3FN": ir.Float8E4M3FNType}[kind].get()


def _as_f32(x, like):
    """`x` (f16, f32, f64 or a narrow float) as f32 over the shape of `like`."""
    f32 = _like(like, F32Type.get())
    if _kind(x.type):
        return widen(x)
    name = str(_elem(x.type))
    if name == "f32":
        return x
    return (arith.TruncFOp if name == "f64" else arith.ExtFOp)(f32, x).result


def _cast(op):
    src, res = op.operands[0], op.results[0]
    with InsertionPoint(op), op.location:
        if op.name == "arith.extf" and _kind(src.type):
            got = widen(src)
            if str(_elem(res.type)) != "f32":
                got = (arith.TruncFOp if str(_elem(res.type)) == "f16" else arith.ExtFOp)(res.type, got).result
        elif op.name == "arith.truncf" and _kind(res.type):
            got = narrow(_as_f32(src, res.type), _kind(res.type))
        else:
            return
    res.replace_all_uses_with(got)
    op.erase()


def _op(op):
    """A bf16 arithmetic op as f32 arithmetic, its narrow result narrowed again."""
    kinds = [_kind(r.type) for r in op.results]
    types = [_like(r.type, F32Type.get()) if k else r.type for r, k in zip(op.results, kinds)]
    with InsertionPoint(op), op.location:
        wide = [widen(v) if _kind(v.type) else v for v in op.operands]
        new = Operation.create(op.name, results=types, operands=wide, attributes={a.name: a.attr for a in (op.attributes[i] for i in range(len(op.attributes)))})
        for r, n, k in zip(op.results, new.results, kinds):
            r.replace_all_uses_with(narrow(n, k) if k else n)
    op.erase()


def _globals(module):
    """The memref.global of an fp8 element as the i8 one, its zero initial value included."""
    for op in [o for o in walk(module.operation) if o.name == "memref.global"]:
        ty = MemRefType(TypeAttr(op.attributes["type"]).value)
        if fp8._holds_fp8(ty):
            new = MemRefType(fp8._get_retyped(ty))
            op.attributes["type"] = TypeAttr.get(new)
            if "initial_value" in op.attributes:
                if not StringAttr(op.attributes["sym_name"]).value.endswith(spad.SUFFIX):
                    raise fp8.Fp8Refused(f"an fp8 global with a value: {op}")
                i8 = _int(8)
                op.attributes["initial_value"] = DenseElementsAttr.get_splat(
                    RankedTensorType.get(list(new.shape), i8), IntegerAttr.get(i8, 0))


def run(module, **_):
    """Every cast and bf16 op over a bf16 or an fp8 as integer and f32 ops; fp8 left in the types as i8. The first pass
    of the host's codegen: refused when a pytorchsim op is left, the target having lowered every one but
    program_id, which pytorchsim_to_llvm lowers."""
    left = forbidden_ops(("pytorchsim.*", "-pytorchsim.program_id"), module)
    if left:
        raise RuntimeError(f"{NAME}: the host target left {', '.join(f'{n} x{c}' for n, c, _ in left)}, which the "
                           f"codegen does not lower. First one: {left[0][2]}")
    for op in walk(module.operation):
        if op.name in ("arith.extf", "arith.truncf"):
            _cast(op)
        elif op.name in ARITH and any(_kind(v.type) == "bf16" for v in list(op.operands) + list(op.results)):
            _op(op)
    if not any(fp8._has_fp8(o) or (o.name == "memref.global" and fp8._holds_fp8(TypeAttr(o.attributes["type"]).value))
               for o in walk(module.operation)):
        return
    fp8._rewrite_constants(module)
    fp8._check_no_fp8_arithmetic(module)
    _globals(module)
    fp8._rewrite_storage(module)
    for op in [o for o in walk(module.operation) if o.name in ("arith.bitcast", "vector.bitcast")]:
        if op.operands[0].type == op.results[0].type:
            op.results[0].replace_all_uses_with(op.operands[0])
            op.erase()
