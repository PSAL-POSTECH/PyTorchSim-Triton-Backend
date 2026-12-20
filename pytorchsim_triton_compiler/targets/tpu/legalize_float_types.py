"""tpu-legalize-float-types: every convert to or from an 8-bit float as Zvfofp8min's instruction (format in vtype.altfmt,
e8 = E4M3, e8alt = E5M2), then every fp8 left in a type retyped to i8. The vector unit only converts fp8: arithmetic on
it is refused."""
from ...passes.utils import fp8
from ...passes.utils.fp8 import Fp8Refused

_LMUL = {1: "mf8", 2: "mf4", 4: "mf2", 8: "m1", 16: "m2", 32: "m4", 64: "m8"}

_UNARY_ASM = "li t0, {n}\nvsetvli zero, t0, {sew}, {lmul}, ta, ma\n{op} $0, $1"
_UNARY_CONSTRAINTS = "=&^vr,^vr,~{t0}"


def run(module, *, subtarget, **_):
    """Lower every fp8 op in `module` in place; a module without fp8 is left as it is."""
    from ...passes.utils.ir_utils import walk
    if not any(fp8.has_fp8(o) for o in walk(module.operation)):
        return module
    vlen = subtarget.vlen_bits
    _rewrite_converts(module, vlen)
    fp8.rewrite_constants(module)
    fp8.verify_no_fp8_arithmetic(module)
    fp8.rewrite_storage(module)
    return module


def _rewrite_converts(module, vlen):
    """Every truncf/extf across an fp8 -> one Zvfp8 convert: f32 -> fp8 in one rounding
    (vfncvt.f.f.q), f16 -> fp8 (vfncvt.f.f.w), fp8 -> f16 (vfwcvt.f.f.v) then extf to the rest."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ...passes.utils.ir_utils import walk
    todo = [o for o in walk(module.operation) if o.name in ("arith.truncf", "arith.extf")
            and (fp8.get_fp8_vector(o.results[0]) or fp8.get_fp8_vector(o.operands[0]))]
    for op in todo:
        res, src = op.results[0], op.operands[0]
        with ir.InsertionPoint(op), op.location:
            if fp8.get_fp8_vector(res):
                n, sew = fp8.get_fp8_vector(res)
                wide = ir.VectorType(src.type).element_type
                if fp8.is_a(wide, ir.F32Type):
                    bits = _build_convert(src, n, vlen, sew, "vfncvt.f.f.q", 4)
                elif fp8.is_a(wide, ir.F16Type):
                    bits = _build_convert(src, n, vlen, sew, "vfncvt.f.f.w", 2)
                else:
                    raise Fp8Refused(f"{wide} -> fp8 has no one-rounding Zvfp8 convert: {op}")
                new = fp8.build_from_i8(bits, res.type)
            else:
                n, sew = fp8.get_fp8_vector(src)
                half = _build_convert(_build_as_i8(src), n, vlen, sew, "vfwcvt.f.f.v", 2,
                                      to=ir.F16Type.get())
                new = half if half.type == res.type else arith.ExtFOp(res.type, half).result
        res.replace_all_uses_with(new)
        op.erase()


def _build_convert(src, n, vlen, sew, op, ratio, to=None):
    """One Zvfp8 convert of `src` (n elements); `ratio` is the wide side's bits over 8, and the
    result is i8 unless `to` names the wide element type."""
    return _build_asm([src], n, vlen, sew, op, 64 // ratio, to=to)


def _build_asm(operands, n, vlen, sew, op, max_eighths, to=None):
    """`op` under `vsetvli n, sew` as inline asm over scalable registers: each fixed operand inserted
    at element 0, the fixed result extracted back. THE VSETVLI IS THE i8 SIDE's: a wide operand is the
    same scalable count at a wider LMUL, so `max_eighths` keeps the widest within m8."""
    import mlir.ir as ir
    from mlir.dialects import llvm
    eighths = _get_eighths(n, vlen)
    if eighths > max_eighths:
        raise Fp8Refused(f"an {n}-element fp8 {op} needs LMUL {eighths}/8 on the e8 side, and its "
                         f"widest operand would pass m8")
    i64 = ir.IntegerType.get_signless(64)
    big = []
    for v in operands:
        sc = ir.VectorType.get([eighths], ir.VectorType(v.type).element_type, scalable=[True])
        big.append(ir.Operation.create(
            "llvm.intr.vector.insert", results=[sc], operands=[llvm.PoisonOp(sc).result, v],
            attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0])
    out_elt = to if to is not None else ir.IntegerType.get_signless(8)
    out_sc = ir.VectorType.get([eighths], out_elt, scalable=[True])
    asm = _UNARY_ASM.format(n=n, sew=sew, lmul=_LMUL[eighths], op=op)
    got = llvm.InlineAsmOp(out_sc, big, asm, _UNARY_CONSTRAINTS,
                           has_side_effects=False, asm_dialect=0).res
    return ir.Operation.create(
        "llvm.intr.vector.extract", results=[ir.VectorType.get([n], out_elt)], operands=[got],
        attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]


def _get_eighths(n, vlen):
    """The e8 side's LMUL in eighths for n elements: the scalable count k with vscale * k >= n."""
    vscale, k = vlen // 64, 1
    while vscale * k < n:
        k *= 2
    return k


def _build_as_i8(v):
    """`v`, an fp8 vector, as the i8 vector of its bits."""
    import mlir.ir as ir
    from mlir.dialects import vector
    vt = ir.VectorType(v.type)
    return vector.BitCastOp(ir.VectorType.get(list(vt.shape), ir.IntegerType.get_signless(8)), v).result
