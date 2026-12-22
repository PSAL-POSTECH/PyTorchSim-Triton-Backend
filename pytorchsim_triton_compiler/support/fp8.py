"""What the fp8 lowerings of every target share: the 8-bit float types, a zero constant as i8 bits, the refusal of arithmetic
on them, and the retype of every fp8 left in a type to i8, as LLVM IR has no fp8."""
from ..contract.stop import Reason, Refusal
from .math_ops import is_elementwise

CARRIERS = ("arith.select", "arith.bitcast", "arith.constant")


class Fp8Refused(NotImplementedError, Refusal):
    """An fp8 op this target's lowering has no instruction for."""
    reason = Reason.DTYPE_NOT_RUN


class Fp8ArithmeticRefused(NotImplementedError, Refusal):
    """Arithmetic on an 8-bit float: the vector unit only converts fp8, it does not compute on it."""
    reason = Reason.DTYPE_NOT_RUN


def rewrite_constants(module):
    """Every fp8 zero constant, scalar or vector -> the i8 zero, bitcast back. Any other value would be
    rounding to the format in the compiler, which is what the instruction is for, so it is refused."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from .ir_utils import walk
    for op in [o for o in walk(module.operation) if o.name == "arith.constant"]:
        res = op.results[0]
        got = get_fp8_vector(res)
        if got is None and get_fp8_sew(res.type) is None:
            continue
        if not is_zero(op.attributes["value"]):
            raise Fp8Refused(f"a non-zero fp8 constant would be rounded by the compiler: {op}")
        i8 = ir.IntegerType.get_signless(8)
        with ir.InsertionPoint(op), op.location:
            if got is None:
                new = arith.BitcastOp(res.type, arith.ConstantOp(i8, ir.IntegerAttr.get(i8, 0)).result).result
            else:
                ty = ir.VectorType.get([got[0]], i8)
                splat = ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(i8, 0))
                zero = arith.ConstantOp(ty, splat).result
                new = build_from_i8(zero, res.type)
        res.replace_all_uses_with(new)
        op.erase()


def verify_no_fp8_arithmetic(module):
    """Refuse an arith or math op still reading or making an fp8 once the converts are gone: retyped
    to i8 it would compute on the bits."""
    from .ir_utils import walk
    for op in walk(module.operation):
        if is_elementwise(op.name) and op.name not in CARRIERS and has_fp8(op):
            raise Fp8ArithmeticRefused(f"{op.name} on an 8-bit float: fp8 is converted, not computed "
                                       f"on; widen it first: {op}")


def rewrite_storage(module):
    """Every fp8 left in a type -> i8, in place, through the bindings: results, block arguments and
    type attributes (a function's signature). What is left is memory and the moves of it, which do
    not read the format; an fp8 value still held by an attribute is refused."""
    import mlir.ir as ir
    from .ir_utils import walk
    for op in walk(module.operation):
        for r in op.results:
            r.set_type(retyped(r.type))
        for region in op.regions:
            for block in region.blocks:
                for a in block.arguments:
                    a.set_type(retyped(a.type))
        for name in [getattr(a, "name", a) for a in op.attributes]:
            attr = op.attributes[name]
            try:
                ty = ir.TypeAttr(attr).value
            except (TypeError, ValueError):
                ty = None
            if ty is not None:
                op.attributes[name] = ir.TypeAttr.get(retyped(ty))
            elif holds_fp8(getattr(attr, "type", None)):
                raise Fp8Refused(f"an fp8 value in attribute {name} has no i8 spelling here: {op}")


def build_from_i8(v, ty):
    """The i8 vector `v` as `ty`, the fp8 vector it holds the bits of."""
    from mlir.dialects import vector
    return vector.BitCastOp(ty, v).result


def get_fp8_sew(ty):
    """The vsetvli element spelling of an 8-bit float type -- e8 for E4M3, e8alt for E5M2 -- else None."""
    import mlir.ir as ir
    if ty is None:
        return None
    for cls, sew in ((ir.Float8E4M3FNType, "e8"), (ir.Float8E5M2Type, "e8alt")):
        if is_a(ty, cls):
            return sew
    return None


def get_fp8_vector(v):
    """(element count, vsetvli element) when `v` is a 1-D vector of an 8-bit float, else None."""
    import mlir.ir as ir
    if not is_a(v.type, ir.VectorType):
        return None
    vt = ir.VectorType(v.type)
    sew = get_fp8_sew(vt.element_type)
    if sew is None:
        return None
    if vt.rank != 1 or vt.scalable:
        raise Fp8Refused(f"an fp8 vector of rank {vt.rank} reached the e8 lowering: {v.type}")
    return vt.shape[0], sew


def holds_fp8(ty):
    """Is `ty` an 8-bit float, or shaped (vector, memref, tensor) over one?"""
    import mlir.ir as ir
    if ty is None:
        return False
    if is_a(ty, ir.ShapedType):
        return get_fp8_sew(ir.ShapedType(ty).element_type) is not None
    return get_fp8_sew(ty) is not None


def has_fp8(op):
    """Does any operand or result of `op` hold an 8-bit float?"""
    return any(holds_fp8(v.type) for v in list(op.operands) + list(op.results))


def retyped(ty):
    """`ty` with its 8-bit float element (or itself, if a scalar one) as i8; a function type
    argument by argument. Every other type unchanged."""
    import mlir.ir as ir
    i8 = ir.IntegerType.get_signless(8)
    if get_fp8_sew(ty) is not None:
        return i8
    if is_a(ty, ir.FunctionType):
        ft = ir.FunctionType(ty)
        return ir.FunctionType.get([retyped(t) for t in ft.inputs],
                                   [retyped(t) for t in ft.results])
    if not holds_fp8(ty):
        return ty
    if is_a(ty, ir.VectorType):
        vt = ir.VectorType(ty)
        return ir.VectorType.get(list(vt.shape), i8, scalable=list(vt.scalable_dims))
    if is_a(ty, ir.MemRefType):
        mt = ir.MemRefType(ty)
        return ir.MemRefType.get(list(mt.shape), i8, mt.layout, mt.memory_space)
    if is_a(ty, ir.UnrankedMemRefType):
        return ir.UnrankedMemRefType.get(i8, ir.UnrankedMemRefType(ty).memory_space)
    if is_a(ty, ir.RankedTensorType):
        rt = ir.RankedTensorType(ty)
        return ir.RankedTensorType.get(list(rt.shape), i8, rt.encoding)
    raise Fp8Refused(f"a type over an 8-bit float this lowering cannot retype: {ty}")


def is_a(ty, cls):
    """Is `ty` of the binding type `cls`?"""
    try:
        cls(ty)
        return True
    except (TypeError, ValueError):
        return False


def is_zero(attr):
    """Is this float constant (scalar or dense) zero everywhere? An 8-bit float dense one, whose elements the
    bindings do not read, by its splat value."""
    import mlir.ir as ir
    try:
        return all(float(x) == 0.0 for x in ir.DenseFPElementsAttr(attr))
    except (TypeError, ValueError):
        pass
    try:
        dense = ir.DenseElementsAttr(attr)
        return dense.is_splat and float(ir.FloatAttr(dense.get_splat_value()).value) == 0.0
    except (TypeError, ValueError):
        pass
    try:
        return float(ir.FloatAttr(attr).value) == 0.0
    except (TypeError, ValueError):
        return False

