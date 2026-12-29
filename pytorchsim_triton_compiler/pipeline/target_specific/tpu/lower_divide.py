"""lower_divide: the f32 divides and square roots of a machine whose vector unit has neither (FP_DIVIDE_KEY 0) on its
EUP, which computes 1 / x and 1 / sqrt(x) (lower_math.push_and_pop): a / b is a * (1 / b), sqrt(x) is x * (1 / sqrt(x))
with an infinity and a zero kept as they are. A source 1 / sqrt(x) uses the EUP's rsqrt directly.
The quotient is within an ulp of a / b where b and 1 / b are normal,
not the nearest float to it: floor(a / b) of an exact multiple can be one less. A
lane value's broadcast is computed of the lane value, and what a loop does not change before the loop. It runs ahead
of lower_lane_broadcast, which leaves no such broadcast to be seen. An f64 or f16 one, and a scalar one, stay the core's."""
import math

from ....support.ir_utils import defined_outside, op_of, producer, walk
from ....support.math_ops import MathUnlowered

from .lower_math import is_f32_vector, push_and_pop

MARKERS = ("arith.divf", "math.sqrt", "math.rsqrt")

FP_DIVIDE_KEY = "tpu_vpu_fp_divide"


def on_the_eup(subtarget):
    """Whether the machine's vector unit has no float divide or square root (FP_DIVIDE_KEY 0; unsaid, it has both)."""
    return int(subtarget.cp.get(FP_DIVIDE_KEY, 1)) == 0


def _splat(v):
    """The value every element of `v`, a constant, holds, or None."""
    from mlir.ir import DenseElementsAttr, FloatAttr
    p = producer(v)
    if p is None or p.name != "arith.constant":
        return None
    dense = DenseElementsAttr(p.attributes["value"])
    return FloatAttr(dense.get_splat_value()).value if dense.is_splat else None


def _constant(vt, x):
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, FloatAttr
    return arith.ConstantOp(vt, DenseElementsAttr.get_splat(vt, FloatAttr.get(vt.element_type, x))).result


def _reciprocal_of(c):
    """1 / c of a float `c`, a zero's an infinity of its sign."""
    return 1.0 / c if c else math.copysign(math.inf, c)


def _sqrt(x):
    """x * (1 / sqrt(x)), but x itself where it is an infinity and a zero of x's sign where it is a zero, whose
    products are a NaN."""
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, IntegerAttr, IntegerType, VectorType
    vt = VectorType(x.type)
    i32 = IntegerType.get_signless(32)
    words = VectorType.get(list(vt.shape), i32)
    equal = lambda c: arith.CmpFOp(arith.CmpFPredicate.OEQ, x, _constant(vt, c)).result
    root = arith.MulFOp(push_and_pop(x, "rsqrt"), x).result
    root = arith.SelectOp(equal(math.inf), x, root).result
    sign = arith.ConstantOp(words, DenseElementsAttr.get_splat(words, IntegerAttr.get(i32, -1 << 31))).result
    zero = arith.BitcastOp(vt, arith.AndIOp(arith.BitcastOp(words, x).result, sign).result).result
    return arith.SelectOp(equal(0.0), zero, root).result


_BUILD = {"reciprocal": lambda x: push_and_pop(x, "reciprocal"), "rsqrt": lambda x: push_and_pop(x, "rsqrt"),
          "sqrt": _sqrt}


def _before_loops(v, op):
    """`op`, or the outermost loop around it that neither makes `v` nor holds an op of the transfers' graph: what is
    made of `v` for `op` goes before it."""
    from .schedule_unit_instructions import _in_the_graph
    loop = op.parent
    while loop.name in ("affine.for", "scf.for") and defined_outside(v, op.block) \
            and not any(_in_the_graph(o) for o in walk(loop)):
        op, loop = op_of(loop), loop.parent
    return op


def _function_of(fn, v, op, made):
    """`fn` (_BUILD) of the vector `v` for its reader `op`: made of the lane value `v` broadcasts, if it is one, ahead of
    the loops around `op` that do not change it, once for all the readers it reaches (`made`)."""
    from mlir.ir import InsertionPoint, Operation, VectorType
    vt, p = VectorType(v.type), producer(v)
    src = p.operands[0] if p is not None and p.name == "vector.broadcast" else v
    at = _before_loops(src, op)
    around = at
    while around.name != "func.func":
        if (fn, src, vt, around.block) in made:
            return made[fn, src, vt, around.block]
        around = op_of(around.parent)
    with InsertionPoint(at):
        x, one = src, VectorType.get([1], vt.element_type)
        if not isinstance(src.type, VectorType):
            x = Operation.create("vector.broadcast", results=[one], operands=[src]).results[0]
        got = _BUILD[fn](x)
        if got.type != vt:
            got = Operation.create("vector.broadcast", results=[vt], operands=[got]).results[0]
    made[fn, src, vt, at.block] = got
    return got


def _quotient(op, made):
    """a / b: a times b's reciprocal, a constant b's a constant; the reciprocal alone where a is 1."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, VectorType
    a, b = op.operands
    c = _splat(b)
    if c is None:
        inverse = _function_of("reciprocal", b, op, made)
        if _splat(a) == 1.0:
            return inverse
    with InsertionPoint(op):
        if c is not None:
            inverse = _constant(VectorType(b.type), _reciprocal_of(c))
        return arith.MulFOp(a, inverse).result


def _fold_rsqrt(op):
    """Use the native 1 / sqrt(x) before expanding sqrt to x * rsqrt(x) would introduce extra rounding."""
    from mlir.dialects.math import RsqrtOp
    from mlir.ir import InsertionPoint
    root = producer(op.operands[1])
    if root is None or root.name != "math.sqrt" or _splat(op.operands[0]) != 1.0:
        return op
    with InsertionPoint(op):
        inv = RsqrtOp(root.operands[0])
    op.results[0].replace_all_uses_with(inv.result)
    op.erase()
    return inv.operation


def run(module, *, subtarget, **_):
    """Every f32 vector divide, square root and reciprocal square root on the EUP, on a machine whose vector unit has
    none."""
    from .schedule_unit_instructions import LATENCY_KEY, QUEUE_KEY, eup_registers
    if not on_the_eup(subtarget):
        return module
    ops = [o for o in walk(module.operation) if o.name in MARKERS and is_f32_vector(o.results[0].type)]
    if ops and eup_registers(subtarget) is None:
        raise MathUnlowered(f"{ops[0].name} on {subtarget.name}: its vector unit has none ({FP_DIVIDE_KEY} 0), and it "
                            f"states no EUP ({QUEUE_KEY}, {LATENCY_KEY}) to compute it")
    ops = [_fold_rsqrt(op) if op.name == "arith.divf" else op for op in ops]
    made = {}
    for op in ops:
        if op.name == "math.sqrt" and not list(op.results[0].uses):
            op.erase()
            continue
        new = _quotient(op, made) if op.name == "arith.divf" else \
            _function_of(op.name.split(".")[1], op.operands[0], op, made)
        op.results[0].replace_all_uses_with(new)
        op.erase()
    return module
