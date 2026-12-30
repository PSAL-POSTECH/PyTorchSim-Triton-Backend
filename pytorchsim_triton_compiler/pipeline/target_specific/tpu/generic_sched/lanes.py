"""lanes: what the numbers of the lanes decide. A tile whose columns wrap round the lanes is loaded by several transfers,
each some of its lanes (legalize_transfers), and a reader that keeps what it loads in those of one alone, by a select on
the lane's number, needs no other. Lanes are the bits of an int; None is every lane, or that it is not known."""
import operator

from .....support.descriptor import read_subview
from .....support.ir_utils import elem_bits, name_of, producer

_ARITH = {"arith.addi": operator.add, "arith.subi": operator.sub, "arith.muli": operator.mul}
_SAME = ("vector.broadcast", "vector.extract", "llvm.intr.vector.extract", "arith.trunci", "arith.index_cast")
_COMPARE = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]     # cmpi's predicates, signed


def take_sides(s, module):
    """The selects of `module` on the lanes' numbers that go one way in every lane, each the value it takes. How many."""
    memo, n = {}, 0
    for op in [o for o in s.u.walk(module.operation) if o.name == "arith.select"]:
        holds = _by_lane(op.operands[0], s.subtarget.vector_lanes, memo)
        if holds is not None and len(set(holds)) == 1:
            op.results[0].replace_all_uses_with(op.operands[1 if holds[0] else 2])
            op.erase()
            n += 1
    return n


def moved(transfer):
    """The lanes of its tile, axis 0, that `transfer` moves."""
    lo, hi = (read_subview(transfer) or {}).get(0, (0, 0))
    return (1 << hi) - (1 << lo) or None


def used(value, lanes, memo):
    """The lanes, of the first `lanes`, in which an op uses the vector `value`."""
    bits = 0
    for use in value.uses:
        op, k = use.owner, use.operand_number
        holds = _by_lane(op.operands[0], lanes, memo) if name_of(op) == "arith.select" and k else None
        if holds is None:
            return None
        bits |= sum(1 << i for i, held in enumerate(holds) if bool(held) == (k == 1))
    return bits


def _by_lane(v, lanes, memo):
    """What the integer `v`, or every element of it, is in each lane; None where that is not known."""
    if v not in memo:
        memo[v] = _compute(v, lanes, memo)
    return memo[v]


def _compute(v, lanes, memo):
    import mlir.ir as ir
    op = producer(v)
    name = name_of(op)
    if name == "pytorchsim_tpu.misc.lane_idx":
        return list(range(lanes))
    if name == "arith.constant":
        c = op.attributes["value"]
        if isinstance(c, ir.DenseElementsAttr):
            c = c.get_splat_value() if c.is_splat else None
        return [ir.IntegerAttr(c).value] * lanes if isinstance(c, ir.IntegerAttr) else None
    if name == "vector.shuffle":
        n = ir.VectorType(op.operands[0].type).shape[0]
        of = {int(k >= n) for k in ir.DenseI64ArrayAttr(op.attributes["mask"])}
        return _by_lane(op.operands[of.pop()], lanes, memo) if len(of) == 1 else None
    if name not in (*_ARITH, *_SAME, "arith.cmpi"):
        return None
    args = [_by_lane(x, lanes, memo) for x in (op.operands[:1] if name in _SAME else op.operands)]
    if None in args:
        return None
    if name == "arith.cmpi":
        test = ir.IntegerAttr(op.attributes["predicate"]).value
        return [_COMPARE[test](a, b) for a, b in zip(*args)] if test < len(_COMPARE) else None
    half = 1 << elem_bits(ir.VectorType(v.type).element_type if isinstance(v.type, ir.VectorType) else v.type) - 1
    of = _ARITH.get(name, lambda a: a)
    return [(of(*x) + half) % (2 * half) - half for x in zip(*args)]
