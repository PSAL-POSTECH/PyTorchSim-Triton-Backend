"""pytorchsim-simplify-index-arithmetic: the kernel's integer index arithmetic, after legalize-vectors fixed
its vector widths, in three parts that read one fact, upstream's integer range analysis:
- no signed wrap: adds and multiplies carry `overflow<nsw>` by the premise kernel_spec.OFFSET_INDEX_BITS for
  i32 index arithmetic and by the argument extents (`arg_numels`), so the analysis bounds what they make;
- remainders: a remainder drops the terms of its dividend its divisor divides, `(m*P + r) rem P == r rem P`,
  when the analysis proves the dividend and every sum on the way to its terms non-negative (one left is
  logged);
- narrowing: arithmetic the analysis proves fits a narrower width the function reads its index vectors at is
  computed there (upstream's arith-int-range-narrowing, ArithIntRangeOpts.cpp), offered only the widths index
  vectors are cast to and lane numbers and steps are made at."""

import logging

from .. import pass_name

NAME = pass_name(__name__)
LOG = logging.getLogger(__name__)
NARROWING = "arith-int-range-narrowing"
"""Upstream's pass the narrowing part runs."""


class EmptyBound(RuntimeError):
    """Two bounds of one integer that no value meets: a premise a bound came from does not hold, and
    narrowing on would never end."""


# No signed wrap: nsw by the premise and by the transfers' extents.

def _classes():
    """(casts, unsigned casts, add, multiply): the binding classes the bounds pass through."""
    from mlir.dialects import arith, vector
    casts = (arith.IndexCastOp, arith.IndexCastUIOp, arith.ExtSIOp, arith.ExtUIOp, vector.BroadcastOp)
    return casts, (arith.IndexCastUIOp, arith.ExtUIOp), arith.AddIOp, arith.MulIOp


def _width(v):
    """The signed width the integer range analysis gives `v`'s elements (an index is 64 bits)."""
    from mlir.ir import IndexType, IntegerType, VectorType
    t = VectorType(v.type).element_type if isinstance(v.type, VectorType) else v.type
    if isinstance(t, IndexType):
        return 64
    return IntegerType(t).width if isinstance(t, IntegerType) else None


def _combine(op, ins):
    """The exact range of the add or multiply `op` of operands in the ranges `ins`."""
    from mlir.dialects import arith
    if isinstance(op.opview, arith.AddIOp):
        return ins[0][0] + ins[1][0], ins[0][1] + ins[1][1]
    corners = [x * y for x in ins[0] for y in ins[1]]
    return min(corners), max(corners)


def _fits(v, lo, hi):
    w = _width(v)
    return w is not None and -(1 << (w - 1)) <= lo and hi < (1 << (w - 1))


def _index_leaf(v):
    """True, False or None (look at its operands): whether `v` is an index by what makes it -- a program id,
    a lane number, a step, a loop counter or a constant is; a loaded value or an argument is data."""
    from mlir.dialects import arith, vector
    from mlir.ir import BlockArgument
    from ...dialect.pytorchsim import LaneIdOp, ProgramIdOp, is_memory_effect_free, loop_like
    from ..utils.ir_utils import producer
    if isinstance(v, BlockArgument):
        loop = loop_like(v.owner.owner) if v.owner.owner is not None else None
        return loop is not None and any(v == iv for iv in loop.ivs)
    o = producer(v)
    if isinstance(o.opview, (ProgramIdOp, LaneIdOp, vector.StepOp, arith.ConstantOp)):
        return True
    return None if not o.regions and is_memory_effect_free(o) else False


def _indices(values):
    """Which of `values` are indices: each is, when every integer operand of the memory-free ops that make it
    is, down to _index_leaf's answers."""
    from ..utils.ir_utils import producer
    known, todo = {}, list(values)
    while todo:
        v = todo[-1]
        if v in known:
            todo.pop()
            continue
        leaf = _index_leaf(v)
        if leaf is not None:
            known[v] = leaf
            todo.pop()
            continue
        ins = [x for x in producer(v).operands if _width(x) is not None]
        missing = [x for x in ins if x not in known]
        if missing:
            todo += missing
            continue
        known[v] = all(known[x] for x in ins)
        todo.pop()
    return known


def _index_arithmetic(func):
    """The i32 adds and multiplies of `func` that compute an index, by _indices; the premise
    kernel_spec.OFFSET_INDEX_BITS says none of them wraps."""
    from mlir.ir import IntegerType, VectorType
    from ...contract.kernel_spec import OFFSET_INDEX_BITS
    from ..utils.ir_utils import walk
    _, _, add, mul = _classes()
    ops = []
    for o in walk(func.operation):
        t = o.results[0].type if isinstance(o.opview, (add, mul)) else None
        t = VectorType(t).element_type if isinstance(t, VectorType) else t
        if isinstance(t, IntegerType) and t.width == OFFSET_INDEX_BITS:
            ops.append(o)
    known = _indices([o.results[0] for o in ops])
    return [o for o in ops if known[o.results[0]]]


class _Bounds:
    """The analysis's range of each integer of `func`, narrowed by what the transfers' extents bound."""

    def __init__(self, func, arg_numels, premised):
        from ...dialect.pytorchsim import signed_ranges
        from ..utils.ir_utils import values
        self.func = func
        ints = [v for v in values(func.operation) if _width(v) is not None]
        self.range = {v: r for v, r in zip(ints, signed_ranges(func, ints)) if r is not None}
        self.bound = {}
        self.premised = set(premised)
        self.marked = set()
        self.arg_numels = arg_numels

    def of(self, v):
        b, r = self.bound.get(v), self.range.get(v)
        if b is None or r is None:
            return b or r
        return max(b[0], r[0]), min(b[1], r[1])

    def narrow(self, v, lo, hi):
        """Bound `v` by [lo, hi]; whether that told anything new."""
        old = self.of(v)
        got = (lo, hi) if old is None else (max(lo, old[0]), min(hi, old[1]))
        if got[0] > got[1]:
            raise EmptyBound(f"{v}: the bound [{lo}, {hi}] meets the bound {old} it already "
                             f"has in no value, so a premise of one of them is wrong")
        if got == old:
            return False
        self.bound[v] = got
        return True

    def seeds(self):
        """The DRAM offset of every ungathered, uncut transfer whose first element it moves (each mask's
        constant clamp holds index 0, and no element mask selects among the box): inside its argument.
        A cut axis states its offset as digits, so the offset is the origin they wrap around, not an address."""
        from ...dialect.pytorchsim import TransferOp
        from ..utils.ir_utils import const_int, walk
        got = []
        for o in walk(self.func.operation):
            t = o.opview
            if not isinstance(t, TransferOp) or t.index is not None or t.element_masked or t.cut is not None:
                continue
            clamp = [const_int(c) for c in t.clamp]
            if None in clamp or any(not lo <= 0 < hi for lo, hi in zip(clamp[::2], clamp[1::2])):
                continue
            numel = self.arg_numels.get(t.dram_arg.value)
            if numel and self.narrow(t.dram_idx, 0, int(numel) - 1):
                got.append(t.dram_idx)
        return got

    def down(self, v):
        """What `v`'s bound makes of the operands of the op that defines it, marking that op: where their
        ranges keep it from wrapping, or for an add of non-negatives, whose wrapped sum would be negative."""
        from ..utils.ir_utils import producer
        casts, _, add, mul = _classes()
        o, b = producer(v), self.of(v)
        if o is None or b is None:
            return []
        if isinstance(o.opview, casts):
            src = o.operands[0]
            return [src] if b[0] >= 0 and _fits(src, *b) and self.narrow(src, 0, b[1]) else []
        if not isinstance(o.opview, (add, mul)):
            return []
        ins = [self.of(x) for x in o.operands]
        if None in ins:
            return []
        exact = _fits(v, *_combine(o, ins)) or o in self.premised
        if not exact and not (isinstance(o.opview, add) and min(b[0], ins[0][0], ins[1][0]) >= 0):
            return []
        self.marked.add(o)
        got = []
        for x, y in zip(o.operands, reversed(ins)):
            if isinstance(o.opview, add):
                lo, hi = b[0] - y[1], b[1] - y[0]
            elif b[0] >= 0 and y[0] > 0:
                lo, hi = 0, b[1] // y[0]
            else:
                continue
            if self.narrow(x, lo, hi):
                got.append(x)
        return got

    def up(self, v):
        """The results of `v`'s users its bound keeps inside their width, marking each such add or
        multiply."""
        casts, unsigned, add, mul = _classes()
        got = []
        for use in v.uses:
            o = use.owner
            if not isinstance(o.opview, casts + (add, mul)) or not o.results or _width(o.results[0]) is None:
                continue
            ins = [self.of(x) for x in o.operands]
            if any(r is None for r in ins):
                continue
            lo, hi = ins[0] if isinstance(o.opview, casts) else _combine(o, ins)
            if lo < 0 and isinstance(o.opview, unsigned):
                continue
            r = o.results[0]
            if not _fits(r, lo, hi):
                continue
            if isinstance(o.opview, (add, mul)):
                self.marked.add(o)
            if self.narrow(r, lo, hi):
                got.append(r)
        return got


def mark(func, arg_numels):
    """Mark `func`'s adds and multiplies nsw by the premise and by the transfers' extents; (marked, left)."""
    from ...dialect.pytorchsim import mark_no_signed_wrap
    from ..utils.ir_utils import walk
    _, _, add, mul = _classes()
    premised = _index_arithmetic(func)
    for o in premised:
        mark_no_signed_wrap(o)
    b = _Bounds(func, arg_numels, premised)
    todo = b.seeds()
    while todo:
        v = todo.pop()
        todo += b.down(v) + b.up(v)
    marked = b.marked | b.premised
    for o in b.marked - b.premised:
        mark_no_signed_wrap(o)
    left = sum(1 for o in walk(func.operation) if isinstance(o.opview, (add, mul)) and o not in marked)
    return len(marked), left


# Remainders: the terms the divisor divides dropped where the ranges prove it keeps the value.

def _casts():
    """(casts the terms are peeled through, the unsigned ones among them), as binding classes."""
    from mlir.dialects import arith
    unsigned = (arith.IndexCastUIOp, arith.ExtUIOp)
    return (arith.IndexCastOp, arith.ExtSIOp) + unsigned, unsigned


def _const(v):
    """The integer `v` is everywhere (a scalar or a splat constant), or None."""
    from mlir.dialects import arith, vector
    from ..utils.ir_utils import const_int, producer
    c = const_int(v)
    if c is not None:
        return c
    o = producer(v)
    if o is not None and isinstance(o.opview, vector.BroadcastOp):
        return _const(o.operands[0])
    if o is not None and isinstance(o.opview, arith.ConstantOp):
        from mlir.ir import DenseIntElementsAttr
        try:
            a = DenseIntElementsAttr(o.opview.value)
        except (TypeError, ValueError):
            return None
        if a.is_splat:
            return a.get_splat_value().value
    return None


def _multiple(v, p, scale=1):
    """Whether `v` times `scale` is a multiple of `p` by what divides `v` (_divisor)."""
    d = _divisor(v)
    return d == 0 or (d * scale) % p == 0


def _divisor(v, depth=0):
    """A number every value of `v` is a multiple of, by its ops (0: every value is 0): a constant's own, a
    product's the product of its factors', a sum's their gcd, a loop's induction value its start's and step's."""
    import math
    from mlir.dialects import arith, vector
    from ..utils.ir_utils import producer
    c = _const(v)
    if c is not None:
        return abs(c)
    o = producer(v)
    if o is None:
        return _induction_divisor(v)
    if depth > 32:
        return 1
    if isinstance(o.opview, _casts()[0] + (vector.BroadcastOp,)):
        return _divisor(o.operands[0], depth + 1)
    if isinstance(o.opview, arith.MulIOp):
        return _divisor(o.operands[0], depth + 1) * _divisor(o.operands[1], depth + 1)
    if isinstance(o.opview, arith.AddIOp):
        return math.gcd(_divisor(o.operands[0], depth + 1), _divisor(o.operands[1], depth + 1))
    return 1


def _induction_divisor(v):
    """gcd(start, step) of the affine.for or scf.for whose induction value `v` is, constants both; else 1."""
    import math
    from mlir.ir import BlockArgument
    from ..utils.ir_utils import name_of
    if not isinstance(v, BlockArgument) or v.arg_number != 0:
        return 1
    loop = v.owner.owner
    if name_of(loop) == "affine.for":
        lo = loop.attributes["lowerBoundMap"]
        try:
            start = int(str(lo).split("->")[-1].strip(" ()>"))
        except ValueError:
            return 1
        return math.gcd(start, int(loop.attributes["step"].value))
    if name_of(loop) == "scf.for":
        start, step = _const(loop.operands[0]), _const(loop.operands[2])
        return 1 if start is None or step is None else math.gcd(start, step)
    return 1


def _peel(o, unsigned):
    """The signedness `o` widens by when the descent from `unsigned` goes through it, else None."""
    casts, unsigned_casts = _casts()
    if not isinstance(o.opview, casts):
        return None
    u = isinstance(o.opview, unsigned_casts)
    return u if unsigned is None or unsigned == u else None


def _terms(v, unsigned=None, depth=0, scale=1, mixed=False):
    """`v` as the (term, widened unsigned, scale, mixed) its additions sum, through the casts between them
    and products by a positive constant (`scale`); a cast of the other signedness is passed `mixed`."""
    from mlir.dialects import arith
    from ..utils.ir_utils import producer
    o = producer(v)
    if o is not None and depth < 32:
        if isinstance(o.opview, arith.AddIOp):
            return (_terms(o.operands[0], unsigned, depth + 1, scale, mixed)
                    + _terms(o.operands[1], unsigned, depth + 1, scale, mixed))
        if isinstance(o.opview, arith.MulIOp):
            for k in (0, 1):
                c = _const(o.operands[k])
                if c is not None and c > 0:
                    return _terms(o.operands[1 - k], unsigned, depth + 1, scale * c, mixed)
        u = _peel(o, unsigned)
        if u is not None:
            return _terms(o.operands[0], u, depth + 1, scale, mixed)
        u = _peel(o, None)
        if u is not None:
            return _terms(o.operands[0], u, depth + 1, scale, True)
    return [(v, bool(unsigned), scale, mixed)]


def _summed(v, unsigned=None, depth=0, cast=False):
    """The values _terms passes on its way to `v`'s terms, each sum, product and cast with what they add;
    a term a cast takes is left out, as the cast says what it adds."""
    from mlir.dialects import arith
    from ..utils.ir_utils import producer
    o = producer(v)
    if o is not None and depth < 32:
        if isinstance(o.opview, arith.AddIOp):
            return [v] + [x for a in o.operands for x in _summed(a, unsigned, depth + 1)]
        if isinstance(o.opview, arith.MulIOp):
            for k in (0, 1):
                c = _const(o.operands[k])
                if c is not None and c > 0:
                    return [v] + _summed(o.operands[1 - k], unsigned, depth + 1)
        u = _peel(o, unsigned)
        if u is not None:
            return [v] + _summed(o.operands[0], u, depth + 1, True)
        u = _peel(o, None)
        if u is not None:
            return [v] + _summed(o.operands[0], u, depth + 1, True)
    return [] if cast else [v]


def _cast_to(v, ty, unsigned=False):
    """`v` at `ty`, widened as it was peeled (`unsigned`); a lane number is read at `ty` from the
    hardware, not cast to it."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, IntegerType, VectorType
    from ...dialect.pytorchsim import LaneIdOp
    from ..utils.ir_utils import producer
    o = producer(v)
    if o is not None and isinstance(o.opview, LaneIdOp):
        return LaneIdOp(ty, o.opview.lanes.value).result
    src = VectorType(v.type).element_type if isinstance(v.type, VectorType) else v.type
    dst = VectorType(ty).element_type if isinstance(ty, VectorType) else ty
    if src == dst:
        return v
    if isinstance(src, IndexType) or isinstance(dst, IndexType):
        return (arith.IndexCastUIOp if unsigned else arith.IndexCastOp)(ty, v).result
    if IntegerType(src).width < IntegerType(dst).width:
        return (arith.ExtUIOp if unsigned else arith.ExtSIOp)(ty, v).result
    return arith.TruncIOp(ty, v).result


def _kept(func, rem, why):
    """Log why `rem` stays as it is; False, as _fold answers then."""
    LOG.warning("%s: %s in %s kept, %s", NAME, rem.name, func.attributes["sym_name"], why)
    return False


def _fold(func, rem):
    """Fold `rem` when its terms allow it; whether it did."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, VectorType
    from ...dialect.pytorchsim import signed_ranges
    p = _const(rem.operands[1])
    if p is None or p <= 0:
        return False
    terms = _terms(rem.operands[0])
    rest = [(t, u, k) for t, u, k, _ in terms if not _multiple(t, p, k)]
    if not rest or len(rest) == len(terms):
        return False
    ranges = signed_ranges(func, _summed(rem.operands[0]) + [t for t, _, _, mixed in terms if mixed])
    if any(r is None or r[0] < 0 for r in ranges):
        return _kept(func, rem, "a sum of its dividend not proven non-negative")
    ty = rem.results[0].type
    if any(isinstance(t.type, VectorType) != isinstance(ty, VectorType) for t, _, _ in rest):
        return _kept(func, rem, "a term it keeps is a scalar and the remainder a vector, or the other way")
    with InsertionPoint(rem), rem.location:
        got = None
        for t, u, k in rest:
            x = _cast_to(t, ty, u)
            if k != 1:
                x = arith.MulIOp(x, _splat(ty, k)).result
            got = x if got is None else arith.AddIOp(got, x).result
        got = type(rem.opview)(got, rem.operands[1]).result
    rem.results[0].replace_all_uses_with(got)
    rem.erase()
    return True


def _splat(ty, k):
    """The integer `k` at `ty`, a scalar or every element of a vector."""
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, IntegerAttr, VectorType
    if isinstance(ty, VectorType):
        return arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, IntegerAttr.get(ty.element_type, k))).result
    return arith.ConstantOp(ty, IntegerAttr.get(ty, k)).result


def _erase_dead(func):
    """Arithmetic and vector values nothing reads, the fold's leftovers, erased: results of ops of the
    arith and vector bindings."""
    from mlir.dialects import arith, vector
    from mlir.ir import OpView
    from ..utils.ir_utils import walk
    kinds = tuple(c for d in (arith, vector) for c in vars(d).values()
                  if isinstance(c, type) and issubclass(c, OpView) and c is not OpView)
    changed = True
    while changed:
        changed = False
        for o in reversed(list(walk(func.operation))):
            if (isinstance(o.opview, kinds) and o.results and not o.regions
                    and all(not list(r.uses) for r in o.results)):
                o.erase()
                changed = True


# Narrowing: upstream's pass, offered the widths the function reads its index vectors at.

def _vector_int_widths(func):
    """The widths, below the index width (XLEN), `func` reads its index vectors at: what an index vector
    is cast to, and the integer widths lane numbers and steps are made at."""
    from mlir.dialects import arith, vector
    from mlir.ir import IndexType, IntegerType, VectorType
    from ...contract.target import XLEN
    from ...dialect.pytorchsim import LaneIdOp
    from ..utils.ir_utils import walk
    got = set()
    for o in walk(func.operation):
        if not o.results or not isinstance(o.results[0].type, VectorType):
            continue
        made = isinstance(o.opview, (LaneIdOp, vector.StepOp))
        cast = (isinstance(o.opview, (arith.IndexCastOp, arith.IndexCastUIOp))
                and isinstance(VectorType(o.operands[0].type).element_type, IndexType))
        ty = VectorType(o.results[0].type).element_type
        if (made or cast) and isinstance(ty, IntegerType) and 1 < ty.width < XLEN:
            got.add(ty.width)
    return sorted(got)


def _narrow(module, func):
    from mlir.passmanager import PassManager
    widths = _vector_int_widths(func)
    if widths:
        PassManager.parse(f"func.func({NARROWING}{{int-bitwidths-supported={','.join(map(str, widths))}}})",
                          module.context).run(func.operation)


def _decide(module, func):
    """Comparisons whose answer is the same for every value their operands can take replaced by it, and a
    mask that is then all true taken out of what reads it: an `andi` with it is its other operand, a `select`
    on it its true value. A mask every lane of a loop's trips passes -- a walk's columns all below the extent
    it is masked to -- is no work. The ranges are exact for what makes indices (_range): a loop counter takes
    only the values its step reaches, which upstream's analysis widens to the bound."""
    from mlir.dialects import arith
    from mlir.ir import BoolAttr, DenseElementsAttr, InsertionPoint, IntegerType, VectorType
    from ..utils.ir_utils import walk
    memo, folded = {}, 0
    for o in list(walk(func.operation)):
        if not isinstance(o.opview, arith.CmpIOp):
            continue
        answer = _compare(o, _range(o.operands[0], memo), _range(o.operands[1], memo))
        if answer is None:
            continue
        t = o.results[0].type
        with InsertionPoint(o), o.location:
            attr = (DenseElementsAttr.get_splat(t, BoolAttr.get(answer)) if isinstance(t, VectorType)
                    else BoolAttr.get(answer))
            c = arith.ConstantOp(t, attr)
        o.results[0].replace_all_uses_with(c.result)
        folded += 1
    if not folded:
        return 0
    for o in list(walk(func.operation)):
        v = o.opview
        if isinstance(v, arith.AndIOp):
            for x, y in ((o.operands[0], o.operands[1]), (o.operands[1], o.operands[0])):
                if _all_true(x):
                    o.results[0].replace_all_uses_with(y)
                    break
        elif isinstance(v, arith.SelectOp) and _all_true(o.operands[0]):
            o.results[0].replace_all_uses_with(o.operands[1])
    _erase_dead(func)
    return folded


_SIGNED = {0: "eq", 1: "ne", 2: "slt", 3: "sle", 4: "sgt", 5: "sge", 6: "ult", 7: "ule", 8: "ugt", 9: "uge"}


def _compare(o, a, b):
    """True or False when the cmpi `o` answers so for every value in the ranges `a`, `b`; else None."""
    from mlir.ir import IntegerAttr
    if a is None or b is None:
        return None
    pred = _SIGNED[IntegerAttr(o.attributes["predicate"]).value]
    if pred[0] == "u" and (a[0] < 0 or b[0] < 0):
        return None
    lt = (a[1] < b[0], a[0] >= b[1])
    le = (a[1] <= b[0], a[0] > b[1])
    gt, ge = (le[1], le[0]), (lt[1], lt[0])
    eq = (a[0] == a[1] == b[0] == b[1], a[1] < b[0] or b[1] < a[0])
    yes, no = {"lt": lt, "le": le, "gt": gt, "ge": ge, "eq": eq, "ne": (eq[1], eq[0])}[pred.lstrip("su")]
    return True if yes else False if no else None


def _range(v, memo):
    """[lo, hi] of every value (every lane of a vector) `v` takes, from what makes it: a constant, a loop
    counter (the values its constant bounds and step reach), a step, and casts, broadcasts, adds and
    multiplies of those; None for anything else or a value that leaves its width."""
    from mlir.dialects import arith, vector
    from mlir.ir import BlockArgument
    from ..utils.ir_utils import loop_bounds, producer
    if v in memo:
        return memo[v]
    memo[v] = None
    got = None
    if isinstance(v, BlockArgument):
        owner = v.owner.owner
        # an scf.for that compares its counter unsigned (unsignedCmp) runs over other values than its signed
        # bounds say: refused
        unsigned = owner is not None and owner.name == "scf.for" and "unsignedCmp" in owner.attributes
        b = loop_bounds(owner) if owner is not None and v.arg_number == 0 and not unsigned else None
        if b is not None and None not in b and b[2] > 0 and b[1] > b[0]:
            got = (b[0], b[0] + (b[1] - 1 - b[0]) // b[2] * b[2])
    else:
        o = producer(v)
        ov = o.opview if o is not None else None
        if isinstance(ov, arith.ConstantOp):
            x = _const(v)
            got = None if x is None else (x, x)
        elif isinstance(ov, vector.StepOp):
            from mlir.ir import VectorType
            got = (0, VectorType(v.type).shape[0] - 1)
        elif isinstance(ov, (vector.BroadcastOp, arith.IndexCastOp, arith.ExtSIOp)):
            got = _range(o.operands[0], memo)
        elif isinstance(ov, (arith.IndexCastUIOp, arith.ExtUIOp)):
            r = _range(o.operands[0], memo)
            got = r if r is not None and r[0] >= 0 else None
        elif isinstance(ov, (arith.AddIOp, arith.SubIOp, arith.MulIOp)):
            x, y = _range(o.operands[0], memo), _range(o.operands[1], memo)
            if x is not None and y is not None:
                if isinstance(ov, arith.AddIOp):
                    got = (x[0] + y[0], x[1] + y[1])
                elif isinstance(ov, arith.SubIOp):
                    got = (x[0] - y[1], x[1] - y[0])
                else:
                    c = [p * q for p in x for q in y]
                    got = (min(c), max(c))
    if got is not None and not _fits(v, *got):
        got = None
    memo[v] = got
    return got


def _all_true(v):
    """Whether `v` is an i1 constant (or splat) of true."""
    from mlir.ir import DenseIntElementsAttr, IntegerAttr, IntegerType, VectorType
    if getattr(v.owner, "name", None) != "arith.constant":
        return False
    t = VectorType(v.type).element_type if isinstance(v.type, VectorType) else v.type
    if not (isinstance(t, IntegerType) and IntegerType(t).width == 1):
        return False
    a = v.owner.attributes["value"]
    if isinstance(v.type, VectorType):
        d = DenseIntElementsAttr(a)
        return d.is_splat and bool(IntegerAttr(d.get_splat_value()).value)
    return bool(IntegerAttr(a).value)


def run(module, arg_numels=None, **_opts):
    """The three parts over every function in order: nsw marked, remainders folded, arithmetic narrowed."""
    from mlir.dialects import arith
    from ..utils.ir_utils import funcs, walk
    if arg_numels is None:
        raise ValueError(f"{NAME} needs arg_numels: the kernel's argument extents bound its offsets")
    for func in funcs(module):
        marked, left = mark(func, arg_numels)
        if left:
            LOG.info("%s: %s: %d add/mul marked nsw, %d neither the premise nor an extent reaches",
                     NAME, func.attributes["sym_name"], marked, left)
        rems = [o for o in walk(func.operation) if isinstance(o.opview, (arith.RemSIOp, arith.RemUIOp))]
        if sum(_fold(func, r) for r in rems):
            _erase_dead(func)
        if _decide(module, func):
            LOG.info("%s: %s: masks every lane passes taken out", NAME, func.attributes["sym_name"])
        _narrow(module, func)
    return module
