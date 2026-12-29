"""tpu-narrow-index-vectors: a vector of `index` that is only read cut to a narrower integer is computed at that
width. The cut of a sum, a difference or a product is the sum, difference or product of its operands' cuts, so an
arith.index_cast to iN (N below the index's 64 bits) moves up through arith.addi, subi and muli to the vectors they
start from: a scalar's broadcast (the scalar cut, then broadcast), a splat constant, vector.step and
pytorchsim.lane_id, which lower_step and lower_lane_id then make at that width. Without it every such vector is
made at 64 bits, at twice the registers of an i32 one, and narrowed where it is compared.

What of such a vector is one value for all its elements is then computed as a scalar (_Linear): the core adds up the
loop counters and offsets, and the vector unit adds the sum to the element's place or the lane's index, once. A
quotient is one value where the vector lies between two multiples of the divisor, as a register of a tile's
positions does when its start is a multiple of its length and that length divides the divisor."""
import math
from collections import namedtuple

MARKERS = ("arith.index_cast",)

_ARITH = ("arith.addi", "arith.subi", "arith.muli")
_SOURCES = ("vector.step", "pytorchsim.lane_id")

_QUOTIENTS = ("arith.divsi", "arith.divui")
_REMAINDERS = ("arith.remsi", "arith.remui")

# An integer vector that is, element by element, `start` plus the element's place in the vector if `step` plus the
# lane's index if `lane`, made by `ops` vector instructions as it stands. `start`: an int, a scalar, or (op, *operands).
_Linear = namedtuple("_Linear", "start step lane ops")


def _cut(v, ty, memo):
    """`v`, a vector of index, as the vector type `ty`; built before the insertion point."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
    from ....support.ir_utils import const_int
    if v in memo:
        return memo[v]
    owner = None if isinstance(v, ir.BlockArgument) else v.owner
    name = getattr(owner, "name", None)
    elem = ir.VectorType(ty).element_type
    got = None
    if name in _ARITH:
        a, b = (_cut(x, ty, memo) for x in owner.operands)
        got = ir.Operation.create(name, results=[ty], operands=[a, b]).results[0]
    elif name == "vector.broadcast" and not isinstance(owner.operands[0].type, ir.VectorType):
        got = vector.BroadcastOp(ty, arith.IndexCastOp(elem, owner.operands[0]).result).result
    elif name in _SOURCES:
        attrs = {a.name: a.attr for a in (owner.attributes[k] for k in range(len(owner.attributes)))}
        if name == "pytorchsim.lane_id":
            got = ir.Operation.create(name, results=[ty], attributes=attrs).results[0]
        else:
            got = arith.IndexCastOp(ty, ir.Operation.create(name, results=[v.type], attributes=attrs).results[0]).result
    elif name == "arith.constant":
        attr = owner.attributes["value"]
        if isinstance(attr, ir.DenseElementsAttr) and attr.is_splat:
            n = int(ir.DenseIntElementsAttr(attr)[0]) & ((1 << ir.IntegerType(elem).width) - 1)
            n -= (n >> (ir.IntegerType(elem).width - 1)) << ir.IntegerType(elem).width
            got = arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(elem, n))).result
    if got is None:
        got = arith.IndexCastOp(ty, v).result
    memo[v] = got
    return got


def run(module, **_):
    """Each cut of an index vector's sum, difference or product computed at the cut's width, and the 64-bit ops
    nothing reads any more erased."""
    import mlir.ir as ir
    from ....support.ir_utils import walk
    index = ir.IndexType.get()
    casts = []

    def maker(v):
        return getattr(v.owner, "operation", v.owner)
    for o in walk(module.operation):
        if o.name != "arith.index_cast" or not isinstance(o.results[0].type, ir.VectorType):
            continue
        src, dst = ir.VectorType(o.operands[0].type), ir.VectorType(o.results[0].type)
        if src.element_type == index and isinstance(dst.element_type, ir.IntegerType) \
                and ir.IntegerType(dst.element_type).width < 64 and not isinstance(o.operands[0], ir.BlockArgument) \
                and o.operands[0].owner.name in _ARITH:
            casts.append(o)
    dead = {}               # ops to look at, each once
    for o in casts:
        with ir.InsertionPoint(o), o.location:
            got = _cut(o.operands[0], o.results[0].type, {})
        dead[maker(o.operands[0])] = None
        o.results[0].replace_all_uses_with(got)
        o.erase()
    while dead:
        o = dead.popitem()[0]
        if o.name not in _ARITH + _SOURCES + ("vector.broadcast", "arith.constant") \
                or any(True for r in o.results for _ in r.uses):
            continue
        dead.update((maker(v), None) for v in o.operands if not isinstance(v, ir.BlockArgument))
        o.erase()
    _rewrite_shared_parts_as_scalars(module)
    return module


def _rewrite_shared_parts_as_scalars(module):
    """Each integer vector that takes fewer vector instructions made of its _Linear than as it stands, made so."""
    import mlir.ir as ir
    from mlir.passmanager import PassManager
    from ....support.ir_utils import walk
    forms, extents = {}, {}
    for o in walk(module.operation):
        if len(o.results) == 1 and isinstance(o.results[0].type, ir.VectorType):
            f = _get_linear(o, forms, extents)
            if f is not None:
                forms[o.results[0]] = f
    changed = False
    for v, f in forms.items():
        if (f.ops > max(0, f.step + f.lane + (f.start != 0) - 1)
                and any(len(u.owner.results) != 1 or u.owner.results[0] not in forms for u in v.uses)):
            with ir.InsertionPoint(v.owner), v.owner.location:
                v.replace_all_uses_with(_build_linear(f, v.type))
            changed = True
    if changed:             # what is made for each reader is one value again, and what nothing reads goes
        PassManager.parse("builtin.module(func.func(cse))", module.context).run(module.operation)


def _get_linear(o, forms, extents):
    """The _Linear of the vector the op `o` makes, or None."""
    import mlir.ir as ir
    ty, name = ir.VectorType(o.results[0].type), o.name
    if len(ty.shape) != 1 or not (isinstance(ty.element_type, ir.IndexType) or (
            isinstance(ty.element_type, ir.IntegerType) and ty.element_type.width >= 32)):
        return None
    if name in _SOURCES:
        return _Linear(0, int(name == "vector.step"), int(name != "vector.step"), 0)
    if name == "vector.broadcast":
        return None if isinstance(o.operands[0].type, ir.VectorType) else _Linear(o.operands[0], 0, 0, 0)
    if name == "arith.constant":
        attr = o.attributes["value"]
        return (_Linear(int(ir.DenseIntElementsAttr(attr)[0]), 0, 0, 0)
                if isinstance(attr, ir.DenseElementsAttr) and attr.is_splat else None)
    fs = [forms.get(v) for v in o.operands]
    if name not in _ARITH + _QUOTIENTS + _REMAINDERS + MARKERS or any(f is None for f in fs):
        return None
    a, b, ops = fs[0], fs[-1], sum(f.ops for f in fs) + 1
    if name in MARKERS:
        # the cut of a sum is the sum of the cuts; a sum widened is not that of its widened terms, had it wrapped
        if not isinstance(ir.VectorType(o.operands[0].type).element_type, ir.IndexType):
            return None
        return a._replace(start=a.start if isinstance(a.start, int) and abs(a.start) < 1 << 31 else (name, a.start))
    if name == "arith.addi" and a.step + b.step < 2 and a.lane + b.lane < 2:
        start = a.start if b.start == 0 else b.start if a.start == 0 else (name, a.start, b.start)
        return _Linear(start, a.step + b.step, a.lane + b.lane, ops)
    if b.step or b.lane:
        return None
    if name == "arith.subi" or not (a.step or a.lane):
        return _Linear((name, a.start, b.start), a.step, a.lane, ops)
    if name not in _QUOTIENTS + _REMAINDERS or a.lane or not isinstance(b.start, int) or b.start <= 0:
        return None
    # start to start + reach: no multiple of the divisor cuts it when it starts at a multiple of what it is shorter than
    extent, reach = _get_extent(a.start, extents), ty.shape[0] - 1
    if extent is None or extent[0] < 0 or (extent[1] + reach >= b.start and reach >= math.gcd(extent[2], b.start)):
        return None
    if extent[1] + reach < b.start:
        return a._replace(ops=ops) if name in _REMAINDERS else _Linear(0, 0, 0, ops)
    return _Linear((name, a.start, b.start), int(name in _REMAINDERS), 0, ops)


def _get_extent(start, memo):
    """(least, greatest, divisor) of a _Linear's `start`: no less than the first, no more than the second, a multiple of
    the third, as the constants and the loop bounds it is made of say. None where they do not, or not that it stays
    between 0 and 2^30, where no sum of it with an element's place wraps."""
    import mlir.ir as ir
    from ....support.ir_utils import const_int, loop_bounds
    n = None if isinstance(start, tuple) else const_int(start)
    if n is not None:
        return (n, n, n) if 0 <= n < 1 << 30 else None
    if start in memo:
        return memo[start]
    out = None
    if isinstance(start, ir.BlockArgument):
        b = loop_bounds(start.owner.owner) if start.arg_number == 0 else None
        if b is not None and None not in b and 0 <= b[0] < b[1] and b[2] > 0:
            out = b[0], b[0] + (b[1] - 1 - b[0]) // b[2] * b[2], math.gcd(b[0], b[2])
    else:
        name, *operands = start if isinstance(start, tuple) else (start.owner.name, *start.owner.operands)
        got = [_get_extent(x, memo) for x in operands] if name in ("arith.addi", "arith.muli") + MARKERS else [None]
        if None not in got:
            (low, high, by), (low2, high2, by2) = got[0], got[-1]
            out = ((low + low2, high + high2, math.gcd(by, by2)) if name == "arith.addi" else
                   (low * low2, high * high2, by * by2) if name == "arith.muli" else got[0])
    memo[start] = out if out is not None and out[1] < 1 << 30 else None
    return memo[start]


def _build_linear(f, ty):
    """The vector of type `ty` the _Linear `f` is, at the insertion point."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
    from ....contract import machine
    from ....dialect.pytorchsim import LaneIdOp
    ty = ir.VectorType(ty)
    elem = ty.element_type

    def scalar(x, want):
        if isinstance(x, int):
            return arith.ConstantOp(want, ir.IntegerAttr.get(want, x)).result
        if not isinstance(x, tuple):
            return x
        name, *operands = x
        if name in MARKERS:
            return arith.IndexCastOp(want, scalar(operands[0], ir.IndexType.get())).result
        return ir.Operation.create(name, results=[want], operands=[scalar(v, want) for v in operands]).results[0]
    parts = []
    if f.step:
        step = vector.StepOp(ir.VectorType.get(ty.shape, ir.IndexType.get())).result
        parts.append(step if isinstance(elem, ir.IndexType) else arith.IndexCastOp(ty, step).result)
    if f.lane:
        parts.append(LaneIdOp(ty, machine.VECTORLANE_SIZE).result)
    if isinstance(f.start, int) and (f.start or not parts):
        parts.append(arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(elem, f.start))).result)
    elif not isinstance(f.start, int):
        parts.append(vector.BroadcastOp(ty, scalar(f.start, elem)).result)
    got = parts[0]
    for p in parts[1:]:
        got = arith.AddIOp(got, p).result
    return got
