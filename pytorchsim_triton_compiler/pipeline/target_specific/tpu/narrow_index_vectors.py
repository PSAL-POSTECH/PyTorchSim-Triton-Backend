"""tpu-narrow-index-vectors: a vector of `index` that is only read cut to a narrower integer is computed at that
width. The cut of a sum, a difference or a product is the sum, difference or product of its operands' cuts, so an
arith.index_cast to iN (N below the index's 64 bits) moves up through arith.addi, subi and muli to the vectors they
start from: a scalar's broadcast (the scalar cut, then broadcast), a splat constant, vector.step and
pytorchsim.lane_id, which lower_step and lower_lane_id then make at that width. Without it every such vector is
made at 64 bits, at twice the registers of an i32 one, and narrowed where it is compared. A 64-bit compare of a
vector 32 bits hold is one of 32 bits (_narrow_compares): a loop's width goes by its widest value. A compare of two such
sums is then of their vectors' difference with their scalars' (_compare_differences)."""
import math

MARKERS = ("arith.index_cast", "arith.cmpi")

_ARITH = ("arith.addi", "arith.subi", "arith.muli")
_SOURCES = ("vector.step", "pytorchsim.lane_id")
_SMALL = 1 << 30
_LAST_SIGNED = 5


def _cut(v, ty, memo):
    """`v`, a vector of index, as the vector type `ty`; built before the insertion point."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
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
        dead[_maker(o.operands[0])] = None
        o.results[0].replace_all_uses_with(got)
        o.erase()
    dead.update(_narrow_compares(module))
    dead.update(_compare_differences(module))
    while dead:
        o = dead.popitem()[0]
        if o.name not in _ARITH + _SOURCES + ("vector.broadcast", "arith.constant", "arith.index_cast", "arith.extsi") \
                or any(True for r in o.results for _ in r.uses):
            continue
        dead.update((_maker(v), None) for v in o.operands if not isinstance(v, ir.BlockArgument))
        o.erase()
    return module


def _maker(v):
    return getattr(v.owner, "operation", v.owner)


def _narrow_compares(module):
    """Each compare of two 64-bit vectors that are what a sign extension makes of 32-bit ones, as one of those: the
    extension keeps every order; and each signed one of a vector known to be small (_magnitudes) with a scalar's
    broadcast, the scalar clamped to what 32 bits hold. Returns the ops left unread."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
    from ....support.ir_utils import elem_bits, walk
    left, magnitude = {}, _magnitudes(module)

    def held(v, ty):
        """`v` as the 32-bit vector type `ty`, for the caller to build; None unless it is known to hold `v`."""
        o = None if isinstance(v, ir.BlockArgument) else v.owner
        name = getattr(o, "name", None)
        if name in ("arith.extsi", "arith.index_cast"):
            bits = elem_bits(ir.VectorType(o.operands[0].type).element_type)
            return None if bits > 32 else lambda: (
                o.operands[0] if bits == 32 else arith.ExtSIOp(ty, o.operands[0]).result)
        return None if magnitude(v) >= 1 << 31 else lambda: _cut(v, ty, {})

    def clamped(v, ty):
        """The scalar broadcast to `v` clamped, broadcast to `ty`, for the caller to build; None for any other `v`."""
        o = None if isinstance(v, ir.BlockArgument) else v.owner
        if getattr(o, "name", None) != "vector.broadcast" or isinstance(o.operands[0].type, ir.VectorType):
            return None

        def build():
            x, elem = o.operands[0], ir.VectorType(ty).element_type
            low, high = (arith.ConstantOp(x.type, ir.IntegerAttr.get(x.type, n)).result for n in (-_SMALL, _SMALL))
            x = arith.MinSIOp(arith.MaxSIOp(x, low).result, high).result
            cast = arith.IndexCastOp if isinstance(x.type, ir.IndexType) else arith.TruncIOp
            return vector.BroadcastOp(ty, cast(elem, x).result).result
        return build

    for o in walk(module.operation):
        if o.name != "arith.cmpi" or not isinstance(o.operands[0].type, ir.VectorType):
            continue
        ty = ir.VectorType(o.operands[0].type)
        if elem_bits(ty.element_type) != 64:
            continue
        ty = ir.VectorType.get(ty.shape, ir.IntegerType.get_signless(32))
        narrow = [held(v, ty) for v in o.operands]
        if narrow.count(None) == 1 and int(o.attributes["predicate"]) <= _LAST_SIGNED:
            k = narrow.index(None)
            if magnitude(o.operands[1 - k]) < _SMALL:
                narrow[k] = clamped(o.operands[k], ty)
        if None in narrow:
            continue
        left.update((_maker(v), None) for v in o.operands)
        with ir.InsertionPoint(o), o.location:
            for k, build in enumerate(narrow):
                o.operands[k] = build()
    return left


def _magnitudes(module):
    """The function that gives the most the elements of an integer vector are from 0, or a scalar is: a vector made of
    lane numbers, steps and scalars by addi (_terms), in every trip of the loops; inf where that is not known."""
    import mlir.ir as ir
    from ....support.ir_utils import attr_int, loop_bounds, walk
    from ....support.liveness import interval, known_of
    ranges = {}
    for o in walk(module.operation):
        if o.name in ("affine.for", "scf.for"):
            lo, hi, step = loop_bounds(o)
            if None not in (lo, hi, step):
                ranges[o.regions[0].blocks[0].arguments[0]] = (lo, max(lo, hi - 1))
    known = known_of(ranges)

    def magnitude(x):
        if isinstance(x, tuple):
            return math.prod(map(magnitude, x))
        if isinstance(x, int):
            return abs(x)
        if isinstance(x.type, ir.VectorType):
            if (made := _source(x)) is not None:
                return attr_int(made, "lanes") if made.name in _SOURCES[1:] else ir.VectorType(x.type).shape[0]
            vectors, scalars = _terms(x)
            return math.inf if x in vectors else sum(map(magnitude, vectors + scalars))
        got = interval(x, known)
        return math.inf if got is None else max(map(abs, got))
    return magnitude


def _source(v):
    """The op a lane number or a step is made by, through its cut; None for any other vector."""
    o = _maker(v)
    o = _maker(o.operands[0]) if getattr(o, "name", None) == "arith.index_cast" else o
    return o if getattr(o, "name", None) in _SOURCES else None


def _terms(v):
    """(vectors, scalars) whose sum the integer vector `v` is, by addi: a scalar is a broadcast's operand, a splat
    constant's int, or a tuple, the product of such two."""
    import mlir.ir as ir
    o = None if isinstance(v, ir.BlockArgument) else v.owner
    name = getattr(o, "name", None)
    if name == "vector.broadcast" and not isinstance(o.operands[0].type, ir.VectorType):
        return [], [o.operands[0]]
    if name == "arith.constant" and isinstance(o.attributes["value"], ir.DenseElementsAttr) \
            and o.attributes["value"].is_splat:
        return [], [int(ir.DenseIntElementsAttr(o.attributes["value"])[0])]
    if name in ("arith.addi", "arith.muli"):
        (va, sa), (vb, sb) = map(_terms, o.operands)
        if name == "arith.addi":
            return va + vb, sa + sb
        if not va and not vb and len(sa) == len(sb) == 1:
            return [], [(sa[0], sb[0])]
    return [v], []


def _compare_differences(module):
    """Each signed compare of a + x with b + y, x and y scalars too small for the difference to wrap, a and b lane
    numbers or steps, as one of a - b with y - x: one vector serves every x and y once the invariants are hoisted and
    the repeats merged. Returns the ops left unread."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
    from ....support.ir_utils import walk
    left, magnitude = {}, _magnitudes(module)

    for o in walk(module.operation):
        if o.name != "arith.cmpi" or not isinstance(o.operands[0].type, ir.VectorType):
            continue
        ty = ir.VectorType(o.operands[0].type)
        (va, xs), (vb, ys) = map(_terms, o.operands)
        if len(va) != 1 or len(vb) != 1 or not xs + ys or any(_source(v) is None for v in va + vb) \
                or not 2 <= int(o.attributes["predicate"]) <= _LAST_SIGNED \
                or sum(map(magnitude, xs + ys)) >= _SMALL:
            continue
        elem = ty.element_type

        def scalar(x):
            if isinstance(x, tuple):
                return arith.MulIOp(*map(scalar, x)).result
            return arith.ConstantOp(elem, ir.IntegerAttr.get(elem, x)).result if isinstance(x, int) else x

        with ir.InsertionPoint(o), o.location:
            apart = scalar(0)
            for y in ys:
                apart = arith.AddIOp(apart, scalar(y)).result
            for x in xs:
                apart = arith.SubIOp(apart, scalar(x)).result
            left.update((_maker(v), None) for v in o.operands)
            a, b = (_cut(_source(v).results[0], ty, {}) for v in va + vb)
            o.operands[0] = arith.SubIOp(a, b).result
            o.operands[1] = vector.BroadcastOp(ty, apart).result
    return left
