"""schedule_vpu_loads: an innermost loop of vector work that writes no memory and loads more than PIECE registers
at once, its loads put where the in-order core does not wait on them. The wide load is split into loads of PIECE
registers; a load of at most PIECE registers that starts its trip is made a trip ahead and carried by the loop;
the trip's ops are then ordered so a load goes out between vector ops, as early as REGISTERS allow. A module with a loop so ordered states
SOURCE_ORDER: the build has llc keep that order; a loop no order fits keeps its own and says why on LOAD_SCHEDULE."""
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402
from mlir.dialects import affine  # noqa: E402

from ...dialect.pytorchsim import UNKNOWN, effects_of  # noqa: E402
from ...passes.utils.ir_utils import (  # noqa: E402
    clone_ops, const_index, loop_bounds, producer, strides_and_offset, trip_count, walk)

SOURCE_ORDER = "pytorchsim.source_order"
LOAD_SCHEDULE = "pytorchsim.load_schedule"

# A whole-register load enters the core's load queue two registers at a time, and the vector unit's results
# commit behind it in order: a load of two goes in at once, a wider one holds the vector unit up. REGISTERS is
# v0..v31.
PIECE, REGISTERS = 2, 32

LOAD = "affine.vector_load"
MISC = "pytorchsim_tpu.misc."
ALIASES = ("vector.bitcast", "vector.shape_cast")
NO_WORK = ("arith.constant", "vector.shuffle") + ALIASES
_BOUNDS = ("lowerBoundMap", "upperBoundMap", "step", "operandSegmentSizes")


def run(module, **_):
    """Every innermost loop _kind admits scheduled; the module marked SOURCE_ORDER when one was ordered."""
    from ...driver import machine
    vlen = machine.VLEN_BITS
    loops = [o for o in walk(module.operation) if _candidate(o, vlen)]
    if [_schedule(loop, vlen) for loop in loops].count(True):
        module.operation.attributes[SOURCE_ORDER] = ir.UnitAttr.get()
    return module


def _kind(op):
    """"load", "pure" or "misc" (a misc unit op, which states no effects but touches no memory); None for an
    op that writes or holds state, which keeps its loop as it is."""
    effects = effects_of(op)
    if op.name == LOAD and effects == {"read"}:
        return "load"
    if not effects:
        return "pure"
    if effects == UNKNOWN and op.name.startswith(MISC):
        return "misc"
    return None


def _candidate(op, vlen):
    """An affine.for of two trips or more, nothing nested, nothing _kind refuses and a load _wide splits."""
    if op.name != "affine.for" or (trip_count(op) or 0) < 2:
        return False
    if any(len(o.regions) for o in walk(op)):
        return False
    body = [o.operation for o in op.regions[0].blocks[0].operations][:-1]
    return None not in [_kind(o) for o in body] and any(_wide(o, vlen) for o in body)


def _wide(op, vlen):
    """(elements, elements a piece) of a rank-1 load of more than PIECE registers along a unit-stride last
    dimension that a power of two of PIECE-register loads make up; None for any other op."""
    if op.name != LOAD or _regs(op.results[0], vlen) <= PIECE:
        return None
    vt = ir.VectorType(op.results[0].type)
    layout = strides_and_offset(op.operands[0].type)
    if vt.rank != 1 or (layout is not None and layout[0][-1] != 1):
        return None
    n, per = vt.shape[0], PIECE * vlen // _width(vt.element_type)
    k = n // per if per else 0
    return None if n % per or k & (k - 1) else (n, per)


def _schedule(loop, vlen):
    """`loop` with its wide loads split, its narrow leading loads carried, and its trip ordered; whether it was."""
    groups = _split(loop.regions[0].blocks[0], vlen)
    loop = _carry(loop, vlen) or loop
    if _order(loop.regions[0].blocks[0], groups, vlen):
        return True
    loop.attributes[LOAD_SCHEDULE] = ir.StringAttr.get("no order of the trip leaves every value registers")
    return False


def _regs(v, vlen):
    """The vector registers value `v` takes: none for a scalar or a splat constant, one for a mask."""
    if not isinstance(v.type, ir.VectorType):
        return 0
    p = producer(v)
    if p is not None and p.name == "arith.constant" and ir.DenseElementsAttr(p.attributes["value"]).is_splat:
        return 0
    vt = ir.VectorType(v.type)
    n = 1
    for d in vt.shape:
        n *= d
    bits = _width(vt.element_type)
    if bits == 1:
        return 1
    return max(1, -(-n * bits // vlen))


def _width(t):
    """The bits of an element type; an index is lowered to a 64-bit integer."""
    if isinstance(t, ir.IndexType):
        return 64
    for cls in (ir.IntegerType, ir.FloatType):
        try:
            return cls(t).width
        except (TypeError, ValueError):
            continue
    raise ValueError(f"no width for element type {t}")


def _carry(loop, vlen):
    """`loop` rebuilt with each load of at most PIECE registers that only pure ops and loads precede in its trip
    and that reads the induction variable and values from outside, carried: loaded for the first trip before the
    loop and for the next at the end of each trip, the last trip peeled after it; None when there is none."""
    body = loop.regions[0].blocks[0]
    iv, carried = body.arguments[0], list(body.arguments[1:])
    ops = [o.operation for o in body.operations]
    inside = set(ops)
    leading = []
    for o in ops[:-1]:
        if _kind(o) != "load":
            if _kind(o) != "pure":
                break
            continue
        outside = all(v == iv or _outside(v, body, inside) for v in o.operands)
        if outside and iv in list(o.operands) and _regs(o.results[0], vlen) <= PIECE:
            leading.append(o)
    if not leading:
        return None
    first, _, step = loop_bounds(loop)
    last = first + (trip_count(loop) - 1) * step
    inits = list(loop.operands)[len(list(loop.operands)) - len(carried):]
    before = ir.InsertionPoint(loop)
    firsts = []
    with before, loop.location:
        start = const_index(first)
        for o in leading:
            m = {iv: start}
            clone_ops([o], m, before)
            firsts.append(m[o.results[0]])
        new = affine.AffineForOp(first, last, step, iter_args=inits + firsts)
    for name in [loop.attributes[i].name for i in range(len(loop.attributes))
                 if loop.attributes[i].name not in _BOUNDS]:
        new.operation.attributes[name] = loop.attributes[name]
    nbody = new.operation.regions[0].blocks[0]
    niv, nargs = nbody.arguments[0], list(nbody.arguments[1:])
    with ir.InsertionPoint(nbody), loop.location:
        nxt = ir.AffineMap.get(1, 0, [ir.AffineAddExpr.get(ir.AffineDimExpr.get(0), ir.AffineConstantExpr.get(step))])
        anchor = ir.Operation.create("affine.apply", results=[ir.IndexType.get()], operands=[niv],
                                     attributes={"map": ir.AffineMapAttr.get(nxt)})
        nexts = []
        for o in leading:
            m = {iv: anchor.results[0]}
            clone_ops([o], m, ir.InsertionPoint(nbody))
            nexts.append(m[o.results[0]])
        affine.AffineYieldOp(list(ops[-1].operands) + nexts)
    for o in ops[:-1]:
        o.move_before(anchor)
    iv.replace_all_uses_with(niv)
    for old, arg in zip(carried, nargs):
        old.replace_all_uses_with(arg)
    for o, arg in zip(leading, nargs[len(carried):]):
        o.results[0].replace_all_uses_with(arg)
        o.erase()
    trip = [o.operation for o in nbody.operations]
    trip = trip[:trip.index(anchor)]
    with before, loop.location:
        m = {niv: const_index(last), **dict(zip(nargs, new.results))}
        clone_ops(trip, m, before)
    for r, v in zip(loop.results, list(ops[-1].operands)):
        r.replace_all_uses_with(m.get(v, v))
    loop.erase()
    return new.operation


def _outside(v, body, inside):
    """Whether `v` comes from outside the loop: an op not in `inside`, or an argument of another block."""
    p = producer(v)
    return v.owner != body if p is None else p not in inside


def _split(body, vlen):
    """Each load _wide splits as its PIECE-register loads, put back together by shuffles of equal halves (an
    unequal one lowers element by element); returns, per load, (its pieces and shuffles, the last, its registers)."""
    groups = []
    for o in [o.operation for o in body.operations]:
        if not _wide(o, vlen):
            continue
        (n, per), vt = _wide(o, vlen), ir.VectorType(o.results[0].type)
        amap = ir.AffineMapAttr(o.attributes["map"]).value
        exprs = list(amap.results)
        with ir.InsertionPoint(o), o.location:
            parts, members = [], set()
            for at in range(0, n, per):
                m = ir.AffineMap.get(amap.n_dims, amap.n_symbols, exprs[:-1] + [
                    ir.AffineAddExpr.get(exprs[-1], ir.AffineConstantExpr.get(at))])
                attrs = {o.attributes[j].name: o.attributes[j].attr for j in range(len(o.attributes))}
                attrs["map"] = ir.AffineMapAttr.get(m)
                parts.append(ir.Operation.create(LOAD, results=[ir.VectorType.get([per], vt.element_type)],
                                                 operands=list(o.operands), attributes=attrs).results[0])
            members.update(parts)
            while len(parts) > 1:
                parts = [_join(a, b) for a, b in zip(parts[0::2], parts[1::2])]
                members.update(parts)
        groups.append((members, parts[0], _regs(o.results[0], vlen)))
        o.results[0].replace_all_uses_with(parts[0])
        o.erase()
    return groups


def _join(a, b):
    """`a` then `b`, of one type, as one vector: a shuffle of the two."""
    vt = ir.VectorType(a.type)
    return ir.Operation.create(
        "vector.shuffle", results=[ir.VectorType.get([2 * vt.shape[0]], vt.element_type)], operands=[a, b],
        attributes={"mask": ir.DenseI64ArrayAttr.get(list(range(2 * vt.shape[0])))}).results[0]


class _File:
    """The vector registers as llc assigns them: a value of n registers in a group of the next power of two,
    aligned to it (wider than eight, in groups of eight). A group of eight goes from the top down and never in
    v0's, whatever llc's allocator puts there; a narrower value goes off v0, in the fullest group of eight."""

    def __init__(self, busy=None, held=None):
        self.busy = busy or [False] * REGISTERS
        self.held = held or {}

    def copy(self):
        return _File(list(self.busy), dict(self.held))

    def take(self, key, n):
        """Whether n registers for `key` found free groups; they are held under `key` when so."""
        size = 1 << max(n - 1, 0).bit_length()
        size, count = (size, 1) if size <= 8 else (8, -(-n // 8))
        free = [b for b in range(size if size == 8 else 0, REGISTERS, size) if not any(self.busy[b:b + size]) and b]
        if size < 8:
            free.sort(key=lambda b: (self.busy[b - b % 8:b - b % 8 + 8].count(False), b))
        else:
            free.reverse()
        if len(free) < count:
            return False
        for b in free[:count]:
            self.busy[b:b + size] = [True] * size
        self.held[key] = [(b, size) for b in free[:count]]
        return True

    def give(self, key):
        for b, size in self.held.pop(key, ()):
            self.busy[b:b + size] = [False] * size


class _State:
    """How far an order of a trip has gone: its registers, the uses left, the groups opened, the operands each
    op still waits on, the ops done, and whether a vector op went since the last load."""

    def __init__(self, regs, uses, left):
        self.regs, self.uses, self.left = regs, uses, left
        self.opened, self.done, self.gap = set(), [False] * len(left), True

    def copy(self):
        new = _State(self.regs.copy(), dict(self.uses), list(self.left))
        new.opened, new.done, new.gap = set(self.opened), list(self.done), self.gap
        return new


def _order(body, groups, vlen):
    """The trip's ops in an order that keeps every operand before its user and a load or a misc op in place
    against each other: scalars first, a load once a vector op went since the last and the rest can still find
    registers after it (_File), else the vector op that frees the most; False, the trip as it was, when none can."""
    ops = [o.operation for o in body.operations]
    term, ops = ops[-1], ops[:-1]
    index = {o: i for i, o in enumerate(ops)}
    kinds = [_kind(o) for o in ops]
    preds = [set() for _ in ops]
    for i, o in enumerate(ops):
        for v in o.operands:
            p = producer(v)
            if p is not None and p in index:
                preds[i].add(index[p])
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            if "misc" in (kinds[i], kinds[j]) and {kinds[i], kinds[j]} & {"load", "misc"}:
                preds[j].add(i)
    succs = [[] for _ in ops]
    for j, ps in enumerate(preds):
        for i in ps:
            succs[i].append(j)
    member = {v: g for g, (vs, _, _) in enumerate(groups) for v in vs}
    root = {r: g for g, (_, r, _) in enumerate(groups)}
    store = {}
    for o in ops:
        if o.name in ALIASES:
            store[o.results[0]] = store.get(o.operands[0], o.operands[0])
    at = lambda v: store.get(v, v)
    padded = {}
    for o in ops:
        n = _regs(o.results[0], vlen) if o.name == "vector.shuffle" else 0
        if n > sum(_regs(at(v), vlen) for v in set(o.operands)):
            for v in o.operands:
                padded[at(v)] = max(padded.get(at(v), 0), n)
    for v, arg in zip(term.operands, list(body.arguments)[1:]):
        if arg in padded:
            padded[at(v)] = max(padded.get(at(v), 0), padded[arg])
    weight = lambda v: 0 if v in member else max(_regs(v, vlen), padded.get(v, 0))
    uses = {}
    for o in [o for o in ops if o.name not in ALIASES] + [term]:
        for v in o.operands:
            uses[at(v)] = uses.get(at(v), 0) + 1
    regs = _File()
    outside = [v for v in uses if uses[v] and weight(v) and (producer(v) is None or producer(v) not in index)]
    if not all(regs.take(v, weight(v)) for v in sorted(outside, key=weight, reverse=True)):
        return False

    def dying(st, i):
        if ops[i].name in ALIASES:
            return []
        got = [at(v) for v in ops[i].operands]
        return [v for v in set(got) if st.uses.get(v) == got.count(v)]

    def opens(st, i):
        g = member.get(ops[i].results[0]) if ops[i].results else None
        return groups[g][2] if g is not None and g not in st.opened else 0

    def gain(st, i):
        freed = sum(weight(v) + (groups[root[v]][2] if v in root else 0) for v in dying(st, i))
        made = sum(weight(r) for r in ops[i].results if ops[i].name not in ALIASES and st.uses.get(r))
        return freed - made - opens(st, i)

    def step(st, i):
        """Op i done in `st`; False when a value it makes finds no registers."""
        o = ops[i]
        if opens(st, i):
            g = member[o.results[0]]
            if not st.regs.take(("group", g), groups[g][2]):
                return False
            st.opened.add(g)
        for v in dying(st, i):
            st.regs.give(("group", root[v]) if v in root else v)
        if _selects(o) and st.regs.busy[0]:
            return False
        if o.name not in ALIASES:
            if not all(st.regs.take(r, weight(r)) for r in o.results if st.uses.get(r) and weight(r)):
                return False
            got = [at(v) for v in o.operands]
            for v in set(got):
                st.uses[v] -= got.count(v)
        if kinds[i] == "load":
            st.gap = False
        elif _work(o):
            st.gap = True
        st.done[i] = True
        for j in succs[i]:
            st.left[j] -= 1
        return True

    def choices(st, eager):
        ready = [i for i in range(len(ops)) if not st.done[i] and not st.left[i]]
        scalar = [i for i in ready if not _vector(ops[i])]
        if scalar:
            return scalar[:1]
        loads = [i for i in ready if kinds[i] == "load"]
        work = sorted((i for i in ready if kinds[i] != "load"), key=lambda k: (-gain(st, k), k))
        return loads + work if eager and st.gap else work + loads

    def advance(st, eager):
        for i in choices(st, eager):
            nxt = st.copy()
            if step(nxt, i) and (not eager or finishes(nxt.copy())):
                return nxt, i
        return None, None

    def finishes(st):
        while not all(st.done):
            st, _ = advance(st, False)
            if st is None:
                return False
        return True

    st, order = _State(regs, uses, [len(p) for p in preds]), []
    while not all(st.done):
        st, i = advance(st, True)
        if st is None:
            return False
        order.append(i)
    joins = [i for i in order if ops[i].name == "vector.shuffle" and ops[i].results[0] in member]
    rest = [i for i in order if i not in joins]
    for g, (_, r, _) in enumerate(groups):
        mine = [i for i in joins if member[ops[i].results[0]] == g]
        users = [k for k, i in enumerate(rest) if any(at(v) == r for v in ops[i].operands)]
        at_k = users[0] if users else len(rest)
        rest[at_k:at_k] = mine
    for i in rest:
        ops[i].move_before(term)
    return True


def _selects(op):
    """Whether `op` selects by a mask, which the vector unit reads from v0."""
    return op.name == "arith.select" and isinstance(op.operands[0].type, ir.VectorType)


def _vector(op):
    return any(isinstance(v.type, ir.VectorType) for v in list(op.operands) + list(op.results))


def _work(op):
    """Whether `op` keeps the vector unit busy: a vector op other than a constant, a cast or a shuffle."""
    return op.name not in NO_WORK and _vector(op)
