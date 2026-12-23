"""pytorchsim-pipeline-loads: Triton's num_stages. A loop of n stages issues each of its loads whose address varies
with the trip n-1 trips ahead, into n buffers (slots) of its tile; trip t reads slot t % n and its compute stays
where the author wrote it, in trip order. n is the loop's own `tt.num_stages` (tl.range(..., num_stages=)), else
the kernel's (KernelSpec.num_stages, the Triton option), else DEFAULT; n = 1 leaves the loop as written.

A loop is pipelined when it is an scf.for of constant bounds and two trips or more, with at least one load that
qualifies: a top-level async load, not indirect, whose address the trip computes from its iv, reading neither
memory nor a value carried from the trip before, filling a scratchpad alloc made outside the loop that only it
writes, that nothing in the body reads before it and nothing outside the loop but its free uses, from a tensor
no store of the loop writes. A load that does not qualify stays in its trip's compute, as written. Trips are
unrolled by n:

    prologue: start trips 0 .. n-2
    trip t:   wait slot t%n; start trip t+n-1 (while < trips) into slot (t+n-1)%n; compute trip t on slot t%n

as a loop over the groups of n trips whose starts all fall within the trips, then the rest of the trips in line.
Loop-carried values pass from trip to trip. Each wait is this pass's own; PIPELINE_KEY on a load and its waits,
one key per (load, slot), tells pytorchsim-place-transfer-waits that they share one semaphore and that it places
no wait for them.

A tile the trip writes whole and only the trip's DMA stores read (_stored) takes n slots too, trip t
writing slot t % n: what a store of trip t reads is trip t's own, so trip t+1 does not wait for that store
to leave the tile before it writes (the wait place_transfer_waits puts before the next writer), and the
store overlaps the next trip's compute as the loads do. Whole: an unconditional affine nest of vector
stores into the alloc itself, identity-indexed by constant loops that walk each lane's rows and every
other axis to its end, before every store of the trip.

The slots must fit: when the scratchpad allocs of the function (summed as if none shared a slot, an upper bound
of what the build places) and the extra slots (loads' and stored tiles') exceed the target's spad_budget, n is lowered until they fit, to 1
at worst. Every decision is stated on the function (NOTES), which the transform step logs. It runs last in transform, so
08-transformed.mlir holds the laid-out trips and every pass of lower sees them."""

import math

from ...dialect import pytorchsim
from ..utils.ir_utils import clone_ops, is_memref, loop_bounds, op_of, walk
from .. import pass_name

NAME = pass_name(__name__)

MARKERS = (pytorchsim.TransferOp.OPERATION_NAME,)

DEFAULT = 2
"""The stages of a kernel that does not say its num_stages."""
LOOP_ATTR = "tt.num_stages"
PIPELINE_KEY = "pytorchsim.pipeline_sem"
NOTES = "pytorchsim.pipeline_notes"


def run(module, subtarget=None, num_stages=None, **_):
    from mlir.ir import ArrayAttr, Location, StringAttr
    kernel_n = DEFAULT if num_stages is None else int(num_stages)
    budget = subtarget.spad_budget if subtarget is not None else None
    lanes = subtarget.vector_lanes if subtarget is not None else None
    keys = [0]
    for func in [o for o in module.operation.regions[0].blocks[0].operations if o.operation.name == "func.func"]:
        notes, chosen = [], []
        have = _spad_per_lane(func, lanes) if budget is not None else 0
        with Location.unknown():
            for loop in [o for o in walk(func.operation) if o.name == "scf.for"]:
                where = str(loop.location)
                want = _stages_of(loop, kernel_n)
                plan, why = _plan(loop, lanes)
                if plan is None:
                    if why:
                        notes.append(f"loop at {where} as written: {why}")
                    continue
                for w in plan.left:
                    notes.append(f"loop at {where}: a load stays in its trip: {w}")
                if want <= 1:
                    notes.append(f"loop at {where} as written: num_stages {want}")
                    continue
                n = min(want, plan.trips)
                said = [f"num_stages {want}"] + ([f"{plan.trips} trips"] if n < want else [])
                per = sum(_bytes_per_lane(a, lanes) for a in [a for _, a in plan.loads] + plan.stored) \
                    if budget is not None else 0
                while n > 1 and budget is not None and have + (n - 1) * per > budget:
                    n -= 1
                if n < min(want, plan.trips):
                    said.append(f"a slot of its loads takes {per} bytes/lane beside the {have} its allocs take "
                                f"(summed unshared), over the budget of {budget} past {n} stages")
                if n <= 1:
                    notes.append(f"loop at {where} as written: {'; '.join(said)}")
                    continue
                have += (n - 1) * per
                plan.n = n
                chosen.append(plan)
                notes.append(f"loop at {where} pipelined, {n} stages ({'; '.join(said)}): {len(plan.loads)} "
                             f"load(s), {len(plan.stored)} stored tile(s) in slots, {plan.trips} trips as "
                             f"{plan.groups} group(s) of {n} and {plan.tail} in line")
                for w in plan.unslotted:
                    notes.append(f"loop at {where}: a stored tile keeps one buffer: {w}")
            for plan in chosen:   # disjoint: a loop with a load nested in it is never planned
                _pipeline(plan, keys)
        if notes:
            func.operation.attributes[NOTES] = ArrayAttr.get([StringAttr.get(n) for n in notes])
    return module


def notes(module):
    """What this pass stated on each function of `module`."""
    from mlir.ir import ArrayAttr, StringAttr
    out = []
    for o in module.operation.regions[0].blocks[0].operations:
        if o.operation.name == "func.func" and NOTES in o.operation.attributes:
            out += [StringAttr(x).value for x in ArrayAttr(o.operation.attributes[NOTES])]
    return out


def _stages_of(loop, kernel_n):
    from mlir.ir import IntegerAttr
    attrs = loop.attributes
    return IntegerAttr(attrs[LOOP_ATTR]).value if LOOP_ATTR in attrs else kernel_n


class _Plan:
    def __init__(self, loop, lb, step, trips, loads, left, stored=(), unslotted=()):
        self.loop, self.lb, self.step, self.trips = loop, lb, step, trips
        self.loads, self.left = loads, left   # loads: [(transfer, alloc)]; left: why each other load stays
        self.stored, self.unslotted = list(stored), list(unslotted)   # stored tiles' allocs; why not others
        self.n = None

    @property
    def groups(self):
        """The groups of n trips the loop runs; one is laid out in line."""
        g = (self.trips - self.n + 1) // self.n
        return g if g > 1 else 0

    @property
    def tail(self):
        return self.trips - self.groups * self.n


def _plan(loop, lanes=None):
    """(_Plan, None) for a loop with a load to pipeline, else (None, why) -- why None for a loop with no load."""
    body = loop.regions[0].blocks[0]
    ops = [o.operation for o in body.operations][:-1]
    tx = pytorchsim.TransferOp.OPERATION_NAME
    every = [x for o in ops for x in [o] + walk(o) if x.name == tx]
    if not any(pytorchsim.is_load(x) for x in every):
        return None, None
    b = loop_bounds(loop)
    if b is None or None in b or b[2] <= 0:
        return None, "bounds that are not constants"
    lb, ub, step = b
    trips = max(0, -(-(ub - lb) // step))
    if trips < 2:
        return None, f"{trips} trip(s)"
    top = [o for o in ops if o.name == tx and pytorchsim.is_load(o)]
    stored = {_dram_of(x) for x in every if not pytorchsim.is_load(x)}
    pos = {o: i for i, o in enumerate(ops)}
    loads, left = [], []
    nested = [x for x in every if pytorchsim.is_load(x) and x not in top]
    if nested:
        left.append(f"{len(nested)} load(s) inside a region of its body")
    for t in top:
        why = _why_not(t, loop, body, pos, stored, [a for _, a in loads])
        if why:
            left.append(why)
        else:
            loads.append((t, t.opview.sram))
    if not loads:
        return None, "; ".join(left)
    stored, unslotted = _stored(loop, body, ops, lanes, [a for _, a in loads])
    return _Plan(loop, lb, step, trips, loads, left, stored, unslotted), None


def _stored(loop, body, ops, lanes, taken):
    """([alloc], [why not]) of the tiles the trip's top-level DMA stores read: each that the trip writes
    whole before every store of it and that nothing else reads (_stored_ok) takes slots."""
    tx = pytorchsim.TransferOp.OPERATION_NAME
    out, why = [], []
    for o in ops:
        if o.name != tx or pytorchsim.is_load(o):
            continue
        root = pytorchsim.view_root(o.opview.sram)
        if root in out or root in taken or any(w[0] == root for w in why):
            continue
        reason = _stored_ok(root, loop, body, lanes)
        if reason is None:
            out.append(root)
        else:
            why.append((root, reason))
    return out, [r for _, r in why]


def _stored_ok(root, loop, body, lanes):
    """Why the stored tile `root` cannot take a slot per trip, or None: an alloc in the scratchpad made
    outside the loop, used outside it only by its free; in the loop read only by DMA stores of the
    body's top level, each after a write of the whole tile (_writes_whole) earlier in the trip."""
    alloc = _producer(root)
    if alloc is None or alloc.name != "memref.alloc" or _inside(alloc, loop):
        return "not an alloc made outside the loop"
    if not _in_spad(root) or lanes is None:
        return "not a scratchpad tile of known lanes"
    order = {o: i for i, o in enumerate(op_of(x) for x in body.operations)}
    stores, whole = [], []
    for o, v in _users(root):
        effects = pytorchsim.effects_on(o, v)
        if not _inside(o, loop):
            if effects == frozenset({"free"}):
                continue
            return "its buffer is used outside the loop"
        if o.name == pytorchsim.TransferOp.OPERATION_NAME and not pytorchsim.is_load(o):
            if o.block != body:
                return "a store of it inside a region of the body"
            stores.append(order[o])
            continue
        if effects == pytorchsim.UNKNOWN or "read" in effects:
            return f"{o.name} reads it"
        if v == root and _writes_whole(o, root, loop, lanes):
            whole.append(order[_top_in(o, body)])
    if not stores:
        return "no store"
    if not whole or min(whole) >= min(stores):
        return "no write of the whole tile before its first store in the trip"
    return None


def _writes_whole(st, root, loop, lanes):
    """Is `st` an affine.vector_store into `root` itself that, run in every lane the tile spreads over,
    writes each of its elements: its map the identity, each index the iv of its own affine.for around it
    (inside the loop, every op between them a counted affine.for) from 0 to the axis's extent in a lane
    (axis 0: the rows each lane holds, lane_split) by step 1, the last by the vector's width."""
    from mlir.ir import AffineMap, AffineMapAttr, MemRefType, VectorType
    from ..utils.bank_layout import is_uniform, lane_split
    from ..utils.ir_utils import loop_bounds
    if st.name != "affine.vector_store" or st.operands[1] != root or is_uniform(root):
        return False
    shape = list(MemRefType(root.type).shape)
    vt = VectorType(st.operands[0].type)
    if len(shape) < 2 or len(vt.shape) != 1 or \
            AffineMapAttr(st.attributes["map"]).value != AffineMap.get_identity(len(shape)):
        return False
    try:
        depth, _ = lane_split(shape, False, lanes)
    except ValueError:
        return False
    want = [depth] + shape[1:]
    loops = {}
    p = st.parent
    while p is not None and op_of(p) != op_of(loop):
        if p.name != "affine.for":
            return False
        loops[op_of(p).regions[0].blocks[0].arguments[0]] = loop_bounds(p)
        p = p.parent
    for axis, v in enumerate(list(st.operands)[2:]):
        b = loops.get(v)
        if b is None or None in b or b[0] != 0 or b[1] != want[axis]:
            return False
        if b[2] != (vt.shape[0] if axis == len(shape) - 1 else 1):
            return False
    return len(set(list(st.operands)[2:])) == len(shape)


def _why_not(t, loop, body, pos, stored, taken):
    """Why the load `t` cannot start trips early into slots of its own, or None."""
    if not pytorchsim.is_async(t):
        return "a load that is not async"
    if t.opview.index is not None:
        return "an indirect load"
    sl = _slice(t, pos)
    if any(pytorchsim.effects_of(o) for o in sl):
        return "a load whose address the trip reads from memory"
    iv, carried = body.arguments[0], list(body.arguments)[1:]
    if any(v == c for o in [t] + sl for x in [o] + walk(o) for v in x.operands for c in carried):
        return "a load whose address a value carried from the trip before computes"
    if not any(v == iv for o in [t] + sl for v in o.operands):
        return "a load whose address does not vary with the trip"
    if _dram_of(t) in stored:
        return "a load of a tensor the loop stores to"
    sram = t.opview.sram
    alloc = _producer(sram)
    if alloc is None or alloc.name != "memref.alloc":
        return "a load into a buffer that is not an alloc"
    if _inside(alloc, loop):
        return "a load into a buffer allocated inside the loop"
    if any(a == sram for a in taken):
        return "two loads into one buffer"
    return _uses_ok(sram, t, loop, body)


def _dram_of(t):
    """The kernel argument a transfer moves (its dram_arg), else the root of its DRAM buffer."""
    from mlir.ir import IntegerAttr
    attrs = op_of(t).attributes
    if "dram_arg" in attrs:
        return ("arg", IntegerAttr(attrs["dram_arg"]).value)
    return ("buf", pytorchsim.view_root(op_of(t).opview.dram))


def _producer(v):
    """The op that makes `v`, or None for a block argument."""
    from mlir.ir import OpResult
    try:
        return op_of(OpResult(v).owner)
    except (TypeError, ValueError):
        return None


def _inside(op, loop):
    p, loop = op_of(op), op_of(loop)
    while p is not None:
        if p == loop:
            return True
        p = p.parent
    return False


def _users(value):
    """Every (op, the memref it takes) reached from `value` through the views of it."""
    out, front, seen = [], [value], set()
    while front:
        v = front.pop()
        for use in v.uses:
            o = op_of(use.owner)
            if o.results and all(is_memref(r) for r in o.results) and pytorchsim.is_view_like(o):
                for r in o.results:
                    if r not in seen:
                        seen.add(r)
                        front.append(r)
                continue
            out.append((o, v))
    return out


def _top_in(op, body):
    """The op of `body` that `op` is or is nested in."""
    o = op_of(op)
    while o is not None and o.parent is not None and o.block != body:
        o = o.parent
    return o


def _uses_ok(buf, t, loop, body):
    """Why the buffer `buf` that `t` fills cannot take more slots, or None: a use outside the loop but its
    free, another writer in the loop, or a read of it before `t` in the body."""
    order = {o: i for i, o in enumerate(op_of(x) for x in body.operations)}
    at = order[op_of(t)]
    for o, v in _users(buf):
        if o == op_of(t):
            continue
        effects = pytorchsim.effects_on(o, v)
        if not _inside(o, loop):
            if effects == frozenset({"free"}):
                continue
            return "its buffer is used outside the loop"
        if "write" in effects or effects == pytorchsim.UNKNOWN:
            return "its buffer is written by more than the load"
        top = _top_in(o, body)
        if order.get(top, -1) <= at:
            return "its buffer is read before the load in the body"
    return None


def _spad_per_lane(func, lanes):
    return sum(_bytes_per_lane(o.results[0], lanes) for o in walk(func.operation)
               if o.name == "memref.alloc" and _in_spad(o.results[0]))


def _in_spad(v):
    from mlir.ir import IntegerAttr, MemRefType
    t = MemRefType(v.type)
    try:
        return t.memory_space is not None and IntegerAttr(t.memory_space).value == 1
    except (TypeError, ValueError):
        return False


def _bytes_per_lane(v, lanes):
    from mlir.ir import MemRefType
    from ..utils.bank_layout import need_per_lane
    from ..utils.ir_utils import elem_type
    t = MemRefType(v.type)
    shape = list(t.shape)
    numel = math.prod(shape) if shape else 1
    width = _width(elem_type(v))
    return need_per_lane(numel, shape[0] if shape else 1, lanes) * (-(-width // 8))


def _width(t):
    from mlir.ir import FloatType, IntegerType
    for cls in (FloatType, IntegerType):
        try:
            return cls(t).width
        except (TypeError, ValueError):
            pass
    return 64


def _const(ty, v):
    from mlir.dialects import arith
    from mlir.ir import IntegerAttr
    return arith.ConstantOp(ty, IntegerAttr.get(ty, v)).result


def _pipeline(plan, keys):
    """The plan's loop replaced by its trips laid out over n slots per load (the module docstring)."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr, IntegerType
    loop, n, s, trips = plan.loop, plan.n, plan.step, plan.trips
    body = loop.regions[0].blocks[0]
    iv, carried_args = body.arguments[0], list(body.arguments)[1:]
    ty = iv.type
    ops = [o.operation for o in body.operations][:-1]
    yielded = list([o.operation for o in body.operations][-1].operands)
    loads = [t for t, _ in plan.loads]
    pos = {o: i for i, o in enumerate(ops)}
    slices = {t: _slice(t, pos) for t in loads}
    started = _only_feeding(loads, [o for sl in slices.values() for o in sl])
    compute = [o for o in ops if o not in loads and o not in started]

    # slots 1 .. n-1: an alloc beside each first, freed where the first is
    slot = {}
    for _, a in plan.loads:
        alloc = op_of(a.owner)
        slot[(a, 0)] = a
        frees = [o for o, v in _users(a) if v == a and pytorchsim.effects_on(o, v) == frozenset({"free"})]
        for k in range(1, n):
            new = alloc.clone(InsertionPoint(alloc)).operation
            if "pytorchsim.prefetch_operand" in new.attributes:
                del new.attributes["pytorchsim.prefetch_operand"]
            slot[(a, k)] = new.results[0]
            for f in frees:
                c = f.clone(InsertionPoint(f)).operation
                for i, v in enumerate(list(c.operands)):
                    if v == a:
                        c.operands[i] = slot[(a, k)]
    for a in plan.stored:
        alloc = op_of(a.owner)
        slot[(a, 0)] = a
        frees = [o for o, v in _users(a) if v == a and pytorchsim.effects_on(o, v) == frozenset({"free"})]
        for k in range(1, n):
            new = alloc.clone(InsertionPoint(alloc)).operation
            if "pytorchsim.prefetch_operand" in new.attributes:
                del new.attributes["pytorchsim.prefetch_operand"]
            slot[(a, k)] = new.results[0]
            for f in frees:
                c = f.clone(InsertionPoint(f)).operation
                for i, v in enumerate(list(c.operands)):
                    if v == a:
                        c.operands[i] = slot[(a, k)]
    sem = {}
    for _, a in plan.loads:
        for k in range(n):
            sem[(a, k)] = keys[0]
            keys[0] += 1
    moved = {a: math.prod(pytorchsim.moved_shape(t)) for t, a in plan.loads}
    idx = IndexType.get()

    def key(owner, a, k):
        owner.attributes[PIPELINE_KEY] = IntegerAttr.get(IntegerType.get_signless(64), sem[(a, k)])

    def slots(k):
        return {a: slot[(a, k)] for a in [a for _, a in plan.loads] + plan.stored}

    def start(ip, at, k):
        """Each load of the trip whose iv is `at` into slot k."""
        for t, a in plan.loads:
            mapping = {iv: at, **slots(k)}
            clone_ops(slices[t], mapping, ip)
            clone_ops([t], mapping, ip)
            key(_last_op(ip), a, k)

    def wait(ip, k):
        with ip:
            for _, a in plan.loads:
                w = pytorchsim.WaitOp(_const(idx, 0), _const(idx, moved[a]), [slot[(a, k)]])
                key(w.operation, a, k)

    reads_iv = any(v == iv for o in compute for x in [o] + walk(o) for v in x.operands)

    def trip(ip, at, k, carried):
        """Trip k's compute; `at` makes its iv, when the compute reads it."""
        mapping = {**slots(k), **dict(zip(carried_args, carried))}
        if reads_iv:
            mapping[iv] = at()
        clone_ops(compute, mapping, ip)
        return [mapping.get(v, v) for v in yielded]

    def iv_at(ip, base, off):
        """base + off of iv's type, base a value or an int."""
        with ip:
            if isinstance(base, int):
                return _const(ty, base + off)
            return arith.AddIOp(base, _const(ty, off)).result if off else base

    def step(ip, base, t, absolute, carried):
        """Trip t of iv base + t*s: wait its slot, start trip t+n-1 (where that is a trip), compute it."""
        wait(ip, t % n)
        if not absolute or t + n - 1 < trips:
            start(ip, iv_at(ip, base, (t + n - 1) * s), (t + n - 1) % n)
        return trip(ip, lambda: iv_at(ip, base, t * s), t % n, carried)

    here = InsertionPoint(loop)
    carried = list(loop.operands)[3:]
    for t in range(n - 1):
        start(here, iv_at(here, plan.lb, t * s), t)
    g = plan.groups
    done = 0
    if g:
        new = loop.clone(here).operation
        with InsertionPoint(new):
            new.operands[0] = _const(ty, 0)
            new.operands[1] = _const(ty, n * s * g)
            new.operands[2] = _const(ty, n * s)
        nb = new.regions[0].blocks[0]
        for o in reversed([x.operation for x in nb.operations][:-1]):
            o.erase()
        yield_op = [x.operation for x in nb.operations][-1]
        ip = InsertionPoint(yield_op)
        j = iv_at(ip, nb.arguments[0], plan.lb)
        inner = list(nb.arguments)[1:]
        for t in range(n):
            inner = step(ip, j, t, False, inner)
        for i, v in enumerate(inner):
            yield_op.operands[i] = v
        carried, done = list(new.results), g * n
    for t in range(done, trips):
        carried = step(here, plan.lb, t, True, carried)
    for r, v in zip(loop.results, carried):
        r.replace_all_uses_with(v)
    bounds = [_producer(v) for v in list(loop.operands)[:3]]
    loop.erase()
    for o in dict.fromkeys(b for b in bounds if b is not None):
        if o.name == "arith.constant" and not any(True for r in o.results for _ in r.uses):
            o.erase()


def _only_feeding(loads, candidates):
    """The ops of `candidates` whose every result only the loads, or other such ops, use: the starts compute
    them, the trips need not."""
    out = set(loads)
    changed = True
    while changed:
        changed = False
        for o in candidates:
            if o not in out and all(op_of(u.owner) in out for r in o.results for u in r.uses):
                out.add(o)
                changed = True
    return out - set(loads)


def _last_op(ip):
    """The op just before `ip`'s point."""
    ref = getattr(ip, "ref_operation", None)
    if ref is not None:
        prev = [o.operation for o in ip.block.operations]
        k = prev.index(ref.operation if hasattr(ref, "operation") else ref)
        return prev[k - 1] if k else None
    ops = [o.operation for o in ip.block.operations]
    return ops[-1] if ops else None


def _slice(t, pos):
    """The ops of the body, `pos` their order, that compute `t`'s operands, in order."""
    need, front = set(), list(t.operands)
    while front:
        o = _producer(front.pop())
        if o is None or o not in pos or o in need:
            continue
        need.add(o)
        front += list(o.operands)
    return sorted(need, key=pos.get)
