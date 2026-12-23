"""schedule_mxu_stream: where each op of a block that drives the units is issued. Each unit's ops keep their order
(a matmul's mxu.* lower_matmul's, so its lag bound holds; the next matmul's pushes, or the next fold's, may go ahead
of the pops before), and the units' streams interleave as an in-order core waits least on a pop, unless the lowering's
order is asked (driver.stage.LOWERING, which the spill retry times beside it). A bank access, a loop by the accesses under it,
or a store DMA by its tile and DRAM write, moves past another it cannot alias."""
import functools
import heapq
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ...dialect.pytorchsim import LaneIdOp, TransferOp, is_load  # noqa: E402
from ...passes.utils.ir_utils import const_index, const_int, is_view, loop_bounds, producer, trip_count, walk
from ...passes.utils.matmul import DOT_FILE
from .pack import PACK_OP  # noqa: E402
from . import mxu  # noqa: E402
from .pytorchsim_tpu import MxuMatmulOp, MxuPopOp, MxuPrepOp, MxuPushOp  # noqa: E402
from ...passes import pass_name  # noqa: E402
from ...driver.stage import INTERLEAVED, LOWERING  # noqa: E402

NAME = pass_name(__name__)

MXU_OPS = frozenset((MxuPrepOp.OPERATION_NAME, MxuPushOp.OPERATION_NAME, MxuMatmulOp.OPERATION_NAME,
                     MxuPopOp.OPERATION_NAME))


def run(module, *, subtarget=None, unit_schedule=None, mxu_order=INTERLEAVED, mxu_moved=None, **kw):
    """Every block that holds a vcix op with its repeats merged and its accesses rebased, every loop that
    drives a unit with what it does not vary moved out, and every such block's ops placed in `mxu_order`;
    the blocks whose unit ops the interleaving moved go to `mxu_moved`. Under the generic unit scheduler (the
    machine's compiler.unit_scheduler) the blocks are left unplaced here (`mxu_moved` stays empty: there is one
    order) and that scheduler places every unit op of the module (generic_sched.run; `unit_schedule` is the
    compile's record it reads its register cap from and reports into)."""
    from . import generic_sched
    machine = subtarget or _machine_or_none()
    generic = generic_sched.enabled(machine)
    _open_single_trips(module)
    for block in _driving_blocks(module):
        _merge_repeats(block)
        _rebase(block)
    loops = [o for o in walk(module.operation) if o.name == "affine.for" and _drives(o)]
    for loop in reversed(loops):
        _hoist_invariants(loop)
    for k, block in enumerate(_driving_blocks(module)):
        _merge_repeats(block)
        if not generic:
            _schedule(block, mxu_order, k, mxu_moved)
    if generic:
        generic_sched.run(module, machine,
                          unit_schedule if unit_schedule is not None else {"cap": None, "models": []}, **kw)
    return module


def _machine_or_none():
    """The compile's machine, or None where none is named (a pass run on its own)."""
    from ...driver import machine
    from ...contract.target import TargetError
    try:
        return machine.subtarget()
    except TargetError:
        return None


# _is_vcix, _is_value, _root, _access, _linear and _uses_in are read by targets/tpu/generic_sched/scheduler.py too
def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op convert-to-vcix writes as one."""
    return op.name.split(".", 1)[0] == "vcix" or op.name in _unit_ops()


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from .to_vcix import TO_VCIX
    return frozenset(TO_VCIX)


def _drives(op):
    return any(_is_vcix(o) for o in walk(op))


def _open_single_trips(module):
    """Every affine.for of one trip and no results whose unit ops are the EUP's, with any of the MISC's, replaced by
    its body at its lower bound, innermost first: its push and pop then stand in the block, where other work may go
    between."""
    for loop in reversed([o for o in walk(module.operation) if o.name == "affine.for"]):
        if trip_count(loop) != 1 or len(loop.results):
            continue
        units = {_unit_of(o) for o in walk(loop) if _is_vcix(o)}
        if "eup" not in units or not units <= {"eup", "misc"}:
            continue
        body = loop.regions[0].blocks[0]
        with ir.InsertionPoint(loop):
            iv = const_index(loop_bounds(loop)[0])
        body.arguments[0].replace_all_uses_with(iv)
        for o in [x.operation for x in body.operations]:
            if o.name not in YIELDS:
                o.move_before(loop)
        loop.erase()


def _driving_blocks(module):
    """Every block a vcix op sits in directly, each once, in program order."""
    seen, out = set(), []
    for o in walk(module.operation):
        if _is_vcix(o) and o.block not in seen:
            seen.add(o.block)
            out.append(o.block)
    return out


def _is_memref(t):
    return isinstance(t, ir.MemRefType) or isinstance(t, ir.UnrankedMemRefType)


def _is_value(op):
    """An op that takes no buffer and gives a value, outside the unit: it moves wherever its
    operands are defined."""
    return (not _is_vcix(op) and not op.regions and len(op.results) > 0
            and not any(_is_memref(v.type) for v in op.operands)
            and not any(_is_memref(r.type) for r in op.results))


def _defined_inside(op):
    inside = set()
    for o in walk(op):
        inside.update(o.results)
        for region in o.regions:
            for block in region.blocks:
                inside.update(block.arguments)
    for region in op.regions:
        for block in region.blocks:
            inside.update(block.arguments)
    return inside


def _hoist_invariants(loop):
    """Each value op of `loop`'s body whose operands come from outside it, moved before it; a loop
    that runs at least once, so nothing is computed that the program would not."""
    if not (trip_count(loop) or 0):
        return
    inside = _defined_inside(loop)
    body = loop.regions[0].blocks[0]
    for o in [x.operation for x in body.operations]:
        if _is_value(o) and not any(v in inside for v in o.operands):
            o.move_before(loop)
            inside.difference_update(o.results)


def _merge_repeats(block):
    """A value op of `block` that repeats an earlier one -- same op, operands, attributes and
    types -- replaced by it."""
    held = {}
    for o in [x.operation for x in block.operations]:
        # Each nest's lane number stays its own: merged, the one vector and all a mask makes of it
        # live from the first nest that reads them to the last, which llc then spills (a causal
        # prefill's query blocks, unrolled, each mask the same rows).
        if not _is_value(o) or o.name == LaneIdOp.OPERATION_NAME:
            continue
        attrs = tuple((a.name, a.attr) for a in (o.attributes[k] for k in range(len(o.attributes))))
        key = (o.name, tuple(o.operands), tuple(r.type for r in o.results))
        for prev_attrs, prev in held.get(key, ()):
            if prev_attrs == attrs:
                for new, old in zip(o.results, prev.results):
                    new.replace_all_uses_with(old)
                o.erase()
                break
        else:
            held.setdefault(key, []).append((attrs, o))


def _linear(v, memo):
    """`v` as ({leaf: coefficient}, constant) over arith's integer add, sub and multiply by a
    constant; any other value is a leaf of its own."""
    if v in memo:
        return memo[v]
    c = const_int(v)
    got = ({}, c) if c is not None else None
    owner = v.owner if not isinstance(v, ir.BlockArgument) else None
    name = owner.name if got is None and isinstance(owner, (ir.Operation, ir.OpView)) else None
    if name in ("arith.addi", "arith.subi"):
        (a, ca), (b, cb) = (_linear(x, memo) for x in owner.operands)
        s = 1 if name == "arith.addi" else -1
        terms = dict(a)
        for k, n in b.items():
            terms[k] = terms.get(k, 0) + s * n
        got = ({k: n for k, n in terms.items() if n}, ca + s * cb)
    elif name == "arith.muli":
        (a, ca), (b, cb) = (_linear(x, memo) for x in owner.operands)
        if not a or not b:
            (t, ct), k = ((a, ca), cb) if not b else ((b, cb), ca)
            got = ({x: n * k for x, n in t.items() if n * k}, ct * k)
    if got is None:
        got = ({v: 1}, 0)
    memo[v] = got
    return got


def _access(op):
    """(buffer, indices, length, writes) of a one-dimensional vector transfer, length None where
    the access is not one run of the buffer's last dimension; None for any other op."""
    from mlir.dialects import vector
    view = op.opview
    if isinstance(view, vector.TransferReadOp):
        base, vec, writes, at = op.operands[0], op.results[0].type, False, 1
    elif isinstance(view, vector.TransferWriteOp):
        base, vec, writes, at = op.operands[1], op.operands[0].type, True, 2
    else:
        return None
    rank = len(ir.MemRefType(base.type).shape)
    shape = ir.VectorType(vec).shape
    perm = ir.AffineMapAttr(op.attributes["permutation_map"]).value
    run = len(shape) == 1 and perm == ir.AffineMap.get_minor_identity(rank, 1)
    return base, list(op.operands[at:at + rank]), shape[0] if run else None, writes


def _root(v):
    """The buffer `v` names, as mxu reads it, through a packed view too."""
    while True:
        r = mxu.buffer_root(v)
        p = None if isinstance(r, tuple) else producer(r)
        if p is None or p.name != PACK_OP:
            return r
        v = p.operands[0]


def _apart(a, b, memo):
    """Do accesses `a` and `b` of one root touch no byte in common? Both are runs (`_span`) counted from one value,
    with the same variable terms, and their byte intervals do not meet. Anything _span cannot read may meet.
    (Accesses of two roots are apart when both roots are fresh; _depends decides that from the roots alone.)"""
    sa, sb = _span(a, memo), _span(b, memo)
    if sa is None or sb is None or sa[:2] != sb[:2]:
        return False
    return sa[2] + sa[3] <= sb[2] or sb[2] + sb[3] <= sa[2]


def _span(acc, memo):
    """The bytes an access (`_access`'s (buffer, indices, length, writes); an index may be an int) touches, as one
    interval: (base, terms, start, length) -- base the value they are counted from (`_byte_base`: its views that
    are its own bytes from the first looked through), terms the variable part of the first byte's offset
    ({leaf: bytes per unit} as frozenset; a stride or an offset the type leaves dynamic is a leaf of its own),
    start its constant part, length the bytes from the first element of the run to past its last. From the
    memref type alone: its element width, its strided layout. None when the access is no run of known length,
    the type states no strided layout or an element of no whole byte, or a variable index meets a dynamic stride."""
    v, idx, n, _ = acc
    if n is None:
        return None
    base, shift = _byte_base(v)
    got = _layout_bytes(v.type)
    if got is None:
        return None
    strides, offset, width = got
    terms, start = {}, shift
    for d, (x, st) in enumerate(zip(idx, strides)):
        t, c = ({}, x) if isinstance(x, int) else _linear(x, memo)
        if isinstance(st, int):
            for leaf, k in t.items():
                terms[leaf] = terms.get(leaf, 0) + k * st * width
            start += c * st * width
        elif t:
            return None
        elif c:
            key = (st, v, d)
            terms[key] = terms.get(key, 0) + c
    if isinstance(offset, int):
        start += offset * width
    else:
        terms[(offset, v, None)] = terms.get((offset, v, None), 0) + 1
    last = strides[-1] if strides else 1
    if not isinstance(last, int):
        return None
    length = ((n - 1) * abs(last) + 1) * width
    if last < 0:
        start -= (n - 1) * -last * width
    return base, frozenset((k, c) for k, c in terms.items() if c), start, length


_DYNAMIC = "dynamic"


def _layout_bytes(t):
    """(strides, offset, element bytes) of a memref type: a stride or the offset the type leaves dynamic is the
    string _DYNAMIC; None when it states no strided layout or its element is no whole number of bytes."""
    from ...passes.utils.ir_utils import strides_and_offset
    try:
        mt = ir.MemRefType(t)
    except (TypeError, ValueError):
        return None
    got = strides_and_offset(mt)
    width = getattr(mt.element_type, "width", None)
    if got is None or not width or width % 8:
        return None
    dyn = ir.ShapedType.get_dynamic_stride_or_offset()
    strides, offset = got
    return ([_DYNAMIC if x == dyn else x for x in strides], _DYNAMIC if offset == dyn else offset, width // 8)


def _byte_base(v):
    """(value, byte shift) an access through `v` counts its bytes from: `v`, or the source of a view (is_view) that
    is that source's own bytes from its first -- both types of static shape and a dense row-major layout of offset
    0, and as many bytes -- looked through as far as such views go. Nothing more is read into a view: one of
    another size or layout is a base of its own (its bytes are not known against its source's)."""
    from ...passes.utils.ir_utils import view_source
    while True:
        p = producer(v)
        src = view_source(p) if p is not None else None
        if src is None or not (_dense_bytes(v.type) is not None and _dense_bytes(v.type) == _dense_bytes(src.type)):
            return v, 0
        v = src


def _dense_bytes(t):
    """The bytes of a memref type of static shape and a dense row-major layout of offset 0, else None."""
    got = _layout_bytes(t)
    if got is None:
        return None
    strides, offset, width = got
    shape = list(ir.MemRefType(t).shape)
    if offset != 0 or any(not isinstance(x, int) or x < 0 for x in shape):
        return None
    want, size = [], 1
    for dim in reversed(shape):
        want.append(size)
        size *= dim
    if strides != list(reversed(want)):
        return None
    return size * width


def _rebase(block):
    """Each access of `block` at a constant distance from an earlier one of the same buffer, row
    and terms reads its offset as that one's plus the distance: one base a set, kept in a register
    by llc and stepped by an immediate, where `x + c` each would be a constant of its own."""
    from mlir.dialects import arith
    sets, memo = {}, {}
    for o in [x.operation for x in block.operations]:
        acc = _access(o)
        if acc is None or acc[2] is None:
            continue
        at = (2 if acc[3] else 1) + len(acc[1]) - 1
        terms, c = _linear(o.operands[at], memo)
        if terms:
            key = (acc[0], tuple(acc[1][:-1]), frozenset(terms.items()))
            sets.setdefault(key, []).append((c, o, at))
    for (first_c, first, first_at), *rest in sets.values():
        base, made = first.operands[first_at], {}
        for c, o, at in rest:
            if c != first_c and c not in made:
                with ir.InsertionPoint(o):
                    made[c] = arith.AddIOp(base, const_index(c - first_c)).result
            o.operands[at] = base if c == first_c else made[c]
    _drop_unread(block)


def _drop_unread(block):
    """Every value op of `block` nothing reads, erased."""
    for o in reversed([x.operation for x in block.operations]):
        if _is_value(o) and not any(len(list(r.uses)) for r in o.results):
            o.erase()


def _uses_in(op, index):
    """The ops of the block (by position in `index`) whose values `op` reads, its regions' too."""
    out = set()
    for o in [op] + walk(op):
        for v in o.operands:
            owner = v.owner if not isinstance(v, ir.BlockArgument) else None
            if isinstance(owner, (ir.Operation, ir.OpView)) and owner.operation in index:
                out.add(index[owner.operation])
    return out


UNITS = ("mxu", "xlu", "eup", "misc")
ANY = "any"
MEMORY = {"affine.vector_load": (0, False), "affine.load": (0, False), "memref.load": (0, False),
          "vector.load": (0, False), "vector.transfer_read": (0, False), "affine.vector_store": (1, True),
          "affine.store": (1, True), "memref.store": (1, True), "vector.store": (1, True),
          "vector.transfer_write": (1, True)}
REGIONS = frozenset(("affine.for", "scf.for", "affine.if", "scf.if"))
YIELDS = frozenset(("affine.yield", "scf.yield"))


def _unit_of(op):
    """The unit a unit op is for, by its name (pytorchsim_tpu.<unit>.*); ANY for a vcix op the kernel wrote."""
    parts = op.name.split(".")
    return parts[1] if parts[0] == "pytorchsim_tpu" and len(parts) > 2 and parts[1] in UNITS else ANY


def _is_view_op(op):
    """Is `op` another name for a buffer's elements, a packed view among them: it touches no memory."""
    return not op.regions and (op.name == PACK_OP or is_view(op))


def _summary(op):
    """(accesses, units) of a loop or branch: (buffer, writes) of each access under it and the units its unit
    ops are for; None when an op under it is of an effect this pass does not read."""
    accesses, units = [], set()
    for o in walk(op):
        if _is_vcix(o):
            units.add(_unit_of(o))
        elif o.name in MEMORY:
            at, writes = MEMORY[o.name]
            accesses.append((o.operands[at], writes))
        elif not (o.name in YIELDS or o.name in REGIONS or _is_value(o) or _is_view_op(o)):
            return None
    return accesses, units


def _classify(op):
    """(kind, accesses, units) of a block's op: kind "vcix" (a unit op, or a loop holding one), "value", "barrier" or
    an access; accesses (buffer, writes, the run _access reads or None)."""
    if _is_vcix(op):
        return "vcix", [], {_unit_of(op)}
    acc = _access(op)
    if acc is not None:
        return acc, [(acc[0], acc[3], acc)], set()
    if _is_value(op) or _is_view_op(op):
        return "value", [], set()
    if op.name in MEMORY:
        at, writes = MEMORY[op.name]
        return ("memory",), [(op.operands[at], writes, None)], set()
    if op.name == TransferOp.OPERATION_NAME and not op.results and not is_load(op):
        return ("transfer",), _transfer_accesses(op), set()
    if op.name in REGIONS:
        got = _summary(op)
        if got is not None:
            accesses = [(b, w, None) for b, w in got[0]]
            return ("vcix" if got[1] else ("memory",)), accesses, got[1]
    return "barrier", [], set()


def _space(v):
    """The memory space of the buffer `v` names, as printed: buffers of two spaces never alias."""
    ms = v.type.memory_space if isinstance(v.type, (ir.MemRefType, ir.UnrankedMemRefType)) else None
    return "" if ms is None else str(ms)


DMA_WRITE = "dma write"


def _may_alias(a, b):
    """Whether two accesses, each (memory space, a store DMA's DRAM write), may name one element: any two but a
    store DMA's DRAM write and an access of another space."""
    return a[0] == b[0] or not (a[1] or b[1])


def _transfer_accesses(op):
    """A store DMA's accesses: it reads its scratchpad tile and a gather's index, and writes DRAM. (A load stays a
    barrier: work moved ahead of it would issue the read it was placed early for later.)"""
    out = [(op.operands[0], True, DMA_WRITE), (op.operands[2], False, None)]
    out += [(v, False, None) for v in list(op.operands)[5:] if _is_memref(v.type)]
    return out


def _depends(ops):
    """For each op, the earlier ones it must stay after: what it reads, the op of each of its units before it,
    an access of its memory space it could alias of which one writes (a store DMA's tile and DRAM write among
    them), the store DMA before a store DMA, and every effect across an op of unknown effects. Also each op's
    kind, its units and the op of its unit before it."""
    index = {o: i for i, o in enumerate(ops)}
    kind, accs, units = [], [], []
    for o in ops:
        k, a, u = _classify(o)
        kind.append(k), accs.append(a), units.append(u)
    reads = [_uses_in(o, index) - {i} for i, o in enumerate(ops)]
    preds = [set(r) for r in reads]
    chain = [None] * len(ops)
    memo, last, last_barrier, since = {}, {}, None, []
    root_of, fresh_of = {}, {}
    ahead = _ahead(ops, kind, units)
    dot_last, popped_by, last_pop, last_issue = {}, {}, None, None
    tiles, tile_of = _fold_tiles(ops, kind, units)
    queue, eup_pushes, eup_pops = _eup_queue(), [], []

    def root(v):
        if v not in root_of:
            root_of[v] = _root(v)
        return root_of[v]

    def fresh(r):
        if r not in fresh_of:
            fresh_of[r] = mxu.is_fresh(r)
        return fresh_of[r]

    # The accesses since the last barrier: by root, and every one with its root; one of a root that is not fresh
    # depends on every access of another root that it or the other writes.
    by_root, every, last_transfer = {}, [], None
    for i, k in enumerate(kind):
        if k == "value":
            continue
        if last_barrier is not None:
            preds[i].add(last_barrier)
        if k == "barrier":
            preds[i].update(since)
            preds[i].update(last.values())
            last_barrier, since, last = i, [], {}
            by_root, every, last_transfer = {}, [], None
            continue
        if k == ("transfer",):
            if last_transfer is not None:
                preds[i].add(last_transfer)
            last_transfer = i
        mine = units[i]
        if ANY in mine:
            preds[i].update(last.values())
            for u in UNITS + (ANY,):
                last[u] = i
        if ahead and mine == {"mxu"}:
            d, pop = _mxu_dot(ops[i]), ops[i].name == MxuPopOp.OPERATION_NAME
            preds[i].update(p for p in (dot_last.get(d), last_pop if pop else last_issue) if p is not None)
            if not pop:
                bound = popped_by.get(ahead.get(d), last_pop) if ahead.get(d) in dot_last else last_pop
                if bound is not None:
                    preds[i].add(bound)
                popped_by.setdefault(d, last_pop)
            chain[i] = dot_last.get(d)
            dot_last[d], last["mxu"] = i, i
            if pop:
                last_pop = i
            else:
                last_issue = i
            mine = set()
        if queue and mine == {"eup"} and not ops[i].regions and \
                _eup_place(i, ops[i], preds, chain, eup_pushes, eup_pops, last, queue):
            mine = set()
        if i in tile_of:
            this = tiles[tile_of[i]]
            link, mine_at = this["link"], this["nodes"].index(i)
            if mine_at:
                preds[i].add(this["nodes"][mine_at - 1])
                chain[i] = this["nodes"][mine_at - 1]
            elif link is not None:
                preds[i].add(tiles[link]["pushes"][-1])
            else:
                preds[i].update(tiles[b]["nodes"][-1] for b in this["follows"])
                if len(this["follows"]) == 1:
                    chain[i] = tiles[this["follows"][0]]["nodes"][-1]
            if link is not None and this["pops"] and this["pops"][0] == i:
                preds[i].add(tiles[link]["pops"][-1])
            last["xlu"] = i
            mine = mine - {"xlu"}
        for u in mine - {ANY}:
            for p in (last.get(u), last.get(ANY), last.get(EUP_PUSHED) if u == "eup" else None):
                if p is not None:
                    preds[i].add(p)
            if len(mine) == 1:
                chain[i] = last.get(u)
            last[u] = i
        got = []
        for buf, w, run in accs[i]:
            r = root(buf)
            sp = (_space(buf), run == DMA_WRITE)
            run = None if run == DMA_WRITE else run
            if fresh(r):
                for j, wj, rj in by_root.get(r, ()):
                    if (w or wj) and not (run and rj and _apart(rj, run, memo)):
                        preds[i].add(j)
                preds[i].update(j for j, r2, wj, _, s2 in every if not fresh(r2) and (w or wj) and _may_alias(s2, sp))
            else:
                for j, r2, wj, rj, s2 in every:
                    if (w or wj) and _may_alias(s2, sp) and not (r2 == r and run and rj and _apart(rj, run, memo)):
                        preds[i].add(j)
            got.append((r, w, run, sp))
        for r, w, run, sp in got:
            by_root.setdefault(r, []).append((i, w, run))
            every.append((i, r, w, run, sp))
        since.append(i)
    return kind, preds, reads, units, chain


def _coprocessor():
    """The machine's coprocessor block, {} for a module scheduled with no machine."""
    try:
        from ...driver import machine
        return machine.subtarget().cp
    except Exception:  # noqa: BLE001
        return {}


def _latencies():
    """{unit: cycles from the op before a pop to its result} for the MXU, XLU and EUP, as the machine states them
    (0 where it does not)."""
    cp = _coprocessor()
    keys = {"mxu": "tpu_mxu_delay_cycles", "xlu": "tpu_xlu_fold_latency_cycles", "eup": "tpu_sfu_latency_cycles"}
    return {u: int(cp.get(k, 0)) for u, k in keys.items()}


EUP_PUSHED = "eup push"


def _eup_queue():
    """(result registers the EUP's queue holds, VLEN bits) from the machine, or None when it does not say."""
    try:
        from ...driver import machine
        held, vlen = int(_coprocessor().get("tpu_sfu_queue_registers", 0)), machine.VLEN_BITS
    except Exception:  # noqa: BLE001
        return None
    return (held, vlen) if held and vlen else None


def _eup_place(i, op, preds, chain, pushes, pops, last, queue):
    """Op `i`, an EUP push or pop, after its unit's ops it must follow: pushes in order, pops in order, a pop after
    its own push, a push after the pop that leaves room in the queue for its registers. False, placing nothing, for
    a pop whose push is not in the block."""
    from .lower_vector_functions import POP
    placed = set(pops) | {p for p, _ in pushes}
    own = [p for p in (last.get(ANY), last.get("eup")) if p is not None and p not in placed]
    if op.name == POP:
        if len(pops) >= len(pushes):
            return False
        mine = pushes[len(pops)][0]
        preds[i].update(own + [mine] + pops[-1:])
        chain[i] = mine
        pops.append(i)
    else:
        held, vlen = queue
        regs = max(1, -(-ir.VectorType(op.operands[0].type).shape[0] * 32 // vlen))
        preds[i].update(own + [p for p, _ in pushes[-1:]])
        total, j = regs, len(pushes) - 1
        while j >= 0 and total + pushes[j][1] <= held:
            total, j = total + pushes[j][1], j - 1
        if j >= 0:
            preds[i].add(pops[j] if j < len(pops) else last.get("eup", pushes[j][0]))
        chain[i] = pushes[-1][0] if pushes else None
        pushes.append((i, regs))
        last[EUP_PUSHED] = i
    last["eup"] = i
    return True


def _dot_of(op):
    """The matmul number lower_matmul gave a unit op's location (matmul.DOT_FILE), or None."""
    loc = op.location
    return loc.start_line if isinstance(loc, ir.FileLineColLoc) and loc.filename == DOT_FILE else None


def _mxu_dot(op):
    """_dot_of a unit op; of a loop, the one matmul its unit ops all issue for (MXU ops of one matmul, no pop), or
    None."""
    if not op.regions:
        return _dot_of(op)
    dots = set()
    for o in walk(op):
        if _is_vcix(o):
            if _unit_of(o) != "mxu" or o.name == MxuPopOp.OPERATION_NAME:
                return None
            dots.add(_dot_of(o))
    return dots.pop() if len(dots) == 1 and None not in dots else None


def _fold_tiles(ops, kind, units):
    """The block's cross-lane tiles in order -- each its ops ("nodes"), "pushes", "pops", the tiles whose last op it
    follows and the tile it is "link"ed to: pushed ahead of that one's pops, popped after them -- and {op: its tile}.
    A loop or an op of every unit is a tile of every XLU. Linked to the tile before on its XLU: both folds, that one
    closed at its last push; or one result as the unit folds both (rules in _linked)."""
    tiles, tile_of, cur, prev, barrier, other = [], {}, {}, {}, None, False
    for i, o in enumerate(ops):
        u = units[i]
        if not u or u == {"misc"}:
            continue
        if u != {"xlu"} or o.regions:
            if "xlu" in u or ANY in u:
                follows = sorted(set(prev.values()) | ({barrier} if barrier is not None else set()))
                tiles.append({"nodes": [i], "pushes": [], "pops": [], "key": None, "folds": False,
                              "closed": False, "follows": follows, "link": None})
                tile_of[i] = barrier = len(tiles) - 1
                cur, prev = {}, {}
            other = True
            continue
        xu, pop = _xlu_unit(o), o.name.split(".")[-1] == "pop"
        c = cur.get(xu)
        if c is None or (not pop and c["pops"]):
            before = prev.get(xu, barrier)
            c = {"nodes": [], "pushes": [], "pops": [], "key": None if pop else _fold_key(o), "folds": not pop,
                 "closed": False, "other": other, "follows": [] if before is None else [before], "link": None}
            tiles.append(c)
            cur[xu] = c
            prev[xu] = len(tiles) - 1
        if not pop:
            if _fold_key(o) != c["key"]:
                c["key"] = None
            c["folds"] = c["folds"] and _fold_key(o) is not None
            c["closed"] = "last" in o.attributes
            c["pushes"].append(i)
            other = False
        else:
            named = {a.name: a.attr for a in (o.attributes[k] for k in range(len(o.attributes)))}
            if "mode" not in named or ir.StringAttr(named["mode"]).value != "reduce":
                c["key"], c["folds"] = None, False
            c["pops"].append(i)
        c["nodes"].append(i)
        tile_of[i] = len(tiles) - 1
    for b in tiles:
        b["how"] = _linked(tiles[b["follows"][0]], b) if len(b["follows"]) == 1 and b["pushes"] else None
        if b["how"]:
            b["link"] = b["follows"][0]
    return tiles, tile_of


def _linked(a, b):
    """How tile `b`, the next on `a`'s XLU, may be pushed ahead of `a`'s pops: "closed", both folds and `a` closed at
    its last push (its result apart from `b`'s); "merged", `a` not merged itself, each one fold of one kind and width
    popped once, no MXU or EUP op between their pushes (one result as the unit folds them); else None."""
    if not a["pops"] or not a["pushes"]:
        return None
    if a["closed"] and a["folds"] and b["folds"]:
        return "closed"
    if (b["key"] is not None and b["key"] == a["key"] and a.get("how") != "merged" and not b["other"]
            and len(a["pops"]) == 1 and len(b["pops"]) == 1):
        return "merged"
    return None


def _xlu_unit(op):
    """The XLU a cross-lane op is for: its `unit`, else 0."""
    return ir.IntegerAttr(op.attributes["unit"]).value if "unit" in op.attributes else 0


def _fold_key(op):
    """(fold kind, pushed element type) of an xlu.push_reduce; None for any other cross-lane push."""
    if op.name.split(".")[-1] != "push_reduce":
        return None
    named = {a.name: a.attr for a in (op.attributes[k] for k in range(len(op.attributes)))}
    return ir.StringAttr(named["kind"]).value, str(ir.VectorType(op.operands[0].type).element_type)


def _ahead(ops, kind, units):
    """{matmul: the matmul before it} for each whose pushes may go ahead of the one before's pops: the block's MXU
    ops at its top or in loops that issue for one matmul (_mxu_dot), each matmul's in one run that pushes all it
    pushes before its first pop, the later one pushing weights, and the rows both leave in each output queue
    within the queue."""
    entries = int(_coprocessor().get("tpu_mxu_queue_entries", 0))
    seq, rows, popped, weights = [], {}, set(), set()
    for i, o in enumerate(ops):
        if "mxu" not in units[i] and ANY not in units[i]:
            continue
        d = _mxu_dot(o) if kind[i] == "vcix" and units[i] == {"mxu"} else None
        if d is None or (seq and seq[-1] != d and d in rows):
            return {}
        if not seq or seq[-1] != d:
            seq.append(d)
            rows[d] = {}
        if o.name == MxuPopOp.OPERATION_NAME:
            vl = const_int(o.operands[0])
            if vl is None:
                return {}
            named = {a.name: a.attr for a in (o.attributes[k] for k in range(len(o.attributes)))}
            q = (ir.IntegerAttr(named["array"]).value if "array" in named else 0,
                 "upper" in named and ir.BoolAttr(named["upper"]).value)
            rows[d][q] = rows[d].get(q, 0) + vl
            popped.add(d)
        elif d in popped:
            return {}
        elif o.name == MxuPushOp.OPERATION_NAME or any(x.name == MxuPushOp.OPERATION_NAME for x in walk(o)):
            weights.add(d)
    out = {}
    for a, b in zip(seq, seq[1:]):
        if b in weights and all(n + rows[a].get(q, 0) <= entries for q, n in rows[b].items()) \
                and all(n + rows[b].get(q, 0) <= entries for q, n in rows[a].items()):
            out[b] = a
    return out


def _is_pop(op):
    return op is not None and not op.regions and op.name.split(".")[-1] == "pop"


def _cost(op, lat, nested=False):
    """Cycles the in-order core spends issuing `op`: a vector op one, a scalar none, a loop its trips over its
    body (a pop in it waiting out its unit's latency)."""
    if op.regions:
        trips = (trip_count(op) or 1) if op.name in ("affine.for", "scf.for") else 1
        body = sum(_cost(o, lat, True) for region in op.regions for b in region.blocks for o in b.operations)
        return trips * body
    if _is_vcix(op):
        return 1 + (lat.get(_unit_of(op), 0) if nested and _is_pop(op) else 0)
    if op.name in YIELDS or not op.results and op.name not in MEMORY:
        return 0
    return 0 if _scalar(op) and op.name not in MEMORY else 1


def _unit_order(ops, kind, chain, preds, succs):
    """The unit ops (and loops holding one) in the order an in-order core issues them soonest: every op
    list-scheduled on one issue, a pop due its unit's latency after its unit's op before it, the ready op on the
    longest path to the block's end first."""
    lat = _latencies()
    n = len(ops)
    cost = [_cost(o, lat) for o in ops]
    wait = [0] * n
    for i in range(n):
        j = chain[i]
        if j is not None and _is_pop(ops[i]) and not _is_pop(ops[j]):
            wait[i] = lat.get(_unit_of(ops[i]), 0)
    height = [0] * n
    for i in reversed(range(n)):
        height[i] = cost[i] + max((height[s] + (wait[s] if chain[s] == i else 0) for s in succs[i]), default=0)
    left = [len(p) for p in preds]
    due = [0] * n
    now, later, order, t = [], [], [], 0
    for i in range(n):
        if not left[i]:
            heapq.heappush(later, (0, -height[i], i))
    while now or later:
        while later and later[0][0] <= t:
            _, h, i = heapq.heappop(later)
            heapq.heappush(now, (h, i))
        if not now:
            t = later[0][0]
            continue
        _, i = heapq.heappop(now)
        t += cost[i]
        order.append(i)
        for s in succs[i]:
            due[s] = max(due[s], t + (wait[s] if chain[s] == i else 0))
            left[s] -= 1
            if not left[s]:
                heapq.heappush(later, (due[s], -height[s], s))
    if len(order) != n:
        raise RuntimeError(f"{NAME} found a cycle among a block's ops")
    return [i for i in order if kind[i] == "vcix"]


def _narrow(op):
    """Does `op` make or store a vector of 16-bit elements?"""
    vals = list(op.results) + ([op.operands[0]] if op.name == "vector.transfer_write" else [])
    for v in vals:
        if isinstance(v.type, ir.VectorType):
            if str(ir.VectorType(v.type).element_type) in ("bf16", "f16", "i16"):
                return True
    return False


def _scalar(op):
    return all(not isinstance(r.type, (ir.VectorType, ir.ShapedType)) for r in op.results)


def _schedule(block, order=INTERLEAVED, at=0, moved=None):
    """The block's ops by (slot, tier, level): a unit op at its place in _unit_order's stream (the lowering's in
    LOWERING), what a pop run's results are combined with and the operand pushed after it read before the run,
    each pop's result used after the next pop, the rest before what waits on them; in a slot address arithmetic,
    then breadth-first. `at` goes to `moved` when the stream is not the lowering's."""
    ops = [o.operation for o in block.operations]
    term = ops.pop() if ops and ops[-1].has_trait(ir.IsTerminatorTrait) else None
    kind, preds, reads, _, chain = _depends(ops)
    n = len(ops)
    succs, users = [[] for _ in range(n)], [[] for _ in range(n)]
    for i in range(n):
        for p in preds[i]:
            succs[p].append(i)
        for p in reads[i]:
            users[p].append(i)
    lowered = [i for i in range(n) if kind[i] == "vcix"]
    unit = lowered if order == LOWERING else _unit_order(ops, kind, chain, preds, succs)
    if moved is not None and unit != lowered:
        moved.add(at)
    for a, b in zip(unit, unit[1:]):
        if a not in preds[b]:
            preds[b].add(a)
            succs[a].append(b)
    order_of = {i: k for k, i in enumerate(unit)}
    slot = [None] * n
    for i in unit:
        slot[i] = order_of[i]
    for s, e in _pop_runs(ops, unit):
        reached = set()
        for k in range(s, e + 1):
            mine = set()
            _forward(unit[k], users, kind, mine)
            at = min(k + 2, e + 1)
            for i in mine:
                slot[i] = at if slot[i] is None else max(slot[i], at)
            reached |= mine
        ahead = (_backward(reached, reads, kind) - reached) | _backward(
            _first_operand(ops, unit, e + 1), reads, kind)
        for i in ahead:
            if slot[i] is None or slot[i] > s:
                slot[i] = s
    default, after = [0] * n, len(unit)
    for i in reversed(range(n)):
        default[i] = after
        if kind[i] == "vcix":
            after = order_of[i]
    for i in reversed(range(n)):
        if kind[i] == "vcix":
            continue
        wait = [slot[u] for u in users[i]] + ([slot[i]] if slot[i] is not None else [])
        slot[i] = min(wait) if wait else min([default[i]] + [slot[s] for s in succs[i] if slot[s] is not None])
    # In a slot: address arithmetic, then 32-bit vector work, then 16-bit (an epilogue's cast to bf16 and
    # its store): llc sets vtype once each way, where interleaved each pair of them costs a vsetvli, which
    # the in-order core waits out.
    tier = [0 if kind[i] == "value" and _scalar(ops[i]) else 2 if _narrow(ops[i]) else 1 for i in range(n)]
    level = [0] * n
    for i in range(n):
        same = [level[p] + 1 for p in preds[i]
                if slot[p] == slot[i] and tier[p] == tier[i] == 1 and kind[p] != "vcix"]
        level[i] = max(same) if same else 0
    key = [(slot[i], 1 if kind[i] == "vcix" else 0, tier[i], level[i], i) for i in range(n)]
    order = _topological(n, preds, succs, key, [k == "value" for k in kind])
    if [i for i in order if kind[i] == "vcix"] != unit:
        raise RuntimeError(f"{NAME} moved a vcix op past another")
    if term is not None:
        for i in order:
            ops[i].move_before(term)
    return order


def _pop_runs(ops, unit):
    """(first, last) positions in the stream of each run of unit ops that give a value -- pops."""
    runs, start = [], None
    for k, i in enumerate(unit + [None]):
        pop = i is not None and ops[i].name == MxuPopOp.OPERATION_NAME
        if pop and start is None:
            start = k
        elif not pop and start is not None:
            runs.append((start, k - 1))
            start = None
    return runs


def _first_operand(ops, unit, k):
    """The pushes from stream position `k` that carry one operand: a vmatprep and the push after
    it, or the one push; none where `k` is past the stream or a pop."""
    out = []
    while k < len(unit) and ops[unit[k]].name in MXU_OPS and not len(ops[unit[k]].results):
        out.append(unit[k])
        if not _prepares(ops[unit[k]]):
            break
        k += 1
    return out


def _prepares(op):
    return op.name == MxuPrepOp.OPERATION_NAME


def _backward(starts, reads, kind):
    """Every op the ops `starts` read, transitively, short of the unit's ops and the barriers."""
    seen, stack = set(), list(starts)
    while stack:
        for p in reads[stack.pop()]:
            if p not in seen and kind[p] not in ("vcix", "barrier"):
                seen.add(p)
                stack.append(p)
    return seen


def _forward(i, users, kind, reached):
    """Every op that reads op `i`'s values, transitively, short of the unit's ops."""
    stack = [i]
    while stack:
        for u in users[stack.pop()]:
            if u not in reached and kind[u] != "vcix" and kind[u] != "barrier":
                reached.add(u)
                stack.append(u)


def _topological(n, preds, succs, key, value=None):
    """The ops in an order every pred precedes, the smallest key first among those ready. A value
    op (`value`) of a later key than an op still to come that is not one waits while such an op is
    ready: else, when that op waits on one of a later slot, the values of every slot up to it run
    first and live through all of it (a later nest's lane number and its mask, from the top)."""
    if value is None:
        value = [False] * n
    left = [len(p) for p in preds]
    ready = [key[i] for i in range(n) if not left[i] and not value[i]]
    vready = [key[i] for i in range(n) if not left[i] and value[i]]
    heapq.heapify(ready)
    heapq.heapify(vready)
    rest = [key[i] for i in range(n) if not value[i]]
    heapq.heapify(rest)
    done, out = [False] * n, []
    while ready or vready:
        while rest and done[rest[0][-1]]:
            heapq.heappop(rest)
        front = rest[0] if rest else None
        if vready and (not ready or vready[0] < ready[0]) and (
                not ready or front is None or vready[0] <= front):
            i = heapq.heappop(vready)[-1]
        elif ready:
            i = heapq.heappop(ready)[-1]
        else:
            i = heapq.heappop(vready)[-1]
        done[i] = True
        out.append(i)
        for u in succs[i]:
            left[u] -= 1
            if not left[u]:
                heapq.heappush(vready if value[u] else ready, key[u])
    if len(out) != n:
        raise RuntimeError(f"{NAME} found a cycle among a block's ops")
    return out
