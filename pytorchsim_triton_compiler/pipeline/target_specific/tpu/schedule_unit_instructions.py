"""schedule_unit_instructions: the order of every block's instructions, which llc keeps. An innermost loop whose
trips wait on a unit's pop or on a load is software-pipelined, that work issued as many trips ahead as its latency
needs; then every block is list-scheduled by its critical path on the machine's units."""
import functools
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402
from mlir.dialects import affine  # noqa: E402

from ....dialect.pytorchsim import LaneIdOp, TransferOp, WaitOp, effects_of, is_load  # noqa: E402
from ...target_independent.mark_runtime_attributes import RECORDS  # noqa: E402
from ....support.ir_utils import (  # noqa: E402
    clone_ops, const_index, const_int, is_view, loop_bounds, producer, strides_and_offset, trip_count, walk)
from ....support.passes import pass_name  # noqa: E402
from .pack import PACK_OP  # noqa: E402
from . import mxu  # noqa: E402
from .lower_dot import MACS_KEY, MACS_MEMBER, REGISTERS_KEY, ROWS_A_WORD  # noqa: E402
from .to_vcix import FORMAT_BITS  # noqa: E402
from .pytorchsim_tpu import MxuPopOp, MxuPushOp  # noqa: E402

NAME = pass_name(__name__)

EUP_PIPELINE = "pytorchsim.eup_pipeline"
QUEUE_KEY, LATENCY_KEY = "tpu_sfu_queue_registers", "tpu_sfu_latency_cycles"
PUSH, POP = "pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop"
MIN_DEPTH = 1
MXU_PREFIX = "pytorchsim_tpu.mxu."

UNITS = ("mxu", "xlu", "eup", "misc")
ANY = "any"
LOADS = {"affine.vector_load": 0, "affine.load": 0, "memref.load": 0, "vector.load": 0, "vector.transfer_read": 0}
STORES = {"affine.vector_store": 1, "affine.store": 1, "memref.store": 1, "vector.store": 1,
          "vector.transfer_write": 1}
REGIONS = frozenset(("affine.for", "scf.for", "affine.if", "scf.if"))
YIELDS = frozenset(("affine.yield", "scf.yield"))
ALIASES = frozenset(("vector.bitcast", "vector.shape_cast"))
DMA_OPS = frozenset((TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME))
_BOUNDS = ("lowerBoundMap", "upperBoundMap", "step", "operandSegmentSizes")


def eup_registers(subtarget):
    """The registers the EUP holds between a push and its pop (its queue and its pipeline), or None when the
    machine does not say."""
    if QUEUE_KEY not in subtarget.cp or LATENCY_KEY not in subtarget.cp:
        return None
    return int(subtarget.cp[QUEUE_KEY]) + int(subtarget.cp[LATENCY_KEY])


def run(module, **_):
    """Every block's ops in the order the machine (contract.machine.subtarget) issues them soonest."""
    from ....contract import machine
    return schedule(module, Machine(machine.subtarget()))


def schedule(module, m):
    """run's work on the machine `m`: in a module that drives the matrix unit, the blocks that drive a unit with
    their repeats merged, accesses rebased and invariants hoisted; the innermost loops pipelined; then every block
    that holds vector work list-scheduled."""
    _open_single_trips(module)
    matmul = any(o.name.startswith(MXU_PREFIX) for o in walk(module.operation))
    for block in _driving_blocks(module) if matmul else ():
        _merge_repeats(block)
        _rebase(block)
    for loop in reversed([o for o in walk(module.operation) if matmul and o.name == "affine.for" and _drives(o)]):
        _hoist_invariants(loop)
    for loop in [o for o in walk(module.operation) if _innermost(o)]:
        _pipeline_loop(loop, m)
    for block in _driving_blocks(module) if matmul else ():
        _merge_repeats(block)
    for block in _vector_blocks(module):
        _schedule(block, m)
    return module


class Unit:
    """A unit the core drives by pushes and pops: its result latency, the results its queue holds (`capacity`, in
    its own measure) and the transactions it may hold at once (`slots`)."""

    def __init__(self, latency, capacity=None, slots=None):
        self.latency, self.capacity, self.slots = latency, capacity, slots


class Machine:
    """What the schedule reads of the machine file: the in-order core's VALU slots and latency, load queue and
    scratchpad latency and vsetvli latency, and each unit's latency, queue and slots (the MXU its weight registers;
    an XLU a tile and the next, which its rule links to the one before)."""

    def __init__(self, sub):
        cp, core = dict(sub.cp), dict(sub.gem5)
        k = lambda d, key, default: int(d.get(key, default))
        self.vlen = int(sub.vlen_bits)
        self.valu, self.valu_latency = k(core, "vpu_valu_slots", 1), k(core, "vpu_valu_latency_cycles", 1)
        self.lsq, self.spad_latency = k(core, "vpu_lsq_request_entries", 1), k(core, "vpu_spad_latency_cycles", 1)
        self.config_latency = k(core, "vpu_vector_config_latency_cycles", 1)
        self.units = {
            "mxu": Unit(k(cp, "tpu_mxu_delay_cycles", 0), k(cp, "tpu_mxu_queue_entries", 0) or None,
                        k(cp, REGISTERS_KEY, 1)),
            "xlu": Unit(k(cp, "tpu_xlu_fold_latency_cycles", 0), None, 2),
            "eup": Unit(k(cp, LATENCY_KEY, 0), k(cp, QUEUE_KEY, 0) or None, None),
            "misc": Unit(0)}
        self.xlu_move_latency = k(cp, "tpu_xlu_move_latency_cycles", self.units["xlu"].latency)
        macs = cp.get(MACS_KEY) or {}
        self.mxu_rows_a_cycle = {f: k(cp, REGISTERS_KEY, 1) * int(macs[name])
                                 for f, name in MACS_MEMBER.items() if name in macs}
        self.eup_holds = eup_registers(sub)

    def wait(self, kind, issue, pop):
        """Cycles from `issue` to the cycle `pop` can take its result (Coprocessor mxu.hpp): a matmul's last row at the
        line's delay + 2 + its rows' cycles - 1, registers x its format's MACs per PE rows a cycle; an EUP push's last
        register at its latency + 2 + its registers - 1 (a register a cycle); an XLU's fold or move its latency."""
        if kind == "mxu":
            vl = const_int(issue.operands[1]) if len(issue.operands) > 1 else None
            fmt = ir.IntegerAttr(issue.attributes["format"]).value & FORMAT_BITS
            rows = (vl or 1) * ROWS_A_WORD[fmt]
            return self.units["mxu"].latency + 1 + -(-rows // self.mxu_rows_a_cycle[fmt])
        if kind == "eup":
            return self.units["eup"].latency + 1 + self.regs(issue.operands[0].type)
        if kind == "xlu":
            fold = issue.name.split(".")[-1] == "push_reduce"
            return self.units["xlu"].latency if fold else self.xlu_move_latency
        return 0

    def regs(self, t):
        """The vector registers a value of type `t` takes: its register group, one for a mask, none for a scalar."""
        if not isinstance(t, ir.VectorType):
            return 0
        vt = ir.VectorType(t)
        n = 1
        for d in vt.shape:
            n *= d
        bits = _width(vt.element_type)
        if bits == 1:
            return 1
        r = max(1, -(-n * bits // self.vlen))
        return 1 << (r - 1).bit_length()


def _width(t):
    """The bits of an element type; an index is lowered to a 64-bit integer."""
    if isinstance(t, ir.IndexType):
        return 64
    for cls in (ir.IntegerType, ir.FloatType):
        try:
            return cls(t).width
        except (TypeError, ValueError):
            continue
    return 32


def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op tpu-to-vcix writes as one."""
    return op.name.split(".", 1)[0] == "vcix" or op.name in _unit_ops()


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from .to_vcix import TO_VCIX
    return frozenset(TO_VCIX)


def _unit_of(op):
    """The unit a unit op is for (pytorchsim_tpu.<unit>.*), with its XLU when it names one; ANY for any other."""
    parts = op.name.split(".")
    if parts[0] != "pytorchsim_tpu" or len(parts) < 3 or parts[1] not in UNITS:
        return ANY
    if parts[1] == "xlu" and "unit" in op.attributes:
        return f"xlu{ir.IntegerAttr(op.attributes['unit']).value}"
    return parts[1]


def _kind_of_unit(u):
    return "xlu" if u.startswith("xlu") else u


def _is_pop(op):
    return not op.regions and op.name.split(".")[-1] == "pop"


def _drives(op):
    return any(_is_vcix(o) for o in walk(op))


def _innermost(op):
    return op.name == "affine.for" and not any(o.name in REGIONS for o in walk(op) if o is not op)


def _driving_blocks(module):
    """Every block a vcix op sits in directly, each once, in program order."""
    seen, out = set(), []
    for o in walk(module.operation):
        if _is_vcix(o) and o.block not in seen:
            seen.add(o.block)
            out.append(o.block)
    return out


def _vector_blocks(module):
    """Every block that holds a vector op or a unit op directly, each once, in program order."""
    seen, out = set(), []
    for o in walk(module.operation):
        if o.block in seen or o.name in YIELDS:
            continue
        if _is_vcix(o) or any(isinstance(v.type, ir.VectorType) for v in list(o.results) + list(o.operands)):
            seen.add(o.block)
            out.append(o.block)
    return out


def _is_memref(t):
    return isinstance(t, (ir.MemRefType, ir.UnrankedMemRefType))


def _is_value(op):
    """An op that takes no buffer and gives a value, outside the units: it moves wherever its operands are
    defined."""
    return (not _is_vcix(op) and not op.regions and len(op.results) > 0
            and not any(_is_memref(v.type) for v in op.operands)
            and not any(_is_memref(r.type) for r in op.results))


def _vector(op):
    return any(isinstance(v.type, ir.VectorType) for v in list(op.operands) + list(op.results))


def _scalar(op):
    return all(not isinstance(r.type, (ir.VectorType, ir.ShapedType)) for r in op.results)


def _is_view_op(op):
    """Is `op` another name for a buffer's elements, a packed view among them: it touches no memory."""
    return not op.regions and (op.name == PACK_OP or is_view(op))


def _open_single_trips(module):
    """Every affine.for of one trip that holds no DMA op replaced by its body at its lower bound, its results the
    values it yields, innermost first: a loop of one trip is its body, whose work then interleaves with the block's."""
    for loop in reversed([o for o in walk(module.operation) if o.name == "affine.for"]):
        if trip_count(loop) != 1 or any(o.name in DMA_OPS or o.name in RECORDS for o in walk(loop)):
            continue
        body = loop.regions[0].blocks[0]
        with ir.InsertionPoint(loop):
            iv = const_index(loop_bounds(loop)[0])
        args = list(body.arguments)
        inits = list(loop.operands)[len(list(loop.operands)) - len(args) + 1:]
        args[0].replace_all_uses_with(iv)
        for a, v in zip(args[1:], inits):
            a.replace_all_uses_with(v)
        ops = [x.operation for x in body.operations]
        for o in ops[:-1]:
            o.move_before(loop)
        for r, v in zip(loop.results, list(ops[-1].operands)):
            r.replace_all_uses_with(v)
        loop.erase()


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
    """Each value op of `loop`'s body whose operands come from outside it, moved before it; a loop that runs at
    least once, so nothing is computed that the program would not."""
    if not (trip_count(loop) or 0):
        return
    inside = _defined_inside(loop)
    body = loop.regions[0].blocks[0]
    for o in [x.operation for x in body.operations]:
        if _is_value(o) and not any(v in inside for v in o.operands):
            o.move_before(loop)
            inside.difference_update(o.results)


def _merge_repeats(block):
    """A value op of `block` that repeats an earlier one -- same op, operands, attributes and types -- replaced by
    it; a lane number stays its own, which merged would live from the first nest that reads it to the last."""
    held = {}
    for o in [x.operation for x in block.operations]:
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
    """`v` as ({leaf: coefficient}, constant) over arith's integer add, sub and multiply by a constant; any other
    value is a leaf of its own."""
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
    """(buffer, indices, length, writes) of a one-dimensional vector transfer, length None where the access is not
    one run of the buffer's last dimension; None for any other op."""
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


def _rebase(block):
    """Each access of `block` at a constant distance from an earlier one of the same buffer, row and terms reads
    its offset as that one's plus the distance: one base a set, stepped by an immediate."""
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
    for o in reversed([x.operation for x in block.operations]):
        if _is_value(o) and not any(len(list(r.uses)) for r in o.results):
            o.erase()


def _wide(op, m):
    """(elements, elements a piece) of a rank-1 affine.vector_load of more registers than the load queue takes at
    once, along a unit-stride last dimension, that a power of two of such pieces make up; None for any other."""
    if op.name != "affine.vector_load" or m.regs(op.results[0].type) <= m.lsq:
        return None
    vt = ir.VectorType(op.results[0].type)
    layout = strides_and_offset(op.operands[0].type)
    if vt.rank != 1 or (layout is not None and layout[0][-1] != 1):
        return None
    n, per = vt.shape[0], m.lsq * m.vlen // _width(vt.element_type)
    k = n // per if per else 0
    return None if not k or n % per or k & (k - 1) else (n, per)


def _split_wide_loads(body, m):
    """Each load of `body` _wide splits, as its pieces joined by shuffles of equal halves: the core issues the
    pieces between other work where the whole load would hold it up."""
    for o in [x.operation for x in body.operations]:
        got = _wide(o, m)
        if not got:
            continue
        (n, per), vt = got, ir.VectorType(o.results[0].type)
        amap = ir.AffineMapAttr(o.attributes["map"]).value
        exprs = list(amap.results)
        attrs = {o.attributes[j].name: o.attributes[j].attr for j in range(len(o.attributes))}
        with ir.InsertionPoint(o), o.location:
            parts = []
            for at in range(0, n, per):
                attrs["map"] = ir.AffineMapAttr.get(ir.AffineMap.get(amap.n_dims, amap.n_symbols, exprs[:-1] + [
                    ir.AffineAddExpr.get(exprs[-1], ir.AffineConstantExpr.get(at))]))
                parts.append(ir.Operation.create("affine.vector_load", results=[
                    ir.VectorType.get([per], vt.element_type)], operands=list(o.operands),
                    attributes=dict(attrs)).results[0])
            while len(parts) > 1:
                parts = [_join(a, b) for a, b in zip(parts[0::2], parts[1::2])]
        o.results[0].replace_all_uses_with(parts[0])
        o.erase()


def _join(a, b):
    """`a` then `b`, of one type, as one vector: a shuffle of the two."""
    vt = ir.VectorType(a.type)
    return ir.Operation.create(
        "vector.shuffle", results=[ir.VectorType.get([2 * vt.shape[0]], vt.element_type)], operands=[a, b],
        attributes={"mask": ir.DenseI64ArrayAttr.get(list(range(2 * vt.shape[0])))}).results[0]


def _writes(op):
    return op.name in STORES


def _reads(op):
    return op.name in LOADS


def _memref(op):
    return op.operands[1] if _writes(op) else op.operands[0]


def _remakable(op):
    """Whether `op` may run again: every effect it states is a read. A unit op, which states none, is not one."""
    return effects_of(op) <= {"read"}


def _leads(loop, m):
    """(the trip's leads, their unit) of an innermost loop: its EUP pushes; else, in a loop with no write and no
    unit op, each load of at most the load queue's registers before its first other work that reads the induction
    variable and values from outside; ([], None) when it has none."""
    body = loop.regions[0].blocks[0]
    ops = [o.operation for o in body.operations][:-1]
    pushes = [o for o in ops if o.name == PUSH]
    if pushes:
        return pushes, "eup"
    if not _reads_only(loop):
        return [], None
    iv, inside, leads = body.arguments[0], set(ops), []
    for o in ops:
        if not _reads(o):
            if _vector(o) and o.name not in ALIASES and o.name != "arith.constant":
                break
            continue
        outside = all(v == iv or (producer(v) is None and v.owner != body) or
                      (producer(v) is not None and producer(v) not in inside) for v in o.operands)
        if outside and iv in list(o.operands) and 0 < m.regs(o.results[0].type) <= m.lsq:
            leads.append(o)
    return leads, ("load" if leads else None)


def _reads_only(loop):
    """Whether an innermost loop's trips only read memory and compute: no write, no unit op, no other effect."""
    ops = [o.operation for o in loop.regions[0].blocks[0].operations][:-1]
    return not any(_writes(o) or _is_vcix(o) or effects_of(o) - {"read"} for o in ops)


def _issue_cycles(ops, m):
    """Cycles the in-order core spends issuing `ops` with no wait: each op's micro-ops over its units."""
    valu = mem = unit = 0
    for o in ops:
        r = max([m.regs(v.type) for v in list(o.results) + list(o.operands)] + [0])
        if _is_vcix(o):
            unit += 1
        elif _reads(o) or _writes(o):
            mem += -(-max(r, 1) // m.lsq) * m.spad_latency
        elif r:
            valu += -(-r // m.valu)
    return max(valu, mem, unit, 1)


def _pipeline_loop(loop, m):
    """`loop` pipelined on its leads, or for a loop that pushes into the EUP, marked EUP_PIPELINE with why not. A
    loop whose leads are loads has its wide loads split first: their pieces go between the work of the leads."""
    leads, unit = _leads(loop, m)
    if not leads:
        return
    if unit == "load" and (trip_count(loop) or 0) > MIN_DEPTH:
        _split_wide_loads(loop.regions[0].blocks[0], m)
    why = _pipeline(loop, leads, unit, m)
    if why and unit == "eup":
        loop.attributes[EUP_PIPELINE] = ir.StringAttr.get(why)


def _depth(body_ops, leads, unit, m):
    """The trips ahead a lead runs: as many as its latency (an EUP push: the pipeline and the registers it puts in
    one a cycle; a load: the load queue's turns) takes trips to cover, at least MIN_DEPTH."""
    trip = _issue_cycles(body_ops, m)
    if unit == "eup":
        wait = m.units["eup"].latency + 1 + sum(m.regs(p.operands[0].type) for p in leads)
    else:
        wait = sum(-(-m.regs(o.results[0].type) // m.lsq) * m.spad_latency for o in leads) + m.spad_latency
    return max(MIN_DEPTH, -(-wait // trip))


def _pipeline(loop, leads, unit, m):
    """`loop` rebuilt with its leads `depth` trips ahead; None when done, else why not."""
    trips, bounds = trip_count(loop), loop_bounds(loop)
    body = loop.regions[0].blocks[0]
    ops = [o.operation for o in body.operations]
    ops, yielded = ops[:-1], list(ops[-1].operands)
    depth = _depth(ops, leads, unit, m)
    if unit == "eup":
        if m.eup_holds is None:
            return f"the subtarget states no {QUEUE_KEY} and {LATENCY_KEY}: what the EUP holds is not known"
        pops = [o for o in ops if o.name == POP]
        if len(leads) != len(pops):
            return f"{len(leads)} pushes and {len(pops)} pops a trip: a trip pops what it pushes"
        group = sum(m.regs(p.operands[0].type) for p in leads)
        depth = min(depth, m.eup_holds // group - 1)
        if depth < MIN_DEPTH:
            return f"the EUP would hold {(MIN_DEPTH + 1) * group} registers at a pop, more than the {m.eup_holds} it holds"
    if trips is None or trips < depth + 1:
        return f"a trip count of {trips}: pipelining {depth} trips deep needs a constant one of at least {depth + 1}"
    first, _, step = bounds
    iv, carried = body.arguments[0], list(body.arguments[1:])
    inside = set(ops)
    stage0, todo = set(), list(leads)
    while todo:
        o = todo.pop()
        if o in stage0:
            continue
        stage0.add(o)
        for v in o.operands:
            p = producer(v)
            if p is not None and p in inside:
                todo.append(p)
            elif v in carried:
                return "a lead reads what the loop carries"
    if any(o.name == POP for o in stage0):
        return "a push reads a pop of its own trip (exp of a log): run ahead, that pop takes an earlier trip's push"
    stage0_ops = [o for o in ops if o in stage0]
    stage1_ops = [o for o in ops if o not in stage0]
    if any(_writes(o) for o in stage0_ops):
        return "stage 0 writes memory"
    for wo in [o for o in stage1_ops if _writes(o)]:
        w = mxu.buffer_root(_memref(wo))
        for ro in [o for o in stage0_ops if _reads(o)]:
            r = mxu.buffer_root(_memref(ro))
            if not (mxu.is_fresh(w) and mxu.is_fresh(r) and w != r) and not _own_trip(wo, ro, iv, step, first):
                return "a stage-1 write may share a buffer with a stage-0 read"
    lead_values = [r for o in leads for r in o.results]
    consts = {o for o in stage0_ops if o.name == "arith.constant"}
    made0 = {r for o in stage0_ops if o not in consts for r in o.results} - set(lead_values)
    remade, todo = set(), [producer(v) for o in stage1_ops for v in o.operands if v in made0]
    todo += [producer(v) for v in yielded if v in made0]
    while todo:
        o = todo.pop()
        if o in remade or o in consts:
            continue
        if not _remakable(o):
            return "the rest of a trip reads a value its leads made by more than a read, which it cannot make again"
        remade.add(o)
        todo += [producer(v) for v in o.operands if v in made0]
    remade_ops = [o for o in stage0_ops if o in remade]
    lead_values = [v for v in lead_values if any(u.owner in set(stage1_ops + remade_ops) for u in v.uses) or
                   v in yielded]
    used1 = {v for o in remade_ops + stage1_ops for v in o.operands}
    shared = [o for o in stage0_ops if o in consts and any(r in used1 for r in o.results)]
    end = first + (trips - depth) * step
    inits = list(loop.operands)[len(list(loop.operands)) - len(carried):]

    def at(base, k):
        """The index `base` + k: an affine.apply of the loop's own induction variable, else a constant."""
        if isinstance(base, int):
            return const_index(base + k)
        if not k:
            return base
        return ir.Operation.create("affine.apply", results=[ir.IndexType.get()], operands=[base], attributes={
            "map": ir.AffineMapAttr.get(ir.AffineMap.get(1, 0, [ir.AffineAddExpr.get(
                ir.AffineDimExpr.get(0), ir.AffineConstantExpr.get(k))]))}).results[0]

    def lead_trip(base, ip):
        mp = {iv: at(base, 0)}
        clone_ops(stage0_ops, mp, ip)
        return [mp[v] for v in lead_values]

    def rest_trip(base, values, got, ip):
        mp = {iv: at(base, 0), **dict(zip(carried, values)), **dict(zip(lead_values, got))}
        clone_ops(shared + remade_ops + stage1_ops, mp, ip)
        return [mp.get(v, v) for v in yielded]

    before = ir.InsertionPoint(loop)
    with before, loop.location:
        ahead = [lead_trip(first + g * step, before) for g in range(depth)]
        flat = [v for trip_values in ahead for v in trip_values]
        new = affine.AffineForOp(first, end, step, iter_args=inits + flat)
    for name in [loop.attributes[i].name for i in range(len(loop.attributes))
                 if loop.attributes[i].name not in _BOUNDS]:
        new.operation.attributes[name] = loop.attributes[name]
    nbody = new.operation.regions[0].blocks[0]
    niv, nargs = nbody.arguments[0], list(nbody.arguments[1:])
    ncarried, slots = nargs[:len(carried)], nargs[len(carried):]
    k = len(lead_values)
    with ir.InsertionPoint(nbody), loop.location:
        got = lead_trip(at(niv, depth * step), ir.InsertionPoint(nbody))
        values = rest_trip(niv, ncarried, slots[:k], ir.InsertionPoint(nbody))
        affine.AffineYieldOp(values + slots[k:] + got)
    results = list(new.results)
    values, held = results[:len(carried)], results[len(carried):]
    with before, loop.location:
        for g in range(depth):
            values = rest_trip(end + g * step, values, held[g * k:(g + 1) * k], before)
    for r, f in zip(loop.results, values):
        r.replace_all_uses_with(f)
    loop.erase()
    return None


def _own_trip(write, read, iv, step, first=0):
    """Whether `write` and `read` each touch only their own trip's elements: one affine vector access of one memref
    through one map and the same operands, the loop's step apart in the last index and no wider than it."""
    if write.name == "vector.transfer_write" and read.name == "vector.transfer_read":
        return _own_trip_transfer(write, read, iv, step, first)
    if write.name != "affine.vector_store" or read.name != "affine.vector_load" or \
            write.operands[1] != read.operands[0] or write.attributes["map"] != read.attributes["map"]:
        return False
    w_idx, r_idx = list(write.operands)[2:], list(read.operands)[1:]
    if len(w_idx) != len(r_idx) or any(a != b for a, b in zip(w_idx, r_idx)):
        return False
    amap = ir.AffineMapAttr(write.attributes["map"]).value
    dims = [i for i, v in enumerate(w_idx[:amap.n_dims]) if v == iv]
    if len(dims) != 1 or any(v == iv for v in w_idx[amap.n_dims:]):
        return False
    results = list(amap.results)
    if any(_iv_coefficient(e, dims[0]) != 0 for e in results[:-1]):
        return False
    coef = _iv_coefficient(results[-1], dims[0])
    width = ir.VectorType(read.results[0].type)
    return coef not in (None, 0) and width.rank == 1 and width.shape[0] <= abs(coef) * step


def _own_trip_transfer(write, read, iv, step, first):
    """_own_trip for a vector.transfer pair: one view of one buffer, the same indices but the last, and the last the
    same function of the induction variable on both -- `iv` or `iv >> c` -- that moves on by the vector's width."""
    w_mem, r_mem = write.operands[1], read.operands[0]
    rank = ir.MemRefType(w_mem.type).rank
    w_idx, r_idx = list(write.operands)[2:2 + rank], list(read.operands)[1:1 + rank]
    if not _same_view(w_mem, r_mem) or len(w_idx) != len(r_idx) or not w_idx:
        return False
    if any(a != b or a == iv for a, b in zip(w_idx[:-1], r_idx[:-1])):
        return False
    w_last, r_last = _trip_index(w_idx[-1], iv), _trip_index(r_idx[-1], iv)
    if w_last is None or w_last != r_last or step % (1 << w_last) or first % (1 << w_last):
        return False
    width = ir.VectorType(read.results[0].type)
    return width.rank == 1 and ir.VectorType(write.operands[0].type).shape == width.shape and \
        width.shape[0] <= step >> w_last


def _trip_index(v, iv):
    """c when `v` is `iv >> c` (0 for `iv` itself), else None."""
    if v == iv:
        return 0
    p = producer(v)
    if p is None or p.name != "arith.shrui" or p.operands[0] != iv:
        return None
    c = const_int(p.operands[1])
    return c if c is not None and c >= 0 else None


def _same_view(a, b):
    """Whether two memrefs are one: the same value, or the same view op of the same operands."""
    if a == b:
        return True
    pa, pb = producer(a), producer(b)
    if pa is None or pb is None or pa.name != pb.name or a.type != b.type:
        return False
    if list(pa.operands) != list(pb.operands) or len(pa.regions) or len(pb.regions):
        return False
    attrs = lambda o: {o.attributes[i].name: str(o.attributes[i].attr) for i in range(len(o.attributes))}
    return attrs(pa) == attrs(pb)


def _iv_coefficient(e, dim):
    """The coefficient of dimension `dim` in `e` when `e` is that times a constant plus terms free of it, else
    None."""
    if isinstance(e, ir.AffineDimExpr):
        return 1 if ir.AffineDimExpr(e).position == dim else 0
    if isinstance(e, (ir.AffineConstantExpr, ir.AffineSymbolExpr)):
        return 0
    if isinstance(e, ir.AffineAddExpr):
        a, b = _iv_coefficient(ir.AffineAddExpr(e).lhs, dim), _iv_coefficient(ir.AffineAddExpr(e).rhs, dim)
        return None if a is None or b is None else a + b
    if isinstance(e, ir.AffineMulExpr):
        x = ir.AffineMulExpr(e)
        for a, k in ((x.lhs, x.rhs), (x.rhs, x.lhs)):
            if isinstance(k, ir.AffineConstantExpr):
                c = _iv_coefficient(a, dim)
                return None if c is None else c * ir.AffineConstantExpr(k).value
    return 0 if not _involves(e, dim) else None


def _involves(e, dim):
    if isinstance(e, ir.AffineDimExpr):
        return ir.AffineDimExpr(e).position == dim
    if isinstance(e, ir.AffineBinaryExpr):
        b = ir.AffineBinaryExpr(e)
        return _involves(b.lhs, dim) or _involves(b.rhs, dim)
    return False


def _uses_in(op, index):
    """The ops of the block (by position in `index`) whose values `op` reads, its regions' too."""
    out = set()
    for o in [op] + walk(op):
        for v in o.operands:
            owner = v.owner if not isinstance(v, ir.BlockArgument) else None
            if isinstance(owner, (ir.Operation, ir.OpView)) and owner.operation in index:
                out.add(index[owner.operation])
    return out


def _summary(op):
    """(accesses, units) of a loop or branch: (buffer, writes) of each access under it and the units its unit ops
    are for; None when an op under it is of an effect this pass does not read."""
    accesses, units = [], set()
    for o in walk(op):
        if _is_vcix(o):
            units.add(_unit_of(o))
        elif o.name in LOADS or o.name in STORES:
            accesses.append((o.operands[LOADS.get(o.name, STORES.get(o.name))], o.name in STORES))
        elif not (o.name in YIELDS or o.name in REGIONS or _is_value(o) or _is_view_op(o)):
            return None
    return accesses, units


DMA_WRITE = "dma write"


def _classify(op):
    """(kind, accesses, units) of a block's op: kind "unit" (a unit op, or a loop holding one), "value", "barrier",
    "access", or "transfer" (a store DMA, or a runtime attribute record, which the DMA after it reads: they keep
    their order); accesses (buffer, writes, the run _access reads or None or DMA_WRITE)."""
    if _is_vcix(op):
        return "unit", [], {_unit_of(op)}
    acc = _access(op)
    if acc is not None:
        return "access", [(acc[0], acc[3], acc)], set()
    if _is_value(op) or _is_view_op(op):
        return "value", [], set()
    if op.name in LOADS or op.name in STORES:
        at = LOADS.get(op.name, STORES.get(op.name))
        return "access", [(op.operands[at], op.name in STORES, None)], set()
    if op.name in RECORDS and op.operands and _is_memref(op.operands[0].type):
        return "transfer", [(op.operands[0], False, None)], set()
    if op.name == TransferOp.OPERATION_NAME and not op.results and not is_load(op):
        out = [(op.operands[0], True, DMA_WRITE), (op.operands[2], False, None)]
        out += [(v, False, None) for v in list(op.operands)[5:] if _is_memref(v.type)]
        return "transfer", out, set()
    if op.name in REGIONS:
        got = _summary(op)
        if got is not None:
            return ("unit" if got[1] else "access"), [(b, w, None) for b, w in got[0]], got[1]
    return "barrier", [], set()


def _root(v):
    """The buffer `v` names, as mxu reads it, through a packed view too."""
    while True:
        r = mxu.buffer_root(v)
        p = None if isinstance(r, tuple) else producer(r)
        if p is None or p.name != PACK_OP:
            return r
        v = p.operands[0]


def _apart(a, b, memo):
    """Do accesses `a` and `b` of one root touch no element in common?"""
    if a[0] != b[0] or a[2] is None or b[2] is None:
        return False
    diffs = []
    for x, y in zip(a[1], b[1]):
        (tx, cx), (ty, cy) = _linear(x, memo), _linear(y, memo)
        if tx != ty:
            return False
        diffs.append(cx - cy)
    last = diffs.pop()
    return not any(diffs) and (last >= b[2] or -last >= a[2])


def _space(v):
    ms = v.type.memory_space if isinstance(v.type, (ir.MemRefType, ir.UnrankedMemRefType)) else None
    return "" if ms is None else str(ms)


def _depends(ops):
    """(kind, units, preds, reads) of a block's ops: each op's earlier ops it must stay after for what it reads, its
    memory and the barriers, and an op with regions or a runtime attribute record after every scalar made before it
    (a later pass reads one there); the units' own order is _unit_edges'."""
    index = {o: i for i, o in enumerate(ops)}
    kind, accs, units = [], [], []
    for o in ops:
        k, a, u = _classify(o)
        kind.append(k), accs.append(a), units.append(u)
    reads = [_uses_in(o, index) - {i} for i, o in enumerate(ops)]
    preds = [set(r) for r in reads]
    made = []
    for i, o in enumerate(ops):
        if o.regions or o.name in RECORDS:
            preds[i].update(made)
        elif kind[i] == "value" and _scalar(o):
            made.append(i)
    memo, root_of, fresh_of = {}, {}, {}

    def root(v):
        if v not in root_of:
            root_of[v] = _root(v)
        return root_of[v]

    def fresh(r):
        if r not in fresh_of:
            fresh_of[r] = mxu.is_fresh(r)
        return fresh_of[r]

    last_barrier, since, by_root, every, last_transfer = None, [], {}, [], None
    for i, k in enumerate(kind):
        if k == "value":
            continue
        if last_barrier is not None:
            preds[i].add(last_barrier)
        if k == "barrier":
            preds[i].update(since)
            last_barrier, since, by_root, every, last_transfer = i, [], {}, [], None
            continue
        if k == "transfer":
            if last_transfer is not None:
                preds[i].add(last_transfer)
            last_transfer = i
        got = []
        for buf, w, run in accs[i]:
            r = root(buf)
            sp = (_space(buf), run == DMA_WRITE)
            run = None if run == DMA_WRITE else run
            alias = lambda s2: s2[0] == sp[0] or not (s2[1] or sp[1])
            if fresh(r):
                for j, wj, rj in by_root.get(r, ()):
                    if (w or wj) and not (run and rj and _apart(rj, run, memo)):
                        preds[i].add(j)
                preds[i].update(j for j, r2, wj, _, s2 in every if not fresh(r2) and (w or wj) and alias(s2))
            else:
                for j, r2, wj, rj, s2 in every:
                    if (w or wj) and alias(s2) and not (r2 == r and run and rj and _apart(rj, run, memo)):
                        preds[i].add(j)
            got.append((r, w, run, sp))
        for r, w, run, sp in got:
            by_root.setdefault(r, []).append((i, w, run))
            every.append((i, r, w, run, sp))
        since.append(i)
    return kind, units, preds, reads


def _transactions(ops, members):
    """The unit's ops `members` (positions) cut into transactions: a run of issues and the run of pops after it;
    each (issues, pops, fence) where fence is an op of the unit holding both."""
    out, cur = [], None
    for i in members:
        o = ops[i]
        if o.regions and any(_is_pop(x) for x in walk(o)):
            out.append(([], [], i))
            cur = None
            continue
        if _is_pop(o):
            if cur is None:
                cur = ([], [], None)
                out.append(cur)
            cur[1].append(i)
        else:
            if cur is None or cur[1]:
                cur = ([], [], None)
                out.append(cur)
            cur[0].append(i)
    return out


def _pop_rows(op):
    """(the output queue a matrix pop takes from, the rows it takes) or None when its row count is not a constant."""
    vl = const_int(op.operands[0]) if op.operands else None
    if vl is None:
        return None
    named = {a.name: a.attr for a in (op.attributes[k] for k in range(len(op.attributes)))}
    q = (ir.IntegerAttr(named["array"]).value if "array" in named else 0,
         "upper" in named and ir.BoolAttr(named["upper"]).value)
    return q, vl


def _fold_key(op):
    """(fold kind, pushed element type) of an xlu.push_reduce; None for any other cross-lane push."""
    if op.name.split(".")[-1] != "push_reduce":
        return None
    named = {a.name: a.attr for a in (op.attributes[k] for k in range(len(op.attributes)))}
    if "kind" not in named:
        return None
    kind = named["kind"]
    try:
        kind = ir.StringAttr(kind).value
    except ValueError:
        kind = str(kind)
    return kind, str(ir.VectorType(op.operands[0].type).element_type)


def _may_overlap(kind, ops, prev, nxt, held):
    """Whether transaction `nxt` of a unit of `kind` may issue while `prev` (and those `held` before it) wait to be
    popped: the MXU when `nxt` latches its own weights; the EUP always; an XLU when `prev` is a fold closed at its
    last push, or both one fold of one kind each popped once with nothing held before."""
    if kind == "mxu":
        return any(_pushes_weights(x) for i in nxt[0] for x in [ops[i]] + walk(ops[i]))
    if kind == "eup":
        return True
    if kind == "xlu":
        keys_a = [_fold_key(ops[i]) for i in prev[0]]
        keys_b = [_fold_key(ops[i]) for i in nxt[0]]
        if not keys_a or not keys_b or None in keys_a or None in keys_b:
            return False
        if "last" in ops[prev[0][-1]].attributes:
            return True
        return not held and len(set(keys_a + keys_b)) == 1 and len(prev[1]) == 1 and len(nxt[1]) == 1
    return False


def _pushes_weights(op):
    """Whether `op` stages the matrix unit's weights: a vmatpush, transposed or not."""
    return op.name == MxuPushOp.OPERATION_NAME or op.name.startswith(MxuPushOp.OPERATION_NAME + ".")


def _measure(kind, ops, t, m):
    """What transaction `t` holds in its unit's queue until popped: {output queue: rows} for the MXU, {"": registers}
    for the EUP; None when it cannot be told."""
    if kind == "mxu":
        got = {}
        for i in t[1]:
            qr = _pop_rows(ops[i])
            if qr is None:
                return None
            got[qr[0]] = got.get(qr[0], 0) + qr[1]
        return got
    if kind == "eup":
        return {"": sum(m.regs(ops[i].operands[0].type) for i in t[0])}
    return {}


def _unit_edges(ops, units, m):
    """(pred, op, latency) edges of one rule for every unit: issues keep their order, pops theirs, a transaction's
    pops follow its issues, and it issues ahead of earlier pops while the unit may overlap them (_may_overlap) within
    its slots and its queue; an op of ANY unit keeps its place against every unit op."""
    edges = []
    by_unit, anys = {}, []
    for i, us in enumerate(units):
        for u in us:
            (anys if u == ANY else by_unit.setdefault(u, [])).append(i)
    unit_ops = sorted({i for us in by_unit.values() for i in us})
    for a in anys:
        edges += [(j, a, 0) for j in unit_ops if j < a] + [(a, j, 0) for j in unit_ops if j > a]
        edges += [(j, a, 0) for j in anys if j < a]
    for u, members in by_unit.items():
        kind = _kind_of_unit(u)
        spec = m.units.get(kind, Unit(0))
        ts = _transactions(ops, members)
        last_issue = last_pop = None
        for k, t in enumerate(ts):
            issues, pops, fence = t
            if fence is not None:
                edges += [(j, fence, 0) for j in members if j < fence] + [(fence, j, 0) for j in members if j > fence]
                last_issue = last_pop = fence
                continue
            for i in issues:
                if last_issue is not None:
                    edges.append((last_issue, i, 0))
                last_issue = i
            for i in pops:
                if last_pop is not None:
                    edges.append((last_pop, i, 0))
                if issues:
                    edges.append((issues[-1], i, 0))
                last_pop = i
            if issues:
                edges.append((_bound(ts, k, kind, ops, spec, m), issues[0], 0))
        edges += _waits(ops, members, ts, kind, m)
    return [e for e in edges if e[0] is not None]


PRODUCES = {"mxu": "pytorchsim_tpu.mxu.matmul", "eup": PUSH}


def _waits(ops, members, ts, kind, m):
    """(issue, pop, latency) for each pop and the issue whose result it takes: a pop of the MXU or the EUP the
    earliest matmul or push before it no other pop took, an XLU's pop its transaction's last push. A pop whose issue
    is not in the block (a loop's earlier trip) waits on nothing here."""
    if kind not in PRODUCES:
        return [(t[0][-1], i, m.wait(kind, ops[t[0][-1]], ops[i])) for t in ts if t[0] and not ops[t[0][-1]].regions
                for i in t[1]]
    made = [i for i in members if ops[i].name == PRODUCES[kind]]
    out, k = [], 0
    for b in [i for i in members if _is_pop(ops[i])]:
        if k < len(made) and made[k] < b:
            out.append((made[k], b, m.wait(kind, ops[made[k]], ops[b])))
            k += 1
    return out


def _bound(ts, k, kind, ops, spec, m):
    """The op transaction `k`'s first issue waits for: the last pop of the latest transaction before it that it may
    not overlap, or None."""
    held, total = [], dict(_measure(kind, ops, ts[k], m) or {})
    for j in range(k - 1, -1, -1):
        prev = ts[j]
        if prev[2] is not None:
            return prev[2]
        if not prev[1]:
            continue
        size = _measure(kind, ops, prev, m)
        fits = size is not None and all(total.get(q, 0) + n <= (spec.capacity or 0) or spec.capacity is None
                                        for q, n in size.items())
        if (spec.slots is not None and len(held) + 1 >= spec.slots) or not fits or \
                not _may_overlap(kind, ops, prev, ts[k] if not held else held[-1], held):
            return prev[1][-1]
        for q, n in size.items():
            total[q] = total.get(q, 0) + n
        held.append(prev)
    return None


def _cost(op, m):
    """(class, micro-ops, latency, vtype (element bits, registers) of its widest vector) of an op: "unit" one a cycle,
    its value the next; "mem" a register a micro-op through the load queue; "valu" a register a micro-op over the
    VALU slots; "scalar" free; "loop" its body's issue cycles times its trips."""
    if op.regions:
        trips = (trip_count(op) or 1) if op.name in ("affine.for", "scf.for") else 1
        body = [x.operation for r in op.regions for b in r.blocks for x in b.operations]
        return "loop", trips * _issue_cycles(body, m), 0, None
    vectors = [v.type for v in list(op.results) + list(op.operands) if isinstance(v.type, ir.VectorType)]
    r = max([m.regs(t) for t in vectors] + [0])
    vtype = max(((_width(ir.VectorType(t).element_type), m.regs(t)) for t in vectors), default=None)
    if _is_vcix(op):
        return "unit", 1, 1 if op.results else 0, vtype
    if op.name in LOADS or op.name in STORES:
        return "mem", max(r, 1), m.spad_latency, vtype
    if op.name in ALIASES or op.name == "arith.constant" or not r:
        return "scalar", 0, 0, None
    return "valu", r, m.valu_latency, vtype


def _schedule(block, m):
    """The block's ops placed in list-scheduled order; a unit's ops stay in the order _unit_edges allows."""
    ops = [o.operation for o in block.operations]
    term = ops.pop() if ops and ops[-1].has_trait(ir.IsTerminatorTrait) else None
    n = len(ops)
    if n < 2 or term is None:
        return
    kind, units, preds, reads = _depends(ops)
    lat = {}
    for p, i, c in _unit_edges(ops, units, m):
        preds[i].add(p)
        lat[(p, i)] = max(lat.get((p, i), 0), c)
    cost = [_cost(o, m) for o in ops]
    for i in range(n):
        for p in reads[i]:
            lat[(p, i)] = max(lat.get((p, i), 0), cost[p][2])
    order = _list_schedule(ops, kind, preds, lat, cost, m)
    if sorted(order) != list(range(n)):
        raise RuntimeError(f"{NAME} lost an op of a block")
    for i in order:
        ops[i].move_before(term)


def _on_demand(ops, kind):
    """Whether each op is placed right before its first user instead of on its own: a scalar value or a constant."""
    return [kind[i] == "value" and (_scalar(o) or o.name == "arith.constant" or o.name in ALIASES)
            for i, o in enumerate(ops)]


def _list_schedule(ops, kind, preds, lat, cost, m):
    """The block's op order: a list schedule of the ops not on demand (_on_demand), each with its on-demand
    operands placed right before it; a DMA transfer, whose time runs outside the core, first among those ready."""
    n = len(ops)
    demand = _on_demand(ops, kind)
    succs = [[] for _ in range(n)]
    for i in range(n):
        for p in preds[i]:
            succs[p].append(i)
    height = [0] * n
    for i in reversed(range(n)):
        cls, uops = cost[i][:2]
        own = -(-uops // m.valu) if cls == "valu" else -(-uops // m.lsq) * m.spad_latency if cls == "mem" else uops
        height[i] = own + max((lat.get((i, s), 0) + height[s] for s in succs[i]), default=0)
    first = max(height, default=0) + 1
    for i, o in enumerate(ops):
        if o.name == TransferOp.OPERATION_NAME:
            height[i] = first
    lpreds = [None] * n

    def list_preds(i):
        if lpreds[i] is None:
            got = set()
            for p in preds[i]:
                if demand[p]:
                    got |= list_preds(p)
                else:
                    got.add(p)
            lpreds[i] = got
        return lpreds[i]

    nodes = [i for i in range(n) if not demand[i]]
    for i in nodes:
        list_preds(i)
    lsuccs = {i: [] for i in nodes}
    for i in nodes:
        for p in lpreds[i]:
            lsuccs[p].append(i)
    placed, order = [False] * n, []

    def place(i):
        """Op i and the on-demand ops it reads, those first in program order; for a DMA op, before the DMA ops
        placed last, so no work splits a run of them (the TOG makes a compute node of what stands between)."""
        need, todo = [], [p for p in preds[i] if demand[p] and not placed[p]]
        while todo:
            p = todo.pop()
            if placed[p] or p in need:
                continue
            need.append(p)
            todo += [q for q in preds[p] if demand[q] and not placed[q]]
        need.sort()
        at = len(order)
        if ops[i].name in DMA_OPS:
            while at and ops[order[at - 1]].name in DMA_OPS and not any(order[at - 1] in preds[p] for p in need):
                at -= 1
        order[at:at] = need
        order.append(i)
        for p in need + [i]:
            placed[p] = True

    left = {i: len(lpreds[i]) for i in nodes}
    ready_at = {i: 0 for i in nodes}
    ready = [i for i in nodes if not left[i]]
    core = _Core(m)
    while ready:
        best = None
        for i in ready:
            start = core.start(cost[i], ready_at[i])
            rank = (start, -height[i], i)
            if best is None or rank < best[0]:
                best = (rank, i, start)
        _, i, start = best
        ready.remove(i)
        place(i)
        end = core.issue(cost[i], start)
        for s in lsuccs[i]:
            ready_at[s] = max(ready_at[s], end + lat.get((i, s), 0))
            left[s] -= 1
            if not left[s]:
                ready.append(s)
    for i in range(n):
        if not placed[i]:
            order.append(i)
            placed[i] = True
    return order


class _Core:
    """The in-order core's clock: the cycle the last op issued in, and each class's units busy until when."""

    def __init__(self, m):
        self.m, self.now, self.valu, self.lsq, self.unit = m, 0, {}, [0] * max(m.lsq, 1), 0
        self.vtype = None

    def start(self, cost, ready):
        """The cycle an op of `cost` could start issuing, its operands ready at `ready`: after a vsetvli when its
        vtype is not the last one's."""
        cls, _, _, vtype = cost
        at = max(self.now, ready) + (self.m.config_latency if vtype is not None and vtype != self.vtype else 0)
        if cls == "mem":
            at = max(at, min(self.lsq))
        elif cls == "unit":
            at = max(at, self.unit)
        elif cls == "valu":
            while self.valu.get(at, 0) >= self.m.valu:
                at += 1
        return at

    def issue(self, cost, at):
        """The op of `cost` issued from cycle `at`, its micro-ops in order; the cycle its last one issues in."""
        cls, uops, _, vtype = cost
        self.vtype = vtype if vtype is not None else self.vtype
        last = at
        if cls == "valu":
            t = at
            for _ in range(uops):
                while self.valu.get(t, 0) >= self.m.valu:
                    t += 1
                self.valu[t] = self.valu.get(t, 0) + 1
                last = t
        elif cls == "mem":
            for _ in range(uops):
                k = min(range(len(self.lsq)), key=self.lsq.__getitem__)
                last = max(last, self.lsq[k])
                self.lsq[k] = last + self.m.spad_latency
        elif cls == "unit":
            last = max(at, self.unit)
            self.unit = last + 1
        elif cls == "loop":
            last = at + uops
            self.valu, self.lsq, self.unit, self.vtype = {}, [last] * len(self.lsq), last, None
        self.now = last
        return last
