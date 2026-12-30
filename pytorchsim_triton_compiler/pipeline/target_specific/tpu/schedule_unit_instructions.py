"""schedule_unit_instructions: the order of every block's instructions, which llc keeps. The blocks that drive a unit
are cleaned (repeats merged, accesses rebased, loop invariants hoisted) and the unit scheduler (generic_sched: each
unit a declaration, one placement for all of them) unrolls the loops of a function that drives a unit and places every
block of it. The reading of the IR here (_root, _access, _linear) is the scheduler's too
(generic_sched.ir_view)."""
import bisect
import functools
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ....dialect.pytorchsim import LaneIdOp, effects_list, native  # noqa: E402
from ....support.carried_buffers import get_reaching_values  # noqa: E402
from ....support.ir_utils import (  # noqa: E402
    add_linear, const_index, const_int, funcs, is_view, linear as _linear, loop_bounds, producer, strides_and_offset,
    trip_count, walk)
from ....support.matmul import KEPT_APART  # noqa: E402
from ....support.passes import pass_name  # noqa: E402
from .pack import PACK_OP  # noqa: E402
from . import mxu  # noqa: E402
from .pytorchsim_tpu import MiscLaneIdxOp  # noqa: E402

NAME = pass_name(__name__)

EUP_PIPELINE = "pytorchsim.eup_pipeline"
QUEUE_KEY, LATENCY_KEY = "tpu_sfu_queue_registers", "tpu_sfu_latency_cycles"
PUSH, POP = "pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop"


def eup_registers(subtarget):
    """The registers the EUP holds between a push and its pop (its queue and its pipeline), or None when the
    machine does not say."""
    if QUEUE_KEY not in subtarget.cp or LATENCY_KEY not in subtarget.cp:
        return None
    return int(subtarget.cp[QUEUE_KEY]) + int(subtarget.cp[LATENCY_KEY])


def run(module, subtarget=None, **opts):
    """Every block of a function that drives a unit with its ops in the order the unit scheduler (generic_sched) places
    them on the machine (`subtarget`, else contract.machine.subtarget)."""
    from ....contract import machine
    return schedule(module, subtarget or machine.subtarget(), **opts)


def schedule(module, subtarget, report=None, **opts):
    """run's work on the machine `subtarget`: the blocks that drive a unit with their repeats merged and accesses
    rebased, and the invariants of their functions' loops hoisted; then the unit scheduler over the module
    (generic_sched.run). `report`: a dict the scheduler's model of the run is appended to under "models" (None: not
    kept)."""
    from . import generic_sched
    _refuse_overfull(module, subtarget)
    _reasons_to_functions(module)
    _open_single_trips(module)
    for block in _driving_blocks(module):
        _merge_repeats(block)
        _rebase(block)
    # every loop of a function that drives a unit, as the scheduler unrolls those that hold no unit op too: what a loop
    # does not change is then read once, not once a trip
    driven = [f for f in walk(module.operation) if f.name == "func.func" and _drives(f)]
    for loop in reversed([o for f in driven for o in walk(f) if o.name == "affine.for"]):
        _hoist_invariants(loop)
    for block in _driving_blocks(module):
        _merge_repeats(block)
    generic_sched.run(module, subtarget, report, **opts)
    return module


def _refuse_overfull(module, subtarget):
    """Refuse a kernel whose buffers do not fit the scratchpad in program order: the scheduler holds an order to what
    program order takes, not to less, and scheduling and generating the code of a tile too big takes minutes."""
    from ....contract.stage_error import SpadOverflow
    from .pipeline_loops import get_scratchpad_usage
    for func in funcs(module):
        usage, budget = get_scratchpad_usage(func, subtarget)
        if usage > budget:
            raise SpadOverflow("target-specific", f"scratchpad overflow: the kernel's tiles take {usage} bytes/lane, "
                               f"over the {budget} it may. Shrink the tile.", usage=usage, budget=budget)


def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op tpu-to-vcix writes as one."""
    return op.name.split(".", 1)[0] == "vcix" or op.name in _unit_ops()


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from .to_vcix import TO_VCIX
    return frozenset(TO_VCIX)


def _drives(op):
    return any(_is_vcix(o) for o in walk(op))


def _driving_blocks(module):
    """Every block a vcix op sits in directly, each once, in program order."""
    seen, out = set(), []
    for o in walk(module.operation):
        if _is_vcix(o) and o.block not in seen:
            seen.add(o.block)
            out.append(o.block)
    return out


def _is_memref(t):
    return isinstance(t, (ir.MemRefType, ir.UnrankedMemRefType))


def _is_value(op):
    """An op outside the units that takes no buffer, gives a value and states it touches nothing else: it moves
    wherever its operands are defined."""
    return (not _is_vcix(op) and not op.regions and len(op.results) > 0 and effects_list(op) == []
            and not any(_is_memref(v.type) for v in op.operands)
            and not any(_is_memref(r.type) for r in op.results))


def _scalar(op):
    return all(not isinstance(r.type, (ir.VectorType, ir.ShapedType)) for r in op.results)


def _in_the_graph(op):
    """Whether `op` acts on what the graph of the kernel's transfers is made of: a semaphore, a runtime record."""
    from .generic_sched.order import RECORD, SEMAPHORE
    return any(resource in (SEMAPHORE, RECORD) for _, resource, _ in effects_list(op) or ())


def _reasons_to_functions(module):
    """Why each loop beside a dot was kept (KEPT_APART) as a list on its function: the loop itself may be unrolled
    here, and the stage logs the reasons after its last pass."""
    for f in [o for o in walk(module.operation) if o.name == "func.func"]:
        why = []
        for o in [o for o in walk(f) if KEPT_APART in o.attributes]:
            why.append(o.attributes[KEPT_APART])
            del o.attributes[KEPT_APART]
        if why:
            f.attributes[KEPT_APART] = ir.ArrayAttr.get(why)


def _open_single_trips(module):
    """Every affine.for of one trip that holds no op of the transfers' graph (_in_the_graph: its loops are the
    graph's) replaced by its body at its lower bound, its results the values it yields, innermost first: a loop of one
    trip is its body, whose work then interleaves with the block's."""
    for loop in reversed([o for o in walk(module.operation) if o.name == "affine.for"]):
        if trip_count(loop) != 1 or any(_in_the_graph(o) for o in walk(loop)):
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


def _get_buffers(v):
    """The buffers `v` may name, through its views and the loops that carry it (get_reaching_values): each a
    memref.alloc or a global (mxu.buffer_root), None an argument."""
    roots = [mxu.buffer_root(x) for x in get_reaching_values(v)]
    return {x if isinstance(x, tuple) or getattr(producer(x), "name", None) == "memref.alloc" else None for x in roots}


def _written(ops):
    """The buffers (_get_buffers; None in it: an argument, which may name any global) `ops` may write, by the effects
    they state; a unit op that states none writes the buffers it takes, one of the transfers' graph any but an
    allocation. None: any -- an op of unknown effects, or one that writes memory it does not name."""
    out = set()
    for o in ops:
        stated = effects_list(o)
        if stated is None:
            if o.name not in _unit_ops():
                return None
            stated = [("write", "", v) for v in o.operands if _is_memref(v.type)]
        if _in_the_graph(o):
            out.add(None)
        for mode, resource, v in stated:
            if mode == "read":
                continue
            if v is not None and _is_memref(v.type):
                out |= _get_buffers(v)
            elif resource == "":
                return None
    return out


def _reads(op):
    """The buffers (_get_buffers; with None: a global, which an argument may name) `op` reads when that is all it does
    and none is an argument, else ()."""
    stated = effects_list(op) or ()
    if op.regions or not all(mode == "read" and resource == "" and v is not None for mode, resource, v in stated):
        return ()
    read = {x for _, _, v in stated for x in _get_buffers(v)}
    return () if None in read else read | {None} if any(isinstance(x, tuple) for x in read) else read


def _hoist_invariants(loop):
    """What `loop`'s body makes the same every trip, moved before it (a loop that runs at least once): value ops, reads
    of an allocation, or of one element of a global, that nothing under the loop writes, and the lane numbers, read once
    a width. The vectors stay where what they hold over the loop takes more registers than the core has."""
    from ....contract.machine import VECTOR_REGISTERS, VLEN_BITS
    from .generic_sched.scheduler import _vec
    if not (trip_count(loop) or 0):
        return
    inside = _defined_inside(loop)
    written, lanes, moved = None, {}, []
    body = loop.regions[0].blocks[0]
    for o in [x.operation for x in body.operations]:
        if any(v in inside for v in o.operands):
            continue
        if o.name == MiscLaneIdxOp.OPERATION_NAME:
            first = lanes.setdefault((tuple(o.operands), o.results[0].type), o)
            if first is not o:
                o.results[0].replace_all_uses_with(first.results[0])
                o.erase()
                continue
        elif not _is_value(o):
            read = _reads(o)
            if not read or None in read and not _is_one_element(o):
                continue
            written = [_written(walk(loop))] if written is None else written
            if written[0] is None or read & written[0]:
                continue
        moved.append(o)
        inside.difference_update(o.results)
    ops = set(moved)
    held = [r.type for o in moved for r in o.results if isinstance(r.type, ir.VectorType)
            and any(getattr(use.owner, "operation", use.owner) not in ops for use in r.uses)]
    fits = sum(_vec(t, ir, VLEN_BITS)[1] for t in held) <= VECTOR_REGISTERS
    for o in moved:
        if fits or not any(isinstance(r.type, ir.VectorType) for r in o.results):
            o.move_before(loop)


def _is_one_element(op):
    """Whether what `op` gives is a vector of one element: a lane's scalar."""
    return [ir.VectorType(r.type).shape for r in op.results if isinstance(r.type, ir.VectorType)] == [[1]]


class _Forms:
    """The ops of `block` and what their forms alone say of them (native op_forms: ops alike share a number), read
    once a form. The ops may be erased and their operands replaced by values of the same types; none is made."""

    def __init__(self, block):
        self.ops = [x.operation for x in block.operations]
        self.numbers = native().op_forms(self.ops)
        self.said = {}

    def ask(self, fact, form, op):
        """fact(op), `op` of number `form`."""
        key = fact, form
        if key not in self.said:
            self.said[key] = fact(op)
        return self.said[key]

    def written(self, form, op):
        """_written of `op` and every op under it."""
        return () if self.ask(_writes_nothing, form, op) else _written([op, *walk(op)] if len(op.regions) else [op])


def _writes_nothing(op):
    """Whether `op` has no regions and _written of it is empty: its operands say which buffers it writes."""
    return not len(op.regions) and _written([op]) == set()


def _merge_repeats(block):
    """A value op of `block`, or a read of one element, that repeats an earlier one (op, operands, attributes, types,
    what it reads not written between) replaced by it. Not one made of scalars alone, which llc makes where it is read,
    nor a lane number, which merged would live from the first nest that reads it to the last."""
    held, reading, splats = {}, {}, set()          # reading: the keys of the reads held, by buffer
    forms = _Forms(block)
    for form, o in zip(forms.numbers, forms.ops):
        value = forms.ask(_is_value, form, o)
        read = not value and forms.ask(_is_one_element, form, o) and _reads(o)
        if not read and (not value or o.name == LaneIdOp.OPERATION_NAME):
            written = forms.written(form, o)
            for buffer in list(reading) if written is None else written:
                for key in reading.pop(buffer, ()):
                    held.pop(key, None)
            continue
        if not read and all(v in splats or not isinstance(v.type, ir.VectorType) for v in o.operands):
            made = [r for r in o.results if isinstance(r.type, ir.VectorType)]
            splats.update(made)
            if made and len(o.operands):
                continue
        key = form, tuple(o.operands)       # the form: op, attributes, types
        prev = held.setdefault(key, o)
        if prev is not o:
            for new, old in zip(o.results, prev.results):
                new.replace_all_uses_with(old)
            o.erase()
            continue
        for buffer in read or ():
            reading.setdefault(buffer, set()).add(key)


def _forward_stores(block):
    """Store-to-load forwarding: a read of `block` of a vector that a store before it wrote whole, with no write of
    those elements between, takes the stored value; an allocation then only written goes, with its stores."""
    # {buffer: (the terms and element type of the stores held, their starts, ascending, {start: (type, value)})}: a
    # store leaves of those before it the ones of its terms and element type that it does not meet: no two of them meet
    held, memo = {}, {}
    forms = _Forms(block)
    for form, o in zip(forms.numbers, forms.ops):
        if forms.ask(_is_value, form, o):
            continue
        at = _get_stored_range(o, memo) if forms.ask(_access_form, form, o) else None
        if at is None:
            written = forms.written(form, o)
            for buffer in list(held) if written is None else written:
                held.pop(buffer, None)
            continue
        buffer, terms, start, vec = at
        kind = terms, vec.element_type
        of, starts, stored = held.setdefault(buffer, (kind, [], {}))
        if o.results:
            of_type, value = stored.get(start, (None, None)) if of == kind else (None, None)
            if of_type == vec:
                o.results[0].replace_all_uses_with(value)
                o.erase()
            continue
        if of != kind:
            held[buffer] = _, starts, stored = kind, [], {}
        first, end = bisect.bisect_left(starts, start), bisect.bisect_left(starts, start + vec.shape[0])
        if first and starts[first - 1] + stored[starts[first - 1]][0].shape[0] > start:
            first -= 1
        for met in starts[first:end]:
            del stored[met]
        starts[first:end] = []
        if len(o.operands) == 2 + len(ir.MemRefType(o.operands[1].type).shape):     # no mask
            starts.insert(first, start)
            stored[start] = vec, o.operands[0]
    for buffer in held:
        _erase_unread(buffer)


def _get_stored_range(op, memo):
    """(buffer, the terms and the constant of the address in it, vector type) of a read or write of consecutive elements
    of one allocation, or None."""
    form = _access_form(op)
    if form is None or form[2] is None:
        return None
    base, rank, _, writes = form
    view, buffers = op.operands[base], _get_buffers(op.operands[base])
    layout = strides_and_offset(view)
    if len(buffers) != 1 or None in buffers or layout is None or layout[0][-1] != 1 \
            or any(x == ir.ShapedType.get_dynamic_stride_or_offset() for x in [*layout[0], layout[1]]):
        return None
    address = ({}, layout[1])
    for index, stride in zip(op.operands[base + 1:base + 1 + rank], layout[0]):
        address = add_linear(address, _linear(index, memo), stride)
    return next(iter(buffers)), frozenset(address[0].items()), address[1], ir.VectorType(
        (op.operands[0] if writes else op.results[0]).type)


def _erase_unread(buffer):
    """Erases the allocation `buffer`, its views and its stores where nothing else uses it."""
    ops, names = [], [buffer]
    if isinstance(buffer, tuple):
        return
    for name in names:
        for use in name.uses:
            user = getattr(use.owner, "operation", use.owner)
            if is_view(user):
                names.extend(user.results)
            elif user.name != "memref.dealloc" and (user.name != "vector.transfer_write" or use.operand_number != 1):
                return
            ops.append(user)
    for op in reversed(dict.fromkeys([producer(buffer), *ops])):
        op.erase()


def _access(op):
    """(buffer, indices, length, writes) of a one-dimensional vector transfer, length None where the access is not
    one run of the buffer's last dimension of a length the type says (a scalable vector's is its registers'); None for
    any other op."""
    return _access_as(op, _access_form(op))


def _access_as(op, form):
    """_access(op), whose _access_form is `form`."""
    if form is None:
        return None
    base, rank, run, writes = form
    operands = op.operands
    return operands[base], [operands[base + 1 + d] for d in range(rank)], run, writes


def _access_form(op):
    """What the name, attributes and types of `op` say of its _access: (the buffer's operand, the indices behind it, length,
    writes), or None."""
    from mlir.dialects import vector
    view = op.opview
    if isinstance(view, vector.TransferReadOp):
        base, vec, writes = 0, op.results[0].type, False
    elif isinstance(view, vector.TransferWriteOp):
        base, vec, writes = 1, op.operands[0].type, True
    else:
        return None
    rank = len(ir.MemRefType(op.operands[base].type).shape)
    shape, scalable = ir.VectorType(vec).shape, ir.VectorType(vec).scalable
    perm = ir.AffineMapAttr(op.attributes["permutation_map"]).value
    run = len(shape) == 1 and not scalable and perm == ir.AffineMap.get_minor_identity(rank, 1)
    return base, rank, shape[0] if run else None, writes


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


def _root(v):
    """The buffer `v` names, as mxu reads it, through a packed view too."""
    while True:
        r = mxu.buffer_root(v)
        p = None if isinstance(r, tuple) else producer(r)
        if p is None or p.name != PACK_OP:
            return r
        v = p.operands[0]
