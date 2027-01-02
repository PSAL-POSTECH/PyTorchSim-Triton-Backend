"""schedule_unit_instructions: the order of every block's instructions, which llc keeps. The blocks that drive a unit,
or in a function that drives none those that hold vectors, are cleaned (repeats merged, accesses rebased, loop
invariants hoisted) and the unit scheduler (generic_sched: each unit a declaration, one placement for all of them)
unrolls the loops of a function that holds vectors and places every block of it. The reading of the IR here (_root, _access, _linear) is the scheduler's too
(generic_sched.ir_view)."""
import functools
import math
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ....dialect.pytorchsim import LaneIdOp, effects_list, native  # noqa: E402
from ....support.carried_buffers import get_reaching_values  # noqa: E402
from ....support.ir_utils import (  # noqa: E402
    add_linear, const_index, const_int, elem_bits, eval_affine, funcs, is_view, linear as _linear, loop_bounds, producer,
    strides_and_offset, trip_count, value_range, walk)
from ....support.matmul import CARRIED, KEPT_APART  # noqa: E402
from ....support.passes import pass_name  # noqa: E402
from ....support.vector_loops import REDUCE_KIND, get_identity  # noqa: E402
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
    _jam_nests(module, subtarget)
    for block in _driving_blocks(module):
        _merge_repeats(_list_ops(block), registers=True)
        _rebase(block)
    # every loop of a function that holds vectors, as the scheduler unrolls those that hold no unit op too: what a loop
    # does not change is then read once, not once a trip
    driven = [f for f in walk(module.operation, "func.func") if _computes(f)]
    for loop in reversed([o for f in driven for o in walk(f) if o.name == "affine.for"]):
        _hoist_invariants(loop)
    for block in _driving_blocks(module):
        _merge_repeats(_list_ops(block), registers=True)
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


def _jam_nests(module, subtarget):
    """Each loop around one other, as makes the tile a dot is pushed, whose trips read some of the same registers: as
    many trips as the matrix units take registers of a tile at once, one to prepare and one to multiply each, made one
    trip of the loop inside, where they read those once (transform.loop.unroll_and_jam)."""
    from mlir.dialects.transform import interpreter
    from .lower_dot import UNITS_KEY
    by = 2 * int(subtarget.cp.get(UNITS_KEY, 1))
    loops = [o for o in walk(module.operation, "affine.for") if _shares_reads(o)]
    if not loops:
        return
    factors = [min(by, trip_count(loop)) for loop in loops]
    for loop, n in zip(loops, factors):
        loop.attributes[_JAMMED] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64, module.context), n)
    script = ir.Module.parse(_JAM % "".join(_JAM_BY % {"mark": _JAMMED, "by": n} for n in sorted(set(factors))),
                             module.context)
    interpreter.apply_named_sequence(module.operation, script.body.operations[0], script)
    for o in walk(module.operation, f"*[{_JAMMED}]"):
        del o.attributes[_JAMMED]


_JAMMED = "pytorchsim.jammed"
_JAM = """module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%%root: !transform.any_op) {%s
    transform.yield
  }
}"""
_JAM_BY = """
    %%loops%(by)d = transform.structured.match ops{["affine.for"]} attributes{%(mark)s = %(by)d : i64} in %%root
      : (!transform.any_op) -> !transform.any_op
    transform.foreach %%loops%(by)d : !transform.any_op {
    ^bb0(%%loop: !transform.any_op):
      transform.loop.unroll_and_jam %%loop {factor = %(by)d} : !transform.any_op
    }"""


def _shares_reads(outer):
    """Whether `outer` is an affine.for of constant trips around one other that is its last op, drives no unit, and its
    trips read in the inner one what does not depend on them, and may run side by side: what they write they do not
    read, each in its own rows of it."""
    if outer.name != "affine.for" or not trip_count(outer) or list(outer.operands):
        return False
    body = [x.operation for x in outer.regions[0].blocks[0].operations][:-1]
    held = [o for o in walk(outer, "affine.for") if o != outer]
    if len(held) != 1 or body[-1] != held[0] or not trip_count(held[0]) or list(held[0].operands):
        return False
    at, inner = outer.regions[0].blocks[0].arguments[0], [o for o in walk(held[0]) if o != held[0]]
    ops = body[:-1] + inner
    stores = [o for o in ops if _writes_a_row_of(o, at)]
    if any(len(o.regions) or effects_list(o) != [] and o not in stores and not _reads(o) for o in ops
           if o.name != "affine.yield"):
        return False
    written = _written(stores)
    if written is None or any(set(_reads(o)) & written for o in ops if o not in stores):
        return False
    moved = {at}
    for o in ops:
        if any(v in moved for v in o.operands):
            moved |= set(o.results)
    return any(o not in stores and _reads(o) and not any(v in moved for v in o.operands) for o in inner)


def _writes_a_row_of(store, at):
    """Whether the affine.vector_store `store` writes at `at` itself in a dimension other than its last."""
    if store.name != "affine.vector_store":
        return False
    operands, rows = list(store.operands)[2:], list(ir.AffineMapAttr(store.attributes["map"]).value.results)[:-1]
    return any(isinstance(e, ir.AffineDimExpr) and operands[e.position] == at for e in rows)


def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op tpu-to-vcix writes as one."""
    return _is_vcix_name(op.name)


def _is_vcix_name(name):
    return name.split(".", 1)[0] == "vcix" or name in _unit_ops()


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from .to_vcix import TO_VCIX
    return frozenset(TO_VCIX)


def _drives(op):
    return any(_is_vcix_name(name) for name in native().op_names(op))


def _has_vectors(op):
    return any(isinstance(v.type, ir.VectorType) for v in (*op.operands, *op.results))


def _computes(func):
    """Whether `func` holds a vector: XLA unrolls and schedules a fusion that only copies as it does any other."""
    return any(_has_vectors(o) for o in walk(func))


def _driving_blocks(module):
    """Every block a vcix op sits in directly, or a vector op of a function that drives no unit, each once, in program
    order."""
    seen, out = set(), []
    for f in walk(module.operation, "func.func"):
        for o in walk(f, "vcix.*", *_unit_ops()) if _drives(f) else filter(_has_vectors, walk(f)):
            if o.block not in seen:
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
    for f in walk(module.operation, "func.func"):
        why = []
        for o in walk(f, f"*[{KEPT_APART}]"):
            why.append(o.attributes[KEPT_APART])
            del o.attributes[KEPT_APART]
        if why:
            f.attributes[KEPT_APART] = ir.ArrayAttr.get(why)


def _open_single_trips(module):
    """Every affine.for of one trip that holds no op of the transfers' graph (_in_the_graph: its loops are the
    graph's) replaced by its body at its lower bound, its results the values it yields, innermost first: a loop of one
    trip is its body, whose work then interleaves with the block's."""
    for loop in reversed(walk(module.operation, "affine.for")):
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


class _Form:
    """What the name, attributes and types of an op say of it, which every op alike shares (_get_forms): the values it
    speaks of are numbers of operands, or past them of results."""

    def __init__(self, op, number=None, stated=None):
        values = [*op.operands, *op.results]
        at = {v: k for k, v in reversed(list(enumerate(values)))}
        self.number, self.regions, self.access = number, len(op.regions) > 0, _get_access(op)
        self.select, self.identity = op.name == "arith.select", _identity_of(op)
        self.value, self.view, self.graph = _is_value(op), is_view(op), _in_the_graph(op)
        self.one_element = _is_one_element(op)
        self.stays = op.name == LaneIdOp.OPERATION_NAME or _compares_a_register(op)
        self.memrefs = [k for k, v in enumerate(op.operands) if _is_memref(v.type)]
        self.vectors = [k for k, v in enumerate(op.operands) if isinstance(v.type, ir.VectorType)]
        self.makes_vector = any(isinstance(r.type, ir.VectorType) for r in op.results)
        self.reads = None if self.regions or not all(
            mode == "read" and resource == "" and v is not None for mode, resource, v in stated or ()) else [
            at[v] for _, _, v in stated or ()]
        if stated is None and op.name in _unit_ops():
            stated = [("write", "", values[k]) for k in self.memrefs]
        changed = [(resource, v) for mode, resource, v in stated or () if mode != "read"]
        named = [at[v] for _, v in changed if v is not None and _is_memref(v.type)]
        self.writes = None if stated is None or any(
            resource == "" and (v is None or not _is_memref(v.type)) for resource, v in changed) else named


def _get_access(op):
    """(the buffer's operand, its indices', whether it writes, the vector's type, the strides and the offset of the
    buffer's type) of an access of consecutive elements (_get_stored_range), or None."""
    form = _access_form(op)
    if op.name in _AFFINE:
        base, rank, writes = _AFFINE[op.name], None, op.name == "affine.vector_store"
    elif form is None or form[2] is None:
        return None
    else:
        base, rank, _, writes = form
    vec = ir.VectorType((op.operands[0] if writes else op.results[0]).type)
    layout = strides_and_offset(op.operands[base])
    if len(vec.shape) != 1 or layout is None or layout[0][-1] != 1 \
            or any(x == ir.ShapedType.get_dynamic_stride_or_offset() for x in [*layout[0], layout[1]]):
        return None
    return base, slice(base + 1, None if rank is None else base + 1 + rank), writes, vec, layout


def _get_forms(ops):
    """The _Form of each of `ops`. Of one that takes a value twice it is its own: which of the two an effect is on is not
    told."""
    made, out = {}, []
    for op, number in zip(ops, native().op_forms(ops)):
        form = made.get(number)
        if form is None:
            stated = effects_list(op)
            form = _Form(op, number, stated)
            if not stated or len(set(op.operands)) == len(op.operands):
                made[number] = form
        out.append(form)
    return out


def _list_ops(block):
    """[(op, its _Form)] of `block`."""
    ops = [o.operation for o in block.operations]
    return list(zip(ops, _get_forms(ops)))


def _clean_unrolled(block, lanes):
    """`block`, whose loops were unrolled, with its repeats merged, its compares of one outcome folded, its stores
    forwarded, what those make known folded and what nothing reads then erased. An op's form stays what it was while
    operands are replaced by values alone, so the ops are listed again only after stores were forwarded."""
    ops = _erase_unread_values(_fold_decided(_merge_repeats(_list_ops(block)), lanes))
    if _forward_stores(block, ops):
        _erase_unread_values(_fold_decided(_list_ops(block), lanes))


def _get_value(op, k):
    """The value of `op` a _Form calls `k`."""
    n = len(op.operands)
    return op.operands[k] if k < n else op.results[k - n]


def _written(ops):
    """The buffers (_get_buffers; None in it: an argument, which may name any global) `ops` may write, by the effects
    they state; a unit op that states none writes the buffers it takes, one of the transfers' graph any but an
    allocation. None: any -- an op of unknown effects, or one that writes memory it does not name."""
    out = set()
    for op, form in zip(ops, _get_forms(ops)):
        if form.writes is None:
            return None
        out |= _written_by(op, form)
    return out


def _written_by(op, form, named=_get_buffers):
    """_written of `op` without what is in its regions; `named`: _get_buffers, or one that keeps what it gave."""
    if form.writes is None:
        return None
    return {x for k in form.writes for x in named(_get_value(op, k))} | ({None} if form.graph else set())


def _reads(op, form=None, named=_get_buffers):
    """The buffers (_get_buffers; with None: a global, which an argument may name) `op` reads when that is all it does
    and none is an argument, else (). `form`, `named`: as _written_by's."""
    form = form or _Form(op, None, effects_list(op))
    if not form.reads:
        return ()
    read = {x for k in form.reads for x in named(_get_value(op, k))}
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


def _compares_a_register(o):
    """Whether `o` is a compare of what one register holds. A merge reads its mask in the one mask
    register, v0: a mask several merges share is held in another register between them and copied to v0 for each, one
    op, as this compare is."""
    if o.name not in ("arith.cmpi", "arith.cmpf") or not isinstance(o.results[0].type, ir.VectorType):
        return False
    from ....contract.machine import VLEN_BITS
    of = ir.VectorType(o.operands[0].type)
    return isinstance(of.element_type, (ir.IntegerType, ir.FloatType)) \
        and math.prod(of.shape) * of.element_type.width <= VLEN_BITS


def _merge_repeats(listed, registers=False):
    """What is left of `listed` (_list_ops of a block) with each value op, or read of one element, that repeats an
    earlier one (op, operands, attributes, types, what it reads not written between) replaced by it. Not one made of
    scalars alone, which llc makes where it is read, nor a lane number, which merged would live from the first nest that
    reads it to the last, nor a mask no dearer than its copy (_compares_a_register). `registers`: reads of whole registers too, as in a trip of a loop, whose repeats lie close;
    those of trips unrolled lie as far as the trips."""
    held, reading, splats = {}, {}, set()          # reading: the keys of the reads held, by buffer
    named, left = functools.cache(_get_buffers), []
    for o, form in listed:
        left.append((o, form))
        read = (registers or form.one_element) and _reads(o, form, named)
        if not read and (not form.value or form.stays):
            written = _written([o, *walk(o)]) if form.regions else _written_by(o, form, named)
            for buffer in list(reading) if written is None else written:
                for key in reading.pop(buffer, ()):
                    held.pop(key, None)
            continue
        operands = tuple(o.operands)
        if not read and all(operands[k] in splats for k in form.vectors):
            if form.makes_vector:
                splats.update(r for r in o.results if isinstance(r.type, ir.VectorType))
                if operands:
                    continue
        key = form.number, operands
        if key in held:
            for new, old in zip(o.results, held[key].results):
                new.replace_all_uses_with(old)
            o.erase()
            left.pop()
            continue
        held[key] = o
        for buffer in read or ():
            reading.setdefault(buffer, set()).add(key)
    return left


_AFFINE = {"affine.vector_load": 0, "affine.vector_store": 1}     # {access: the operand that is its buffer}


_NONE_HELD = (None, {}, {})
"""What _find_stored holds of a buffer: its stores' terms and element type, {(terms, start, type): the value of a store},
{element: the key of the store that wrote it last}. A store looks up its elements alone, not every store."""


def _drop_read(waiting, kind, elements):
    """Drops from `waiting`, a buffer's stores nothing has read, those a read of `elements` may read, all of another
    kind among them: {(terms, element type): ({(start, type): store}, {element: the keys of those that write it})}."""
    stores, by_element = waiting.get(kind, ({}, {}))
    waiting.clear()
    waiting[kind] = stores, by_element
    for key in [key for e in elements for key in by_element.pop(e, ())]:
        stores.pop(key, None)


def _get_places(listed):
    """Each op of `listed` (_list_ops) that is no value and no view: (the op, its _get_stored_range, and where that is
    None the buffers it may write (_written) and those it names)."""
    memo, named, out = {}, functools.cache(_get_buffers), []
    for o, form in listed:
        if form.value:
            continue
        at = _get_stored_range(o, memo, form, named)
        if at is not None:
            out.append((o, at, None, None))
            continue
        if form.view:
            continue
        inner = walk(o) if form.regions else []
        out.append((o, None, _written([o, *inner]) if inner else _written_by(o, form, named),
                    {b for v in [*(o.operands[k] for k in form.memrefs),
                                 *(v for x in inner for v in x.operands if _is_memref(v.type))] for b in named(v)}))
    return out


def _find_stored(places):
    """Each of `places` (_get_places) with, for a read, the vector a store before it wrote whole there with no write of
    those elements between, else None. The caller may erase an op once it has it."""
    held = {}     # {buffer: _NONE_HELD's}
    for o, at, written, names in places:
        if at is None:
            for buffer in list(held) if written is None else written:
                held.pop(buffer, None)
            yield o, None, None, written, names
            continue
        buffer, terms, start, vec = at
        if o.results:
            yield o, at, held.get(buffer, _NONE_HELD)[1].get((terms, start, vec)), None, None
            continue
        kind, elements = (terms, vec.element_type), range(start, start + vec.shape[0])
        if held.get(buffer, _NONE_HELD)[0] != kind:
            held[buffer] = kind, {}, {}
        _, stored, by_element = held[buffer]
        for key in [by_element.pop(e) for e in elements if e in by_element]:
            stored.pop(key, None)
        if not _is_masked(o):
            stored[terms, start, vec] = o.operands[0]
            by_element.update((e, (terms, start, vec)) for e in elements)
        yield o, at, None, None, None


def _is_masked(store):
    """Whether the vector store `store` leaves some elements of its place as they were."""
    return store.name not in _AFFINE and len(store.operands) != 2 + len(ir.MemRefType(store.operands[1].type).shape)


def _forward_stores(block, listed):
    """Store-to-load forwarding, an allocation at a time: where every read of it takes what `block` stored before it, each
    takes the value and the buffer goes; else its accesses stay, as where a read is CARRIED. A store replaced before any
    read of its elements goes too, at a function's end one to its own allocation, and an allocation nothing is left to
    access. `listed`: _list_ops of `block`. Whether anything went."""
    from mlir.dialects import vector
    places, reads, written, unread, erased = _get_places(listed), {}, {}, {}, False
    for o, at, value, *_ in _find_stored(places):
        if at is not None and o.results:
            reads.setdefault(at[0], []).append(value is not None and CARRIED not in o.attributes)
        elif at is not None:
            written[at[0]] = None
    gone = {b for b, given in reads.items() if all(given) and _is_read_times(b, len(given))}
    for o, at, value, changed, named in _find_stored(places):
        if at is None:
            for buffer in list(unread) if changed is None or None in changed | named else named:
                unread.pop(buffer, None)
            continue
        buffer, terms, start, vec = at
        kind, elements = (terms, vec.element_type), range(start, start + vec.shape[0])
        if o.results:
            if buffer in gone:
                if value.type != o.results[0].type:
                    with ir.InsertionPoint(o):
                        value = vector.BitCastOp(o.results[0].type, value).result
                o.results[0].replace_all_uses_with(value)
                o.erase()
                erased = True
            elif buffer in unread:
                _drop_read(unread[buffer], kind, elements)
        elif not _is_masked(o):
            stores, writers = unread.setdefault(buffer, {}).setdefault(kind, ({}, {}))
            if (start, vec) in stores:
                stores[start, vec].erase()
                erased = True
            stores[start, vec] = o
            for e in elements:
                writers.setdefault(e, set()).add((start, vec))
    if block.owner.operation.name == "func.func":
        for buffer, waiting in unread.items():
            for stores, _ in waiting.values() if not isinstance(buffer, tuple) else ():
                for store in stores.values():
                    store.erase()
                    erased = True
    untouched = [o.results[0] for o in block.operations if o.name == "memref.alloc"
                 and all(kind == "view" for _, kind in _get_users(o.results[0]))]
    for buffer in dict.fromkeys([*written, *untouched]):
        erased |= _erase_unread(buffer)
    return erased


def _is_read_times(buffer, times):
    """Whether the allocation `buffer` is only read and written by vectors, and read by `times` ops in all."""
    if isinstance(buffer, tuple) or getattr(producer(buffer), "name", None) != "memref.alloc":
        return False
    kinds = [kind for _, kind in _get_users(buffer)]
    return None not in kinds and kinds.count("read") == times


def _fold_decided(listed, lanes):
    """What is left of `listed` (_list_ops of a block) with each select whose compare comes out one way for all its
    elements in every lane replaced by the value it takes, and a combine with its identity by its other operand (a sum
    of -0 stays -0). Under a causal mask only the vectors that cross the diagonal compare anything, and those above it,
    as what a reduction starts from, add nothing."""
    def leaf(v):
        name = getattr(producer(v), "name", None)
        if name == MiscLaneIdxOp.OPERATION_NAME:
            return 0, lanes - 1
        if name == "llvm.call_intrinsic" and ir.StringAttr(producer(v).attributes["intrin"]).value == "llvm.riscv.vid":
            return 0, const_int(producer(v).operands[1]) - 1
        return -math.inf, math.inf
    left = []
    for o, form in listed:
        left.append((o, form))
        if form.select and getattr(producer(o.operands[0]), "name", None) == "arith.cmpi":
            compare = producer(o.operands[0])
            holds = _compares(ir.IntegerAttr(compare.attributes["predicate"]).value,
                              *(value_range(v, leaf) for v in compare.operands))
            if holds is None:
                continue
            taken = o.operands[1 if holds else 2]
        elif form.identity is not None:
            neutral = [_is_splat(v, form.identity) for v in o.operands]
            if not any(neutral):
                continue
            taken = o.operands[0 if neutral[1] else 1]
        else:
            continue
        o.results[0].replace_all_uses_with(taken)
        o.erase()
        left.pop()
    return left


def _identity_of(op):
    """The value the combine `op` leaves its other operand as it is with; None where `op` is no combine."""
    if op.name not in REDUCE_KIND:
        return None
    held = getattr(op.results[0].type, "element_type", op.results[0].type)
    return None if isinstance(held, ir.IndexType) else get_identity(op.name, held).value


def _compares(predicate, a, b):
    """What the signed arith.cmpi `predicate` gives of every integer of the range `a` with every one of `b`, or None."""
    if predicate in (4, 5):                                   # sgt, sge: slt, sle the other way round
        predicate, a, b = predicate - 2, b, a
    if predicate == 2:                                        # slt
        return True if a[1] < b[0] else False if a[0] >= b[1] else None
    if predicate == 3:                                        # sle
        return True if a[1] <= b[0] else False if a[0] > b[1] else None
    return None


def _is_splat(v, number):
    """Whether `v` is a constant vector, or one constant's broadcast, all `number`."""
    made = producer(v)
    if made is not None and made.name == "vector.broadcast":
        made = producer(made.operands[0])
    if made is None or made.name != "arith.constant":
        return False
    held = made.attributes["value"]
    if isinstance(held, ir.DenseElementsAttr):
        held = held.get_splat_value() if held.is_splat else None
    return isinstance(held, (ir.FloatAttr, ir.IntegerAttr)) and held.value == number


def _erase_unread_values(listed):
    """What is left of `listed` (_list_ops of a block) without what it computes or reads and nothing takes: values,
    reads, and what the EUP computes, its push with its pop."""
    queued, pushed, left = [], {}, []
    for o, _ in listed:                                             # a pop takes the oldest push's result
        if o.name == PUSH:
            queued.append(o)
        elif o.name == POP and queued:
            pushed[o] = queued.pop(0)
    if queued:
        pushed = {}
    for o, form in reversed(listed):
        if any(next(iter(r.uses), None) is not None for r in o.results):
            left.append((o, form))
        elif o in pushed:
            pushed[o].attributes[_UNREAD] = ir.UnitAttr.get()
            o.erase()
        elif _UNREAD in o.attributes or form.value or _reads(o, form):
            o.erase()
        else:
            left.append((o, form))
    return left[::-1]


_UNREAD = "pytorchsim.unread"


def _affine_indices(op, operands, memo):
    """The indices of an affine access as linear()'s forms, or None: each a dim, a symbol or a constant of its map, or
    an expression of operands that are all constants."""
    amap = ir.AffineMapAttr(op.attributes["map"]).value
    forms, out = [_linear(v, memo) for v in operands], []
    for e in amap.results:
        if isinstance(e, ir.AffineDimExpr):
            out.append(forms[e.position])
        elif isinstance(e, ir.AffineConstantExpr) or not any(terms for terms, _ in forms):
            at = [c for _, c in forms]
            out.append(({}, eval_affine(e, at[:amap.n_dims], at[amap.n_dims:])))
        else:
            return None
    return out


def _get_stored_range(op, memo, form=None, named=_get_buffers):
    """(buffer, the terms and the constant of the address in it, vector type) of a read or write of consecutive elements
    of one allocation, or None. In the allocation's elements, whose words a packed view reads. `form`, `named`: as
    _written_by's."""
    access = (form or _Form(op, None, effects_list(op))).access
    if access is None:
        return None
    base, at, writes, vec, (strides, offset) = access
    operands = list(op.operands)
    indices = _affine_indices(op, operands[at], memo) if op.name in _AFFINE else [_linear(v, memo) for v in operands[at]]
    buffers = named(operands[base])
    if indices is None or len(buffers) != 1 or None in buffers:
        return None
    buffer, each = next(iter(buffers)), 1
    held = vec.element_type if isinstance(buffer, tuple) else ir.MemRefType(buffer.type).element_type
    if elem_bits(held) != elem_bits(vec.element_type):
        each, rest = divmod(elem_bits(vec.element_type), elem_bits(held))
        if rest or not each:
            return None
        vec = ir.VectorType.get([vec.shape[0] * each], held)
    address = ({}, offset * each)
    for index, stride in zip(indices, strides):
        address = add_linear(address, index, stride * each)
    return buffer, frozenset(address[0].items()), address[1], vec


_VECTOR_READS = ("vector.transfer_read", "affine.vector_load")
_VECTOR_ACCESSES = {**{(name, 0): "read" for name in _VECTOR_READS},
                    **{(name, 1): "write" for name in ("vector.transfer_write", "affine.vector_store")}}


def _get_users(buffer):
    """(op, how it accesses it) of each op that names the allocation `buffer` or a view of it: "read" or "write" by a
    vector, "view" for one that makes a view of it or frees it, None for any other."""
    users, names = [], [buffer]
    for name in names:
        for use in name.uses:
            user = getattr(use.owner, "operation", use.owner)
            if is_view(user):
                names.extend(user.results)
                users.append((user, "view"))
            else:
                users.append((user, "view" if user.name == "memref.dealloc"
                              else _VECTOR_ACCESSES.get((user.name, use.operand_number))))
    return users


def _erase_unread(buffer):
    """Erases the allocation `buffer`, its views and its accesses where all of them write or all of them read: what is
    read of a buffer nothing writes is any value, and is made 0. Whether it did."""
    if isinstance(buffer, tuple):
        return False
    users = _get_users(buffer)
    kinds = {kind for _, kind in users} - {"view"}
    if None in kinds or len(kinds) > 1:
        return False
    for op in reversed(dict.fromkeys([producer(buffer), *(user for user, _ in users)])):
        for r in op.results if op.name in _VECTOR_READS else ():
            zero = ir.DenseElementsAttr.get_splat(r.type, ir.Attribute.parse(f"0 : {r.type.element_type}") if isinstance(
                r.type.element_type, ir.IntegerType) else ir.FloatAttr.get(r.type.element_type, 0.0))
            r.replace_all_uses_with(ir.Operation.create(
                "arith.constant", results=[r.type], attributes={"value": zero}, ip=ir.InsertionPoint(op)).results[0])
        op.erase()
    return True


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
