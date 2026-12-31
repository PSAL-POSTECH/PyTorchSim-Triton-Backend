"""lower_distributed_reduction: first states on each loop the bytes XLA counts for one trip's reduce outputs
(ReduceOutput::SpillVmemInGranules) for tpu-buffer-tiles, then lowers each `pytorchsim.distributed_reduction` as XLA's
lane reduction on a v6e (EmitLaneReduction): the cross-lane unit's, or its rows transposed and folded within lanes."""

import math

from .pytorchsim_tpu import XluPushReduceOp
from ....dialect import pytorchsim
from ....dialect.pytorchsim import is_memory_effect_free, view_root
from ....support.bank_layout import (
    DISTRIBUTED_REDUCTION_OP, bank_view, build_a_scratchpad_alloc, get_rows_per_lane, in_scratchpad, reduction_by,
    view_lanes)
from ....support.ir_utils import (
    const_index, const_int, elem_bits, i64_array, int_array, is_memref, is_view, name_of, op_of,
    producer, transfer_read, transfer_write, trip_count, walk, walk_ops, zero_of)
from ....support.layout_convert import kind_of, logical_shape, perm_of
from ....support.math_ops import is_elementwise
from ....support.scratchpad_arguments import slot_of
from ....support.vcix import bitcast, i64 as a64
from ....support.vector_loops import REDUCE_KIND, VECTOR_LOOP, get_vector
from ...target_independent.vectorize import LANE_LOOP, REDUCE_LOOP
from . import legalize_vectors
from .units import lane_number
from .xlu import (
    OUTPUT_KEY, UNITS_KEY, XLU_FOLDS, XLU_FOLDS_DROPPING_NAN, build_pop, build_tiles, output_entries, refuse,
    register_bits, row_at, xlu_fold_type)

import mlir.ir as ir  # noqa: E402
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

# A fold names xlu0 or xlu1 (examples/tpu/xlu.hpp), so the reduces take at most two of the machine's XLUs.
FOLD_UNITS = 2

IDENTITY = {"max": float("-inf"), "sum": -0.0, "min": float("inf")}

LOAD, STORE = "affine.vector_load", "affine.vector_store"

FORBIDS = (DISTRIBUTED_REDUCTION_OP,)

MARKERS = (*FORBIDS, "vector.reduction")

REDUCE_OUTPUT_BYTES = "ptb.reduce_output_bytes"


def run(module, *, subtarget, **_):
    """Every lane reduce lowered where it stands, the transposed ones' results first laid across the lanes."""
    _note_reduce_outputs(module, subtarget)
    reductions = _lane_reduces_in(module)
    cap = output_entries(subtarget) if reductions else None
    units = max(1, min(int(subtarget.cp.get(UNITS_KEY, 1)), FOLD_UNITS))
    lanes = subtarget.vector_lanes
    for reduction in reductions:
        _verify_foldable(reduction, lanes)
    transposed, converted = _transposed(reductions, lanes, subtarget.vlen_bits)
    for k, reduction in enumerate(r for r in reductions if r not in transposed and r not in converted):
        _xlu_lane_reduce(reduction, lanes, subtarget.vlen_bits, cap, units, k % units)
    for reduction in transposed:
        _transposed_lane_reduce(reduction, lanes, subtarget.vlen_bits)
    for reduction, readers in converted.items():
        _reduce_into_the_convert(reduction, *readers, lanes, subtarget.vlen_bits)
    return module


def _note_reduce_outputs(module, subtarget):
    """REDUCE_OUTPUT_BYTES on each scf.for: a trip's reduce outputs, each as one f32 window of XLA's chunks (sublanes x
    lanes, the reduced dim one chunk): a partial a lane for each row, whether folded in the loop or after it."""
    lanes, sublanes = subtarget.vector_lanes, subtarget.vlen_bits // 32
    stores = (STORE, "vector.transfer_write", "memref.store")

    def stored(reduction):
        todo = [reduction]
        while todo:
            for use in todo.pop(0).results[0].uses:
                o = op_of(use.owner)
                if o.name in stores:
                    return o.operands[1]
                if len(o.results) == 1:
                    todo.append(o)
        raise ValueError("a vector.reduction of an scf.for reaches no store")

    def chunked(memref):
        return -(-math.prod(ir.MemRefType(memref.type).shape) // sublanes) * lanes * sublanes * 4

    folds = _lane_reduces_in(module)
    for loop in [o for o in walk(module.operation) if o.name == "scf.for"]:
        held = walk(loop)
        filled = [view_root(o.operands[1]) for o in held if o.name in stores]
        total = sum(chunked(o.operands[1]) for o in folds if o in held or view_root(o.operands[0]) in filled)
        total += sum(chunked(stored(o)) for o in held if o.name == "vector.reduction")
        if total:
            loop.attributes[REDUCE_OUTPUT_BYTES] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), total)


def _lane_reduces_in(module):
    return [o.operation for region in module.operation.regions for b in region.blocks
            for o in walk_ops(b) if o.operation.name == DISTRIBUTED_REDUCTION_OP]


def _verify_foldable(move, lanes):
    """Refuses a reduce of another type or combiner than the cross-lane unit's, or of more lanes than the machine's."""
    by, elt = reduction_by(move), ir.MemRefType(move.operands[0].type).element_type
    if by not in XLU_FOLDS or elt != xlu_fold_type():
        refuse(DISTRIBUTED_REDUCTION_OP, move,
               f"the unit lane-reduces {xlu_fold_type()} by {sorted(XLU_FOLDS)}, not {elt} by {by}")
    used = view_lanes(move.operands[0])
    if used > lanes:
        refuse(DISTRIBUTED_REDUCTION_OP, move,
               f"the source rides {used} lanes, more than the {lanes} the machine has: "
               "materialize_layouts reduces the laps in each lane first")


def _transposed(reductions, lanes, vlen):
    """The reduces XLA transposes, whose innermost kept dim is over half a transpose tile's chunks (ChunksPerTile / 2)
    of a register's rows each, and whose results lie across the lanes: those retyped so, with what reads them, and
    {reduce: _converted_across_the_lanes} of those a convert_layout lays so."""
    def chunks(red):
        ty = ir.MemRefType(red.operands[1].type)
        reader = readers.get(red)
        if reader is not None and _rows_in_order(reader[2]):
            return -(-math.prod(ty.shape) // (vlen // elem_bits(ty.element_type)))
        return -(-ty.shape[-1] // (vlen // elem_bits(ty.element_type))) if ty.shape else 1

    def half_a_tile(red):
        return lanes // (vlen // elem_bits(ir.MemRefType(red.operands[1].type).element_type)) // 2

    readers = {r: _converted_across_the_lanes(r, lanes) for r in reductions}
    chosen = [r for r in reductions if chunks(r) > half_a_tile(r)]
    converted = {r: readers[r] for r in chosen if readers[r] is not None}
    chosen = [r for r in chosen if r not in converted]
    while True:
        found = [_rows_laid_alike(r.operands[1], lanes, chosen) for r in chosen]
        if None not in found:
            break
        chosen = [r for r, f in zip(chosen, found) if f is not None]
    done = []
    for buffers, nests, transfers in found:
        if buffers[0] in done:
            continue
        done += buffers
        for mem in buffers:
            ty = ir.MemRefType(mem.type)
            mem.set_type(ir.MemRefType.get([lanes, *ty.shape[1:-1], ty.shape[-1] // lanes], ty.element_type,
                                           memory_space=ty.memory_space))
        for nest in nests:
            _narrow_nest(nest, lanes)
        for transfer in transfers:
            _spread_transfer(transfer, lanes)
    return chosen, converted


def _converted_across_the_lanes(red, lanes):
    """(the fill of its result, the view of it converted or None, the convert_layout, the op of their block that is or
    holds it) of a reduce, in every trip of a loop maybe, that starts from its combiner's identity and whose one reader
    lays its innermost dim across the lanes; else None."""
    src, dst = red.operands
    if name_of(producer(dst)) != "memref.alloc":
        return None
    users = [op_of(u.owner) for u in dst.uses if op_of(u.owner) != red]
    fill = next((o for o in users if o.name == STORE), None)
    if len(users) != 2 or fill is None:
        return None
    reader = next(o for o in users if o != fill)
    top = red
    while top.block != reader.block:
        top = op_of(top.parent)
        if top.name == "func.func":
            return None
    if not _fills_with_identity(fill, red, top, lanes):
        return None
    reshape = reader if reader.name in ("memref.expand_shape", "memref.collapse_shape") else None
    subview = reader if reader.name == "memref.subview" else None
    if reshape is not None:
        read = [op_of(u.owner) for u in reshape.results[0].uses]
        if len(read) != 1:
            return None
        reader = read[0]
    if subview is not None:
        read = [op_of(u.owner) for u in subview.results[0].uses]
        if len(read) != 1 or list(ir.MemRefType(src.type).shape)[1:] != list(ir.MemRefType(dst.type).shape) \
                or len(ir.MemRefType(subview.results[0].type).shape) != len(ir.MemRefType(dst.type).shape):
            return None
        reader = read[0]
    if reader.name != pytorchsim.ConvertLayoutOp.OPERATION_NAME or reader.operands[1] == dst \
            or not (_rows_in_order(reader) or kind_of(reader) == "relayout") or not (
                _follows_at_once(reader, red) if top == red else _may_accumulate_in(reader.operands[1], top, reader)):
        return None
    shape = ir.MemRefType(reader.operands[1].type).shape
    lane = len(shape) - 1 if _rows_in_order(reader) else perm_of(reader, "src_perm")[-1]
    if perm_of(reader, "dst_perm")[0] != lane or shape[0] % lanes:
        return None
    return fill, subview or reshape, reader, top


def _rows_in_order(convert):
    """Whether a convert_layout is a reshape that reads its source's elements in the order they lie."""
    perm, shape = perm_of(convert, "src_perm"), ir.MemRefType(convert.operands[0].type).shape
    read = [a for a, n in zip(perm, shape) if n != 1]
    return kind_of(convert) == "reshape" and read == sorted(read)


def _may_accumulate_in(mem, loop, reader):
    """Whether `mem`, which `reader` after `loop` writes, may be written from before `loop` on: it is known there, and
    no op from `loop` to `reader` takes the buffer it is a view of."""
    root, slot = view_root(mem), slot_of(mem)
    between = [o for o in map(op_of, loop.block.operations)
               if loop.is_before_in_block(o) and o.is_before_in_block(reader)]
    return loop.is_before_in_block(reader) and _is_known_before(mem, loop) and not any(
        view_root(v) == root or slot is not None and slot_of(v) == slot
        for top in [loop, *between] for o in [top, *walk(top)] if not is_view(o) for v in o.operands if is_memref(v))


def _is_known_before(v, op, move=False):
    """Whether `v` is made before `op`, or by ops after it in its block that touch no memory and could be; `move`: those
    ops are moved before it."""
    made = producer(v)
    if made is None or made.block != op.block or made.is_before_in_block(op):
        return True
    if made == op or made.regions or not is_memory_effect_free(made) \
            or not all(_is_known_before(x, op, move) for x in made.operands):
        return False
    if move:
        made.move_before(op)
    return True


def _fills_with_identity(store, red, top, lanes):
    """Whether `store` is all of a nest before `top`, `red` or what holds it, in its block, that writes the identity of
    the combiner of `red` to every element of its destination."""
    nest, made = _elementwise_nest(store, lanes), producer(store.operands[0])
    if nest is None or nest[1] != [store] or name_of(made) != "arith.constant" or not _is_splat(store.operands[0]):
        return False
    lane = _lane_loop_of(store)
    loops = [o for o in walk(lane) if o.name == "affine.for" and VECTOR_LOOP not in o.attributes]
    elements = math.prod([ir.IntegerAttr(nest[0].attributes["step"]).value, *(trip_count(o) or 0 for o in loops)])
    value = ir.DenseElementsAttr(made.attributes["value"]).get_splat_value().value
    return value == IDENTITY[XLU_FOLDS[reduction_by(red)]] and lane.block == top.block \
        and lane.is_before_in_block(top) and elements == math.prod(ir.MemRefType(red.operands[1].type).shape)


def _follows_at_once(op, before):
    """Whether `op` comes after `before` in its block and every op between them has no memory effect."""
    if op.block != before.block or not before.is_before_in_block(op):
        return False
    return all(is_memory_effect_free(o) for o in map(op_of, op.block.operations)
               if before.is_before_in_block(o) and o.is_before_in_block(op))


def _rows_laid_alike(dst, lanes, chosen):
    """The one-lane buffers that must lie as `dst` does, with the elementwise nests and the transfers over them; None
    where a use of one takes its rows in one lane, or its innermost dim is no multiple of the lanes."""
    buffers, nests, transfers, todo = [], [], [], [dst]
    while todo:
        mem = todo.pop()
        if mem in buffers:
            continue
        if name_of(producer(mem)) != "memref.alloc" or not in_scratchpad(mem.type):
            return None
        shape = ir.MemRefType(mem.type).shape
        if len(shape) < 2 or shape[0] != 1 or shape[-1] % lanes:
            return None
        buffers.append(mem)
        for use in mem.uses:
            op = op_of(use.owner)
            if op.name == DISTRIBUTED_REDUCTION_OP and op in chosen and use.operand_number == 1:
                continue
            if op.name == pytorchsim.TransferOp.OPERATION_NAME:
                if not _can_spread_transfer(op, mem, lanes):
                    return None
                transfers.append(op)
                continue
            nest = _elementwise_nest(op, lanes) if op.name in (LOAD, STORE) else None
            if nest is None or op not in nest[1]:
                return None
            if nest[0] not in nests:
                nests.append(nest[0])
                todo += [_accessed(o) for o in nest[1]]
    return buffers, nests, transfers


def _accessed(op):
    """The buffer an affine.vector_load or an affine.vector_store reads or writes."""
    return op.operands[0 if op.name == LOAD else 1]


def _elementwise_nest(op, lanes):
    """(the vector loop, its accesses as wide as it) of the one-lane nest around `op`, where each element is made from
    the same row's alone and the loop's one vector is a multiple of the lanes wide; else None."""
    lane = _lane_loop_of(op)
    if lane is None:
        return None
    inside = walk(lane)
    loops = [o for o in inside if o.name == "affine.for" and VECTOR_LOOP in o.attributes]
    if len(loops) != 1 or trip_count(loops[0]) != 1:
        return None
    loop = loops[0]
    width = ir.IntegerAttr(loop.attributes["step"]).value
    if width % lanes:
        return None

    def wide(v):
        got = get_vector(v)
        return got is not None and got[0] == width

    accesses = []
    for o in inside:
        if o.name in (LOAD, STORE):
            if wide((o.results if o.name == LOAD else o.operands)[0]):
                accesses.append(o)
        elif o.name == "affine.for" and len(o.results) or o.name == "arith.constant" and wide(o.results[0]):
            return None
        elif o.name not in ("affine.for", "affine.yield", "vector.broadcast") and not is_elementwise(o.name):
            return None
        for v in o.operands:
            if wide(v) and op_of(v.owner) not in inside and not _is_splat(v):
                return None
    iv = loop.regions[0].blocks[0].arguments[0]
    if any(op_of(u.owner) not in accesses for u in iv.uses) or not all(_walks_last_dim(o, iv) for o in accesses):
        return None
    return loop, accesses


def _lane_loop_of(op):
    """The loop over the lanes around `op`, or None."""
    while op is not None and not (op.name == "affine.for" and LANE_LOOP in op.attributes):
        op = op_of(op.parent)
    return op


def _is_splat(v):
    """Whether `v` is a constant or a broadcast of one value."""
    made = producer(v)
    return made is not None and (made.name == "vector.broadcast" or made.name == "arith.constant"
                                 and ir.DenseElementsAttr(made.attributes["value"]).is_splat)


def _walks_last_dim(op, iv):
    """Whether an affine.vector_load or an affine.vector_store has `iv` for its last index and no other."""
    indices = list(op.operands)[1 if op.name == LOAD else 2:]
    last = ir.AffineMapAttr(op.attributes["map"]).value.results[-1]
    return isinstance(last, ir.AffineDimExpr) and [k for k, v in enumerate(indices) if v == iv] == [last.position]


def _narrow_nest(loop, lanes):
    """A one-lane elementwise nest as each lane's share of it: its vector `lanes` times narrower."""
    width = ir.IntegerAttr(loop.attributes["step"]).value
    share = width // lanes
    lane = loop
    while LANE_LOOP not in lane.attributes:
        lane = op_of(lane.parent)
    legalize_vectors.set_bounds(lane, 0, lanes, 1)
    legalize_vectors.set_bounds(loop, 0, share, share)
    legalize_vectors.narrow_vectors(loop, width, share)


_PLAIN = {"async", "direction", "dram_arg", "dram_strides", "bounded_dims", "pad", "operandSegmentSizes"}


def _bounds_of(op):
    """{tile axis: its (low, high)} of a transfer's bounds, a pair of values each."""
    if "bounded_dims" not in op.attributes:
        return {}
    bounds = list(op.opview.bounds)
    return {ir.IntegerAttr(d).value: tuple(bounds[2 * k:2 * k + 2])
            for k, d in enumerate(ir.ArrayAttr(op.attributes["bounded_dims"]))}


def _can_spread_transfer(op, mem, lanes):
    """Whether a transfer moves the whole of `mem`, one stride an axis, its innermost axis bounded, if at all, by
    multiples of the lanes."""
    view, bounds = op.opview, _bounds_of(op)
    if any(op.attributes[k].name not in _PLAIN for k in range(len(op.attributes))) or view.sram != mem \
            or const_int(view.sram_offset) != 0 or view.gather_indices is not None or view.dyn_pad is not None:
        return False
    last = [const_int(v) for v in bounds.get(len(ir.MemRefType(mem.type).shape) - 1, ())]
    return 0 not in bounds and all(v is not None and v % lanes == 0 for v in last)


def _spread_transfer(op, lanes):
    """A transfer of a one-lane buffer restated for its innermost axis laid across the lanes."""
    strides = [ir.IntegerAttr(a).value for a in ir.ArrayAttr(op.attributes["dram_strides"])]
    last, bounds = len(strides) - 1, _bounds_of(op)
    strides = [strides[last], *strides[1:last], strides[last] * lanes]
    with ir.InsertionPoint(op):
        if last in bounds:
            bounds[last] = tuple(const_index(const_int(v) // lanes) for v in bounds[last])
        pytorchsim.restated(op, {"bounds": [v for pair in bounds.values() for v in pair]},
                            {"dram_strides": i64_array(strides)})
    op.erase()


def _transposed_lane_reduce(red, lanes, vlen):
    """The source's rows transposed onto the lanes, a lane a row, then each row folded within its lane and combined
    with what the destination, laid across the lanes, holds."""
    from mlir.dialects import affine
    src, dst = red.operands
    rows, one = list(ir.MemRefType(dst.type).shape)[1:], ir.VectorType.get([1], ir.MemRefType(dst.type).element_type)
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(len(rows) + 1))

    def store(total, ivs):
        at = [const_index(0), *ivs]
        there = affine.AffineVectorLoadOp(one, dst, at, identity).result
        affine.AffineVectorStoreOp(_combine(red, total, there), dst, at, identity)
    with ir.InsertionPoint(red), red.location:
        _fold_transposed_rows(red, src, rows, lanes, vlen, store)
    red.erase()


def _reduce_into_the_convert(red, fill, view, convert, top, lanes, vlen):
    """The reduce of the rows `convert` reads, transposed, each row's fold written where `convert` puts it, or combined
    there with the trips' before it where `top` is a loop; the one-lane result, its fill and `convert` go."""
    from mlir.dialects import affine, arith, memref
    one = ir.VectorType.get([1], ir.MemRefType(convert.operands[1].type).element_type)
    src, held, dst = red.operands[0], red.operands[1], convert.operands[1]
    s_perm, d_perm = perm_of(convert, "src_perm"), perm_of(convert, "dst_perm")
    if _rows_in_order(convert):
        axes, rows = [a + 1 for a in d_perm[1:]], logical_shape(list(ir.MemRefType(dst.type).shape), d_perm)
    else:
        axes, rows = [s_perm.index(a) for a in d_perm[1:]], list(ir.MemRefType(convert.operands[0].type).shape)[1:]
    rows[-1] //= lanes
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(len(d_perm)))

    def store(total, ivs):
        at = [ivs[-1], *(const_index(0) if k == 0 else ivs[k - 1] for k in axes)]
        if total is None:
            total = arith.ConstantOp(one, ir.DenseElementsAttr.get_splat(
                one, ir.FloatAttr.get(one.element_type, IDENTITY[XLU_FOLDS[reduction_by(red)]]))).result
        elif top != red:
            total = _combine(red, total, affine.AffineVectorLoadOp(one, dst, at, identity).result)
        affine.AffineVectorStoreOp(total, dst, at, identity)
    if top != red:
        _is_known_before(dst, top, move=True)
        with ir.InsertionPoint(top), red.location:
            _build_row_nest(rows, lanes, lambda ivs: store(None, ivs))
    with ir.InsertionPoint(red if top != red else convert), red.location:
        if view is not None and view.name == "memref.subview":
            low, size = (list(int_array(view.attributes[n])) for n in ("static_offsets", "static_sizes"))
            src = memref.subview(src, [0, *low], [ir.MemRefType(src.type).shape[0], *size], [1] * (len(low) + 1))
        _fold_transposed_rows(red, src, rows, lanes, vlen, store)
    alloc = producer(held)
    for op in (convert, view, red, _lane_loop_of(fill), alloc):
        if op is not None:
            op.erase()


def _combine(red, a, b):
    """`a` and `b` combined by the combiner of `red`."""
    return ir.Operation.create(reduction_by(red), results=[a.type], operands=[a, b]).results[0]


def _fold_transposed_rows(red, src, rows, lanes, vlen, store):
    """`src`'s rows, `rows` of them a lane once transposed onto the lanes, each folded within its lane by `red`'s
    combiner, a vector register at a time, as XLA adds each vpop to one running vector: `store(total, ivs)` writes one
    row's fold, `ivs` the row's index over `rows`."""
    from mlir.dialects import affine, arith, vector
    by, used, elt = reduction_by(red), view_lanes(src), ir.MemRefType(src.type).element_type
    func = red
    while func.name != "func.func":
        func = op_of(func.parent)
    turned = build_a_scratchpad_alloc(func, [lanes, *rows, used], elt)
    rank = len(rows) + 2
    each = math.gcd(used, vlen // register_bits(elt))
    wide, one = ir.VectorType.get([each], elt), ir.VectorType.get([1], elt)

    ir.Operation.create(pytorchsim.ConvertLayoutOp.OPERATION_NAME, operands=[src, turned], attributes={
        "src_perm": ir.DenseI64ArrayAttr.get(list(range(len(ir.MemRefType(src.type).shape)))),
        "dst_perm": ir.DenseI64ArrayAttr.get([rank - 1, *range(1, rank - 1), 0])})
    zero = const_index(0)
    seed = arith.ConstantOp(wide, ir.DenseElementsAttr.get_splat(
        wide, ir.FloatAttr.get(elt, IDENTITY[XLU_FOLDS[by]]))).result

    def fold_row(ivs):
        fold = _build_loop(used, each, (VECTOR_LOOP, REDUCE_LOOP), [seed])
        with ir.InsertionPoint(fold.body):
            run_of = affine.AffineVectorLoadOp(
                wide, turned, [zero, *ivs, fold.induction_variable],
                ir.AffineMapAttr.get(ir.AffineMap.get_identity(rank))).result
            affine.AffineYieldOp([_combine(red, run_of, fold.inner_iter_args[0])])
        kind = vector.CombiningKind[REDUCE_KIND[by]]
        store(vector.BroadcastOp(one, vector.ReductionOp(elt, kind, fold.results[0]).result).result, ivs)
    _build_row_nest(rows, lanes, fold_row)


def _build_loop(trips, step=1, marks=(), inits=()):
    from mlir.dialects import affine
    made = affine.AffineForOp(0, trips, step, iter_args=list(inits))
    for mark in marks:
        made.operation.attributes[mark] = ir.BoolAttr.get(True) if mark == LANE_LOOP else ir.UnitAttr.get()
    if not inits:
        with ir.InsertionPoint(made.body):
            affine.AffineYieldOp([])
    return made


def _build_row_nest(rows, lanes, build):
    """The loop over the lanes, and in it one over each extent of `rows`, `build(their counters)` its body."""
    body, ivs = _build_loop(lanes, marks=(LANE_LOOP,)).body, []
    for n in rows:
        with ir.InsertionPoint.at_block_terminator(body):
            nest = _build_loop(n)
        body, ivs = nest.body, ivs + [nest.induction_variable]
    with ir.InsertionPoint.at_block_terminator(body):
        build(ivs)


def _xlu_lane_reduce(move, lanes, vlen, cap, units, first):
    """Each lane's run of the source pushed to the XLUs, a register a tile, on `units` of them in turn from
    `first`, each as many ahead as its queue's `cap` slots hold; the pops give every lane the fold, which the one-bank
    destination takes with what it held. A lane the source does not ride pushes the combiner's identity."""
    from mlir.dialects import arith
    by = reduction_by(move)
    src, dst = move.operands[0], move.operands[1]
    elt = ir.MemRefType(src.type).element_type
    used = view_lanes(src)
    rows_per_lane = get_rows_per_lane(src, lanes)
    if rows_per_lane is None or get_rows_per_lane(dst, lanes) != rows_per_lane:
        return refuse(DISTRIBUTED_REDUCTION_OP, move, "a lane's run of the source is not the destination's")
    i64, i32 = ir.IntegerType.get_signless(64), ir.IntegerType.get_signless(32)
    step = min(rows_per_lane, vlen // (32 if used == lanes else 64), cap)
    if step < 1:
        return refuse(DISTRIBUTED_REDUCTION_OP, move, f"{OUTPUT_KEY} is {cap}: no element fits a result")
    whole = rows_per_lane - rows_per_lane % step

    def const(t, v):
        return arith.ConstantOp(t, v).result

    with ir.InsertionPoint(move):
        src_bank, dst_bank = bank_view(src, lanes), bank_view(dst, lanes)
        for w, starts in ((step, range(0, whole, step)), (rows_per_lane - whole, range(whole, rows_per_lane, step))):
            if not starts:
                continue
            ty, words, wide = ir.VectorType.get([w], elt), ir.VectorType.get([w], i32), ir.VectorType.get([w], i64)
            rvl, pad = const(i64, a64(w)), zero_of(elt)
            identity = const(ty, ir.DenseElementsAttr.get_splat(ty, ir.FloatAttr.get(elt, IDENTITY[XLU_FOLDS[by]])))

            def push(at, unit):
                unit = (first + unit) % units
                v = transfer_read(ty, src_bank, [const_index(0), row_at(at, None, 1)], pad, True)
                if used < lanes:
                    mine = arith.CmpIOp(arith.CmpIPredicate.slt, lane_number(rvl, w),
                                        const(wide, ir.DenseElementsAttr.get_splat(wide, a64(used)))).result
                    v = arith.SelectOp(mine, v, identity).result
                if by in XLU_FOLDS_DROPPING_NAN:
                    v = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.UNO, v, v).result, identity, v).result
                XluPushReduceOp(bitcast(v, words), rvl, XLU_FOLDS[by], unit=unit or None, last=True)

            def pop(turn):
                taken = [build_pop(w, 32, vlen, "reduce", (first + unit) % units) for _, unit in turn]
                for (row, _), got in zip(turn, taken):
                    at = [const_index(0), row_at(row, None, 1)]
                    there = transfer_read(ty, dst_bank, at, pad, True)
                    combined = ir.Operation.create(by, results=[ty], operands=[bitcast(got, ty), there]).results[0]
                    transfer_write(combined, dst_bank, at, True)
            build_tiles([(at, at) for at in starts], units, cap // step, push, pop)
    move.erase()
    return True
