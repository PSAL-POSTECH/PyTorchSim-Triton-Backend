"""pytorchsim-legalize-transfers: every transfer takes its semaphore and wait (place_waits), then a transfer of
more axes than the descriptor's DMA_DIMS is folded, peeled into affine.for loops, or both, whichever issues
fewest DMAs; a cut transfer, so fitted, becomes one transfer per run of its delinearized axes, moving its `subview`
from that run's DRAM."""

import itertools
import math
from collections import namedtuple

from ....contract.stop import Reason, Refusal

from ....dialect.pytorchsim import (
    TransferOp, is_load, moved_shape, operand_number, renumber_per_axis, renumbered_per_axis, restated)
from ....support.descriptor import DMA_DIMS, TransferFacts, contiguous_ranges
from ....support.ir_utils import int_array, strides_and_offset, walk
from . import place_waits

MARKERS = (TransferOp.OPERATION_NAME,)

Fit = namedtuple("Fit", "peeled groups dmas")


def run(module, **_):
    """Place the semaphores and waits, then fit the transfers to the descriptor, each piece's buffers its wait's."""
    place_waits.run(module)
    fit(module)
    place_waits.verify_waits(module)


def fit(module):
    """Leave out the bounds that take in all of a tile, fit every transfer of `module` whose tile has more axes than the
    descriptor has dims, and split every cut transfer into its chunks."""
    for op in walk(module.operation, TransferOp.OPERATION_NAME):
        tx = TransferFacts(op)
        op = _without_bounds(op, tx, _whole_bounds(tx))
        tx = TransferFacts(op)
        if len(tx.tile_shape) > DMA_DIMS:
            op = _apply(tx, choose_fit(tx, DMA_DIMS))
        if tx.delinearize:
            _split_delinearized(TransferFacts(op), DMA_DIMS)


def _whole_bounds(tx):
    """The axes of `tx` whose bounds are constants that take in all of the tile, which say nothing; none of a gather,
    whose bounds the record of its index names too, by their number."""
    from ....support.ir_utils import const_int
    if tx.op.opview.gather_indices is not None:
        return set()
    ends = {d: (const_int(lo), const_int(hi)) for d, lo, hi in tx.masked_pairs}
    return {d for d, (lo, hi) in ends.items() if None not in (lo, hi) and lo <= 0 and hi >= tx.tile_shape[d]}


def _without_bounds(op, tx, axes):
    """`op`, whose facts are `tx`, without its bounds on `axes`, and without a pad where none is left."""
    from mlir.ir import ArrayAttr, InsertionPoint, IntegerAttr, IntegerType
    kept = [(d, lo, hi) for d, lo, hi in tx.masked_pairs if d not in axes]
    if len(kept) == len(tx.masked_pairs):
        return op
    i64, fill = IntegerType.get_signless(64), op.opview.dyn_pad
    with InsertionPoint(op):
        new = restated(op, operands={
            "bounds": [v for _, lo, hi in kept for v in (lo, hi)],
            "dyn_pad": [fill] if kept and fill is not None else []}, attributes={
            "bounded_dims": ArrayAttr.get([IntegerAttr.get(i64, d) for d, _, _ in kept]) if kept else None,
            **({} if kept else {"pad": None})})
    op.erase()
    return new


def _delinearized_contiguous_ranges(cut, shape, stride):
    """{delinearized axis: its contiguous_ranges} for a transfer of tile `shape` whose `delinearize` is
    {axis: Digits}."""
    return {d: contiguous_ranges(basis, shape[d], stride[d]) for d, basis in sorted(cut.items())}


def _split_delinearized(tx, dims):
    """One transfer per combination of the delinearized axes' contiguous ranges, each moving that subview of the
    tile; a static bounds on a delinearized axis narrows every subview to it, and an MVIN
    fills what it leaves (_pad_chunks). An MVIN's are each waited for alone."""
    from mlir.ir import InsertionPoint
    if tx.subtile is not None:
        raise NotImplementedError(
            f"a cut tile that is also sub-tiled: a piece's box names tile rows and the "
            f"subtile restarts them: {tx.op}")
    bounds = _static_bounds(tx)
    by_axis = _delinearized_contiguous_ranges(tx.delinearize, tx.tile_shape, tx.dram_strides)
    axes, ranges = list(by_axis), list(by_axis.values())
    load = is_load(tx.op)
    whole = math.prod(n if load or d not in bounds else bounds[d][1] - bounds[d][0]
                      for d, n in enumerate(moved_shape(tx.op)))
    chunks = []
    with InsertionPoint(tx.op):
        for combo in itertools.product(*ranges):
            subview = {d: _meet((start, start + count), bounds.get(d))
                   for d, (start, count, _) in zip(axes, combo)}
            if any(lo >= hi for lo, hi in subview.values()):
                continue
            origin = sum(delta for _, _, delta in combo) + sum(
                lo * tx.dram_strides[d] for d, (lo, _) in subview.items())
            dram_offset = _plus(tx.dram_offset, origin) if origin else tx.dram_offset
            chunks.append(_chunk_of(tx, subview, dram_offset, set(bounds)))
        if load:
            for subview, d in _pad_chunks(bounds, tx.tile_shape):
                chunks.append(_chunk_of(tx, subview, tx.dram_offset, set(bounds) - {d}))
    moved = sum(math.prod(moved_shape(o)) for o in chunks)
    if moved != whole:
        raise NotImplementedError(
            f"the pieces of this cut move {moved} elements and the transfer {whole}, so the "
            f"wait on its semaphore would count neither: {tx.op}")
    tx.op.erase()
    if load:
        place_waits.wait_for_each(chunks, whole)


def _static_bounds(tx):
    """{delinearized axis: its bounds' [lo, hi) held to the axis}, refusing bounds a runtime value bounds."""
    from ....support.ir_utils import const_int
    out = {}
    for d, lo, hi in tx.masked_pairs:
        if d not in tx.delinearize:
            continue
        lo, hi = const_int(lo), const_int(hi)
        if lo is None or hi is None:
            raise NotImplementedError(
                f"axis {d} is cut and clamped by a runtime bound: a piece's box is static, so "
                f"no box can be met with that clamp: {tx.op}")
        lo = min(max(lo, 0), tx.tile_shape[d])
        out[d] = (lo, max(min(hi, tx.tile_shape[d]), lo))
    return out


def _meet(run, bounds):
    return run if bounds is None else (max(run[0], bounds[0]), min(run[1], bounds[1]))


def _pad_chunks(bounds, shape):
    """(subview, axis) of each MVIN chunk that takes only the pad: per bounded delinearized axis in turn, each
    range of it outside its bounds, the axes before it held to their bounds, so the subviews partition."""
    out, before = [], {}
    for d in sorted(bounds):
        lo, hi = bounds[d]
        for gap in ((0, lo), (hi, shape[d])):
            if gap[0] < gap[1] and all(a < b for a, b in before.values()):
                out.append(({**before, d: gap}, d))
        before[d] = (lo, hi)
    return out


def _chunk_of(tx, subview, dram_offset, unclamp):
    """One chunk of `tx` at the insertion point moving `subview` from `dram_offset`, without the bounds
    of `unclamp`."""
    from mlir.ir import ArrayAttr, DenseI64ArrayAttr
    chunk = tx.op.clone()
    del chunk.attributes["delinearize"]
    chunk.attributes["subview"] = ArrayAttr.get(
        [DenseI64ArrayAttr.get(list(subview.get(d, ()))) for d in range(max(tx.scratchpad_rank, 1))])
    chunk.operands[operand_number(chunk, "dram_offset")] = dram_offset
    return _without_bounds(chunk, tx, unclamp)


def _plus(index, c):
    from mlir.ir import AffineConstantExpr, AffineExpr, AffineMap, AffineMapAttr, IndexType, Operation
    expr = AffineExpr.get_dim(0) + AffineConstantExpr.get(c)
    return Operation.create(
        "affine.apply", results=[IndexType.get()], operands=[index],
        attributes={"map": AffineMapAttr.get(AffineMap.get(1, 0, [expr]))}).results[0]


class DescriptorCannotState(NotImplementedError, Refusal):
    """No fold or peel states the tile in the descriptor's dims."""
    reason = Reason.DESCRIPTOR_CANNOT_STATE


def choose_fit(tx, dims):
    """The fit issuing fewest DMAs -- its loop trips times the chunks its cut splits into -- then
    walking fewest loops, then peeling the outermost axes."""
    fits, why = candidate_fits(tx, dims)
    if not fits:
        raise DescriptorCannotState(
            f"no fold or peel states this rank-{tx.scratchpad_rank} tile {tx.tile_shape} in "
            f"{dims} descriptor dims: {'; '.join(dict.fromkeys(why))}: {tx.op}")
    return min(fits, key=lambda f: (f.dmas, len(f.peeled), f.peeled))


def candidate_fits(tx, dims):
    """Every (peeled axes, chunk axes as groups of tile axes) a descriptor states and every per-axis
    attribute survives, and why each other peel is not one. Lane axis 0 is never peeled nor grouped."""
    movable = [d for d in tx.eff if d != 0]
    fits, why = [], []
    for n in range(len(movable) + 1):
        for peeled in itertools.combinations(movable, n):
            try:
                _refuse(tx, peeled)
                groups = _groups(tx, peeled, dims)
                _steps_in_the_bank(tx, peeled, groups)
                chunks = _chunks_of(tx, groups, renumbered_per_axis(tx.op, groups, tx.tile_shape))
            except NotImplementedError as e:
                why.append(str(e))
                continue
            fits.append(Fit(peeled, groups,
                            math.prod(tx.tile_shape[d] for d in peeled) * chunks))
    return fits, why


def _steps_in_the_bank(tx, peeled, groups):
    """What a trip of each peeled axis adds to the chunk's scratchpad index, which counts steps of the chunk's innermost
    axis; refused where that is no whole number of them."""
    if not peeled:
        return []
    inner = next((d for d in reversed(groups[-1]) if tx.tile_shape[d] != 1), groups[-1][0])
    unit = tx.tile_stride[inner] or 1
    if any(tx.tile_stride[d] % unit for d in peeled):
        raise NotImplementedError(f"peeling {list(peeled)} leaves an innermost axis of stride {unit}, which their "
                                  f"steps are no multiple of")
    return [tx.tile_stride[d] // unit for d in peeled]


def _chunks_of(tx, groups, attrs):
    """How many chunks the cut of the fit's one transfer, restated in `attrs`, splits it into."""
    from mlir.ir import ArrayAttr
    from ....dialect.pytorchsim import delinearization_basis
    if attrs.get("delinearize") is None:
        return 1
    shape = [math.prod(tx.tile_shape[d] for d in g) for g in groups]
    stride = int_array(attrs["dram_strides"])
    cut = {k: delinearization_basis(int_array(a)) for k, a in enumerate(ArrayAttr(attrs["delinearize"]))
           if len(int_array(a))}
    return math.prod(len(r) for r in _delinearized_contiguous_ranges(cut, shape, stride).values())


def _named_axes(tx):
    named = {d for d, _lo, _hi in tx.masked_pairs} | {d for d, _v in tx.dyn_strides}
    named |= set(tx.subview or ())
    return named | ({tx.gather_axis} if tx.gather_axis is not None else set())


def _groups(tx, peeled, dims):
    shape, named = tx.tile_shape, _named_axes(tx)
    if peeled:
        kept = [d for d in range(tx.scratchpad_rank)
                if d not in peeled and (d == 0 or shape[d] != 1 or d in named)]
        groups = ([[d] for d in kept] if len(kept) <= dims
                  else _merge(tx, [[d] for d in kept], named))
    else:
        groups = _squeeze(shape, named)
        if len(groups) > dims:
            groups = _merge(tx, groups, named)
    if len(groups) > dims:
        raise NotImplementedError(
            f"{'peeling ' + str(list(peeled)) if peeled else 'with no peel, folding'} leaves "
            f"{len(groups)} axes")
    return groups


def _squeeze(shape, named):
    """Each size-1 axis no attribute names joins the next axis that moves or is named (trailing
    ones the last); axis 0 stands alone, and no two named axes share a group."""
    groups, pending = [[0]], []
    for d in range(1, len(shape)):
        if shape[d] == 1 and d not in named:
            pending.append(d)
        else:
            groups.append(pending + [d])
            pending = []
    groups[-1] += pending
    return groups


def _merge(tx, groups, named):
    """Adjacent groups whose moving axes are contiguous in both DRAM and the bank, as one."""
    if tx.subtile is not None:
        return groups
    shape, dram, tile = tx.tile_shape, tx.dram_strides, tx.tile_stride

    def inner(g):
        return next((d for d in reversed(g) if shape[d] != 1), g[0])

    out = [list(groups[0])]
    for g in groups[1:]:
        p, i = inner(out[-1]), inner(g)
        if (len(out) > 1 and not (named & {p, i}) and shape[p] != 1 and shape[i] != 1
                and dram[p] == dram[i] * shape[i] and tile[p] == tile[i] * shape[i]):
            out[-1] += g
        else:
            out.append(list(g))
    return out


def _refuse(tx, peeled):
    """The peels a chunk cannot state."""
    from mlir.ir import ShapedType
    if not peeled:
        return
    if tx.uniform:
        raise NotImplementedError(
            "a uniform tile's transfer is not cut into pieces here: no kernel reaches such a peel, "
            "so what QEMU answers for one is unchecked")
    so = strides_and_offset(tx.sram_ty)
    dyn = ShapedType.get_dynamic_stride_or_offset()
    if so is None or dyn in so[0] or so[1] == dyn:
        raise NotImplementedError(
            f"a peeled tile whose scratchpad type states no static strides: a piece's subview "
            f"has nothing to say where its elements are: {tx.sram_ty}")
    if any(d in peeled for d, _lo, _hi in tx.masked_pairs):
        raise NotImplementedError(f"masked-DMA clamp on peeled axis {list(peeled)}")
    if set(tx.subview or ()) & set(peeled):
        raise NotImplementedError(f"piece box on peeled axis {list(peeled)}")
    if any(d in peeled for d, _v in tx.dyn_strides):
        raise NotImplementedError(f"runtime stride on peeled axis {list(peeled)}")
    if tx.delinearize and set(tx.delinearize) & set(peeled):
        raise NotImplementedError(
            f"cut axis {sorted(set(tx.delinearize) & set(peeled))} peeled: a loop steps DRAM by "
            f"dram_strides per trip, and the digits of a cut axis do not step it affinely")
    if tx.gather_axis in peeled:
        raise NotImplementedError(
            f"the index buffer holds one entry per position on axis {tx.gather_axis}, which "
            f"peeling {list(peeled)} walks in a loop, so the coordinate the DMA reads "
            f"restarts")
    if tx.indirect and tx.gather_axis is None:
        raise NotImplementedError(
            "an indirect transfer with no gather_dim (masked, or its index computed) reads a "
            "tile-shaped index buffer from the start, and every piece of a peel would read the "
            "first piece's indices")


def _apply(tx, fit):
    from mlir.dialects import affine
    from mlir.ir import InsertionPoint
    ip = InsertionPoint(tx.op)
    ivs = []
    for d in fit.peeled:
        loop = affine.AffineForOp(0, tx.tile_shape[d], 1, ip=ip)
        ivs.append(loop.induction_variable)
        with InsertionPoint(loop.body):
            affine.AffineYieldOp([])
        ip = InsertionPoint.at_block_terminator(loop.body)
    with ip:
        chunk = _chunk(tx, fit, ivs)
    whole = math.prod(moved_shape(tx.op))
    chunks = math.prod(tx.tile_shape[d] for d in fit.peeled) * math.prod(moved_shape(chunk))
    if chunks != whole:
        raise NotImplementedError(
            f"the pieces of this fit move {chunks} elements and the transfer {whole}, so the "
            f"wait on its semaphore would count neither: {tx.op}")
    tx.op.erase()
    return chunk


def _chunk(tx, fit, ivs):
    """One transfer of the fit at the current insertion point: a view of the kept axes (a tile-shaped
    index buffer folded with it), the loops' offsets folded into both indices, and every per-axis
    attribute renumbered to the groups."""
    from mlir.ir import AffineExpr, AffineMap, AffineMapAttr, IndexType, MemRefType, Operation
    idx = IndexType.get()
    kept = [d for g in fit.groups for d in g]
    view = _subview(tx, kept) if fit.peeled else tx.sram
    at = {d: k for k, d in enumerate(kept)}
    moved = {}
    if any(len(g) > 1 for g in fit.groups):
        groups = [[at[d] for d in g] for g in fit.groups]
        view = _collapse(view, groups)
        if (tx.indirect and tx.gather_axis is None and not fit.peeled
                and list(MemRefType(tx.gather_indices.type).shape) == list(tx.tile_shape)):
            moved["gather_indices"] = _collapse(tx.gather_indices, groups)

    def offset(base, steps):
        expr = AffineExpr.get_dim(0)
        for k, s in enumerate(steps):
            expr = expr + AffineExpr.get_dim(k + 1) * s
        return Operation.create(
            "affine.apply", results=[idx], operands=[base, *ivs],
            attributes={"map": AffineMapAttr.get(AffineMap.get(len(steps) + 1, 0, [expr]))}
        ).results[0]

    moved["sram"] = view
    if fit.peeled:
        moved["sram_offset"] = offset(tx.sram_offset, _steps_in_the_bank(tx, fit.peeled, fit.groups))
        moved["dram_offset"] = offset(tx.dram_offset, [tx.dram_strides[d] for d in fit.peeled])
    chunk = tx.op.clone()
    for name, v in moved.items():
        chunk.operands[operand_number(chunk, name)] = v
    renumber_per_axis(chunk, fit.groups, tx.tile_shape)
    return chunk


def _subview(tx, kept):
    from mlir.ir import DenseI32ArrayAttr, DenseI64ArrayAttr, MemRefType, Operation, StridedLayoutAttr
    rank = tx.scratchpad_rank
    strides, off = strides_and_offset(tx.sram_ty)
    ty = MemRefType.get([tx.tile_shape[d] for d in kept], tx.elem,
                        layout=StridedLayoutAttr.get(off, [strides[d] for d in kept]),
                        memory_space=tx.space)
    return Operation.create(
        "memref.subview", results=[ty], operands=[tx.sram],
        attributes={"static_offsets": DenseI64ArrayAttr.get([0] * rank),
                    "static_sizes": DenseI64ArrayAttr.get(
                        [tx.tile_shape[d] if d in kept else 1 for d in range(rank)]),
                    "static_strides": DenseI64ArrayAttr.get([1] * rank),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([1, 0, 0, 0])}).results[0]


def _collapse(view, groups):
    from mlir.ir import ArrayAttr, IntegerAttr, IntegerType, MemRefType, Operation, StridedLayoutAttr
    i64 = IntegerType.get_signless(64)
    ty = MemRefType(view.type)
    shape = list(ty.shape)
    target = [math.prod(shape[d] for d in g) for g in groups]
    try:
        StridedLayoutAttr(ty.layout)
        strided = True
    except (TypeError, ValueError):
        strided = False
    if strided:
        strides, off = strides_and_offset(ty)
        layout = StridedLayoutAttr.get(
            off, [strides[next((d for d in reversed(g) if shape[d] != 1), g[0])] for g in groups])
        out = MemRefType.get(target, ty.element_type, layout=layout, memory_space=ty.memory_space)
    else:
        out = MemRefType.get(target, ty.element_type, memory_space=ty.memory_space)
    return Operation.create(
        "memref.collapse_shape", results=[out], operands=[view],
        attributes={"reassociation": ArrayAttr.get(
            [ArrayAttr.get([IntegerAttr.get(i64, d) for d in g]) for g in groups])}).results[0]
