"""togsim-lower-transfers: each togsim.transfer as a togsim.dma, with its buffers, live subview and gather
position; a transfer of an on-chip argument is left out. The transfers stay, each with the code it holds, for
togsim-eliminate-dead-code to erase."""
import json

from ...contract.stop import Reason, Refused
from ...dialect.pytorchsim import RECORD_TRANSFER, is_load, moved_shape
from ...support.descriptor import get_bounded_dims, is_pad_chunk, read_subview, run_time_sized_axes
from ...support.ir_utils import const_int
from . import dependence_analysis as dep
from ...dialect import togsim as ts
from ...support.ir_utils import attr_int, i32, i64_array, str_attr, walk_ops
from ...support.vcix import i64
from .tog_builder import _collect_dma_nodes, _find_kernel, _is_block_arg, ir

TRANSFER = RECORD_TRANSFER


def _arg_id_of(base_addr):
    s = str(base_addr)
    return int(s[3:]) if s.startswith("arg") and s[3:].lstrip("-").isdigit() else -1


class _Live:
    """What a masked transfer's DMA moves: its run-time sized dims [(Desc dim, size)] and its DRAM start; of a
    gather or scatter `first` too, the tile's start entry on each Desc dim (togsim::Offsets.from; None: the corner)."""

    def __init__(self, extents, start, first=None):
        self.extents, self.start, self.first = extents, start, first


def _build_live_subviews(block, dma_by_op):
    """{transfer: _Live} of each transfer whose bounds its DMA states (run_time_sized_axes): the bounds'
    [low, high) held to the tile, which may be empty, and the start moved to its low corner; a fill chunk's
    subview is empty."""
    out = {}
    for op in list(walk_ops(block)):
        node = dma_by_op.get(op.operation)
        if op.operation.name != TRANSFER or node is None:
            continue
        if is_pad_chunk(op):
            with ir.InsertionPoint(op), ir.Location.unknown():
                out[op.operation] = _build_empty(op.operation.opview, node)
            continue
        axes = run_time_sized_axes(op, node.tile_size, node.lead)
        _refuse_unsized_low(op, axes)
        if axes:
            with ir.InsertionPoint(op), ir.Location.unknown():
                out[op.operation] = _build_live(op.operation.opview, node, axes)
    return out


def _refuse_unsized_low(op, axes):
    """A masked axis the DMA does not size starts at the unmasked index, so its bounds' low must be <= 0."""
    tx, masked = op.operation.opview, get_bounded_dims(op.operation)
    bounds = list(tx.bounds)
    for i, a in enumerate(masked):
        low = const_int(bounds[2 * i]) if 2 * i < len(bounds) else None
        if a not in axes and (low is None or low > 0):
            raise Refused(Reason.TOG_MASK_START,
                          f"the TOG DMA moves masked axis {a} from its unmasked start, and the clamp's low "
                          f"{'is known only at run time' if low is None else f'is {low}'}: it would read "
                          f"elements the kernel masks off ({str(op.operation).splitlines()[0][:160]})")


def _build_empty(tx, node):
    """A fill chunk's live subview: size 0 on each masked axis its subview lies on, so the DMA never runs."""
    subview = read_subview(tx.operation)
    return _Live([(node.lead + a, _build_constant(0)) for a in get_bounded_dims(tx.operation) if a in subview],
                 tx.dram_offset)


def _build_live(tx, node, axes):
    """Per masked axis, size min(high, tile) - max(low, 0) and the tile's start max(low, 0): a DRAM start shift by
    its stride, or on a gather or scatter, whose positions hold every stride, Offsets.from on that dim, no shift."""
    bounds, masked = list(tx.bounds), get_bounded_dims(tx.operation)
    extents, shift, first = [], 0, [0] * len(node.tile_size)
    for axis in axes:
        d, i = node.lead + axis, masked.index(axis)
        low = _build_max(bounds[2 * i], 0)
        extents.append((d, _build_constant(_build_sub(_build_min(bounds[2 * i + 1], node.tile_size[d]), low))))
        if tx.gather_indices is not None:
            first[d] = low
        else:
            shift = _build_add(shift, _build_mul(low, node.tile_stride[d]))
    start = _build_constant(_build_add(tx.dram_offset, shift))
    if all(isinstance(f, int) and f == 0 for f in first):
        return _Live(extents, start)
    return _Live(extents, start, [_build_constant(f) for f in first])


def _build_max(v, k):
    if _get_int(v) is not None:
        return max(_get_int(v), k)
    from mlir.dialects import arith
    return arith.MaxSIOp(v, _build_constant(k)).result


def _build_min(v, k):
    if _get_int(v) is not None:
        return min(_get_int(v), k)
    from mlir.dialects import arith
    return arith.MinSIOp(v, _build_constant(k)).result


def _build_sub(a, b):
    if _get_int(a) is not None and _get_int(b) is not None:
        return _get_int(a) - _get_int(b)
    from mlir.dialects import arith
    return arith.SubIOp(_build_constant(a), _build_constant(b)).result


def _build_add(a, b):
    if _get_int(a) is not None and _get_int(b) is not None:
        return _get_int(a) + _get_int(b)
    if _get_int(a) == 0 or _get_int(b) == 0:
        return b if _get_int(a) == 0 else a
    from mlir.dialects import arith
    return arith.AddIOp(_build_constant(a), _build_constant(b)).result


def _build_mul(v, k):
    if _get_int(v) is not None or k == 0:
        return (_get_int(v) or 0) * k
    if k == 1:
        return v
    from mlir.dialects import arith
    return arith.MulIOp(v, _build_constant(k)).result


def _get_int(v):
    """`v` as an int: itself, or the index constant it is; None for a value only the run knows."""
    return v if isinstance(v, int) else const_int(v)


def _build_constant(v):
    """`v` as an index value: itself, or an arith.constant built for the int it is."""
    if not isinstance(v, int):
        return v
    from mlir.dialects import arith
    idx = ir.IndexType.get()
    return arith.ConstantOp(idx, ir.IntegerAttr.get(idx, v)).result


_FLOAT_ELEMS = ("f16", "bf16", "f32", "f64")


def _elem(dma_node):
    """The togsim.hpp element type a transfer moves: its float type by name, else the integer of
    its width (TOGSim reads only the width)."""
    if dma_node.element_type in _FLOAT_ELEMS:
        return dma_node.element_type
    if dma_node.element_size in (8, 16, 32, 64):
        return f"i{dma_node.element_size}"
    raise RuntimeError(f"a transfer of {dma_node.element_type} moves no byte-sized element, "
                       f"which a TOG cannot state")


def _build_dma(ctx, dma_node, dram_index, semaphore, read_bufs, write_bufs, extents=(), gather=None):
    op = dma_node.op
    attrs = {
        ts.ATTR_DIR: i32(ts.DIR_STORE if dma_node.is_write else ts.DIR_LOAD),
        ts.ATTR_DIMS: i64_array(dma_node.tile_size),
        ts.ATTR_STRIDES: i64_array(dma_node.tile_stride),
        ts.ATTR_ELEM: str_attr(_elem(dma_node)),
        ts.ATTR_IS_ASYNC: ir.BoolAttr.get(bool(dma_node.is_async)),
        ts.ATTR_ARG_ID: i32(_arg_id_of(dma_node.base_addr)),
        ts.ATTR_INDIRECT: i32(int(dma_node.indirect_mode)),
        "base": str_attr(dma_node.base_addr),
        ts.ATTR_READ_BUFS: i64_array(read_bufs),
        ts.ATTR_WRITE_BUFS: i64_array(write_bufs),
    }
    if extents:
        attrs[ts.ATTR_DYN_DIMS] = i64_array([a for a, _ in extents])
    tail = []
    if gather is not None:
        gid, at, gather_indices, first = gather
        first = list(first or ())
        attrs[ts.ATTR_GATHER] = i64_array([gid, len(at), len(first)])
        attrs[ts.ATTR_INDEX_BUF] = i64(gather_indices)
        tail = list(at) + first
    elif dma_node.indirect_mode:
        raise RuntimeError(f"an indirect transfer reaches the TOG with no index snapshot: {op}")
    ir.Operation.create(
        ts.DMA,
        results=[],
        operands=[dram_index, semaphore] + [e for _, e in extents] + tail,
        attributes=attrs,
        loc=ir.Location.unknown(ctx),
        ip=ir.InsertionPoint(op),
    )


def _transfer_fields(op):
    tx = op.operation.opview
    return {"dram": tx.dram, "dram_offset": tx.dram_offset, "sram": tx.sram,
            "sram_offset": tx.sram_offset, "semaphore": tx.semaphore,
            "offset": tx.gather_indices}


def _gather_axis(op, node, row_rank):
    """The Desc dim a gather's snapshot row runs along, after the descriptor's `lead` dims (a uniform
    load's lane copies repeat the row), or -1 for a row of every element, which no lane copy repeats."""
    tile = moved_shape(op.operation)
    if row_rank == 1:
        d = op.operation.opview.gather_dim
        d = ir.IntegerAttr(d).value if d is not None else next(
            (k for k, e in enumerate(tile) if e != 1), len(tile) - 1)
        return node.lead + d
    if node.lead:
        raise Refused(Reason.RUNTIME_ATTRIBUTE,
                      f"a gather of one index per element walked over {node.tile_size[:node.lead]} lane "
                      f"copies: its snapshot states one row for the whole walk ({op.operation})")
    return -1


_SCALE_CASTS = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui", "arith.trunci")


def _width(t):
    """The bits of integer or index type `t`: 64 for an index."""
    return 64 if isinstance(t, ir.IndexType) else ir.IntegerType(t).width


def _offset_stride_of(tx):
    """A gather's offset stride as the host states its positions with (kernel_object.GATHER_POSITIONS): the
    literal, or for one the run makes, where the host reads it -- the rank-0 runtime attribute ({attribute}) or the
    kernel's own argument ({arg}, its index among the kernel function's arguments; emit_tog names the scalar) --
    and the casts it goes through on the way, innermost first: ["trunc", n] keeps the low n bits signed,
    ["zext", n] reads the low n bits unsigned. Any other run-time offset stride is refused: the host knows no other
    value of the run."""
    if tx.dyn_offset_stride is None:
        return ir.IntegerAttr(tx.offset_stride).value
    v, casts = tx.dyn_offset_stride, []
    while True:
        if _is_block_arg(v) and _is_kernel_arg(v):
            w = _width(v.type)
            casts.append(["trunc", w] if w < 64 else None)
            return {"arg": ir.BlockArgument(v).arg_number, "casts": [c for c in reversed(casts) if c]}
        o = None if _is_block_arg(v) else v.owner
        if o is not None and o.name == "arith.constant":
            from ...contract.kernel_object import apply_casts
            return apply_casts(ir.IntegerAttr(o.attributes["value"]).value, casts[::-1])
        if o is not None and o.name == ts.ATTRIBUTE and not list(o.operands):
            w = _width(o.results[0].type)
            casts.append(["trunc", w] if w < 64 else None)
            return {"attribute": attr_int(o, "id"), "casts": [c for c in reversed(casts) if c]}
        if o is None or o.name not in _SCALE_CASTS:
            raise Refused(Reason.RUNTIME_ATTRIBUTE,
                          f"a gather's scale is a run-time value no scalar runtime attribute states through casts "
                          f"alone: {str(tx.operation).splitlines()[0][:160]}")
        src, dst = _width(o.operands[0].type), _width(o.results[0].type)
        if dst < src:
            casts.append(["trunc", dst])
        elif dst > src and o.name in ("arith.extui", "arith.index_castui"):
            casts.append(["zext", src])
        v = o.operands[0]


def _is_kernel_arg(v):
    """Whether block argument `v` is an argument of the kernel function itself (not of a loop or region in it)."""
    owner = ir.BlockArgument(v).owner.owner
    return owner is not None and owner.operation.name == "func.func"


def _build_one_dma(ctx, op, node, bufs, live, gathers=None, positions=None):
    f = _transfer_fields(op)
    scratchpad_id = bufs.of(dep.buffer_of(f["sram"]))
    read_bufs = [scratchpad_id] if node.is_write else []
    write_bufs = [] if node.is_write else [scratchpad_id]
    gather = None
    if f["offset"] is not None:
        off_id = bufs.of(dep.buffer_of(f["offset"]))
        if off_id not in read_bufs:
            read_bufs = read_bufs + [off_id]
        if op.operation not in (gathers or {}):
            raise RuntimeError(f"a gather has no index snapshot record of its index buffer before it: {op}")
        gid, at, rank = gathers[op.operation]
        axis = _gather_axis(op, node, rank - len(at))
        subview = live.get(op.operation)
        gather = (gid, at, off_id, None if subview is None else subview.first)
        if positions is not None:
            positions.append({"id": gid, "trips": len(at), "dims": list(node.tile_size),
                              "strides": list(node.tile_stride), "axis": axis,
                              "offset_stride": _offset_stride_of(op.operation.opview)})
    subview = live.get(op.operation)
    _build_dma(ctx, node, f["dram_offset"] if subview is None else subview.start, f["semaphore"], read_bufs, write_bufs,
              () if subview is None else subview.extents, gather)


def _on_chip_transfers(block, on_chip):
    """The transfers in `block` of an argument `on_chip` names."""
    return {o.operation for o in walk_ops(block) if o.operation.name == TRANSFER
            and ir.IntegerAttr(o.operation.attributes["dram_arg"]).value in on_chip}


def _stamp_positions(module, positions):
    """Each gather's positions entry onto the kernel as JSON (kernel_object.GATHER_POSITIONS; gathers sharing a
    record state one), and its attribute's rank the TOG declares: the trip dims, then the tile's dims."""
    if not positions:
        return
    attrs = _find_kernel(module).operation.attributes
    ranks = list(ir.DenseI32ArrayAttr(attrs[ts.ATTR_RUNTIME_ATTRIBUTES]))
    states = {}
    for p in positions:
        if states.setdefault(p["id"], p) != p:
            raise RuntimeError(f"runtime attribute {p['id']} snapshots the index of gathers that state different "
                               f"positions: {states[p['id']]} and {p}")
        ranks[p["id"]] = p["trips"] + len(p["dims"])
    positions = list(states.values())
    attrs[ts.ATTR_GATHER_POSITIONS] = str_attr(json.dumps(positions))
    attrs[ts.ATTR_RUNTIME_ATTRIBUTES] = ir.DenseI32ArrayAttr.get(ranks)


def run(module, state, **_):
    """Each transfer of `state.block` the TOG moves as its DMA (buffer ids numbered in walk order, after the
    computes'), the on-chip ones left out; the gathers' positions, the on-chip buffer ids and the buffer count
    stamped on the kernel."""
    block, ctx = state.block, module.context
    dma_by_op = _collect_dma_nodes(state.builder)
    live = _build_live_subviews(block, dma_by_op)
    left_out = _on_chip_transfers(block, state.on_chip)
    state.unsignalled = left_out | {o.operation for o in walk_ops(block)
                                    if o.operation.name == TRANSFER and is_pad_chunk(o)}
    positions = []
    for op in list(walk_ops(block)):
        if op.operation.name != TRANSFER:
            continue
        node = dma_by_op.get(op.operation)
        if node is None:
            continue
        if op.operation not in left_out:
            _build_one_dma(ctx, op, node, state.bufs, live, state.gathers, positions)
        state.originals.append(op)
    _stamp_positions(module, positions)
    chip = [o for o in left_out if is_load(o)]
    if chip:
        ids = sorted({state.bufs.of(dep.buffer_of(o.opview.sram)) for o in chip})
        _find_kernel(module).operation.attributes[ts.ATTR_ON_CHIP_BUFFERS] = ir.DenseI64ArrayAttr.get(ids)
    _find_kernel(module).operation.attributes[ts.ATTR_BUFFER_COUNT] = i64(len(state.bufs.names()))
