"""descriptor: what a pytorchsim.transfer (or the togsim.transfer record of it) states that a DMA descriptor has to fit, read once for
the pass that fits it (legalize-transfers) and the pass that writes it (tpu-lower-transfer)."""

from collections import namedtuple

from ...dialect.pytorchsim import Direction, delinearized_offset, direction_of, tile_shape, walked_shape
from .bank_layout import bank_block_strides, bank_strides, in_scratchpad, is_uniform, row_major, why_no_lane_axis
from .ir_utils import elem_bytes, int_array, strides_and_offset


class TransferFacts:
    """A transfer's operands and per-axis attributes, as the descriptor will need them."""

    def __init__(self, op):
        from mlir.ir import IntegerAttr, MemRefType
        from ...dialect.pytorchsim import DRAM_ARG_POINTER_TILE
        self.op = op
        tx = op.opview
        self.dram, self.dram_offset = tx.dram, tx.dram_offset
        self.sram, self.sram_offset = tx.sram, tx.sram_offset
        self.gather_indices = tx.gather_indices
        self.indirect = self.gather_indices is not None
        if not in_scratchpad(self.sram.type):
            raise RuntimeError(
                f"the transfer's scratchpad side has no recorded lane axis, and "
                f"this pass does not decide layouts: {why_no_lane_axis(self.sram)}: {op}")
        self.uniform = is_uniform(self.sram)
        self.dram_bound = tx.dram_bound
        self.pointer_tile = (IntegerAttr(tx.dram_arg).value
                             == DRAM_ARG_POINTER_TILE)
        self.delinearize = read_delinearization(op)
        self.subview = read_subview(op)
        self.gather_axis = (None if tx.gather_dim is None
                            else IntegerAttr(tx.gather_dim).value)
        self.dram_strides = int_array(tx.dram_strides)
        self.subtile = (None if tx.chunk_sizes is None
                        else int_array(tx.chunk_sizes))
        masked = [] if tx.bounded_dims is None else int_array(tx.bounded_dims)
        bounds = list(tx.bounds)
        self.masked_pairs = [(a, bounds[2 * i], bounds[2 * i + 1])
                             for i, a in enumerate(masked)]
        self.pad = (0 if tx.bounded_dims is None
                            else IntegerAttr(tx.pad).value)
        self.dyn_pad = tx.dyn_pad
        strided = ([] if tx.dyn_stride_axes is None
                   else int_array(tx.dyn_stride_axes))
        self.dyn_strides = list(zip(strided, tx.dyn_strides))
        self.dyn_ostride = tx.dyn_offset_stride
        self.sram_ty = MemRefType(self.sram.type)
        self.elem = self.sram_ty.element_type
        self.space = self.sram_ty.memory_space
        self.bytes = elem_bytes(self.elem)
        self.dram_ty = MemRefType(self.dram.type)
        self.scratchpad_rank = self.sram_ty.rank
        self.tile_shape = tile_shape(self.sram.type)
        self.tile_stride = bank_strides(self.sram) if self.scratchpad_rank else [1]
        self.eff = [i for i, e in enumerate(self.tile_shape) if e > 1]


def read_subview(op):
    """The transfer's `subview`, as {tile axis: (lo, hi)}; None when it moves its whole tile."""
    box = op.opview.subview
    if box is None:
        return None
    out = {d: tuple(int_array(a)) for d, a in enumerate(box) if len(int_array(a))}
    return out or None


def read_delinearization(op):
    """The transfer's `delinearize`, as {tile axis: its Digits, outer to inner}; None when no axis is cut."""
    from ...dialect.pytorchsim import delinearization_basis
    cut = op.opview.cut
    if cut is None:
        return None
    out = {d: delinearization_basis(int_array(a)) for d, a in enumerate(cut) if len(int_array(a))}
    return out or None


def contiguous_ranges(digits, n, stride):
    """(start, count, DRAM delta) of each contiguous range an axis of size `n` cut into `digits` splits into --
    one per value of its outer basis elements, split again where the inner one wraps -- the DRAM a descriptor
    walking the whole axis at `stride` from dram_offset + delta reads at the contiguous range's coordinates."""
    inner = digits[-1]
    block = inner.radix or n
    wrap = (lambda j: (inner.phase + j * inner.stride) // inner.modulus) if inner.modulus else (
        lambda j: 0)
    ranges = []
    for s in range(0, n, block):
        count, p0 = min(block, n - s), 0
        for p in range(1, count + 1):
            if p == count or wrap(p) != wrap(p0):
                ranges.append((s + p0, p - p0, delinearized_offset(digits, s + p0) - (s + p0) * stride))
                p0 = p
    return ranges


def is_pad_chunk(transfer):
    """Whether `transfer` is a chunk whose subview lies on an axis its bounds still masks: it moves no DRAM element
    and writes only its pad, so the MVIN empties a descriptor dim and the TOG moves nothing."""
    subview = read_subview(transfer.operation)
    return bool(subview) and any(a in subview for a in get_bounded_dims(transfer))


def get_bounded_dims(transfer):
    """The axes `transfer`'s bounds mask, in its bounds' order."""
    from mlir.ir import IntegerAttr
    tx = transfer.operation.opview
    return [IntegerAttr(a).value for a in tx.bounded_dims] if tx.bounded_dims is not None else []


def run_time_sized_axes(transfer, dims, lead):
    """The bounded dims the TOG's DMA sizes from its bounds, its descriptor walking `dims` after `lead` pads, a
    gather's as a plain transfer's; none of a fill chunk, nor of an async load a barrier outside its
    block follows by bounds defined inside that block (the barrier could not test what ran)."""
    from ...dialect.pytorchsim import is_async, is_load, moved_shape
    tx, o = transfer.operation.opview, transfer.operation
    masked, bounds, moved = get_bounded_dims(transfer), list(tx.bounds), moved_shape(o)
    if not masked or is_pad_chunk(o) or any(dims[lead + a] != moved[a] for a in masked):
        return []
    if is_load(o) and is_async(o) and not all(_reaches_waits(bounds[2 * i + k], tx.semaphore, o)
                                              for i in range(len(masked)) for k in (0, 1)):
        return []
    return masked


def _reaches_waits(value, semaphore, load):
    """Whether `value` is a constant or sits in a block holding `load`'s every user of `semaphore` outside `load`'s
    own block, so a barrier there may recompute what `load` ran from it."""
    from .ir_utils import const_int
    if const_int(value) is not None:
        return True
    owner = value.owner
    home = owner if hasattr(owner, "operations") else owner.operation.block
    outside = [u.owner.operation.block for u in semaphore.uses if u.owner.operation.block != load.block]
    return not outside or (home != load.block and all(block_within(b, home) for b in outside))


def block_within(block, home):
    """Whether `block` is `home` or sits inside an op of `home`."""
    while block is not None:
        if block == home:
            return True
        op = block.owner.operation
        block = op.block if op.parent is not None else None
    return False


DMA_DIMS = 4
LANE_STRIDE = 1

Desc4 = namedtuple("Desc4", "expand shape dram spad vsa lo hi skip")


class Walk(TransferFacts):
    """A transfer as the DMA's descriptor walks it: the descriptor's four dims, the lane axis, the subview and the
    skipped axes, read from what the transfer (or its togsim.transfer record) states."""

    def __init__(self, op, vectorlane):
        super().__init__(op)
        self.vectorlane = vectorlane
        self.skip_axes = tuple(sorted(self.subview)) if self.subview else ()
        in_subview = set(self.subview or ())
        self.fill_only = is_pad_chunk(op)
        self.masked_pairs = [p for p in self.masked_pairs if p[0] not in in_subview]

    def four_dims(self, cfg_shape, dram_strides, scratchpad_strides, subview, skip_axes,
                   subtile_shape):
        expand = DMA_DIMS - len(cfg_shape)
        shape4 = [1] * expand + list(cfg_shape)
        dram4 = [0] * expand + list(dram_strides)
        scratchpad4 = [0] * expand + list(scratchpad_strides)
        vsa = lane_dim(self, shape4, dram4, scratchpad4, expand)
        lo4 = hi4 = None
        if subview:
            if subtile_shape is not None:
                raise NotImplementedError(
                    f"a wrapped tile that is also sub-tiled: the descriptor "
                    f"describes the subtile and the box names tile rows: "
                    f"{self.op}")
            lo4, hi4 = [0] * DMA_DIMS, list(shape4)
            for d, (lo, hi) in subview.items():
                lo4[expand + d], hi4[expand + d] = lo, hi
            if self.fill_only:
                empty = empty_dim(skip_axes, self.masked_pairs, expand, self.op)
                lo4[empty] = hi4[empty] = 0
        return Desc4(expand, shape4, dram4, scratchpad4, vsa,
                      lo4, hi4, sum(1 << (expand + d) for d in skip_axes))


def descriptor_depth(shape4, scratchpad4, vsa, lanes):
    """How many elements of one lane's bank, from the spad address on, the DMA walks for a
    descriptor of `shape4` and `scratchpad4` that spreads dim `vsa` over `lanes`."""
    outer, block = bank_block_strides(shape4, scratchpad4, vsa, lanes)
    dims = [LANE_STRIDE if i == vsa else d for i, d in enumerate(shape4)]
    last = block[vsa] * LANE_STRIDE * (outer - 1)
    return last + sum(b * (d - 1) for b, d in zip(block, dims)) + 1


def index_lanes(tx):
    """How many lanes hold a gather's index buffer, as the descriptor names them."""
    from mlir.ir import MemRefType
    if is_uniform(tx.gather_indices):
        return 1
    return min(MemRefType(tx.gather_indices.type).shape[0], tx.vectorlane)


def direct(tx):
    """The descriptor a direct transfer `tx` packs and the sram indices (an int, or tx's index
    value) its address is taken at: the one statement of both, emitted by _build_direct and walked
    by sram_footprints."""
    d4 = tx.four_dims(walked_shape(tx.op), tx.dram_strides, tx.tile_stride,
                       tx.subview, tx.skip_axes, tx.subtile)
    return d4, ([0] * (tx.scratchpad_rank - 1) + [tx.sram_offset] if tx.scratchpad_rank else [])


def empty_dim(skip_axes, masked_pairs, expand, op):
    """A descriptor dim no skip and no runtime bounds names: an empty [0, 0) there puts every element
    outside the subview but inside the skipped axes' subviews, which an MVIN fills (dma.hpp)."""
    named = {expand + d for d in skip_axes} | {expand + d for d, _lo, _hi in masked_pairs}
    for d in range(DMA_DIMS):
        if d not in named:
            return d
    raise NotImplementedError(
        f"a fill piece needs a descriptor dim no skip and no runtime clamp names, to be empty "
        f"on, and every dim is named: {op}")


def lane_dim(tx, shape4, dram4, scratchpad4, expand):
    """The dim the lanes ride: a spread side's axis 0; a uniform side's free size-1 dim, which an
    MVIN widens in place to every lane at DRAM stride 0 and a scratchpad stride no other dim exceeds, so
    each bank gets the whole tile and dma.hpp rescales no block stride; an MVOUT reads lane 0 alone."""
    if not tx.uniform:
        return expand
    named = ({expand + d for d in (tx.subview or {})} | {expand + d for d in tx.skip_axes}
             | {expand + d for d, _lo, _hi in tx.masked_pairs}
             | {expand + d for d, _v in tx.dyn_strides}
             | ({expand + tx.gather_axis} if tx.indirect and tx.gather_axis is not None else set()))
    slot = one_lane_slot(shape4, named, tx.op)
    assert slot not in named, (slot, named)
    if direction_of(tx.op) != Direction.load:
        return slot
    shape4[slot], dram4[slot], scratchpad4[slot] = tx.vectorlane, 0, max(scratchpad4)
    return slot


def one_lane_slot(shape4, named, op):
    """The first size-1 dim of `shape4` no runtime field or subview names, refused by name if none is."""
    for d, size in enumerate(shape4):
        if size == 1 and d not in named:
            return d
    raise NotImplementedError(
        f"this tile sits in one bank, but its descriptor {shape4} has no extent-1 dim that a box, "
        f"a clamp, a runtime stride, a skip or a gather leaves free (named: {sorted(named)}), so "
        f"there is no dim to name as the lane axis -- for an MVIN, none to spread its copies over "
        f"every lane: {op}")


def elem_offset(mtype, indices):
    """(the offset `mtype` states, [(index, its row-major stride)] of each index that moves it) of
    the element `indices` name: where a DMA end's address is taken. None when no offset is stated."""
    from mlir.ir import ShapedType
    so = strides_and_offset(mtype)
    if so is None or so[1] == ShapedType.get_dynamic_stride_or_offset():
        return None
    return so[1], [(i, st) for i, st in zip(indices, row_major(list(mtype.shape))) if st != 0]


def sram_footprints(op, vectorlane, interval_of):
    """(memref, [lo, hi) of its elements from its buffer's start, or None) of each scratchpad side
    the descriptor `_build_direct` writes for transfer `op` reaches in one lane, the DMA's own walk
    (dma.hpp): the tile from its address, and a gather's index buffer; a cut's subview only narrows it."""
    tx = Walk(op, vectorlane)
    if len(walked_shape(op)) > DMA_DIMS:
        return [(tx.sram, None)] + ([(tx.gather_indices, None)] if tx.indirect else [])
    d4, sidx = direct(tx)
    depth = descriptor_depth(d4.shape, d4.spad, d4.vsa, vectorlane)
    at = elem_offset(tx.sram_ty, sidx)
    reach = None if at is None else [(i, i) if isinstance(i, int) else interval_of(i)
                                     for i, _ in at[1]]
    out = [(tx.sram, None if reach is None or None in reach else (
        at[0] + sum(min(a * s, b * s) for (a, b), (_, s) in zip(reach, at[1])),
        at[0] + sum(max(a * s, b * s) for (a, b), (_, s) in zip(reach, at[1])) + depth))]
    if tx.indirect:
        axis = None if tx.gather_axis is None else d4.expand + tx.gather_axis
        rows = depth if axis is None else (d4.shape[axis] - 1) // index_lanes(tx) + 1
        out.append((tx.gather_indices, (0, rows)))
    return out
