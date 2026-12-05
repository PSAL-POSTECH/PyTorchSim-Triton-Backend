"""lower_dma: what the TPU's DMA descriptor states of a pytorchsim.transfer (the model's four dims, strides,
lane axis, box, skips, clamps, fill and index; Target.descriptor, walk, sram_footprints); codegen/riscv writes it."""

from collections import namedtuple

from ...dialect.pytorchsim import Direction, direction_of, walked_shape
from ...passes.utils.bank_layout import elem_offset, is_uniform
from ...passes.utils.descriptor import TransferFacts, is_fill_piece

DMA_DIMS = 4
VLANE_STRIDE = 1

_Desc4 = namedtuple("_Desc4", "expand shape dram spad vsa lo hi skip")


class _Tx(TransferFacts):

    def __init__(self, op, vectorlane):
        kind = direction_of(op)
        if kind not in (Direction.load, Direction.store):
            raise NotImplementedError(
                f"transfer carries direction={kind!r}, which the descriptor does not state: "
                f"a load and a store are the whole set")
        super().__init__(op)
        self.load = kind == Direction.load
        self.vectorlane = vectorlane
        self.box = self.piece_box
        self.skip_axes = tuple(sorted(self.box)) if self.box else ()
        boxed = set(self.box or ())
        self.fill_only = is_fill_piece(op)
        self.masked_pairs = [p for p in self.masked_pairs if p[0] not in boxed]

    def _four_dims(self, cfg_shape, dram_strides, spad_strides, box, skip_axes,
                   subtile_shape):
        expand = DMA_DIMS - len(cfg_shape)
        shape4 = [1] * expand + list(cfg_shape)
        dram4 = [0] * expand + list(dram_strides)
        spad4 = [0] * expand + list(spad_strides)
        vsa = _lane_dim(self, shape4, dram4, spad4, expand)
        lo4 = hi4 = None
        if box:
            if subtile_shape is not None:
                raise NotImplementedError(
                    f"a wrapped tile that is also sub-tiled: the descriptor "
                    f"describes the subtile and the box names tile rows: "
                    f"{self.op}")
            lo4, hi4 = [0] * DMA_DIMS, list(shape4)
            for d, (lo, hi) in box.items():
                lo4[expand + d], hi4[expand + d] = lo, hi
            if self.fill_only:
                empty = _empty_dim(skip_axes, self.masked_pairs, expand, self.op)
                lo4[empty] = hi4[empty] = 0
        return _Desc4(expand, shape4, dram4, spad4, vsa,
                      lo4, hi4, sum(1 << (expand + d) for d in skip_axes))


def sram_footprints(op, vectorlane, interval_of):
    """(memref, [lo, hi) of its elements from its buffer's start, or None) of each scratchpad side
    the descriptor of transfer `op` reaches in one lane, the DMA's own walk
    (dma.hpp): the tile from its address, and a gather's index buffer; a cut's box only narrows it."""
    tx = _Tx(op, vectorlane)
    if len(walked_shape(op)) > DMA_DIMS:
        return [(tx.sram, None)] + ([(tx.offset_buf, None)] if tx.indirect else [])
    d4, sidx = _direct(tx)
    depth = _descriptor_depth(d4.shape, d4.spad, d4.vsa, vectorlane)
    at = elem_offset(tx.sram_ty, sidx)
    reach = None if at is None else [(i, i) if isinstance(i, int) else interval_of(i)
                                     for i, _ in at[1]]
    out = [(tx.sram, None if reach is None or None in reach else (
        at[0] + sum(min(a * s, b * s) for (a, b), (_, s) in zip(reach, at[1])),
        at[0] + sum(max(a * s, b * s) for (a, b), (_, s) in zip(reach, at[1])) + depth))]
    if tx.indirect:
        axis = None if tx.gather_axis is None else d4.expand + tx.gather_axis
        rows = depth if axis is None else (d4.shape[axis] - 1) // _index_lanes(tx) + 1
        out.append((tx.offset_buf, (0, rows)))
    return out


def walk(op, vectorlane):
    """(dims, DRAM strides, lead) the descriptor of transfer `op` walks, its
    box narrowing them as moved_shape does, a uniform MVIN's lane copies included; leading extent-1
    pad dims are left out, and `lead` counts the pad dims kept ahead of the tile's axis 0."""
    tx = _Tx(op, vectorlane)
    if len(tx.tile_shape) > DMA_DIMS:
        _unfitted(tx)
    d4, _ = _direct(tx)
    shape = list(d4.shape)
    for d, (lo, hi) in (tx.box or {}).items():
        shape[d4.expand + d] = hi - lo
    start = next((i for i in range(d4.expand) if shape[i] != 1), d4.expand)
    return shape[start:], list(d4.dram[start:]), d4.expand - start


def _descriptor_depth(shape4, spad4, vsa, lanes):
    """How many elements of one lane's bank, from the spad address on, the DMA walks for a
    descriptor of `shape4` and `spad4` that spreads dim `vsa` over `lanes`."""
    outer = -(-shape4[vsa] // (VLANE_STRIDE * lanes))
    block = [s // shape4[vsa] * VLANE_STRIDE * outer if s > spad4[vsa] else s for s in spad4]
    dims = [VLANE_STRIDE if i == vsa else d for i, d in enumerate(shape4)]
    last = block[vsa] * VLANE_STRIDE * (outer - 1)
    return last + sum(b * (d - 1) for b, d in zip(block, dims)) + 1


def _index_lanes(tx):
    """How many lanes hold a gather's index buffer, as the descriptor names them."""
    from mlir.ir import MemRefType
    if is_uniform(tx.offset_buf):
        return 1
    return min(MemRefType(tx.offset_buf.type).shape[0], tx.vectorlane)


def _direct(tx):
    """The descriptor a direct transfer `tx` packs and the sram indices (an int, or tx's index
    value) its address is taken at: the one statement of both, read by Target.descriptor and walked
    by sram_footprints."""
    d4 = tx._four_dims(walked_shape(tx.op), tx.dram_stride, tx.tile_stride,
                       tx.box, tx.skip_axes, tx.subtile)
    return d4, ([0] * (tx.spad_rank - 1) + [tx.sram_idx] if tx.spad_rank else [])


def _empty_dim(skip_axes, masked_pairs, expand, op):
    """A descriptor dim no skip and no runtime clamp names: an empty [0, 0) there puts every element
    outside the box but inside the skipped axes' boxes, which an MVIN fills (dma.hpp)."""
    named = {expand + d for d in skip_axes} | {expand + d for d, _lo, _hi in masked_pairs}
    for d in range(DMA_DIMS):
        if d not in named:
            return d
    raise NotImplementedError(
        f"a fill piece needs a descriptor dim no skip and no runtime clamp names, to be empty "
        f"on, and every dim is named: {op}")


def _unfitted(tx):
    """A tile of more than four axes that pytorchsim-legalize-transfers left uncut."""
    raise RuntimeError(
        f"a transfer of rank {len(tx.tile_shape)} reached the DMA lowering: "
        f"pytorchsim-legalize-transfers runs before this pass and leaves every uncut "
        f"transfer at rank <= {DMA_DIMS}: {tx.op}")


def _lane_dim(tx, shape4, dram4, spad4, expand):
    """The dim the lanes ride: a spread side's axis 0; a uniform side's free extent-1 dim, which an
    MVIN widens in place to every lane at DRAM stride 0 and a spad stride no other dim exceeds, so
    each bank gets the whole tile and dma.hpp rescales no block stride; an MVOUT reads lane 0 alone."""
    if not tx.uniform:
        return expand
    named = ({expand + d for d in (tx.box or {})} | {expand + d for d in tx.skip_axes}
             | {expand + d for d, _lo, _hi in tx.masked_pairs}
             | {expand + d for d, _v in tx.dyn_strides}
             | ({expand + tx.gather_axis} if tx.indirect and tx.gather_axis is not None else set()))
    slot = _one_lane_slot(shape4, named, tx.op)
    assert slot not in named, (slot, named)
    if not tx.load:
        return slot
    shape4[slot], dram4[slot], spad4[slot] = tx.vectorlane, 0, max(spad4)
    return slot


def _one_lane_slot(shape4, named, op):
    """The first extent-1 dim of `shape4` no runtime field or box names, refused by name if none is."""
    for d, extent in enumerate(shape4):
        if extent == 1 and d not in named:
            return d
    raise NotImplementedError(
        f"this tile sits in one bank, but its descriptor {shape4} has no extent-1 dim that a box, "
        f"a clamp, a runtime stride, a skip or a gather leaves free (named: {sorted(named)}), so "
        f"there is no dim to name as the lane axis -- for an MVIN, none to spread its copies over "
        f"every lane: {op}")


def descriptor(op, vectorlane):
    """What the descriptor for transfer `op` states, as the targets.compiler Descriptor a
    codegen that moves the data itself reads: the same dims, strides, box, skips, clamps, fill and index."""
    from mlir.ir import IntegerAttr
    from ..compiler import Descriptor, Indirect
    tx = _Tx(op, vectorlane)
    d4, _ = _direct(tx)
    back = sum(lo * tx.dram_stride[d] for d, (lo, _hi) in (tx.box or {}).items())
    ind = None
    if tx.indirect:
        if tx.gather_axis is not None and tx.subtile is not None:
            raise NotImplementedError(f"the index buffer holds one entry per position on axis {tx.gather_axis}, "
                                      f"and the axis is sub-tiled: {op}")
        dim = 0 if tx.gather_axis is None else d4.expand + tx.gather_axis + 1
        ind = Indirect(tx.offset_buf, IntegerAttr(op.attributes["offset_stride"]).value, tx.dyn_ostride, dim,
                       _index_lanes(tx) if dim else 0)
    return Descriptor(
        load=tx.load, expand=d4.expand, shape=list(d4.shape), dram=list(d4.dram), spad=list(d4.spad),
        split=d4.vsa, lo=list(d4.lo or [0] * DMA_DIMS), hi=list(d4.hi or d4.shape), skip=d4.skip,
        element_bytes=tx.bytes, dram_ref=tx.dram, dram_idx=tx.dram_idx, back=back, sram=tx.sram,
        sram_idx=tx.sram_idx, masked=[(d4.expand + d, lo, hi) for d, lo, hi in tx.masked_pairs],
        dyn_strides=[(d4.expand + d, v) for d, v in tx.dyn_strides],
        fill=tx.masked_fill if tx.masked_pairs or tx.fill_only else 0, dyn_fill=tx.dyn_fill, indirect=ind,
        dram_bound=bool(tx.dram_bound), pointer_tile=tx.pointer_tile, lane_stride=VLANE_STRIDE)
