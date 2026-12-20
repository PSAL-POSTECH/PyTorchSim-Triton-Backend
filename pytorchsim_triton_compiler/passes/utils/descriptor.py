"""descriptor: what a pytorchsim.transfer (or the togsim.transfer record of it) states that a DMA descriptor has to fit, read once for
the pass that fits it (legalize-transfers) and the pass that writes it (tpu-lower-transfer)."""

from ...dialect.pytorchsim import delinearized_offset, tile_shape
from .bank_layout import bank_strides, in_scratchpad, is_uniform, why_no_lane_axis
from .ir_utils import elem_bytes, int_array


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
