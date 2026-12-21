"""descriptor: what a pytorchsim.transfer states that a DMA descriptor has to fit, read once for
the pass that fits it (legalize-transfers) and the pass that writes it (convert-transfers-to-dma)."""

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
    """The masked axes the TOG's DMA sizes from its clamp, its descriptor walking `dims` after `lead` pads;
    of a gather all those off its gather axis or none (what keeps its snapshot one entry per row); none of
    a fill piece, nor of an async load that a barrier elsewhere could not follow were it sized away."""
    from ...dialect.pytorchsim import is_async, is_load, moved_shape
    from .ir_utils import const_int
    tx, o = transfer.operation.opview, transfer.operation
    masked, bounds, moved = get_bounded_dims(transfer), list(tx.bounds), moved_shape(o)
    axes = masked
    if tx.gather_indices is not None:
        axes = [a for a in masked if tx.gather_dim is not None and a != tx.gather_dim.value]
    if (not axes or len(bounds) != 2 * len(masked) or is_pad_chunk(o)
            or any(dims[lead + a] != moved[a] for a in axes)):
        return []
    if is_load(o) and is_async(o) and not _is_waited_in_its_block(tx.semaphore, o):
        bound_values = [(const_int(bounds[2 * masked.index(a)]), const_int(bounds[2 * masked.index(a) + 1])) for a in axes]
        if any(lo is None or hi is None or min(hi, moved[a]) <= max(lo, 0) for a, (lo, hi) in zip(axes, bound_values)):
            return []
    return axes


def _is_waited_in_its_block(semaphore, load):
    """Whether every transfer and wait on `semaphore` sits in `load`'s block: the TOG guards barriers only there."""
    from ...dialect.pytorchsim import TransferOp, WaitOp
    names = (TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME)
    return all(u.owner.name in names and u.owner.operation.block == load.block for u in semaphore.uses)
