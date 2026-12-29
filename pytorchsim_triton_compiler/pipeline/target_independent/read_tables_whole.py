"""pytorchsim-read-tables-whole: an argument the kernel only reads, one element at a time (sequence lengths, page
numbers, offsets), is read whole where the program starts, by one transfer into one lane, and its elements out of
that tile. What picks the next tile's transfers is then there before the loops, and no trip waits for it: a TPU
kernel has such operands on the chip when it starts (Pallas' PrefetchScalarGridSpec). Not an argument of many
elements the kernel reads one of once; only one that fits beside the most the tiles of the kernel can take
(_get_most_held); none an index may leave, which the elements' own transfers may under an `if`; and none a store may
write: two arguments of one element type may be one memory."""
from itertools import accumulate

from ...dialect.pytorchsim import DRAM_ARG_POINTER_TILE, TransferOp, is_load
from ...support.bank_layout import bytes_per_lane, found_per_lane
from ...support.ir_utils import FOR_INITS, funcs, op_of, walk
from ...support.passes import pass_name
from ..common.verify_scratchpad_containment import Ranges

NAME = pass_name(__name__)
MARKERS = (TransferOp.OPERATION_NAME,)

_LOOPS, _EMPTY = ("scf.for", "scf.while"), ("tensor.empty", "bufferization.alloc_tensor")


def run(module, **_opts):
    from mlir.ir import Location, MemRefType, RankedTensorType
    from mlir.passmanager import PassManager
    from ...contract import machine
    changed = False
    for func in funcs(module):
        transfers = [o for o in walk(func.operation) if o.name == TransferOp.OPERATION_NAME]
        stores = [o for o in transfers if not is_load(o)]
        if any(_dram_arg(o) == DRAM_ARG_POINTER_TILE for o in stores):
            continue
        written = {MemRefType(o.opview.dram.type).element_type for o in stores}
        by_arg = {}
        for o in transfers:
            by_arg.setdefault(_dram_arg(o), []).append(o)
        room, known = None, Ranges(func)
        for reads in by_arg.values():
            ty = MemRefType(reads[0].opview.dram.type)
            if (not all(_is_element_read(o, reads[0]) for o in reads) or ty.element_type in written
                    or ty.shape[0] > 1 and len(reads) == 1 and not _is_in_a_loop(reads[0])
                    or any(_may_leave(ty.shape[0], known.of(o.opview.dram_offset)) for o in reads)):
                continue
            with Location.unknown():
                table = RankedTensorType.get([1, ty.shape[0]], ty.element_type)
                taken = _get_bytes(table)
                if room is None:
                    t = machine.subtarget()
                    room = min(t.spad_budget, t.spad_size - found_per_lane(module.operation)) - _get_most_held(func)
                if taken <= room:
                    room -= taken
                    _read_whole(reads, table)
                    changed = True
    if changed:
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


def _dram_arg(o):
    from mlir.ir import IntegerAttr
    return IntegerAttr(o.opview.dram_arg).value


def _may_leave(size, span):
    """Whether an index of the range `span`, (low, high) or None where it is not static, is known to leave [0, `size`):
    verify-scratchpad-containment, which knows no `if` around a read, would refuse it of a tile."""
    return span is not None and (span[0] < 0 or span[1] >= size)


def _is_in_a_loop(o):
    while o is not None and o.name not in _LOOPS:
        o = op_of(o.parent) if o.parent is not None else None
    return o is not None


def _is_element_read(o, first):
    """Whether `o` loads one element of the DRAM tensor `first` does, as its type, for ops that take it out of its
    tile."""
    from mlir.ir import MemRefType
    tx = o.opview
    dram, tile = MemRefType(tx.dram.type), o.results[0] if len(o.results) else None
    return (is_load(o) and tx.dram == first.opview.dram and dram.memory_space is None and dram.has_static_shape
            and tile is not None and not tile.type.shape and tile.type.element_type == dram.element_type
            and tx.gather_indices is None and tx.bounded_dims is None
            and all(op_of(u.owner).name == "tensor.extract" for u in tile.uses))


def _get_bytes(ty):
    """The bytes of a lane a buffer for a tile of type `ty` takes."""
    from mlir.ir import MemRefType
    return bytes_per_lane(MemRefType.get(ty.shape, ty.element_type))


def _get_most_held(func):
    """The most bytes of a lane the tiles of `func` take in the order the program has them, each in a buffer of its own
    but the empty ones others are made in, where only two of one type share a place, as materialize-scratchpad-buffers
    has it. A tile lives from the op that makes it to the end of the last op of its block that reads it or holds one
    that does. What a scf.for carries is one buffer as long as the loop runs, that of the tile it starts from where
    nothing else reads that."""
    from mlir.ir import BlockArgument, RankedTensorType
    order = walk(func.operation)
    at, last = {o: k for k, o in enumerate(order)}, {}
    for o in reversed(order):       # what an op holds comes behind it
        last[o] = max([at[o]] + [last[op_of(x)] for r in o.regions for b in r.blocks for x in b.operations])
    homes, lives = {}, {}           # a tile -> the one whose buffer it is in; that one -> [its first op, past its last]

    def hold(v, block, first, end, home):
        for u in v.uses:
            reader = op_of(u.owner)
            while reader.block != block:
                reader = op_of(reader.parent)
            end = max(end, last[reader] + 1)
        homes[v] = home
        old = lives.setdefault(home, [first, end])
        lives[home] = [min(old[0], first), max(old[1], end)]

    def tiles(values):
        return [v for v in values if isinstance(v.type, RankedTensorType)]

    for o in order:
        if o.name in _EMPTY:
            continue
        args = [(b, v) for r in o.regions if o.name in _LOOPS for b in r.blocks for v in tiles(b.arguments)]
        if o.name == "scf.for":
            for (body, a), v, got in zip(args, tiles(list(o.operands)[FOR_INITS:]), tiles(o.results)):
                made_in = v.owner if isinstance(v, BlockArgument) else op_of(v.owner).block
                home = homes[v] if v in homes and made_in == o.block and len(list(v.uses)) == 1 else a
                hold(a, body, at[o], last[o] + 1, home)
                hold(got, o.block, at[o], last[o] + 1, home)
            continue
        for body, a in args:
            hold(a, body, at[o], last[o] + 1, a)
        for v in tiles(o.results):
            hold(v, o.block, at[o], at[o] + 1, v)
    grows = {}                      # a type -> by how many the buffers of it grow at each op
    for v, (first, end) in lives.items():
        change = grows.setdefault(v.type, [0] * (len(order) + 1))
        change[first] += 1
        change[end] -= 1
    return sum(max(accumulate(change)) * _get_bytes(ty) for ty, change in grows.items())


def _read_whole(reads, ty):
    """One tile of the type `ty`, read right behind the view of the DRAM the `reads` share, and each element out of
    it."""
    from mlir.dialects import arith, bufferization, tensor
    from mlir.ir import AttrBuilder, IndexType, InsertionPoint, IntegerAttr
    tx = reads[0].opview
    with InsertionPoint.after(op_of(tx.dram.owner)):
        zero = arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), 0)).result
        tile = bufferization.AllocTensorOp(ty, []).result
        table = TransferOp(
            tile.type, tx.dram, zero, tile, zero, zero, [], [], async_=True, direction=tx.direction,
            dram_arg=tx.dram_arg,
            dram_strides=AttrBuilder.get("I64ArrayAttr")([ty.shape[1], 1], context=None)).operation.results[0]
    for o in reads:
        with InsertionPoint(o):
            element = tensor.ExtractOp(table, [zero, o.opview.dram_offset]).result
        for u in list(o.results[0].uses):
            taken = op_of(u.owner)
            taken.results[0].replace_all_uses_with(element)
            taken.erase()
        o.erase()
