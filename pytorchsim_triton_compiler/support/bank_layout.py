"""bank_layout: what a LANE's bank holds for a value."""

import functools
import math

from ..dialect.pytorchsim import BankViewOp, effects_on, is_bank_view, ops_named, ops_that, view_root
from .ir_utils import (
    const_index, elem_bytes, int_array, is_get_global, is_global, is_view, linear, name_of, op_of, producer,
    strides_and_offset, view_source)

SPAD_SPACE = 1

#: `pytorchsim.distributed_reduction`(src, dst) with a combiner region: the distributed axis folded away into
#: one bank, each column combined over it by the region's one elementwise op with what the destination held.
#: vectorize mints it from a reduce that leaves one bank; the target's LOWER_PASSES lower it.
DISTRIBUTED_REDUCTION_OP = "pytorchsim.distributed_reduction"
#: On one: what the destination held is not read, it takes the reduction alone.
REDUCTION_ALONE = "pytorchsim.reduction_alone"
#: On a load of a scratchpad tile: the lanes [first, past the last) it uses what it loads in; every one without it.
USED_LANES = "pytorchsim.used_lanes"


def reduction_by(op):
    """The name of the one op `op`'s combiner is (pytorchsim.math.maximum for a float maximum), or the names of
    its ops joined by "+" when it is more than one."""
    ops = [o.operation for o in op.regions[0].blocks[0].operations][:-1]
    return "+".join(o.name for o in ops)

def need_per_lane(numel, lane_size, vectorlane):
    """Elements one lane actually HOLDS of a `numel`-element tile: its rows, once per lane round of
    a lane axis longer than the machine -- a last, partial lane round as deep as a whole one, since
    the lanes it leaves idle hold nothing else."""
    if lane_size and lane_size > vectorlane:
        return lane_rounds(lane_size, vectorlane) * (numel // lane_size)
    used = lane_size or vectorlane
    return -(-numel // max(used, 1))


def lane_row_bytes(shape, elem_bytes, vectorlane):
    """The bytes of the lane rows, whole ones, a tile of `shape` lies in."""
    return need_per_lane(math.prod(shape), lanes_of_shape(shape), vectorlane) * vectorlane * elem_bytes


def lane_rounds(extent, vectorlane):
    """How many times a lane axis of `extent` wraps the machine's lanes -- the last time partially,
    where `extent` is no multiple of them."""
    return -(-extent // vectorlane)


def bank_block_strides(shape, strides, lane_axis, lanes):
    """(outer, block): how many lane rounds the lane axis of `shape` wraps, and `strides` with each one past the
    lane axis's stride rescaled to the bank's depth -- what a lane's bank is walked by, for the DMA and a direct read."""
    outer = -(-shape[lane_axis] // lanes)
    block = [s // shape[lane_axis] * outer if s > strides[lane_axis] else s for s in strides]
    return outer, block


def is_uniform_shape(shape):
    """Does a tile of `shape` sit in one bank?"""
    return not shape or shape[0] == 1


def is_uniform(value):
    """Is `value` UNIFORM, its buffer held by one lane: its view_root's shape is one bank, whatever
    a view's own type says."""
    from mlir.ir import MemRefType
    return is_uniform_shape(list(MemRefType(view_root(value).type).shape))


def bank_layout(value):
    """`(strides, offset)` a lane's bank has for `value`: its type's, since bufferize lays every
    scratchpad buffer out lane-first."""
    from mlir.ir import ShapedType
    dyn = ShapedType.get_dynamic_stride_or_offset()
    v = value
    while True:
        so = strides_and_offset(v)
        if so is not None and dyn not in so[0] and so[1] != dyn:
            return so
        o = op_of(getattr(v, "owner", None))
        if name_of(o) != "memref.cast":
            return row_major(list(ShapedType(value.type).shape)), 0
        v = o.operands[0]


def bank_strides(value):
    """The strides a lane's bank has for `value`, `bank_layout`'s; its type's where only its start is known at run
    time."""
    from mlir.ir import ShapedType
    so = strides_and_offset(value)
    if so is not None and ShapedType.get_dynamic_stride_or_offset() not in so[0]:
        return so[0]
    return bank_layout(value)[0]


def bank_offset(value):
    """Where `value`'s first element sits inside a lane's bank, `bank_layout`'s; the dynamic offset where its type says
    that only the run knows."""
    from mlir.ir import ShapedType
    v = value
    while True:
        o = op_of(getattr(v, "owner", None))
        if name_of(o) == "memref.subview":
            src = o.operands[0]
            offs = int_array(o.attributes["static_offsets"])
            if (view_lanes(src) or 1) > 1 and offs[0] != 0:
                raise ValueError(
                    f"a subview starts at {offs[0]} along the lane axis "
                    f"0 of its source, which selects a BANK rather than an "
                    f"address inside one -- the lane is chosen by the hardware and "
                    f"there is no index for it: {value}")
        if not is_view(o):
            so = strides_and_offset(value)
            dynamic = ShapedType.get_dynamic_stride_or_offset()
            return dynamic if so is not None and so[1] == dynamic and dynamic not in so[0] else bank_layout(value)[1]
        v = view_source(o)


def lane_round_pitch(ty):
    """The rows in a lane from one lane round of the two-axis memref type `ty` to the next, where the rows of each are
    one run of whole 32-bit words from a place known at compile time: how a dot walks a tile. None for any other."""
    from mlir.ir import MemRefType, ShapedType
    from .ir_utils import elem_bits
    mt = MemRefType(ty)
    so, a_word = strides_and_offset(mt), max(1, 32 // elem_bits(mt.element_type))
    if len(mt.shape) != 2 or so is None or ShapedType.get_dynamic_stride_or_offset() in (*so[0], so[1]):
        return None
    pitch, step = so[0]
    return pitch if step == 1 and pitch % a_word == 0 and so[1] % a_word == 0 else None


def lane_round_view(v, lanes):
    """The bank a lane has of `v`, from where `v` starts to the end of its last lane round: bank_view where the rounds
    are one run."""
    from mlir.ir import MemRefType
    shape = list(MemRefType(v.type).shape)
    pitch, step = bank_strides(v) if len(shape) == 2 else (None, 1)
    if pitch in (None, shape[-1]) or step != 1:
        return bank_view(v, lanes)
    depth = (lane_rounds(shape[0], lanes) - 1) * pitch + shape[1]
    return bank_cast(v, bank_offset(v), [1, depth], [depth, 1])


def bank_cast(value, offset, shape, strides):
    """`value` retyped to `(offset, shape, strides)` by a pytorchsim.bank_view, made ONCE
    beside a scratchpad alloc or a buffer the whole function can see; the result type is all the view states."""
    from mlir.ir import InsertionPoint, MemRefType, StridedLayoutAttr
    mt = MemRefType(value.type)
    shape, strides = list(shape), list(strides)
    ty = MemRefType.get(shape, mt.element_type,
                        StridedLayoutAttr.get(offset, strides), mt.memory_space)

    def mint():
        from mlir.ir import Operation
        return Operation.create(BankViewOp.OPERATION_NAME, results=[ty], operands=[value]).results[0]

    owner = op_of(getattr(value, "owner", None))
    if name_of(getattr(getattr(owner, "operation", None), "parent", None)) != "func.func" \
            and not is_a_scratchpad_alloc(value):
        return mint()
    got = _cast_beside(owner, value, ty)
    if got is None:
        with InsertionPoint.after(owner):
            got = mint()
    return got


def lanes_from(v, low, shape, lanes):
    """The view of `shape` of `v` whose first column is `v`'s `low`-th, a whole number of lane rounds in: a bank view
    or, where a view of a slot starts at a place known at run time, the slot's own from that start."""
    from mlir.dialects import arith, memref
    from mlir.ir import MemRefType, ShapedType, StridedLayoutAttr
    dyn, so = ShapedType.get_dynamic_stride_or_offset(), strides_and_offset(v)
    if so is None or so[1] != dyn:
        strides, first = bank_layout(v)
        return bank_cast(v, first + low // lanes * strides[0], shape, strides)
    strides, past, o = list(so[0]), low // lanes * so[0][0], producer(v)
    while o is not None and o.name == "memref.subview" and len(o.operands) == 1:
        offsets, steps = int_array(o.attributes["static_offsets"]), strides_and_offset(o.operands[0])[0]
        past += offsets[0] // lanes * steps[0] + sum(n * k for n, k in zip(offsets[1:], steps[1:]))
        o = producer(o.operands[0])
    if o is None or o.name != "memref.reinterpret_cast" or len(o.operands) != 2 or dyn in strides:
        raise NotImplementedError("a part over the lanes of %s, whose start is not known" % v.type)
    slot = MemRefType(o.operands[0].type)
    ty = MemRefType.get(list(shape), slot.element_type, StridedLayoutAttr.get(dyn, strides), slot.memory_space)
    at = arith.AddIOp(o.operands[1], const_index(past)).result
    return memref.ReinterpretCastOp(ty, o.operands[0], [at], [], [], [dyn], list(shape), strides).result


def _cast_beside(owner, value, ty):
    """The bank view of `value` as `ty` in the run of bank views of it right after `owner`, read
    from the IR, whichever kind made it (a view is the same view); None when that run holds none."""
    after = False
    for got in owner.block.operations:
        got = op_of(got)
        if not after:
            after = got == owner
            continue
        if not is_bank_view(got) or len(got.operands) != 1 or got.operands[0] != value:
            return None
        if got.results[0].type == ty:
            return got.results[0]
    return None


def row_major(shape):
    """Row-major strides for `shape`: the minor axis gets 1."""
    out, acc = [], 1
    for d in reversed(shape):
        out.insert(0, acc)
        acc *= d
    return out


def build_a_scratchpad_alloc(func, shape, elem):
    """A scratchpad buffer of `shape` x `elem`: a memref.alloc in space 1 at the top of `func`'s entry
    block, so that it lives as long as the function runs."""
    from mlir.ir import InsertionPoint, IntegerAttr, IntegerType, MemRefType
    from mlir.dialects import memref
    ty = MemRefType.get(list(shape), elem,
                        memory_space=IntegerAttr.get(IntegerType.get_signless(64), SPAD_SPACE))
    entry = func.regions[0].blocks[0]
    with InsertionPoint.at_block_begin(entry):
        return memref.AllocOp(ty, [], []).result


def allocate_in(buffer, block):
    """The scratchpad alloc of `buffer` moved to the head of `block`, which holds the block it stood in: all that runs
    between the two then has one buffer."""
    op, first = op_of(buffer.owner), op_of(block.operations[0])
    if op != first:
        op.move_before(first)


def scratchpad_lives_left(module):
    """Every op under `module` that allocates or frees a scratchpad buffer (its effects, never its
    name): what finalize-memref-to-llvm would turn into a malloc or a free."""
    return ops_that(module, "BOUNDS_SCRATCHPAD")


def found_per_lane(module):
    """The bytes of a lane the tensors a kernel finds in the scratchpad take: the globals of its `module`."""
    from mlir.ir import TypeAttr
    held = [TypeAttr(o.attributes["type"]).value for o in ops_named(module, "memref.global")]
    return sum(bytes_per_lane(ty) for ty in held if in_scratchpad(ty))


def fits_unshared(func, subtarget, added=0):
    """Whether a lane's scratchpad holds the buffers of `func`, and `added` bytes of others, when no two of them share a
    place: in the bytes a kernel may claim, and in what the tensors it finds there leave."""
    made = [r.type for o in scratchpad_lives_left(func) for r in o.results]
    room = subtarget.spad_size - found_per_lane(func.operation.parent)
    return added + sum(bytes_per_lane(ty) for ty in made if in_scratchpad(ty)) <= min(subtarget.spad_budget, room)


def bytes_per_lane(ty):
    """The bytes of a lane a scratchpad buffer of type `ty` takes, as reserve_scratchpad.py reserves them: an axis 0 of
    more rows than the machine has lanes goes round them, and every buffer starts on a vector register's boundary."""
    from mlir.ir import MemRefType
    from ..contract import machine
    ty = MemRefType(ty)
    shape = list(ty.shape)
    held = need_per_lane(math.prod(shape), lanes_of_shape(shape), machine.VECTORLANE_SIZE) * elem_bytes(ty.element_type)
    register = machine.VLEN_BITS // 8
    return -(-held // register) * register


def lanes_of_shape(shape):
    """How many lanes a scratchpad buffer of `shape` spreads over: 1 in one bank, else its axis 0's
    size -- the one reading both the reservation and every reader of a buffer's type share."""
    return 1 if is_uniform_shape(shape) else shape[0]


@functools.lru_cache(maxsize=4096)
def in_scratchpad(ty):
    """Is `ty` a memref of the scratchpad's memory space? Kept per type: every pass asks it of every
    operand."""
    from mlir.ir import IntegerAttr, MemRefType
    try:
        mt = MemRefType(ty)
    except (TypeError, ValueError):
        return False
    return mt.memory_space is not None and IntegerAttr(mt.memory_space).value == SPAD_SPACE


def is_a_scratchpad_buffer(v):
    """Is `v` a buffer itself, not a view of one: what a memref.get_global names, or a scratchpad alloc's?"""
    return v is not None and (is_get_global(producer(v)) or is_a_scratchpad_alloc(v))


def is_a_scratchpad_alloc(v):
    """Is `v` a scratchpad memref the op making it states it allocates (its effects, never its name)?"""
    o = producer(v)
    return o is not None and in_scratchpad(v.type) and "allocate" in effects_on(o, v)


def lanes_of_a_buffer(op):
    """`lane_size` for a scratchpad buffer, off the type a `memref.global` declares or an op that
    allocates one makes (is_a_scratchpad_buffer); None for any other op."""
    from mlir.ir import TypeAttr
    op = op_of(op)
    if op is not None and len(op.results) == 1 and not is_get_global(op) \
            and is_a_scratchpad_buffer(op.results[0]):
        return lane_size(op.results[0])
    if not is_global(op) or "type" not in op.attributes:
        return None
    try:
        return _lane_size_of_type(TypeAttr(op.attributes["type"]).value)
    except (TypeError, ValueError):
        return None


def lane_split(shape, one_lane, lanes):
    """(trips over axis 0, machine lanes that carry data) for a tile of `shape`, a last, partial lane round walked whole;
    a one-lane (UNIFORM) tile walks all of axis 0 as trips in one lane."""
    if one_lane:
        return (shape[0] if shape else 1), 1
    return lane_rounds(shape[0], lanes), min(shape[0], lanes)


def lane_size(value):
    """How many lanes the buffer `value` is a view of spreads over: lanes_of_shape of its view_root's
    type, None when it is no scratchpad memref."""
    return _lane_size_of_type(view_root(value).type)


def view_lanes(value):
    """How many lanes `value`'s own elements ride, off its own type: a view's question, as get_rows_per_lane
    is; lane_size asks it of the buffer."""
    return _lane_size_of_type(value.type)


def _lane_size_of_type(ty):
    from mlir.ir import MemRefType
    return lanes_of_shape(list(MemRefType(ty).shape)) if in_scratchpad(ty) else None


def bank_view(v, lanes):
    """`v` as the `[1, in-bank]` view a lane's bank really has, a pytorchsim.bank_view,
    from the depth `v` starts at (a view's own offset -- the cast's is absolute), depth as
    need_per_lane defines it."""
    rows_per_lane = get_rows_per_lane(v, lanes)
    if rows_per_lane is None:
        raise NotImplementedError(
            "a lane's rows of %s are not a run at one step" % v.type)
    return bank_cast(v, bank_offset(v), [1, rows_per_lane], [rows_per_lane, 1])


def view_of_slot(v):
    """The op that makes `v` a view of a scratchpad argument's slot (pytorchsim-lower-scratchpad-accesses) that is not a
    tile of its own from the slot's start, or None."""
    from mlir.ir import MemRefType
    o = producer(v)
    while o is not None and o.name in ("memref.expand_shape", "memref.collapse_shape"):
        v = o.operands[0]
        o = producer(v)
    if o is None or o.name != "memref.reinterpret_cast" or not is_get_global(producer(o.operands[0])):
        return None
    return None if strides_and_offset(v) == (row_major(list(MemRefType(v.type).shape)), 0) else o


def bank_and_base(v, lanes, pack=1):
    """The bank of `v` and the word of it `v` starts at, None for its first: a view of a slot is taken from the slot's
    own bank, `pack` elements a word, and a sum divided term by term: those of views a constant apart stay so."""
    from mlir.dialects import arith
    view = view_of_slot(v)
    if view is None:
        return lane_round_view(v, lanes), None
    at = view.operands[1] if len(view.operands) > 1 else const_index(strides_and_offset(v)[1])
    if pack > 1:
        terms, first = linear(at, {})
        if first % pack or any(k % pack for k in terms.values()):
            return bank_view(view.operands[0], lanes), arith.DivUIOp(at, const_index(pack)).result
        at = const_index(first // pack)
        for v, k in terms.items():
            at = arith.AddIOp(arith.MulIOp(v, const_index(k // pack)).result, at).result
    return bank_view(view.operands[0], lanes), at


def get_rows_per_lane(v, lanes):
    """How many elements one lane's bank holds of `v`, as one run from where `v` starts; None when they are no run."""
    from mlir.ir import MemRefType
    shape = list(MemRefType(v.type).shape)
    numel = 1
    for d in shape:
        numel *= d
    if not _is_one_run_per_lane(v, lanes):
        return None
    return need_per_lane(numel, view_lanes(v), lanes)


def _is_one_run_per_lane(v, lanes):
    """Whether a lane's elements of `v` are one run: every dim but the lane one contiguous inside the lane, its lane
    rounds one after the other, and a subview's lane dim the source's whole first dim from 0 (unit dims a rank-reducing
    subview drops aside)."""
    from mlir.ir import MemRefType
    owner, shape, so = op_of(getattr(v, "owner", None)), list(MemRefType(v.type).shape), strides_and_offset(v)
    if so is None:
        return False
    if name_of(owner) == "memref.subview":
        sizes = int_array(owner.attributes["static_sizes"])
        if (not shape or len(shape) > len(MemRefType(owner.operands[0].type).shape)
                or (len(shape) < len(sizes) and (not sizes or sizes[0] != shape[0]))
                or int_array(owner.attributes["static_offsets"])[0] != 0
                or shape[0] > lanes):
            return False
    run = 1
    for size, stride in reversed(list(zip(shape[1:], so[0][1:]))):
        if size != 1 and stride != run:
            return False
        run *= size
    return not shape or shape[0] <= lanes or so[0][0] == run


def _lower_views(module, kind, rebuild):
    """Every op of `module` of `kind` (ops_that) replaced by what `rebuild(op, result)` makes at its place; how many."""
    from mlir.ir import InsertionPoint
    views = ops_that(module, kind)
    for op in views:
        res = op.results[0]
        with InsertionPoint(op):
            got = rebuild(op, res)
        res.replace_all_uses_with(got)
        op.erase()
    return len(views)


def lower_bank_views(module):
    """Every bank view (an op of the BankView trait) written back as the `memref.reinterpret_cast`
    to its result type, whose strided layout is all it states but an offset the run knows, its source's."""
    from mlir.ir import MemRefType, ShapedType
    from mlir.dialects import memref

    def reinterpret(op, res):
        so, dynamic = strides_and_offset(res), ShapedType.get_dynamic_stride_or_offset()
        if so is None or dynamic in so[0]:
            raise NotImplementedError(f"{op.name}: {res.type} states no static strides")
        strides, offset = so
        shape, source = list(ShapedType(res.type).shape), op.operands[0]
        start = [memref.ExtractStridedMetadataOp(source).offset] if offset == dynamic else []
        return memref.ReinterpretCastOp(MemRefType(res.type), source, start, [], [], [offset], shape, strides).result

    return _lower_views(module, "BANK_VIEW", reinterpret)


def lower_retyped_views(module):
    """Every retyped bank view (an op of the RetypedView trait) written back as a change of type alone:
    lowered, a memref of either element is one descriptor, and the result's offset and strides are
    its type's."""
    from mlir.ir import Operation
    return _lower_views(module, "RETYPED_VIEW", lambda op, res: Operation.create(
        "builtin.unrealized_conversion_cast", results=[res.type], operands=[op.operands[0]]).results[0])
