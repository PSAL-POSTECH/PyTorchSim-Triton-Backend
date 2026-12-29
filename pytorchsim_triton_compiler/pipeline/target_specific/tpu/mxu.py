"""mxu: what the matrix unit lowering reads around a dot -- a C proven zero and its dead fill, how far a masked
operand's data reaches and who reads C past it, and a buffer's uses between two ops."""
import sys
from collections import namedtuple

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ....dialect.pytorchsim import TransferOp, is_bank_view, is_retyped_view, is_load
from ....support.bank_layout import bank_layout, lane_size  # noqa: E402
from ....support.ir_utils import (
    eval_affine, int_array, is_get_global, is_view, loop_bounds, op_of, producer, touches_data, view_source,
    writes_through_this_operand)
from ....support.liveness import interval, program_ids  # noqa: E402,F401
from ....support.matmul import KEPT_APART  # noqa: E402
from ....support.math_ops import is_elementwise  # noqa: E402

ZeroInit = namedtuple("ZeroInit", "dot acc runs fill")


def dead_initializers(inits):
    """The zero fills nothing reads any more before a first-K dot overwrites them."""
    dead, fills = [], []
    for i in inits:
        if not any(i.fill[0] == f for f, _ in fills):
            fills.append(i.fill)
    for fill, runs in fills:
        users = _block_users(_access_buffer(_nest(fill)[1][0]), fill.block)
        for o in _ops_after(fill):
            if not _among(o, users):
                continue
            if any(o == i.dot and i.fill[0] == fill and covers(i.runs, runs) for i in inits):
                dead.append(fill)
            break
    return dead


def buffer_root(v):
    """The buffer `v` names: a global by its symbol, else the value under its view ops -- an
    allocated buffer itself."""
    while True:
        p = producer(v)
        if is_get_global(p):
            return ("global", ir.FlatSymbolRefAttr(p.attributes["name"]).value)
        if p is None or not is_view(p):
            return v
        v = view_source(p)


def is_plain(v):
    p = producer(v)
    return isinstance(v.type, ir.MemRefType) and (p is None or not is_view(p))


_Use = namedtuple("_Use", "operand_number")


def _users(v):
    """(op, operand number) of every op that may read or write `v`'s buffer (touches_data), past
    view ops, off the use-lists of each value naming it -- for a global, its every get_global."""
    from ....support.ir_utils import walk
    root = buffer_root(v)
    names = [root]
    if isinstance(root, tuple):
        func = producer(v)
        while not is_get_global(func):
            func = producer(func.operands[0])
        while func.name != "func.func":
            func = func.parent
        names = [o.results[0] for o in walk(func) if is_get_global(o)
                 and ir.FlatSymbolRefAttr(o.attributes["name"]).value == root[1]]
    out = []
    while names:
        for use in names.pop().uses:
            o = op_of(use.owner)
            if is_view(o):
                names.extend(o.results)
            elif touches_data(o, use):
                out.append((o, use.operand_number))
    return out


def _block_users(v, block, writes=False):
    """The ops of `block` that hold a user of `v`'s buffer (`writes`: one writing it)."""
    out = []
    for o, k in _users(v):
        if writes and not writes_through_this_operand(o, _Use(k)):
            continue
        while o is not None and o.name != "func.func" and o.block != block:
            o = _parent(o)
        if o is not None and o.name != "func.func" and not _among(o, out):
            out.append(o)
    return out


def _among(o, ops):
    return any(o == x for x in ops)


def _ops_after(op):
    ops = [o.operation for o in op.block.operations]
    return ops[next(i for i, o in enumerate(ops) if o == op) + 1:]


def last_writer(op, buf):
    """The last op before `op` in its block that writes `buf`'s buffer, or None."""
    ops = [o.operation for o in op.block.operations]
    writers = _block_users(buf, op.block, True)
    for o in reversed(ops[:next(i for i, o in enumerate(ops) if o == op)]):
        if _among(o, writers):
            return o
    return None


def used_between(buf, a, b, writes=False, first=1):
    """The first op of the block from `a` (`first` = 0) or past it (1) up to, not at, `b` that uses
    (`writes`: writes) `buf`'s buffer, or None."""
    ops = [o.operation for o in a.block.operations]
    lo = next(i for i, o in enumerate(ops) if o == a)
    hi = next(i for i, o in enumerate(ops) if o == b)
    users = _block_users(buf, a.block, writes)
    return next((o for o in ops[lo + first:hi] if _among(o, users)), None)


def _nest(loop):
    """(the perfect affine.for nest from `loop`, the ops of its innermost body)."""
    nest = [loop]
    while True:
        inner = _body_ops(nest[-1])
        if len(inner) == 1 and inner[0].name == "affine.for":
            nest.append(inner[0])
            continue
        return nest, inner


def store_nest(loop, C):
    """The runs of C's bank a nest at `loop` writes with one zero-splat store, or None."""
    if loop.name != "affine.for":
        return None
    nest, inner = _nest(loop)
    if len(inner) != 1 or inner[-1].name not in _STORES:
        return None
    store = inner[-1]
    dst, val = _access_buffer(store), store.operands[0]
    if buffer_root(dst) != buffer_root(C) or not _one_vector(val.type) or not _banked_alike(dst, C):
        return None
    if not _is_zero(_splat_of(val)):
        return None
    bounds = [loop_bounds(lp) for lp in nest]
    if any(b is None or None in b or b[2] <= 0 for b in bounds):
        return None
    ivs = [lp.regions[0].blocks[0].arguments[0] for lp in nest]
    try:
        starts = _consumer_starts(_access(store), bounds, ivs, bank_layout(C)[0])
    except _KeptApart as e:
        loop.attributes[KEPT_APART] = ir.StringAttr.get(f"not read as a zero initializer: {e}")
        return None
    runs = starts and runs_of(starts, ir.VectorType(val.type).shape[0])
    return runs or None


def _is_zero(attr):
    if attr is None:
        return False
    for kind in (ir.FloatAttr, ir.IntegerAttr):
        try:
            return kind(attr).value == 0
        except (TypeError, ValueError):
            continue
    return False


def covers(outer, inner):
    """Is every [lo, hi) run of `inner` inside one of `outer`'s?"""
    return all(any(a <= lo and hi <= b for a, b in outer) for lo, hi in inner)


_LOADS = ("affine.vector_load", "vector.load")


_STORES = ("affine.vector_store", "vector.store")


_MAX_POINTS = 1 << 16


class _KeptApart(Exception):
    """Why a store nest is not read as a zero initializer; stamped on it as KEPT_APART."""


def _body_ops(loop):
    return [o.operation for o in loop.regions[0].blocks[0].operations
            if o.operation.name != "affine.yield"]


def _access_buffer(o):
    return o.operands[1] if o.name in _STORES else o.operands[0]


def _access(o):
    """(map or None, index operands) of a vector load or store."""
    idx = list(o.operands[2:] if o.name in _STORES else o.operands[1:])
    m = ir.AffineMapAttr(o.attributes["map"]).value if "map" in o.attributes else None
    return (m, tuple(idx))


def _one_vector(ty):
    return isinstance(ty, ir.VectorType) and len(ir.VectorType(ty).shape) == 1


def _reshapes_in_lanes(p):
    """Whether view `p` only regroups the axes below the lane one: every element stays where it is in its lane."""
    if p.name not in ("memref.collapse_shape", "memref.expand_shape"):
        return False
    src, dst = ir.MemRefType(p.operands[0].type), ir.MemRefType(p.results[0].type)
    return src.shape[0] == dst.shape[0]


def _banked_alike(x, C):
    """Does element o of `x` sit, in each lane, where element o of C does -- same shape, strides,
    lanes, and neither a view whose own offset would shift it?"""
    if any(is_view(p) and not (is_bank_view(p) or is_retyped_view(p) or _reshapes_in_lanes(p))
           for p in (producer(v) for v in (x, C)) if p is not None):
        return False
    tx, tc = ir.MemRefType(x.type), ir.MemRefType(C.type)
    return (list(tx.shape) == list(tc.shape) and bank_layout(x) == bank_layout(C)
            and lane_size(x) == lane_size(C) and lane_size(C) is not None)


def _parent(o):
    try:
        return o.parent
    except (ValueError, AttributeError):
        return None


def _consumer_starts(access, bounds, ivs, strides):
    """Each in-bank offset the loop's access starts a vector at, in iteration order; _KeptApart
    when they cannot be listed."""
    import itertools
    trips = 1
    for lo, hi, st in bounds:
        trips *= max(0, -(-(hi - lo) // st))
    if trips > _MAX_POINTS:
        raise _KeptApart(f"its {trips} iterations are more than the {_MAX_POINTS} whose offsets "
                         f"this pass checks one by one")
    m, idx = access
    out = []
    for point in itertools.product(*[range(lo, hi, st) for lo, hi, st in bounds]):
        env = list(zip(ivs, point))
        vals = [_index_value(v, env) for v in idx]
        if None in vals:
            raise _KeptApart("an index is neither a loop counter nor a constant")
        if m is not None:
            dims, syms = vals[:m.n_dims], vals[m.n_dims:]
            vals = [eval_affine(e, dims, syms) for e in m.results]
        if len(vals) != len(strides):
            raise _KeptApart("its access has not one index per dimension")
        out.append(sum(v * s for v, s in zip(vals, strides)))
    return out


def _index_value(v, env):
    from ....support.ir_utils import const_int
    for iv, x in env:
        if v == iv:
            return x
    return const_int(v)


def unread_stores(op, buf, lo):
    """The nests in the dot `op`'s block that do nothing but one store to `buf`'s buffer, every element of it at `lo`
    or past it in its bank, where `op` reads nothing and no other op reads the buffer at all."""
    users = _users(buf)
    if any(o != op.operation and not writes_through_this_operand(o, _Use(k)) for o, k in users):
        return []
    out = []
    for nest in _block_users(buf, op.operation.block, True):
        inner = _nest(nest)[1] if nest.name == "affine.for" else []
        if len(inner) != 1 or inner[0].name not in _STORES or not _one_vector(inner[0].operands[0].type):
            continue
        loops = _nest(nest)[0]
        bounds = [loop_bounds(lp) for lp in loops]
        if any(b is None or None in b or b[2] <= 0 for b in bounds):
            continue
        strides, offset = bank_layout(_access_buffer(inner[0]))
        try:
            starts = _consumer_starts(_access(inner[0]), bounds,
                                      [lp.regions[0].blocks[0].arguments[0] for lp in loops], strides)
        except _KeptApart:
            continue
        if starts and offset + min(starts) >= lo:
            out.append(nest)
    return out


def runs_of(starts, width):
    """The [lo, hi) runs `width`-wide vectors at `starts` cover, or None when two overlap."""
    out = []
    for s in sorted(starts):
        if out and s < out[-1][1]:
            return None
        if out and s == out[-1][1]:
            out[-1][1] = s + width
        else:
            out.append([s, s + width])
    return out


def _splat_of(v):
    p = producer(v)
    if p is None or p.name != "arith.constant":
        return None
    attr = ir.DenseElementsAttr(p.attributes["value"])
    return attr.get_splat_value() if attr.is_splat else None


def data_reach(op, buf, axis, known):
    """How far the data of `buf` reaches along its `axis` when `op` runs, or None for all of it:
    its last writer in the block is a load of the whole tile, `buf` itself, that bounds the axis
    and fills what is past the bounds with zeros -- the high end of that bounds."""
    w = last_writer(op.operation, buf)
    if w is None or w.name != TransferOp.OPERATION_NAME or not is_load(w):
        return None
    tx = w.opview
    if (tx.gather_indices is not None or tx.dyn_pad is not None or tx.bounded_dims is None
            or tx.pad is None or ir.IntegerAttr(tx.pad).value != 0
            or tx.sram.type != buf.type or interval(tx.sram_offset, known) != (0, 0)):
        return None
    if tx.chunk_sizes is not None and \
            list(int_array(tx.chunk_sizes)) != list(ir.MemRefType(buf.type).shape):
        return None
    axes = list(int_array(tx.bounded_dims))
    if axis not in axes:
        return None
    high = interval(list(tx.bounds)[2 * axes.index(axis) + 1], known)
    return None if high is None else high[1]


_NEST_OPS = ("affine.for", "affine.yield", "affine.apply", "scf.for", "scf.yield",
             "vector.broadcast", "vector.splat")


def within(o, nest):
    """Whether the op `o` is `nest` or inside it."""
    while o is not None and o.name != "func.func":
        if o == nest:
            return True
        o = _parent(o)
        o = op_of(o) if o is not None else None
    return False


def _carried_to(load, buf, op):
    """The buffer an elementwise loop nest moves `buf` to, column for column, or None: `load`
    reads `buf` in a nest of loops that holds nothing but loads, arithmetic and stores, the dot
    `op` is not in it, and every store is to one other buffer at the indices a load of `buf` has.
    What is past a column of `buf` is then past the same column of that buffer, and nowhere else."""
    from ....support.ir_utils import walk
    if load.name not in _LOADS or buffer_root(load.operands[0]) != buffer_root(buf):
        return None
    nest, o = None, load
    while True:
        o = _parent(o)
        o = op_of(o) if o is not None else None
        if o is None or o.name not in ("affine.for", "scf.for"):
            break
        nest = o
    if nest is None or within(op.operation, nest):
        return None
    reads, stores = set(), []
    for x in walk(nest):
        if x.name in _LOADS:
            if buffer_root(x.operands[0]) == buffer_root(buf):
                reads.add(_access(x))
        elif x.name in _STORES:
            stores.append(x)
        elif x.name not in _NEST_OPS and not is_elementwise(x.name):
            return None
    if not stores:
        return None
    to = stores[0].operands[1]
    for x in stores:
        if buffer_root(x.operands[1]) != buffer_root(to) or buffer_root(to) == buffer_root(buf) \
                or _access(x) not in reads:
            return None
    return to


def read_only_within(op, buf, axis, columns, known, depth=0):
    """Whether nothing reads `buf` past its first `columns` along `axis` but what cannot tell:
    every user is the dot `op`, a write, a store to memory that bounds the axis within the
    columns, or a loop that moves the buffer element for element to another of which the same
    holds (_carried_to: the same indices, so the same axis)."""
    for o, k in _users(buf):
        if o == op.operation or writes_through_this_operand(o, _Use(k)):
            continue
        if o.name == TransferOp.OPERATION_NAME and not is_load(o):
            tx = o.opview
            axes = [] if tx.bounded_dims is None else list(int_array(tx.bounded_dims))
            high = (interval(list(tx.bounds)[2 * axes.index(axis) + 1], known) if axis in axes
                    else None)
            if high is None or high[1] > columns:
                return False
            continue
        to = _carried_to(o, buf, op)
        if (to is None or depth > 2 or ir.MemRefType(to.type).rank != ir.MemRefType(buf.type).rank
                or not read_only_within(op, to, axis, columns, known, depth + 1)):
            return False
    return True
