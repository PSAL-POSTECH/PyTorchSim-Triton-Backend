"""What the host target's whole-tile rules share: the constants and loops over a tile's sizes they build with, the lane
a vectorize loop runs in, a dot operand widened once, and the view and buffer a strided access copies its elements
through. A scratchpad tile is a plain row-major memref of its logical shape here: an element is read at its coordinate."""
from mlir.dialects import arith, memref, scf
from mlir.ir import (
    AffineConstantExpr, AffineDimExpr, AffineFloorDivExpr, AffineModExpr, Attribute, FloatType, IndexType,
    InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation, VectorType)

from ....support.ir_utils import strides_and_offset

NAME = "pytorchsim-host-tiles"
LANE = "pytorchsim.lane_loop"
"""The attribute of vectorize's loop over the lanes: its induction variable is the lane the ops inside run in."""


def cst(n):
    return arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), n)).result


def lane_of(op):
    """The induction variable of the lane loop `op` runs in, or None (outside one, an op runs in lane 0)."""
    p = getattr(op.parent, "operation", op.parent)
    while p is not None:
        if LANE in p.attributes:
            return p.regions[0].blocks[0].arguments[0]
        p = getattr(p.parent, "operation", p.parent)
    return None


def map_dims(m, idx):
    """The index values of the results of an indexing map over the loop variables `idx`: each a variable, or its
    floordiv or mod by a constant."""
    out = []
    for e in m.results:
        if isinstance(e, AffineDimExpr):
            out.append(idx[e.position])
        elif isinstance(e, (AffineFloorDivExpr, AffineModExpr)) and isinstance(e.lhs, AffineDimExpr) \
                and isinstance(e.rhs, AffineConstantExpr):
            op = arith.DivUIOp if isinstance(e, AffineFloorDivExpr) else arith.RemUIOp
            out.append(op(idx[e.lhs.position], cst(e.rhs.value)).result)
        else:
            raise NotImplementedError(f"{NAME}: an indexing map result that is no loop variable: {m}")
    return out


def loops(extents, body, inits=()):
    """`body(ivs, carried) -> carried` in one scf.for per size, outermost first, the values carried by the
    innermost; the loops' results."""
    def rec(k, ivs, carried):
        if k == len(extents):
            return body(ivs, carried)
        loop = scf.ForOp(cst(0), cst(extents[k]), cst(1), list(carried))
        with InsertionPoint(loop.body):
            out = rec(k + 1, ivs + [loop.induction_variable], list(loop.inner_iter_args))
            scf.YieldOp(list(out))
        return list(loop.results)
    return rec(0, [], list(inits))


class Tile:
    """A dot operand: a memref of its logical shape, and whether a step along its axis `pos` moves by one element."""

    def __init__(self, value):
        self.value = value
        self.shape = list(MemRefType(value.type).shape)

    def unit(self, pos):
        so = strides_and_offset(self.value.type)
        return pos == len(self.shape) - 1 and so is not None and so[0][pos] == 1


def widen(tile, acc_ty):
    """`tile` as a plain row-major buffer of `acc_ty`, filled once for the whole dot; (that tile, the buffer to free)."""
    elem = MemRefType(tile.value.type).element_type
    if str(elem) == str(acc_ty):
        return tile, None
    buf = memref.AllocOp(MemRefType.get(tile.shape, acc_ty), [], []).result

    def copy(ivs, _):
        x = memref.LoadOp(tile.value, ivs).result
        if isinstance(acc_ty, FloatType) and isinstance(elem, IntegerType):
            x = arith.SIToFPOp(acc_ty, x).result
        else:
            x = (arith.ExtFOp if isinstance(acc_ty, FloatType) else arith.ExtSIOp)(acc_ty, x).result
        memref.StoreOp(x, buf, ivs)
        return []
    loops(tile.shape, copy)
    return Tile(buf), buf


def vector_dim(tiles, maps, out_dims, size, lanes):
    """(the output dim the dot runs `width` elements at a time along, width), or None: the innermost output dim that is
    unit-stride in every tile having it and whose size is a multiple of the width (the lanes, or the size if less)."""
    for d in reversed(out_dims):
        width = min(lanes, size[d])
        poss = [[e.position for e in m.results] for m in maps]
        if size[d] % width == 0 and all(d not in r or t.unit(r.index(d)) for t, r in zip(tiles, poss)):
            return d, width
    return None


def cast(x, ty):
    """`x` as `ty` (float or integer, a scalar or a vector of them), widening or narrowing."""
    if x.type == ty:
        return x
    e = lambda t: elem(t)
    fx, ft = isinstance(e(x.type), FloatType), isinstance(e(ty), FloatType)
    if fx and ft:
        wide = FloatType(e(ty)).width > FloatType(e(x.type)).width
        return (arith.ExtFOp if wide else arith.TruncFOp)(ty, x).result
    if not fx and not ft:
        wide = IntegerType(e(ty)).width > IntegerType(e(x.type)).width
        return (arith.ExtSIOp if wide else arith.TruncIOp)(ty, x).result
    raise NotImplementedError(f"{NAME}: a dot between {x.type} and {ty}")


def elem(ty):
    try:
        return VectorType(ty).element_type
    except (TypeError, ValueError):
        return ty


def delinear(c, sizes):
    """The row-major digits of `c` over `sizes` (index values)."""
    out, rest = [], c
    for k, s in enumerate(sizes):
        stride = 1
        for t in sizes[k + 1:]:
            stride *= t
        out.append(arith.RemUIOp(arith.DivUIOp(c, cst(stride)).result, cst(s)).result if k else
                   arith.DivUIOp(c, cst(stride)).result)
    return out


def by(name, a, b):
    from mlir.ir import Operation
    return Operation.create(name, results=[a.type], operands=[a, b]).results[0]


def strided_view(op, mem, indices, vt):
    """(a one-dimensional view of `mem`'s buffer holding the `count` elements, `stride` apart, a strided access of vector
    type `vt` through `mem` at `indices` touches, count, a buffer of `vt`'s elements made at the function's start): llc
    of the host crashes on llvm's vp.strided intrinsics, so the access is a loop copying them through the buffer."""
    from mlir.ir import ShapedType
    so = strides_and_offset(mem)
    dyn = ShapedType.get_dynamic_stride_or_offset()
    if so is None or dyn in so[0]:
        raise NotImplementedError(f"a strided access through a memref with no static layout: {op}")
    count = min(IntegerAttr(op.attributes["count"]).value, vt.shape[0])
    stride = IntegerAttr(op.attributes["stride"]).value
    off = memref.ExtractStridedMetadataOp(mem).results[1] if so[1] == dyn else cst(so[1])
    for i, st in zip(indices, so[0]):
        off = arith.AddIOp(off, arith.MulIOp(i, cst(st)).result).result
    view_ty = MemRefType.get([count], vt.element_type, Attribute.parse(f"strided<[{stride}], offset: ?>"))
    view = memref.ReinterpretCastOp(view_ty, mem, [off], [], [], static_offsets=[dyn], static_sizes=[count],
                                    static_strides=[stride]).result
    func = getattr(op.parent, "operation", op.parent)
    while func.name != "func.func":
        func = getattr(func.parent, "operation", func.parent)
    entry = func.regions[0].blocks[0]
    with InsertionPoint.at_block_begin(entry):
        buf = memref.AllocaOp(MemRefType.get(list(vt.shape), vt.element_type), [], []).result
    return view, count, buf
