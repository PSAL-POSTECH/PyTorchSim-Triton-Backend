"""What the host target's whole-tile rules share: where an element of a scratchpad tile sits in the host's plain memory
(a scratchpad tile is lane-banked: row i0 of it in lane i0 % lanes, trip i0 // lanes), loops over a tile's extents, a dot operand widened once, and the addresses of a strided access's elements."""
from mlir.dialects import arith, llvm, memref, scf
from mlir.ir import (
    AffineDimExpr, FloatType, IndexType, InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation, VectorType)

from ...passes.utils.ir_utils import elem_bytes, strides_and_offset
from . import spad

NAME = "pytorchsim-host-tiles"


def layout(mem):
    """(strides, offset) of the tile `mem` as index values: the type's when it states them, else what the view's
    descriptor holds (a view at a loop's offset)."""
    from mlir.ir import Operation, ShapedType
    dyn = ShapedType.get_dynamic_stride_or_offset()
    while True:
        d = getattr(getattr(mem, "owner", None), "operation", getattr(mem, "owner", None))
        so = strides_and_offset(mem.type)
        if (so is not None and dyn not in so[0] and so[1] != dyn) or getattr(d, "name", None) != "memref.cast":
            break
        mem = d.operands[0]
    mt = MemRefType(mem.type)
    if so is not None and dyn not in so[0] and so[1] != dyn:
        return [spad.cst(s) for s in so[0]], spad.cst(so[1])
    rank = mt.rank
    idx = IndexType.get()
    base = MemRefType.get([], mt.element_type, None, mt.memory_space)
    got = Operation.create("memref.extract_strided_metadata", results=[base, idx] + [idx] * (2 * rank),
                           operands=[mem]).results
    return list(got)[2 + rank:], got[1]


def locate(module, lanes, mem, idx, lane=None):
    """(flat global, index in it) of element `idx` (index values) of scratchpad tile `mem`, a whole-tile read of the
    lane and bank the element is in."""
    flat, bank, elem = spad.flat_ref(module, spad.root_global(mem), lanes)
    shape = list(MemRefType(mem.type).shape)
    strides, off = layout(mem)
    if shape and shape[0] > 1:
        lane = arith.RemUIOp(idx[0], spad.cst(lanes)).result
        trip = arith.DivUIOp(idx[0], spad.cst(lanes)).result
    else:
        lane, trip = (spad.cst(0) if lane is None else lane), spad.cst(0)
    at = arith.AddIOp(off, arith.MulIOp(trip, strides[0] if strides else spad.cst(0)).result).result
    for i, s in zip(idx[1:], strides[1:]):
        at = arith.AddIOp(at, arith.MulIOp(i, s).result).result
    return flat, arith.AddIOp(arith.MulIOp(lane, spad.cst(bank)).result, at).result, elem


def map_dims(m, idx):
    """The index values of a result of an indexing map over the loop variables `idx`."""
    out = []
    for e in m.results:
        if isinstance(e, AffineDimExpr):
            out.append(idx[e.position])
        else:
            raise NotImplementedError(f"{NAME}: an indexing map result that is no loop variable: {m}")
    return out


def loops(extents, body, inits=()):
    """`body(ivs, carried) -> carried` in one scf.for per size, outermost first, the values carried by the
    innermost; the loops' results."""
    def rec(k, ivs, carried):
        if k == len(extents):
            return body(ivs, carried)
        loop = scf.ForOp(spad.cst(0), spad.cst(extents[k]), spad.cst(1), list(carried))
        with InsertionPoint(loop.body):
            out = rec(k + 1, ivs + [loop.induction_variable], list(loop.inner_iter_args))
            scf.YieldOp(list(out))
        return list(loop.results)
    return rec(0, [], list(inits))


class Tile:
    """A dot operand: where element `idx` of it sits (a global and an offset), and whether a step along its axis
    `pos` moves by one element. A scratchpad tile is lane-banked (axis 0 splits over the lanes); a widened copy is plain."""

    def __init__(self, module, lanes, value, flat=None):
        self.module, self.lanes, self.value, self.flat = module, lanes, value, flat
        self.shape = list(MemRefType(value.type).shape)

    def addr(self, idx):
        if self.flat is None:
            flat, at, _ = locate(self.module, self.lanes, self.value, idx)
            return flat, at
        at = idx[0]
        for i, n in zip(idx[1:], self.shape[1:]):
            at = arith.AddIOp(arith.MulIOp(at, spad.cst(n)).result, i).result
        return self.flat, at

    def unit(self, pos):
        if self.flat is not None:
            return pos == len(self.shape) - 1
        so = strides_and_offset(self.value.type)
        return pos >= 1 and so is not None and so[0][pos] == 1


def widen(module, lanes, tile, acc_ty):
    """`tile` as a plain row-major buffer of `acc_ty`, filled once for the whole dot; (that tile, the buffer to free)."""
    elem = MemRefType(tile.value.type).element_type
    if str(elem) == str(acc_ty):
        return tile, None
    numel = 1
    for n in tile.shape:
        numel *= n
    buf = memref.AllocOp(MemRefType.get([numel], acc_ty), [], []).result
    out = Tile(module, lanes, tile.value, buf)

    def copy(ivs, _):
        flat, at = tile.addr(ivs)
        x = memref.LoadOp(flat, [at]).result
        if isinstance(acc_ty, FloatType) and isinstance(elem, IntegerType):
            x = arith.SIToFPOp(acc_ty, x).result
        else:
            x = (arith.ExtFOp if isinstance(acc_ty, FloatType) else arith.ExtSIOp)(acc_ty, x).result
        f2, a2 = out.addr(ivs)
        memref.StoreOp(x, f2, [a2])
        return []
    loops(tile.shape, copy)
    return out, buf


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
        out.append(arith.RemUIOp(arith.DivUIOp(c, spad.cst(stride)).result, spad.cst(s)).result if k else
                   arith.DivUIOp(c, spad.cst(stride)).result)
    return out


def by(name, a, b):
    from mlir.ir import Operation
    return Operation.create(name, results=[a.type], operands=[a, b]).results[0]


def strided_elements(op, mem, indices, vt):
    """([the i64 address of each of the `count` elements a strided access of vector type `vt` through `mem` at `indices`
    touches], their pointer type), `stride` elements apart: llc of the host crashes on llvm's vp.strided intrinsics, so
    the access is one scalar access per element."""
    from mlir.ir import ShapedType
    idx, i64 = IndexType.get(), IntegerType.get_signless(64)
    esize = elem_bytes(vt.element_type)
    so = strides_and_offset(mem)
    if so is None or ShapedType.get_dynamic_stride_or_offset() in list(so[0]) + [so[1]]:
        raise NotImplementedError(f"a strided access through a memref with no static layout: {op}")
    count = min(IntegerAttr(op.attributes["count"]).value, vt.shape[0])
    stride = IntegerAttr(op.attributes["stride"]).value

    def cst(ty, v):
        return arith.ConstantOp(ty, IntegerAttr.get(ty, v)).result
    off = cst(idx, so[1])
    for i, st in zip(indices, so[0]):
        off = arith.AddIOp(off, arith.MulIOp(i, cst(idx, st)).result).result
    addr = arith.AddIOp(memref.ExtractAlignedPointerAsIndexOp(mem).result,
                        arith.MulIOp(off, cst(idx, esize)).result).result
    base = arith.IndexCastOp(i64, addr).result
    return [llvm.IntToPtrOp(llvm.PointerType.get(0), arith.AddIOp(base, cst(i64, k * stride * esize)).result).result
            for k in range(count)]
