"""pytorchsim-lower-transfer: every pytorchsim.transfer a copy done where it is issued, from
what the op states (any rank, delinearize, subview, bounds, pad, runtime strides, gather index), the scratchpad tile
read and written at its coordinates. A bf16 or 8-bit float in DRAM is widened to the f32 tile host-legalize-float-types
made of it as it is loaded and narrowed as it is stored; the 8-bit floats left in DRAM's types are i8 after."""
from mlir.dialects import arith, memref, scf
from mlir.ir import (
    DenseI32ArrayAttr, DenseI64ArrayAttr, FloatType, IndexType, InsertionPoint, IntegerAttr, IntegerType, MemRefType,
    Operation, ShapedType, StridedLayoutAttr, Type)

from ....dialect.pytorchsim import POINTER_TILE_BASE, TransferOp, WaitOp, delinearized_offset, is_load
from ....support import fp8
from ....support.passes import pass_name
from ....support.descriptor import TransferFacts
from ....support.ir_utils import const_int, strides_and_offset, walk_ops
from . import tiles as tl
from .legalize_float_types import from_bits, to_bits, _kind

NAME = pass_name(__name__)
UINT16 = 0xFFFF


def run(module, **_):
    """Each transfer replaced by its copy loops, refused when it is sub-tiled or at a scratchpad offset, or when a
    pytorchsim.wait reaches it: no pass the host runs places one."""
    top = module.operation.regions[0].blocks[0]
    for w in (o for o in walk_ops(top) if o.operation.name == WaitOp.OPERATION_NAME):
        raise NotImplementedError(f"{NAME}: a wait reached the host, which has none to place: {w}")
    for op in [o.operation for o in walk_ops(top) if o.operation.name == TransferOp.OPERATION_NAME]:
        facts = TransferFacts(op)
        if facts.subtile is not None:
            raise NotImplementedError(f"a sub-tiled transfer: {op}")
        if const_int(facts.sram_offset) != 0:
            raise NotImplementedError(f"a transfer at a scratchpad offset: {op}")
        with InsertionPoint(op):
            _Copy(facts).build()
        op.erase()
    fp8.rewrite_storage(module)
    for op in [o.operation for o in walk_ops(top) if o.operation.name == "arith.bitcast"]:
        if op.operands[0].type == op.results[0].type:
            op.results[0].replace_all_uses_with(op.operands[0])
            op.erase()


def _loops(extents, body):
    """`body(ivs)` inside one scf.for per size above 1, a constant 0 for a size of 1."""
    def rec(k, ivs):
        if k == len(extents):
            body(ivs)
            return
        if extents[k] == 1:
            rec(k + 1, ivs + [tl.cst(0)])
            return
        loop = scf.ForOp(tl.cst(0), tl.cst(extents[k]), tl.cst(1))
        with InsertionPoint(loop.body):
            rec(k + 1, ivs + [loop.induction_variable])
            scf.YieldOp([])
    rec(0, [])


def _if(cond, results, then, orelse=None):
    """scf.if `cond`: `then()` (and `orelse()`) return the values yielded; the op's results."""
    op = Operation.create("scf.if", results=results, operands=[cond], regions=2)
    for region, fn in ((op.regions[0], then), (op.regions[1], orelse)):
        if fn is None and not results:
            continue
        with InsertionPoint(region.blocks.append()):
            vals = fn() if fn is not None else []
            Operation.create("scf.yield", results=[], operands=list(vals))
    return op.results


def _cmp(pred, a, b):
    return arith.CmpIOp(getattr(arith.CmpIPredicate, pred), a, b).result


def _and(conds):
    got = None
    for c in conds:
        got = c if got is None else arith.AndIOp(got, c).result
    return got


def _bits(esize):
    return IntegerType.get_signless(8 * esize)


def _as_elem(v, ty):
    """`v` as an element of type `ty`: a bitcast of the same width, as the DMA moves bytes; a byte and an i1 are
    each other's low bit."""
    if v.type == ty:
        return v
    if isinstance(ty, IntegerType) and isinstance(v.type, IntegerType):
        return (arith.TruncIOp if ty.width < v.type.width else arith.ExtUIOp)(ty, v).result
    if _bits_of(v.type) != _bits_of(ty):
        raise NotImplementedError(f"a DMA of {ty} elements over {v.type} ones: it moves the bytes of one element a time")
    return arith.BitcastOp(ty, v).result


class _Copy:
    """One transfer's loops: tile coordinate c in the subview and inside its bounds moves DRAM element
    dram_offset + sum(stride * c) (its delinearize basis elements for a delinearized axis) to or from the tile at c; outside bounds or the argument a
    load stores the pad and a store moves nothing."""

    def __init__(self, tx):
        self.tx = tx
        self.idx = IndexType.get()
        self.i64 = IntegerType.get_signless(64)
        self.shape = list(tx.tile_shape)
        self.rank = len(self.shape)
        self.subview = dict(tx.subview or {})
        self.lo = [self.subview[a][0] if a in self.subview else 0 for a in range(self.rank)]
        self.hi = [self.subview[a][1] if a in self.subview else self.shape[a] for a in range(self.rank)]
        self.load = is_load(tx.op)

    def build(self):
        tx = self.tx
        self.sram_type = MemRefType(tx.sram.type)
        self.elem = self.sram_type.element_type
        dram_ty = MemRefType(tx.dram.type)
        # The element the DMA moves: DRAM's narrow float where the tile is its f32, else the tile's.
        self.kind = _kind(dram_ty.element_type) if str(self.elem) == "f32" else None
        self.moved = dram_ty.element_type if self.kind else self.elem
        self.esize = (_bits_of(self.moved) + 7) // 8 if self.kind else tx.bytes
        so = strides_and_offset(tx.dram.type)
        if len(dram_ty.shape) != 1 or so is None or so[0] != [1] or so[1] == ShapedType.get_dynamic_stride_or_offset():
            raise NotImplementedError(f"a DRAM side that is not one unit-stride run of known offset: {dram_ty}")
        self.dram_off, self.dram_n = so[1], dram_ty.shape[0]
        self.dram_elem = dram_ty.element_type
        self.by_bytes = (_bits_of(self.dram_elem) + 7) // 8 != self.esize
        self.delinearize = tx.delinearize or {}
        self.dyn = {a: v for a, v in tx.dyn_strides}
        self.back = {a: arith.IndexCastOp(self.idx, v).result for a, v in self.dyn.items()}
        self.contiguous_axis = self._get_contiguous_axis()
        extents = [self.hi[a] - self.lo[a] for a in range(self.rank)]
        if self.contiguous_axis is not None:
            extents[self.contiguous_axis] = 1
        if any(e <= 0 for e in extents):
            return
        self._nest(self._order(extents), extents)

    def _order(self, extents):
        """The axes outermost first: the axis of the smallest static DRAM stride innermost (ties and the contiguous-axis
        case keep tile order), the rest in tile order; a runtime-stride or delinearized axis stays outer, and a store
        with a stride-0 axis keeps tile order, as the last write to an address is the one that stays."""
        tx = self.tx
        order = list(range(self.rank))
        if self.contiguous_axis is not None:
            return order
        if not self.load and any(extents[a] > 1 and not tx.dram_strides[a] and a not in self.dyn for a in order):
            return order
        cands = [(abs(tx.dram_strides[a]), -a) for a in order
                 if extents[a] > 1 and a not in self.dyn and a not in self.delinearize]
        if not cands:
            return order
        best = -min(cands)[1]
        return [a for a in order if a != best] + [best]

    def _nest(self, order, extents):
        """One scf.for per axis of extent above 1 in `order`; each axis's bounds condition and DRAM offset term are
        computed where its induction variable is defined and passed inward."""
        ivs, coord = [None] * self.rank, [None] * self.rank

        def rec(k, at, have):
            if k == len(order):
                self.element(ivs, coord, at, have)
                return
            a = order[k]

            def inner(iv):
                ivs[a] = iv
                coord[a] = arith.AddIOp(iv, tl.cst(self.lo[a])).result if self.lo[a] else iv
                h = have
                if self._bounded(a):
                    cond = _and([_cmp("uge", coord[a], self._bound(a, 0)), _cmp("ult", coord[a], self._bound(a, 1))])
                    h = cond if h is None else _and([h, cond])
                term = self._axis_term(a, iv, coord[a])
                rec(k + 1, at if term is None else arith.AddIOp(at, term).result, h)
            if extents[a] == 1:
                inner(tl.cst(0))
                return
            loop = scf.ForOp(tl.cst(0), tl.cst(extents[a]), tl.cst(1))
            with InsertionPoint(loop.body):
                inner(loop.induction_variable)
                scf.YieldOp([])
        rec(0, self.tx.dram_offset, None)

    def _axis_term(self, a, iv, c):
        """The DRAM offset `axis` adds at induction variable `iv` and coordinate `c`, None when it adds none."""
        tx = self.tx
        if a in self.delinearize:
            return self._delinearized_offset(self.delinearize[a], c)
        s = self.back[a] if a in self.dyn else (tl.cst(tx.dram_strides[a]) if tx.dram_strides[a] else None)
        return None if s is None else arith.MulIOp(iv, s).result

    def _bounded(self, axis):
        return any(a == axis for a, _, _ in self.tx.masked_pairs)

    def _get_contiguous_axis(self):
        """The innermost axis moving more than one element whose elements are contiguous in DRAM and in the tile, moved
        whole by one copy: nothing makes its elements differ (no bounds, delinearize, runtime stride or conversion), and
        a gather's index, read once per outer coordinate, names a row on another axis."""
        tx = self.tx
        more = [a for a in range(self.rank) if self.hi[a] - self.lo[a] > 1]
        if not more or tx.dram_bound or self.elem != tx.dram_ty.element_type or self.by_bytes or self.kind:
            return None
        last = more[-1]
        if tx.indirect and (tx.pointer_tile or tx.gather_axis in (None, last)):
            return None
        if (tx.tile_stride[last] != 1 or tx.dram_strides[last] != 1
                or last in self.delinearize or last in self.dyn or self._bounded(last)):
            return None
        return last

    def _bound(self, axis, which):
        """The bounds `which` (0 low, 1 high) of `axis` as an index value, read as the DMA reads it: a 32-bit field,
        sign-extended to the 64 bits a coordinate is compared in unsigned."""
        for ax, lo, hi in self.tx.masked_pairs:
            if ax == axis:
                i32 = IntegerType.get_signless(32)
                return arith.IndexCastOp(self.idx, arith.IndexCastOp(i32, (lo, hi)[which]).result).result
        raise AssertionError(axis)

    def _delinearized_offset(self, basis, c):
        """delinearized_offset(basis elements, c) as index arithmetic."""
        total = None
        for d in reversed(basis):
            if d.radix:
                j, c = arith.RemUIOp(c, tl.cst(d.radix)).result, arith.DivUIOp(c, tl.cst(d.radix)).result
            else:
                j, c = c, tl.cst(0)
            if d.modulus:
                x = arith.AddIOp(tl.cst(d.phase), arith.MulIOp(j, tl.cst(d.stride)).result).result
                w = tl.cst(d.modulus)
                m = arith.RemSIOp(arith.AddIOp(arith.RemSIOp(x, w).result, w).result, w).result
                term = arith.SubIOp(m, tl.cst(d.phase)).result
            else:
                term = arith.MulIOp(j, tl.cst(d.stride)).result
            total = term if total is None else arith.AddIOp(total, term).result
        return total

    def element(self, ivs, coord, at, have):
        tx = self.tx
        tile = coord if self.sram_type.rank else []
        if tx.indirect:
            at = self._indexed(at, coord, tile, have)
        if tx.pointer_tile and tx.dram_bound:
            addr = self._pointer_address(at)
            inside = _cmp("sge", addr, arith.ConstantOp(self.i64, 0).result)
            have = inside if have is None else _and([have, inside])
        elif tx.dram_bound and not tx.pointer_tile:
            seen = arith.AddIOp(at, tl.cst(self.dram_off)).result
            bound = _cmp("ult", seen, tl.cst(self.dram_n))
            if self.by_bytes:
                dbytes = (_bits_of(self.dram_elem) + 7) // 8
                seen = arith.AddIOp(at, tl.cst(self.dram_off * dbytes // self.esize)).result
                bound = _cmp("ult", seen, tl.cst(self.dram_n * dbytes // self.esize))
            have = bound if have is None else _and([have, bound])
        if self.contiguous_axis is not None:
            self._copy_contiguous(have, at, tile)
        elif self.load:
            self._load(have, at, tile)
        elif have is None:
            self._store(at, tile)
        else:
            _if(have, [], lambda: self._store(at, tile) or [])

    def _view(self, base, at, n, axis):
        """The n elements of `base` from coordinate `at` on along `axis`, as a contiguous 1-D view."""
        dyn = ShapedType.get_dynamic_stride_or_offset()
        mt = MemRefType(base.type)
        ty = MemRefType.get([n], mt.element_type, StridedLayoutAttr.get(dyn, [1]), mt.memory_space)
        return Operation.create("memref.subview", results=[ty], operands=[base] + at, attributes={
            "static_offsets": DenseI64ArrayAttr.get([dyn] * mt.rank),
            "static_sizes": DenseI64ArrayAttr.get([n if a == axis else 1 for a in range(mt.rank)]),
            "static_strides": DenseI64ArrayAttr.get([1] * mt.rank),
            "operandSegmentSizes": DenseI32ArrayAttr.get([1, mt.rank, 0, 0])}).results[0]

    def _copy_contiguous(self, have, at, tile):
        """The contiguous axis as one memref.copy where it holds data; the pad where it does not."""
        n = self.hi[self.contiguous_axis] - self.lo[self.contiguous_axis]
        dram, sram = self.tx.dram, self.tx.sram
        def move():
            a, b = self._view(dram, [at], n, 0), self._view(sram, tile, n, self.contiguous_axis)
            Operation.create("memref.copy", operands=[a, b] if self.load else [b, a])
            return []

        def pad():
            def one(ivs):
                memref.StoreOp(self._pad(), sram, [arith.AddIOp(x, ivs[0]).result if k == self.contiguous_axis else x
                                                    for k, x in enumerate(tile)])
            _loops([n], one)
            return []
        if have is None:
            move()
        elif self.load:
            _if(have, [], move, pad)
        else:
            _if(have, [], move)

    def _indexed(self, at, coord, tile, have):
        """`at` moved by the entry of the index buffer this position names, read only where it holds data: the entry
        of the coordinate on the gather axis, along the buffer's one axis of more than one entry, or the one at the
        tile's own coordinate."""
        tx = self.tx
        if tx.gather_axis is not None:
            shape = list(MemRefType(tx.gather_indices.type).shape)
            big = next((d for d, k in enumerate(shape) if k != 1), len(shape) - 1)
            where = [coord[tx.gather_axis] if d == big else tl.cst(0) for d in range(len(shape))]
        else:
            shape = list(MemRefType(tx.gather_indices.type).shape)
            where = tile if shape == self.shape[:len(tile)] else self._regrouped(tile, shape)
        if tx.dyn_ostride is not None:
            stride = arith.AndIOp(arith.IndexCastOp(self.idx, tx.dyn_ostride).result, tl.cst(UINT16)).result
        else:
            stride = tl.cst(IntegerAttr(tx.op.attributes["offset_stride"]).value & UINT16)

        def read():
            v = memref.LoadOp(tx.gather_indices, where).result
            wide = arith.ExtSIOp(self.i64, v).result if v.type != self.i64 else v
            return [arith.MulIOp(arith.IndexCastOp(self.idx, wide).result, stride).result]
        if have is None:
            (moved,) = read()
        else:
            (moved,) = _if(have, [self.idx], read, lambda: [tl.cst(0)])
        return arith.AddIOp(at, moved).result

    def _regrouped(self, tile, shape):
        """The coordinate in an index buffer of `shape` of the element at `tile`'s coordinate, counted in row-major order."""
        lin = tl.cst(0)
        for c, n in zip(tile, self.shape):
            lin = arith.AddIOp(arith.MulIOp(lin, tl.cst(n)).result, c).result
        return tl.delinear(lin, shape)

    def _pad(self):
        tx = self.tx
        bits = _bits(self.esize)
        if tx.dyn_pad is not None:
            v = arith.TruncIOp(bits, tx.dyn_pad).result if bits.width < 64 else tx.dyn_pad
        else:
            v = arith.ConstantOp(bits, IntegerAttr.get(bits, _signed(tx.pad & ((1 << bits.width) - 1),
                                                                       bits.width))).result
        return from_bits(v, self.kind) if self.kind else _as_elem(v, self.elem)

    def _byte_address(self, at):
        """The address of the tile element `at` of a DRAM argument whose element is not the tile's: the argument's bytes are
        counted in tile elements, as the descriptor counts them."""
        i64 = self.i64
        base = memref.ExtractAlignedPointerAsIndexOp(self.tx.dram).result
        off = tl.cst(self.dram_off * ((_bits_of(self.dram_elem) + 7) // 8))
        where = arith.AddIOp(base, arith.AddIOp(off, arith.MulIOp(at, tl.cst(self.esize)).result).result).result
        return Operation.create("llvm.inttoptr", results=[Type.parse("!llvm.ptr")],
                                operands=[arith.IndexCastOp(i64, where).result]).results[0]

    def _pointer_address(self, at):
        """The absolute address of a pointer tile's element `at`: POINTER_TILE_BASE plus `at` elements, the inverse of
        the index the frontend built."""
        scaled = arith.MulIOp(arith.IndexCastOp(self.i64, at).result,
                              arith.ConstantOp(self.i64, self.esize).result).result
        return arith.AddIOp(scaled, arith.ConstantOp(self.i64, POINTER_TILE_BASE).result).result

    def _address(self, at):
        if self.tx.pointer_tile:
            return Operation.create("llvm.inttoptr", results=[Type.parse("!llvm.ptr")],
                                    operands=[self._pointer_address(at)]).results[0]
        return self._byte_address(at)

    def _dram_load(self, at):
        if self.tx.pointer_tile:
            return Operation.create("llvm.load", results=[_bits(self.esize)], operands=[self._address(at)],
                                    attributes={"alignment": IntegerAttr.get(self.i64, 1)}).results[0]
        if not self.by_bytes:
            return memref.LoadOp(self.tx.dram, [at]).result
        return Operation.create("llvm.load", results=[_bits(self.esize)], operands=[self._byte_address(at)],
                                attributes={"alignment": IntegerAttr.get(self.i64, 1)}).results[0]

    def _load(self, have, at, tile):
        def read():
            if self.kind:
                return [from_bits(_as_elem(self._dram_load(at), _bits(self.esize)), self.kind)]
            return [_as_elem(self._dram_load(at), self.elem)]
        if have is None:
            (v,) = read()
        else:
            (v,) = _if(have, [self.elem], read, lambda: [self._pad()])
        memref.StoreOp(v, self.tx.sram, tile)

    def _store(self, at, tile):
        v = memref.LoadOp(self.tx.sram, tile).result
        if self.kind:
            v = to_bits(v, self.kind)
        if self.by_bytes or self.tx.pointer_tile:
            Operation.create("llvm.store", operands=[_as_elem(v, _bits(self.esize)), self._address(at)],
                             attributes={"alignment": IntegerAttr.get(self.i64, 1)})
            return
        memref.StoreOp(_as_elem(v, self.dram_elem), self.tx.dram, [at])


def _signed(v, width):
    return v - (1 << width) if v >> (width - 1) else v


def _bits_of(ty):
    from ....support.ir_utils import elem_bits
    return elem_bits(ty)
