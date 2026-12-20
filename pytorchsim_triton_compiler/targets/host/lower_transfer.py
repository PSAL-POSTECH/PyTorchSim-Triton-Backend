"""pytorchsim-lower-transfer: every pytorchsim.transfer a copy done where it is issued, from
what the op states (any rank, cut, piece subview, bounds, pad, runtime strides, gather index), over the host's memory
for the scratchpad (spad.py)."""
from mlir.dialects import arith, memref, scf
from mlir.ir import (
    DenseI32ArrayAttr, DenseI64ArrayAttr, FloatType, IndexType, InsertionPoint, IntegerAttr, IntegerType, MemRefType,
    Operation, ShapedType, StridedLayoutAttr, Type)

from ...dialect.pytorchsim import DRAM_ARG_POINTER_TILE, TransferOp, WaitOp, delinearized_offset, is_load
from ...passes import pass_name
from ...passes.utils.bank_layout import is_uniform
from ...passes.utils.descriptor import TransferFacts
from ...passes.utils.ir_utils import strides_and_offset, walk_ops
from . import spad

NAME = pass_name(__name__)
UINT16 = 0xFFFF


def run(module, vectorlane=None, **_):
    """Each transfer replaced by its copy loops, refused when it moves a pointer tile (absolute addresses) or a sub-tiled
    walk, or when a pytorchsim.wait reaches it: no pass the host runs places one."""
    if vectorlane is None:
        raise ValueError(f"{NAME} needs the lane count: pass vectorlane=machine.VECTORLANE_SIZE.")
    top = module.operation.regions[0].blocks[0]
    for w in (o for o in walk_ops(top) if o.operation.name == WaitOp.OPERATION_NAME):
        raise NotImplementedError(f"{NAME}: a wait reached the host, which has none to place: {w}")
    for op in [o.operation for o in walk_ops(top) if o.operation.name == TransferOp.OPERATION_NAME]:
        facts = TransferFacts(op)
        if facts.pointer_tile:
            raise NotImplementedError(f"a pointer tile holds the absolute addresses of one run, which a host run "
                                      f"cannot reproduce: {op}")
        if facts.subtile is not None:
            raise NotImplementedError(f"a sub-tiled transfer: {op}")
        with InsertionPoint(op):
            _Copy(module, facts, vectorlane).build()
        op.erase()


def _loops(extents, body):
    """`body(ivs)` inside one scf.for per size above 1, a constant 0 for a size of 1."""
    def rec(k, ivs):
        if k == len(extents):
            body(ivs)
            return
        if extents[k] == 1:
            rec(k + 1, ivs + [spad.cst(0)])
            return
        loop = scf.ForOp(spad.cst(0), spad.cst(extents[k]), spad.cst(1))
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


def _or(conds):
    got = None
    for c in conds:
        got = c if got is None else arith.OrIOp(got, c).result
    return got


def _true():
    i1 = IntegerType.get_signless(1)
    return arith.ConstantOp(i1, IntegerAttr.get(i1, 1)).result


def _not(c):
    return arith.XOrIOp(c, _true()).result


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
    dram_offset + sum(stride * c) (cut basis for a cut axis) to or from the tile's bank; outside a bounds or the argument a
    load stores the pad and a store moves nothing."""

    def __init__(self, module, tx, lanes):
        self.module, self.tx, self.lanes = module, tx, lanes
        self.idx = IndexType.get()
        self.i64 = IntegerType.get_signless(64)
        self.shape = list(tx.tile_shape)
        self.rank = len(self.shape)
        self.subview = dict(tx.subview or {})
        self.lo = [self.subview[a][0] if a in self.subview else 0 for a in range(self.rank)]
        self.hi = [self.subview[a][1] if a in self.subview else self.shape[a] for a in range(self.rank)]
        self.load = is_load(tx.op)
        self.uniform = tx.uniform

    def build(self):
        tx = self.tx
        self.sram_type = MemRefType(tx.sram.type)
        self.elem = self.sram_type.element_type
        self.esize = tx.bytes
        dram_ty = MemRefType(tx.dram.type)
        so = strides_and_offset(tx.dram.type)
        if len(dram_ty.shape) != 1 or so is None or so[0] != [1] or so[1] == ShapedType.get_dynamic_stride_or_offset():
            raise NotImplementedError(f"a DRAM side that is not one unit-stride run of known offset: {dram_ty}")
        self.dram_off, self.dram_n = so[1], dram_ty.shape[0]
        self.dram_elem = dram_ty.element_type
        self.by_bytes = (_bits_of(self.dram_elem) + 7) // 8 != self.esize
        sram_so = spad.layout(tx.sram)
        self.sbase = (arith.AddIOp(spad.cst(sram_so[1]), tx.sram_offset).result if self.sram_type.rank
                      else spad.cst(sram_so[1]))
        self.flat, self.bank, _ = spad.flat_ref(self.module, spad.root_global(tx.sram), self.lanes)
        st = list(tx.tile_stride)
        if not self.uniform:
            outer = -(-self.shape[0] // self.lanes)
            st0 = st[0]
            st = [st0] + [s // self.shape[0] * outer if s > st0 else s for s in st[1:]]
        self.stride = st
        if tx.indirect:
            self.iflat, self.ibank, _ = spad.flat_ref(self.module, spad.root_global(tx.gather_indices), self.lanes)
        self.delinearize = tx.delinearize or {}
        self.dyn = {a: v for a, v in tx.dyn_strides}
        self.back = {a: arith.IndexCastOp(self.idx, v).result for a, v in self.dyn.items()}
        self.contiguous_axis = self._get_contiguous_axis()
        extents = [self.hi[a] - self.lo[a] for a in range(self.rank)]
        if self.contiguous_axis is not None:
            extents[self.contiguous_axis] = 1
        if any(e <= 0 for e in extents):
            return
        if self.uniform and self.load:
            _loops([self.lanes] + extents, lambda ivs: self.element(ivs[1:], ivs[0]))
        else:
            _loops(extents, lambda ivs: self.element(ivs, None))

    def _bounded(self, axis):
        return any(a == axis for a, _, _ in self.tx.masked_pairs)

    def _get_contiguous_axis(self):
        """The innermost axis moving more than one element whose elements are one contiguous run of DRAM and of the bank,
        whole by one copy: nothing makes its elements differ (no bounds, delinearize, runtime stride or conversion)."""
        tx = self.tx
        more = [a for a in range(self.rank) if self.hi[a] - self.lo[a] > 1]
        if not more or tx.indirect or tx.dram_bound or self.elem != tx.dram_ty.element_type or self.by_bytes:
            return None
        last = more[-1]
        if ((last == 0 and not self.uniform) or self.stride[last] != 1 or tx.dram_strides[last] != 1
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
                j, c = arith.RemUIOp(c, spad.cst(d.radix)).result, arith.DivUIOp(c, spad.cst(d.radix)).result
            else:
                j, c = c, spad.cst(0)
            if d.modulus:
                x = arith.AddIOp(spad.cst(d.phase), arith.MulIOp(j, spad.cst(d.stride)).result).result
                w = spad.cst(d.modulus)
                m = arith.RemSIOp(arith.AddIOp(arith.RemSIOp(x, w).result, w).result, w).result
                term = arith.SubIOp(m, spad.cst(d.phase)).result
            else:
                term = arith.MulIOp(j, spad.cst(d.stride)).result
            total = term if total is None else arith.AddIOp(total, term).result
        return total

    def element(self, ivs, lane_all):
        tx = self.tx
        coord = [arith.AddIOp(v, spad.cst(self.lo[a])).result if self.lo[a] else v for a, v in enumerate(ivs)]
        conds = [_and([_cmp("uge", coord[a], self._bound(a, 0)), _cmp("ult", coord[a], self._bound(a, 1))])
                 for a in sorted({a for a, _, _ in tx.masked_pairs})]
        have = _and(conds)
        at = tx.dram_offset
        for a in range(self.rank):
            if a in self.delinearize:
                at = arith.AddIOp(at, self._delinearized_offset(self.delinearize[a], coord[a])).result
            else:
                s = self.back[a] if a in self.dyn else (spad.cst(tx.dram_strides[a]) if tx.dram_strides[a] else None)
                if s is not None:
                    at = arith.AddIOp(at, arith.MulIOp(ivs[a], s).result).result
        if self.uniform:
            lane = spad.cst(0) if lane_all is None else lane_all
            rel = spad.cst(0)
            for a in range(self.rank):
                if self.stride[a]:
                    rel = arith.AddIOp(rel, arith.MulIOp(coord[a], spad.cst(self.stride[a])).result).result
        else:
            lane = arith.RemUIOp(coord[0], spad.cst(self.lanes)).result
            rel = arith.MulIOp(arith.DivUIOp(coord[0], spad.cst(self.lanes)).result, spad.cst(self.stride[0])).result
            for a in range(1, self.rank):
                if self.stride[a]:
                    rel = arith.AddIOp(rel, arith.MulIOp(coord[a], spad.cst(self.stride[a])).result).result
        if tx.indirect:
            at = self._indexed(at, coord, lane, rel, have)
        if tx.dram_bound:
            seen = arith.AddIOp(at, spad.cst(self.dram_off)).result
            bound = _cmp("ult", seen, spad.cst(self.dram_n))
            if self.by_bytes:
                dbytes = (_bits_of(self.dram_elem) + 7) // 8
                seen = arith.AddIOp(at, spad.cst(self.dram_off * dbytes // self.esize)).result
                bound = _cmp("ult", seen, spad.cst(self.dram_n * dbytes // self.esize))
            have = bound if have is None else _and([have, bound])
        spad_at = arith.AddIOp(arith.MulIOp(lane, spad.cst(self.bank)).result, arith.AddIOp(self.sbase, rel).result).result
        if self.contiguous_axis is not None:
            self._copy_contiguous(have, at, spad_at)
        elif self.load:
            self._load(have, at, spad_at)
        elif have is None:
            self._store(at, spad_at)
        else:
            _if(have, [], lambda: self._store(at, spad_at) or [])

    def _view(self, base, at, n):
        """The n elements of 1-D `base` from `at` on, as a contiguous view."""
        dyn = ShapedType.get_dynamic_stride_or_offset()
        ty = MemRefType.get([n], MemRefType(base.type).element_type, StridedLayoutAttr.get(dyn, [1]))
        return Operation.create("memref.subview", results=[ty], operands=[base, at], attributes={
            "static_offsets": DenseI64ArrayAttr.get([dyn]), "static_sizes": DenseI64ArrayAttr.get([n]),
            "static_strides": DenseI64ArrayAttr.get([1]),
            "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1, 0, 0])}).results[0]

    def _copy_contiguous(self, have, at, spad_at):
        """The contiguous axis as one memref.copy where it holds data; the pad where it does not."""
        n = self.hi[self.contiguous_axis] - self.lo[self.contiguous_axis]
        dram, bank = self.tx.dram, self.flat
        at = at

        def move():
            a, b = self._view(dram, at, n), self._view(bank, spad_at, n)
            Operation.create("memref.copy", operands=[a, b] if self.load else [b, a])
            return []

        def pad():
            def one(ivs):
                memref.StoreOp(self._pad(), self.flat, [arith.AddIOp(spad_at, ivs[0]).result])
            _loops([n], one)
            return []
        if have is None:
            move()
        elif self.load:
            _if(have, [], move, pad)
        else:
            _if(have, [], move)

    def _indexed(self, at, coord, lane, rel, have):
        """`at` moved by the entry of the index buffer this position names, read only where it holds data: the entry
        of the coordinate on the gather axis, spread over the buffer's lanes, or the one at the tile's own place."""
        tx = self.tx
        if tx.gather_axis is not None:
            c = coord[tx.gather_axis]
            ln = spad.cst(1 if is_uniform(tx.gather_indices) else min(MemRefType(tx.gather_indices.type).shape[0], self.lanes))
            where = arith.AddIOp(arith.MulIOp(arith.RemUIOp(c, ln).result, spad.cst(self.ibank)).result,
                                 arith.DivUIOp(c, ln).result).result
        else:
            where = arith.AddIOp(arith.MulIOp(lane, spad.cst(self.ibank)).result, rel).result
        if tx.dyn_ostride is not None:
            stride = arith.AndIOp(arith.IndexCastOp(self.idx, tx.dyn_ostride).result, spad.cst(UINT16)).result
        else:
            stride = spad.cst(IntegerAttr(tx.op.attributes["offset_stride"]).value & UINT16)

        def read():
            v = memref.LoadOp(self.iflat, [where]).result
            wide = arith.ExtSIOp(self.i64, v).result if v.type != self.i64 else v
            return [arith.MulIOp(arith.IndexCastOp(self.idx, wide).result, stride).result]
        if have is None:
            (moved,) = read()
        else:
            (moved,) = _if(have, [self.idx], read, lambda: [spad.cst(0)])
        return arith.AddIOp(at, moved).result

    def _pad(self):
        tx = self.tx
        bits = _bits(self.esize)
        if tx.dyn_pad is not None:
            v = arith.TruncIOp(bits, tx.dyn_pad).result if bits.width < 64 else tx.dyn_pad
        else:
            v = arith.ConstantOp(bits, IntegerAttr.get(bits, _signed(tx.pad & ((1 << bits.width) - 1),
                                                                       bits.width))).result
        return _as_elem(v, self.elem)

    def _byte_address(self, at):
        """The address of the tile element `at` of a DRAM argument whose element is not the tile's: the argument's bytes are
        counted in tile elements, as the descriptor counts them."""
        i64 = self.i64
        base = memref.ExtractAlignedPointerAsIndexOp(self.tx.dram).result
        off = spad.cst(self.dram_off * ((_bits_of(self.dram_elem) + 7) // 8))
        where = arith.AddIOp(base, arith.AddIOp(off, arith.MulIOp(at, spad.cst(self.esize)).result).result).result
        return Operation.create("llvm.inttoptr", results=[Type.parse("!llvm.ptr")],
                                operands=[arith.IndexCastOp(i64, where).result]).results[0]

    def _dram_load(self, at):
        if not self.by_bytes:
            return memref.LoadOp(self.tx.dram, [at]).result
        return Operation.create("llvm.load", results=[_bits(self.esize)], operands=[self._byte_address(at)],
                                attributes={"alignment": IntegerAttr.get(self.i64, 1)}).results[0]

    def _load(self, have, at, spad_at):
        def read():
            return [_as_elem(self._dram_load(at), self.elem)]
        if have is None:
            (v,) = read()
        else:
            (v,) = _if(have, [self.elem], read, lambda: [self._pad()])
        memref.StoreOp(v, self.flat, [spad_at])

    def _store(self, at, spad_at):
        v = memref.LoadOp(self.flat, [spad_at]).result
        if self.by_bytes:
            Operation.create("llvm.store", operands=[_as_elem(v, _bits(self.esize)), self._byte_address(at)],
                             attributes={"alignment": IntegerAttr.get(self.i64, 1)})
            return
        memref.StoreOp(_as_elem(v, self.dram_elem), self.tx.dram, [at])


def _signed(v, width):
    return v - (1 << width) if v >> (width - 1) else v


def _bits_of(ty):
    from ...passes.utils.ir_utils import elem_bits
    return elem_bits(ty)
