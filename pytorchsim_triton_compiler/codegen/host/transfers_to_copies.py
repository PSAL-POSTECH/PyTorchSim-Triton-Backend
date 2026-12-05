"""convert-transfers-to-copies: every pytorchsim.wait erased and every pytorchsim.transfer written as the loops
that move its data where it stands, element by element, as the target's DMA moves it (dma.hpp: the descriptor's
lanes, outer rounds, box, skips, clamps, fill, strides and index), over the host's plain memory for the
scratchpad (spad.py). The copy is done when it is issued, as QEMU's DMA is."""
from mlir.dialects import arith, memref, scf
from mlir.ir import (
    DenseI32ArrayAttr, DenseI64ArrayAttr, FloatType, IndexType, InsertionPoint, IntegerAttr, IntegerType, MemRefType,
    Operation, ShapedType, StridedLayoutAttr)

from ...dialect.pytorchsim import TransferOp, WaitOp
from ...passes import pass_name
from ...passes.utils.descriptor import TransferFacts
from ...passes.utils.ir_utils import strides_and_offset, walk_ops
from ...targets import target
from . import spad

NAME = pass_name(__name__)
VLANE_STRIDE = 1
UINT16 = 0xFFFF


def run(module, vectorlane=None, subtarget=None, **_):
    """The waits erased, then each transfer replaced by its copy loops, refused when legalize-transfers left
    it cut or wider than the target's descriptor, or when it moves a pointer tile (absolute addresses)."""
    if vectorlane is None:
        raise ValueError(f"{NAME} needs the lane count: pass vectorlane=machine.VECTORLANE_SIZE.")
    tgt = target(subtarget)
    top = module.operation.regions[0].blocks[0]
    for w in [o.operation for o in walk_ops(top) if o.operation.name == WaitOp.OPERATION_NAME]:
        w.erase()
    for op in [o.operation for o in walk_ops(top) if o.operation.name == TransferOp.OPERATION_NAME]:
        facts = TransferFacts(op)
        if facts.cut:
            raise RuntimeError(f"a cut transfer reached {NAME}: pytorchsim-legalize-transfers splits every "
                               f"cut into its pieces: {op}")
        if len(facts.tile_shape) > tgt.DMA_DIMS:
            raise RuntimeError(f"a transfer of rank {len(facts.tile_shape)} reached {NAME}: "
                               f"pytorchsim-legalize-transfers leaves every uncut transfer at rank <= "
                               f"{tgt.DMA_DIMS}: {op}")
        d = tgt.descriptor(op, vectorlane)
        if d.pointer_tile:
            raise NotImplementedError(f"a pointer tile holds the absolute addresses of one run, which a host run "
                                      f"cannot reproduce: {op}")
        with InsertionPoint(op):
            _Copy(module, d, vectorlane).emit()
        op.erase()


def _loops(extents, body):
    """`body(ivs)` inside one scf.for per extent above 1, a constant 0 for an extent of 1."""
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
    """One transfer's loops, mirroring Dma::dma_transfer, mvin and mvout in Coprocessor's dma.hpp."""

    def __init__(self, module, d, lanes):
        self.module, self.d, self.lanes = module, d, lanes
        d_shape, split = d.shape, d.split
        self.outer = -(-d_shape[split] // (VLANE_STRIDE * lanes))
        self.used = lanes if self.outer > 1 else -(-d_shape[split] // VLANE_STRIDE)
        self.block = list(d_shape)
        self.block[split] = VLANE_STRIDE
        self.bstride = list(d.spad)
        for i in range(4):
            if self.bstride[i] > d.spad[split]:
                self.bstride[i] = self.bstride[i] // d_shape[split] * VLANE_STRIDE * self.outer
        self.spad_outer = self.bstride[split] * VLANE_STRIDE
        self.i64 = IntegerType.get_signless(64)
        self.idx = IndexType.get()

    def emit(self):
        d = self.d
        self.sram_type = MemRefType(d.sram.type)
        self.elem = self.sram_type.element_type
        self.esize = d.element_bytes
        dram_ty = MemRefType(d.dram_ref.type)
        so = strides_and_offset(d.dram_ref.type)
        if len(dram_ty.shape) != 1 or so is None or so[0] != [1] or so[1] == ShapedType.get_dynamic_stride_or_offset():
            raise NotImplementedError(f"a DRAM side that is not one unit-stride run of known offset: {dram_ty}")
        self.dram_off, self.dram_n = so[1], dram_ty.shape[0]
        self.dram_elem = dram_ty.element_type
        sram_so = spad.layout(d.sram)
        self.sbase = (arith.AddIOp(spad.cst(sram_so[1]), d.sram_idx).result if self.sram_type.rank
                      else spad.cst(sram_so[1]))
        name = spad.root_global(d.sram)
        self.flat, self.bank, _ = spad.flat_ref(self.module, name, self.lanes)
        self.index = None
        if d.indirect is not None:
            ind = d.indirect
            iname = spad.root_global(ind.buffer)
            self.iflat, self.ibank, ielem = spad.flat_ref(self.module, iname, self.lanes)
            self.ielem = ielem
        self.dbase = arith.SubIOp(d.dram_idx, spad.cst(d.back)).result if d.back else d.dram_idx
        self.masked = self._masked()
        lanes_loop = self.lanes if d.load else self.used
        self.run = self._run()
        block = list(self.block)
        if self.run is not None:
            block[self.run] = 1
        _loops([self.outer, lanes_loop] + block, self.element)

    def _run(self):
        """The axis whose elements are one contiguous run of DRAM and of the bank, moved whole by one copy: the
        innermost axis that moves more than one element, when nothing makes its elements differ (no clamp, skip,
        index, bound or conversion on it)."""
        d = self.d
        more = [i for i in range(4) if self.block[i] > 1]
        if not more or d.indirect is not None or d.dram_bound or self.elem != self.dram_elem:
            return None
        last = more[-1]
        if (last == d.split or self.bstride[last] != 1 or d.dram[last] != 1 or d.skip >> last & 1
                or any(ax == last for ax, _ in d.dyn_strides) or self._inside_needed(last)):
            return None
        return last

    def _inside_needed(self, axis):
        d = self.d
        return (any(ax == axis for ax, _, _ in d.masked) or d.lo[axis] != 0 or d.hi[axis] < d.shape[axis])

    def _masked(self):
        d = self.d
        return (any(h < s for h, s in zip(d.hi, d.shape)) or any(l > 0 for l in d.lo) or bool(d.masked))

    def _bound(self, axis, which):
        """The clamp `which` (0 low, 1 high) of descriptor dim `axis` as an index value, read as the DMA reads
        it: a 32-bit field, sign-extended to the 64 bits a coordinate is compared in unsigned."""
        d = self.d
        for ax, lo, hi in d.masked:
            if ax == axis:
                v = (lo, hi)[which]
                i32 = IntegerType.get_signless(32)
                return arith.IndexCastOp(self.idx, arith.IndexCastOp(i32, v).result).result
        return spad.cst((d.lo, d.hi)[which][axis])

    def _inside(self, axis, coord):
        d = self.d
        runtime = any(ax == axis for ax, _, _ in d.masked)
        if not runtime and d.lo[axis] == 0 and d.hi[axis] >= d.shape[axis]:
            return None
        return _and([_cmp("uge", coord, self._bound(axis, 0)), _cmp("ult", coord, self._bound(axis, 1))])

    def element(self, ivs):
        d, lanes = self.d, self.lanes
        outer, lane, b = ivs[0], ivs[1], ivs[2:]
        split = d.split
        coord = list(b)
        round_ = arith.AddIOp(arith.MulIOp(outer, spad.cst(self.used)).result, lane).result
        coord[split] = arith.AddIOp(arith.MulIOp(round_, spad.cst(VLANE_STRIDE)).result, b[split]).result
        sidx = arith.MulIOp(outer, spad.cst(self.spad_outer)).result
        for i in range(4):
            if self.bstride[i]:
                sidx = arith.AddIOp(sidx, arith.MulIOp(b[i], spad.cst(self.bstride[i])).result).result
        conds = []
        if d.load and self.outer == 1:
            conds.append(_cmp("ult", lane, spad.cst(self.used)))
        conds.append(_cmp("ult", coord[split], spad.cst(d.shape[split])))
        valid = _and(conds)
        inside = [self._inside(i, coord[i]) for i in range(4)] if self.masked else [None] * 4
        in_box = _and([c for c in inside if c is not None])
        skipping = None
        if d.load and d.skip:
            outside = [_not(inside[i]) for i in range(4) if d.skip >> i & 1 and inside[i] is not None]
            if outside:
                skipping = _and([valid, _or(outside)])
        have = valid if in_box is None else _and([valid, in_box])
        at = self._dram_index(coord)
        if d.indirect is not None:
            at = self._indexed(at, coord, lane, sidx, have)
        bound = None
        if d.dram_bound:
            seen = arith.AddIOp(at, spad.cst(self.dram_off)).result
            bound = _cmp("ult", seen, spad.cst(self.dram_n))
        have = have if bound is None else _and([have, bound])
        spad_at = arith.AddIOp(arith.MulIOp(lane, spad.cst(self.bank)).result,
                               arith.AddIOp(self.sbase, sidx).result).result
        if self.run is not None:
            self._copy_run(have, at, spad_at, skipping)
        elif d.load:
            self._load(have, at, spad_at, skipping)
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

    def _copy_run(self, have, at, spad_at, skipping):
        """The run as one memref.copy where it holds data; filled (or left, where skipped) where it does not."""
        n = self.block[self.run]
        dram, bank = self.d.dram_ref, self.flat

        def move():
            a, b = self._view(dram, at, n), self._view(bank, spad_at, n)
            Operation.create("memref.copy", operands=[a, b] if self.d.load else [b, a])
            return []

        def fill():
            def one(ivs):
                memref.StoreOp(self._fill(), self.flat, [arith.AddIOp(spad_at, ivs[0]).result])
            _loops([n], one)
            return []
        if not self.d.load:
            _if(have, [], move)
        elif skipping is None:
            _if(have, [], move, fill)
        else:
            _if(_not(skipping), [], lambda: _if(have, [], move, fill) and [])

    def _dram_index(self, coord):
        d = self.d
        at = self.dbase
        dyn = {ax: v for ax, v in d.dyn_strides}
        for i in range(4):
            c = coord[i]
            if i in dyn:
                s = arith.IndexCastOp(self.idx, dyn[i]).result
                at = arith.AddIOp(at, arith.MulIOp(c, s).result).result
            elif d.dram[i]:
                at = arith.AddIOp(at, arith.MulIOp(c, spad.cst(d.dram[i])).result).result
        return at

    def _indexed(self, at, coord, lane, sidx, have):
        """`at` moved by the entry of the index buffer this position names, which the DMA reads from the lane
        and bank place dma_indirect names; read only where the position holds data."""
        ind = self.d.indirect
        if ind.dim:
            c = coord[ind.dim - 1]
            ln = spad.cst(ind.lanes)
            where = arith.AddIOp(arith.MulIOp(arith.RemUIOp(c, ln).result, spad.cst(self.ibank)).result,
                                 arith.DivUIOp(c, ln).result).result
        else:
            where = arith.AddIOp(arith.MulIOp(lane, spad.cst(self.ibank)).result, sidx).result
        stride = ind.dyn_stride
        if stride is not None:
            stride = arith.AndIOp(arith.IndexCastOp(self.idx, stride).result, spad.cst(UINT16)).result
        else:
            stride = spad.cst(ind.stride & UINT16)
        zero = spad.cst(0)

        def read():
            v = memref.LoadOp(self.iflat, [where]).result
            wide = arith.ExtSIOp(self.i64, v).result if v.type != self.i64 else v
            return [arith.MulIOp(arith.IndexCastOp(self.idx, wide).result, stride).result]
        (moved,) = _if(have, [self.idx], read, lambda: [zero])
        return arith.AddIOp(at, moved).result

    def _fill(self):
        d = self.d
        bits = _bits(self.esize)
        if d.dyn_fill is not None:
            v = arith.TruncIOp(bits, d.dyn_fill).result if bits.width < 64 else d.dyn_fill
        else:
            v = arith.ConstantOp(bits, IntegerAttr.get(bits, _signed(d.fill & ((1 << bits.width) - 1), bits.width))).result
        return _as_elem(v, self.elem)

    def _load(self, have, at, spad_at, skipping):
        def put():
            def read():
                return [_as_elem(memref.LoadOp(self.dram_ref(), [at]).result, self.elem)]
            (v,) = _if(have, [self.elem], read, lambda: [self._fill()])
            memref.StoreOp(v, self.flat, [spad_at])
            return []
        if skipping is None:
            put()
        else:
            _if(_not(skipping), [], put)

    def dram_ref(self):
        return self.d.dram_ref

    def _store(self, at, spad_at):
        v = memref.LoadOp(self.flat, [spad_at]).result
        memref.StoreOp(_as_elem(v, self.dram_elem), self.d.dram_ref, [at])


def _signed(v, width):
    return v - (1 << width) if v >> (width - 1) else v


def _bits_of(ty):
    from ...passes.utils.ir_utils import elem_bits
    return elem_bits(ty)
