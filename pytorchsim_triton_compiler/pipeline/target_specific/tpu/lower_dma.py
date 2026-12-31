"""lower_dma: a pytorchsim.transfer as the model's DMA, CONFIG_DESC + MVIN/MVOUT as custom-1 inline asm over
its 20-slot descriptor, written into its togsim.transfer record's block by tpu-lower-transfer; a wait writes nothing
(the TOG reads it)."""

from collections import namedtuple

from ....dialect.pytorchsim import POINTER_TILE_BASE, Direction, direction_of
from ....support.ir_utils import elem_bytes, _i64_signed
from ....support.descriptor import DMA_DIMS, LANE_STRIDE, Walk, direct, elem_offset, index_lanes

CONSTRAINTS = "r,r,~{memory},~{dirflag},~{fpsr},~{flags}"

CONFIG_DESC = 7
MVIN, MVOUT = 2, 3
FUNC7 = {Direction.load: MVIN, Direction.store: MVOUT, Direction.scalar: MVOUT}
DESC_SLOTS = 20

S_FLAGS = 14
S_INDIRECT_ADDR = 15
S_INDIRECT = 16
S_FILL = 17
S_DRAM_BASE = 18
W_DIM_LOW, W_DIM_HIGH = 4, 8
W_MM_STRIDE = 12
W_INDIRECT_ADDR = 2 * S_INDIRECT_ADDR
W_INDIRECT = 2 * S_INDIRECT
W_FILL = 2 * S_FILL
W_DRAM_BASE = 2 * S_DRAM_BASE
F_INDIRECT, F_MASKED = 1, 2
F_SKIP_SHIFT = 4
CONFIG_TYPE = {MVIN: 0, MVOUT: 3}

_Indirect = namedtuple("_Indirect", "addr stride esize dim lanes")

def lower_transfers(module, written, vectorlane):
    """Each (transfer, block) of `written` as CONFIG_DESC + MVIN/MVOUT at the end of its block, over descriptor
    globals minted once each."""
    descs = _Descriptors(module.operation.regions[0].blocks[0])
    for op, block in written:
        _build_direct(_Tx(op, descs, vectorlane), block)


class _Descriptors:

    def __init__(self, module_top):
        from mlir.ir import IndexType, IntegerType, MemRefType
        self.module_top = module_top
        self.by_slots = {}
        self.n = 0
        self.i64 = IntegerType.get_signless(64)
        self.i32 = IntegerType.get_signless(32)
        self.idx_ty = IndexType.get()
        self.desc_ty = MemRefType.get([DESC_SLOTS], self.i64)
        self.i32_view_ty = MemRefType.get([DESC_SLOTS * 2], self.i32)

    def global_for(self, slots):
        from mlir.ir import (DenseElementsAttr, InsertionPoint, Operation,
                             RankedTensorType, StringAttr, TypeAttr)
        key = tuple(slots)
        if key not in self.by_slots:
            name = f"dma_desc_{self.n}"
            self.n += 1
            import numpy as np
            init = DenseElementsAttr.get(
                np.array([_i64_signed(v) for v in slots], dtype=np.int64),
                type=RankedTensorType.get([DESC_SLOTS], self.i64))
            with InsertionPoint.at_block_begin(self.module_top):
                Operation.create("memref.global", results=[], operands=[], attributes={
                    "sym_name": StringAttr.get(name),
                    "sym_visibility": StringAttr.get("private"),
                    "type": TypeAttr.get(self.desc_ty),
                    "initial_value": init})
            self.by_slots[key] = name
        return self.by_slots[key]

    def _byte_ptr(self, g):
        from mlir.dialects import arith, memref
        return arith.IndexCastOp(
            self.i64,
            memref.ExtractAlignedPointerAsIndexOp(g).result).result

    def _mint_i32_view(self, slots, masked_pairs, fill):
        from mlir.dialects import memref
        from mlir.ir import (DenseElementsAttr, InsertionPoint, Operation,
                             RankedTensorType, StringAttr, TypeAttr)
        import numpy as np
        slots = list(slots)
        if masked_pairs:
            slots[S_FLAGS] |= F_MASKED << 48
            slots[S_FILL] = fill & 0xFFFFFFFFFFFFFFFF
        words = []
        for v in slots:
            v &= 0xFFFFFFFFFFFFFFFF
            words.append(_i32_signed(v & 0xFFFFFFFF))
            words.append(_i32_signed((v >> 32) & 0xFFFFFFFF))
        name = f"dma_desc_{self.n}"
        self.n += 1
        init = DenseElementsAttr.get(
            np.array(words, dtype=np.int32),
            type=RankedTensorType.get([DESC_SLOTS * 2], self.i32))
        with InsertionPoint.at_block_begin(self.module_top):
            Operation.create("memref.global", results=[], operands=[],
                             attributes={
                                 "sym_name": StringAttr.get(name),
                                 "sym_visibility": StringAttr.get("private"),
                                 "type": TypeAttr.get(self.i32_view_ty),
                                 "initial_value": init})
        return memref.GetGlobalOp(self.i32_view_ty, name).result

    def _store_runtime_fields(self, g, masked_pairs, ind_addr_i64,
                              dram_base_i64, fill_i64, stride_pairs,
                              ostride_i64, ind_esize):
        from mlir.dialects import arith, memref
        from mlir.ir import IntegerAttr

        def store_word(v32, i32_idx):
            memref.StoreOp(v32, g, [arith.ConstantOp(
                self.idx_ty, IntegerAttr.get(self.idx_ty, i32_idx)).result])

        def store_i64(v64, word):
            """A 64-bit field is two i32 stores, low half first."""
            store_word(arith.TruncIOp(self.i32, v64).result, word)
            shamt = arith.ConstantOp(
                self.i64, IntegerAttr.get(self.i64, 32)).result
            store_word(
                arith.TruncIOp(self.i32, arith.ShRUIOp(v64, shamt).result).result,
                word + 1)

        for axis4, low_val, high_val in masked_pairs:
            store_word(arith.IndexCastOp(self.i32, low_val).result,
                       W_DIM_LOW + axis4)
            store_word(arith.IndexCastOp(self.i32, high_val).result,
                       W_DIM_HIGH + axis4)
        if ind_addr_i64 is not None:
            store_i64(ind_addr_i64, W_INDIRECT_ADDR)
        if dram_base_i64 is not None:
            store_i64(dram_base_i64, W_DRAM_BASE)
        if fill_i64 is not None:
            store_i64(fill_i64, W_FILL)
        for axis4, val in stride_pairs:
            store_i64(val, W_MM_STRIDE + 2 * axis4)
        if ostride_i64 is not None:
            lo = arith.AndIOp(
                arith.TruncIOp(self.i32, ostride_i64).result,
                arith.ConstantOp(self.i32,
                                 IntegerAttr.get(self.i32, 0xFFFF)).result)
            hi = arith.ConstantOp(
                self.i32,
                IntegerAttr.get(self.i32, (ind_esize & 0xFFFF) << 16))
            store_word(arith.OrIOp(lo.result, hi.result).result, W_INDIRECT)

    def ptr(self, slots, masked_pairs=(), fill=0, ind_addr_i64=None,
            fill_i64=None, stride_pairs=(), ostride_i64=None, ind_esize=0,
            dram_base_i64=None):
        """Byte pointer to the DMA descriptor global: a DEDUPED i64 one when every field is static,
        a UNIQUE i32-view one (same bytes) otherwise, so the runtime fields can be stored a word at
        a time."""
        from mlir.dialects import memref
        if not masked_pairs and ind_addr_i64 is None and fill_i64 is None \
                and not stride_pairs and ostride_i64 is None \
                and dram_base_i64 is None:
            return self._byte_ptr(memref.GetGlobalOp(
                self.desc_ty, self.global_for(slots)).result)
        g = self._mint_i32_view(slots, masked_pairs, fill)
        self._store_runtime_fields(g, masked_pairs, ind_addr_i64,
                                   dram_base_i64, fill_i64, stride_pairs,
                                   ostride_i64, ind_esize)
        return self._byte_ptr(g)


class _Tx(Walk):

    def __init__(self, op, descs, vectorlane):
        from mlir.ir import IndexType, IntegerType
        kind = direction_of(op)
        self.dma_type = FUNC7.get(kind)
        if self.dma_type is None:
            raise NotImplementedError(
                f"transfer carries direction={kind!r}, which has no instruction "
                f"here; FUNC7 is the whole set this pass can emit")
        super().__init__(op, vectorlane)
        self.descs = descs
        self.i64 = IntegerType.get_signless(64)
        self.idx_ty = IndexType.get()

    def const(self, v):
        from mlir.ir import IntegerAttr
        from mlir.dialects import arith
        return arith.ConstantOp(self.idx_ty, IntegerAttr.get(self.idx_ty,
                                                             v)).result

    def _indirect_fields(self, gather_axis, subtile_shape, expand):
        from mlir.ir import IntegerAttr, MemRefType
        from mlir.dialects import arith, memref
        if self.gather_axis is not None and subtile_shape is not None:
            raise NotImplementedError(
                f"the index buffer holds one entry per position on axis "
                f"{self.gather_axis}, and this descriptor cannot address it "
                f"that way -- the axis is sub-tiled, so the "
                f"coordinate the DMA reads restarts: {self.op}")
        if not self.indirect:
            return _Indirect(None, 0, 0, 0, 0)
        off_ty = MemRefType(self.gather_indices.type)
        addr = arith.IndexCastOp(
            self.i64,
            memref.ExtractAlignedPointerAsIndexOp(self.gather_indices).result).result
        esize = elem_bytes(off_ty.element_type)
        stride = IntegerAttr(self.op.attributes["offset_stride"]).value
        dim = 0 if gather_axis is None else expand + gather_axis + 1
        if not dim:
            return _Indirect(addr, stride, esize, 0, 0)
        lanes = index_lanes(self)
        if not 0 < lanes <= 0xFFFF:
            raise NotImplementedError(
                f"the index buffer is held by {lanes} lanes, which the "
                f"descriptor's uint16 field cannot name: {self.op}")
        return _Indirect(addr, stride, esize, dim, lanes)

    def _dram_bound_fields(self):
        from mlir.dialects import arith, memref
        if self.pointer_tile:
            return _build_i64_const(0), 1 << 63
        return (arith.IndexCastOp(
            self.i64,
            memref.ExtractAlignedPointerAsIndexOp(self.dram).result).result,
            self.dram_ty.shape[0] * elem_bytes(self.dram_ty.element_type))

    def asm(self, d4, sram_mem, sram_indices, dram_offset_val, subtile_shape,
            desc_masked_pairs=None, desc_stride_pairs=None, gather_axis=None,
            dram_bound=False):
        """The config descriptor `d4` and the one DMA instruction that reads it."""
        from mlir.ir import MemRefType
        expand = d4.expand
        dram_addr = (_build_i64_const(POINTER_TILE_BASE) if self.pointer_tile else
                     _build_elem_addr_i64(self.dram, [dram_offset_val], self.dram_ty,
                                         self.bytes))
        scratchpad_addr = _build_elem_addr_i64(sram_mem, sram_indices,
                                        MemRefType(sram_mem.type), self.bytes)
        ind = self._indirect_fields(gather_axis, subtile_shape, expand)
        dram_base_i64, dram_bytes = (
            self._dram_bound_fields() if dram_bound else (None, 0))
        slots = _pack_desc(d4.shape, d4.dram, d4.spad, self.bytes,
                           LANE_STRIDE, d4.vsa,
                           CONFIG_TYPE[self.dma_type], self.indirect,
                           ind.stride, ind.esize, hi=d4.hi, lo=d4.lo,
                           ind_dim=ind.dim, ind_lanes=ind.lanes, skip_axes=d4.skip,
                           dram_bytes=dram_bytes)
        if self.fill_only:
            slots[S_FILL] = self.pad & 0xFFFFFFFFFFFFFFFF
        pairs4 = [(expand + d, lo, hi)
                  for d, lo, hi in (desc_masked_pairs or ())]
        strides4 = [(expand + d, v) for d, v in (desc_stride_pairs or ())]
        desc_ptr_val = self.descs.ptr(slots, pairs4, self.pad, ind.addr,
                                      self.dyn_pad, strides4, self.dyn_ostride,
                                      ind.esize, dram_base_i64)
        _build_dma_asm(CONFIG_DESC, desc_ptr_val, _build_i64_const(0))
        _build_dma_asm(self.dma_type, dram_addr, scratchpad_addr)


def walk(op, vectorlane):
    """(dims, DRAM strides, lead, lane dim) the descriptor `_build_direct` writes for transfer `op` walks, its
    subview narrowing them as moved_shape does, a uniform MVIN's lane copies included; leading size-1
    pad dims are left out, `lead` counts the pad dims kept ahead of the tile's axis 0, and the lane dim is the
    one the lanes ride: of a tile stored from one lane, a dim of one element, a pad kept when it has none."""
    tx = _Tx(op, None, vectorlane)
    if len(tx.tile_shape) > DMA_DIMS:
        _unfitted(tx)
    d4, _ = direct(tx)
    shape = list(d4.shape)
    for d, (lo, hi) in (tx.subview or {}).items():
        shape[d4.expand + d] = hi - lo
    start, lane = next((i for i in range(d4.expand) if shape[i] != 1), d4.expand), d4.vsa
    if lane < start:
        lane = next((i for i in range(start, DMA_DIMS) if shape[i] == 1), start - 1)
        start = min(start, lane)
    return shape[start:], list(d4.dram[start:]), d4.expand - start, lane - start


def _build_direct(tx, block):
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint
    with InsertionPoint(block):
        d4, sidx = direct(tx)
        sidx = [tx.const(i) if isinstance(i, int) else i for i in sidx]
        back = sum(lo * tx.dram_strides[d] for d, (lo, _hi) in (tx.subview or {}).items())
        dram_offset = (tx.dram_offset if not back
                    else arith.AddIOp(tx.dram_offset, tx.const(-back)).result)
        tx.asm(d4, tx.sram, sidx, dram_offset, tx.subtile, tx.masked_pairs, tx.dyn_strides,
               gather_axis=tx.gather_axis, dram_bound=tx.dram_bound)


def _unfitted(tx):
    """A tile of more than four axes that pytorchsim-legalize-transfers left uncut."""
    raise RuntimeError(
        f"a transfer of rank {len(tx.tile_shape)} reached the DMA lowering: "
        f"pytorchsim-legalize-transfers runs before this pass and leaves every uncut "
        f"transfer at rank <= {DMA_DIMS}: {tx.op}")


def _i32_signed(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def _build_i64_const(value):
    from mlir.dialects import arith
    from mlir.ir import IntegerAttr, IntegerType
    i64 = IntegerType.get_signless(64)
    return arith.ConstantOp(i64, IntegerAttr.get(i64, _i64_signed(value))).result


def _build_elem_addr_i64(memref_val, indices, mtype, elem_bytes):
    from mlir.dialects import arith, memref
    from mlir.ir import IndexType, IntegerAttr, IntegerType
    i64 = IntegerType.get_signless(64)
    idx_ty = IndexType.get()
    base = memref.ExtractAlignedPointerAsIndexOp(memref_val).result
    at = elem_offset(mtype, indices)
    if at is None:
        raise NotImplementedError(
            f"a DMA end whose strides its type does not state: {mtype}")
    off = None
    if at[0] is None:
        off = memref.ExtractStridedMetadataOp(memref_val).results[1]
    elif at[0]:
        off = arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, at[0])).result
    for ival, stride in at[1]:
        term = ival
        if stride != 1:
            term = arith.MulIOp(ival, arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, stride)).result).result
        off = term if off is None else arith.AddIOp(off, term).result
    if off is not None:
        byte = arith.MulIOp(off, arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, elem_bytes)).result).result
        base = arith.AddIOp(base, byte).result
    return arith.IndexCastOp(i64, base).result


def _pack_desc(shape4, dram4, scratchpad4, elem_bytes, vlstride, vsa4, cfg_type, indirect,
               ind_stride, ind_esize, hi=None, lo=None, ind_dim=0, ind_lanes=0,
               skip_axes=0, dram_bytes=0):
    lo = [0, 0, 0, 0] if lo is None else list(lo)
    if hi is None:
        hi = list(shape4)
    masked = any(h < s for h, s in zip(hi, shape4)) or any(l > 0 for l in lo)
    def s2(a, b): return (a & 0xFFFFFFFF) | ((b & 0xFFFFFFFF) << 32)
    m = 0xFFFFFFFFFFFFFFFF
    slots = [
        s2(shape4[0], shape4[1]), s2(shape4[2], shape4[3]),
        s2(lo[0], lo[1]), s2(lo[2], lo[3]),
        s2(hi[0], hi[1]), s2(hi[2], hi[3]),
        dram4[0] & m, dram4[1] & m, dram4[2] & m, dram4[3] & m,
        scratchpad4[0] & m, scratchpad4[1] & m, scratchpad4[2] & m, scratchpad4[3] & m,
        (elem_bytes & 0xFFFF) | ((vlstride & 0xFFFF) << 16) | ((vsa4 & 0xFF) << 32)
            | ((cfg_type & 0xFF) << 40)
            | (((F_INDIRECT if indirect else 0) | (F_MASKED if masked else 0)
                | ((skip_axes & 0xF) << F_SKIP_SHIFT)) << 48),
        0,
        (ind_stride & 0xFFFF) | ((ind_esize & 0xFFFF) << 16)
            | ((ind_dim & 0xFF) << 32) | ((ind_lanes & 0xFFFF) << 48),
        0,
        0,
        dram_bytes & m,
    ]
    return slots


def _build_dma_asm(func7, rs1, rs2):
    from mlir.dialects import llvm
    llvm.InlineAsmOp(None, [rs1, rs2], insn(func7, "$0", "$1"), CONSTRAINTS,
                     has_side_effects=True, asm_dialect=0)


def insn(func7, rs1, rs2):
    """The one spelling of a DMA instruction: custom-1, funct3 3, `func7`, its two sources as the
    caller's asm names them -- this pass's MLIR inline asm and the ELF wrapper's C alike."""
    return f".insn r CUSTOM_1, 0x3, {func7}, x0, {rs1}, {rs2}"
