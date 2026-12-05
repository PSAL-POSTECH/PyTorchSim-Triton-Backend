"""convert-transfers-to-dma: every pytorchsim.wait written as the target's wait (Target.lower_wait) and every
pytorchsim.transfer as CONFIG_DESC + MVIN/MVOUT, custom-1 inline asm over the 20-slot descriptor the target
states (Target.descriptor), where it stands, then dropped; timing=True drops the transfers unwritten, for the
one-tile binary gem5 times. A module global nothing reads after them goes too."""
from collections import namedtuple

from ...dialect.pytorchsim import POINTER_TILE_BASE, TransferOp, WaitOp, is_load
from ...targets import target
from ...passes.utils.bank_layout import elem_offset
from ...passes.utils.descriptor import TransferFacts
from ...passes.utils.ir_utils import _i64_signed, elem_bytes, walk_ops
from ...passes import pass_name

NAME = pass_name(__name__)

CONSTRAINTS = "r,r,~{memory},~{dirflag},~{fpsr},~{flags}"

CONFIG_DESC = 7
INDEX_KEY = 8
MVIN, MVOUT = 2, 3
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


def run(module, timing=False, vectorlane=None, subtarget=None, **_):
    """The waits first, then the transfers, each refused when legalize-transfers left it cut or
    wider than the target's descriptor."""
    if vectorlane is None:
        raise ValueError(f"{NAME} needs the lane count: a gather's descriptor names how many lanes hold "
                         f"its index. Pass vectorlane=machine.VECTORLANE_SIZE.")
    tgt = target(subtarget)
    top = module.operation.regions[0].blocks[0]
    for w in [o.operation for o in walk_ops(top) if o.operation.name == WaitOp.OPERATION_NAME]:
        tgt.lower_wait(w)
        w.erase()
    transfers = [o.operation for o in walk_ops(top) if o.operation.name == TransferOp.OPERATION_NAME]
    for op in transfers:
        facts = TransferFacts(op)
        if facts.cut:
            raise RuntimeError(f"a cut transfer reached {NAME}: pytorchsim-legalize-transfers "
                               f"splits every cut into its pieces: {op}")
        if len(facts.tile_shape) > tgt.DMA_DIMS:
            raise RuntimeError(
                f"a transfer of rank {len(facts.tile_shape)} reached {NAME}: "
                f"pytorchsim-legalize-transfers runs before it and leaves every uncut "
                f"transfer at rank <= {tgt.DMA_DIMS}: {op}")
    if not timing:
        _lower_transfers(tgt, module, transfers, vectorlane)
    else:
        for op in transfers:
            _keep_read(op)
    for op in transfers:
        op.erase()
    _erase_globals_nothing_reads(top)


def _keep_read(op):
    """Each scratchpad buffer a dropped transfer reads (a store's source, an indirect one's index) handed to an
    empty asm that reads memory, where the transfer stood: the stores into it, and what they store, stay in the
    timed binary as the DMA kept them in the kernel."""
    from mlir.dialects import arith, llvm, memref
    from mlir.ir import InsertionPoint, IntegerType, MemRefType
    facts = TransferFacts(op)
    read = [b for b in ([] if is_load(op) else [facts.sram]) + ([facts.offset_buf] if facts.indirect else [])
            if isinstance(b.type, MemRefType)]
    with InsertionPoint(op):
        for buf in read:
            at = memref.ExtractAlignedPointerAsIndexOp(buf).result
            llvm.InlineAsmOp(None, [arith.IndexCastOp(IntegerType.get_signless(64), at).result], "",
                             "r,~{memory}", has_side_effects=True, asm_dialect=0)


def _erase_globals_nothing_reads(top):
    from mlir.ir import FlatSymbolRefAttr, StringAttr
    for g in [o for o in walk_ops(top)
              if o.operation.name == "memref.get_global"
              and not list(o.operation.results[0].uses)]:
        g.operation.erase()
    read = {FlatSymbolRefAttr(o.operation.attributes["name"]).value for o in walk_ops(top)
            if o.operation.name == "memref.get_global"}
    for g in [o for o in walk_ops(top)
              if o.operation.name == "memref.global"
              and StringAttr(o.operation.attributes["sym_name"]).value not in read]:
        g.operation.erase()


def _lower_transfers(tgt, module, transfers, vectorlane):
    """Each of `transfers` as CONFIG_DESC + MVIN/MVOUT before it, over descriptor globals minted once each."""
    descs = _Descriptors(module.operation.regions[0].blocks[0])
    for op in transfers:
        _emit_direct(op, tgt.descriptor(op, vectorlane), descs)


def _emit_direct(op, d, descs):
    """The config descriptor `d` packs and the one DMA instruction that reads it, before transfer `op`."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, MemRefType
    const = _const_index
    with InsertionPoint(op):
        spad_rank = MemRefType(d.sram.type).rank
        sidx = ([0] * (spad_rank - 1) + [d.sram_idx]) if spad_rank else []
        sidx = [const(i) if isinstance(i, int) else i for i in sidx]
        dram_idx = d.dram_idx if not d.back else arith.AddIOp(d.dram_idx, const(-d.back)).result
        dram_ty = MemRefType(d.dram_ref.type)
        dram_addr = (_emit_i64_const(POINTER_TILE_BASE) if d.pointer_tile else
                     _emit_elem_addr_i64(d.dram_ref, [dram_idx], dram_ty, d.element_bytes))
        spad_addr = _emit_elem_addr_i64(d.sram, sidx, MemRefType(d.sram.type), d.element_bytes)
        ind = _indirect_fields(d)
        dram_base_i64, dram_bytes = _dram_bound_fields(d) if d.dram_bound else (None, 0)
        cfg_type = CONFIG_TYPE[MVIN if d.load else MVOUT]
        slots = _pack_desc(d.shape, d.dram, d.spad, d.element_bytes, d.lane_stride, d.split, cfg_type,
                           d.indirect is not None, ind.stride, ind.esize, hi=d.hi, lo=d.lo, ind_dim=ind.dim,
                           ind_lanes=ind.lanes, skip_axes=d.skip, dram_bytes=dram_bytes)
        if d.fill and not d.masked:
            slots[S_FILL] = d.fill & 0xFFFFFFFFFFFFFFFF
        desc_ptr_val = descs.ptr(slots, d.masked, d.fill, ind.addr, d.dyn_fill, d.dyn_strides,
                                 d.indirect.dyn_stride if d.indirect else None, ind.esize, dram_base_i64)
        _emit_dma_asm(CONFIG_DESC, desc_ptr_val, _emit_i64_const(0))
        _emit_dma_asm(MVIN if d.load else MVOUT, dram_addr, spad_addr)


def _indirect_fields(d):
    """(addr, stride, esize, dim, lanes) of the index buffer the descriptor names; its address is taken here."""
    from mlir.ir import IntegerType, MemRefType
    from mlir.dialects import arith, memref
    if d.indirect is None:
        return _Indirect(None, 0, 0, 0, 0)
    i64 = IntegerType.get_signless(64)
    addr = arith.IndexCastOp(i64, memref.ExtractAlignedPointerAsIndexOp(d.indirect.buffer).result).result
    esize = elem_bytes(MemRefType(d.indirect.buffer.type).element_type)
    if not d.indirect.dim:
        return _Indirect(addr, d.indirect.stride, esize, 0, 0)
    if not 0 < d.indirect.lanes <= 0xFFFF:
        raise NotImplementedError(
            f"the index buffer is held by {d.indirect.lanes} lanes, which the descriptor's uint16 field "
            f"cannot name")
    return _Indirect(addr, d.indirect.stride, esize, d.indirect.dim, d.indirect.lanes)


def _dram_bound_fields(d):
    """(the DRAM base address, the bytes the descriptor bounds it to) of a transfer whose DRAM end is bounded."""
    from mlir.dialects import arith, memref
    from mlir.ir import IntegerType, MemRefType
    if d.pointer_tile:
        return _emit_i64_const(0), 1 << 63
    ty = MemRefType(d.dram_ref.type)
    return (arith.IndexCastOp(IntegerType.get_signless(64),
                              memref.ExtractAlignedPointerAsIndexOp(d.dram_ref).result).result,
            ty.shape[0] * elem_bytes(ty.element_type))


def _const_index(v):
    from mlir.ir import IndexType, IntegerAttr
    from mlir.dialects import arith
    idx_ty = IndexType.get()
    return arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, v)).result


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


def _i32_signed(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def _emit_i64_const(value):
    from mlir.dialects import arith
    from mlir.ir import IntegerAttr, IntegerType
    i64 = IntegerType.get_signless(64)
    return arith.ConstantOp(i64, IntegerAttr.get(i64, _i64_signed(value))).result


def _emit_elem_addr_i64(memref_val, indices, mtype, elem_bytes):
    from mlir.dialects import arith, memref
    from mlir.ir import IndexType, IntegerAttr, IntegerType
    i64 = IntegerType.get_signless(64)
    idx_ty = IndexType.get()
    base = memref.ExtractAlignedPointerAsIndexOp(memref_val).result
    at = elem_offset(mtype, indices)
    if at is None:
        raise NotImplementedError(
            f"a DMA end whose offset its type does not state: {mtype}")
    off = (arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, at[0])).result
           if at[0] else None)
    for ival, stride in at[1]:
        term = ival
        if stride != 1:
            term = arith.MulIOp(ival, arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, stride)).result).result
        off = term if off is None else arith.AddIOp(off, term).result
    if off is not None:
        byte = arith.MulIOp(off, arith.ConstantOp(idx_ty, IntegerAttr.get(idx_ty, elem_bytes)).result).result
        base = arith.AddIOp(base, byte).result
    return arith.IndexCastOp(i64, base).result


def _pack_desc(shape4, dram4, spad4, elem_bytes, vlstride, vsa4, cfg_type, indirect,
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
        spad4[0] & m, spad4[1] & m, spad4[2] & m, spad4[3] & m,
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


def _emit_dma_asm(func7, rs1, rs2):
    from mlir.dialects import llvm
    llvm.InlineAsmOp(None, [rs1, rs2], insn(func7, "$0", "$1"), CONSTRAINTS,
                     has_side_effects=True, asm_dialect=0)


def insn(func7, rs1, rs2):
    """The one spelling of a DMA instruction: custom-1, funct3 3, `func7`, its two sources as the
    caller's asm names them -- this pass's MLIR inline asm and the ELF wrapper's C alike."""
    return f".insn r CUSTOM_1, 0x3, {func7}, x0, {rs1}, {rs2}"
