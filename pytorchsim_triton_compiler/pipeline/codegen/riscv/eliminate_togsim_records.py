"""convert-eliminate-togsim-records: every togsim.transfer, togsim.wait and togsim.access erased, the records the TOG
reads (a pytorchsim transfer or wait never gets here: convert-pytorchsim-extern-to-vcix refuses it). A transfer's code is moved out to
where it stood; timing=True erases it with the record instead and keeps what its stores read, and its address and sizes,
for the one-tile binary gem5 times. A wait leaves a barrier to memory accesses. A module global nothing reads after them
goes too, but the slot of a scratchpad argument, which the driver reads."""
from ....dialect.pytorchsim import RECORD_ACCESS, RECORD_TRANSFER, RECORD_WAIT, is_load, ops_named
from ....support.descriptor import TransferFacts
from ....support.ir_utils import const_int
from ....support.scratchpad_arguments import argument_slots


def run(module, timing=False, **_):
    """Each record erased; the code of a transfer first moved out in order, or, timed, each buffer it reads kept
    alive where it stood."""
    transfers = ops_named(module, RECORD_TRANSFER)
    records = transfers + ops_named(module, RECORD_WAIT, RECORD_ACCESS)
    for op in transfers:
        if timing:
            _keep_read(op)
            _keep_operands(op)
        else:
            for code in list(op.regions[0].blocks[0].operations):
                code.operation.move_before(op)
    for op in records:
        if op.name == RECORD_WAIT and not timing:
            _hold_memory(op)
        op.erase()
    _erase_globals_nothing_reads(module.operation.regions[0].blocks[0], argument_slots(module))


def _hold_memory(op):
    """An empty asm that writes memory where a wait stood: the wait is no instruction, and without it llc may read a
    transfer's buffer before the place that waits for the transfer. The timed binary has its markers there."""
    from mlir.dialects import llvm
    from mlir.ir import InsertionPoint
    with InsertionPoint(op):
        llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True, asm_dialect=0)


def _keep_read(op):
    """Each scratchpad buffer a transfer reads (a store's source, an indirect one's index) handed to an empty asm
    that reads memory, where the transfer stood: the stores into it, and what they store, stay in the timed binary
    as the DMA kept them in the kernel."""
    from mlir.dialects import arith, llvm, memref
    from mlir.ir import InsertionPoint, IntegerType, MemRefType
    facts = TransferFacts(op)
    read = [b for b in ([] if is_load(op) else [facts.sram]) + ([facts.gather_indices] if facts.indirect else [])
            if isinstance(b.type, MemRefType)]
    with InsertionPoint(op):
        for buf in read:
            at = memref.ExtractAlignedPointerAsIndexOp(buf).result
            llvm.InlineAsmOp(None, [arith.IndexCastOp(IntegerType.get_signless(64), at).result], "",
                             "r,~{memory}", has_side_effects=True, asm_dialect=0)


def _keep_operands(op):
    """Each offset and size of a transfer the kernel computes handed to an empty asm where the transfer stood: the core
    computes them for the DMA, and with the DMA alone gone nothing else would."""
    from mlir.dialects import arith, llvm
    from mlir.ir import IndexType, InsertionPoint, IntegerType
    i64 = IntegerType.get_signless(64)
    with InsertionPoint(op):
        for v in dict.fromkeys(op.operands):
            if const_int(v) is None and isinstance(v.type, (IndexType, IntegerType)):
                v = arith.IndexCastOp(i64, v).result if isinstance(v.type, IndexType) else v
                llvm.InlineAsmOp(None, [v], "", "r", has_side_effects=True, asm_dialect=0)


def _erase_globals_nothing_reads(top, kept=()):
    from mlir.ir import FlatSymbolRefAttr, StringAttr
    named = ops_named(top.owner, "memref.get_global", "memref.global")
    read, declared = set(), [o for o in named if o.name == "memref.global"]
    for o in named:
        if o.name == "memref.get_global":
            if next(iter(o.results[0].uses), None) is None:
                o.erase()
            else:
                read.add(FlatSymbolRefAttr(o.attributes["name"]).value)
    for g in declared:
        if StringAttr(g.attributes["sym_name"]).value not in {*read, *kept}:
            g.erase()
