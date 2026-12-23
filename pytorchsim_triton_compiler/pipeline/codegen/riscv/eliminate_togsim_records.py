"""convert-eliminate-togsim-records: every togsim.transfer, togsim.wait and togsim.access erased, the records the TOG
reads (a pytorchsim transfer or wait never gets here: convert-pytorchsim-extern-to-vcix refuses it). A transfer's code is moved out to
where it stood; timing=True erases it with the record instead and keeps what its stores read, for the one-tile binary
gem5 times. A wait leaves a barrier to memory accesses. A module global nothing reads after them goes too."""
from ....dialect.pytorchsim import RECORD_ACCESS, RECORD_TRANSFER, RECORD_WAIT, is_load
from ....support.descriptor import TransferFacts
from ....support.ir_utils import walk_ops


def run(module, timing=False, **_):
    """Each record erased; the code of a transfer first moved out in order, or, timed, each buffer it reads kept
    alive where it stood."""
    top = module.operation.regions[0].blocks[0]
    ops = [o.operation for o in walk_ops(top)]
    transfers = [o for o in ops if o.name == RECORD_TRANSFER]
    records = transfers + [o for o in ops if o.name in (RECORD_WAIT, RECORD_ACCESS)]
    for op in transfers:
        if timing:
            _keep_read(op)
        else:
            for code in list(op.regions[0].blocks[0].operations):
                code.operation.move_before(op)
    for op in records:
        if op.name == RECORD_WAIT and not timing:
            _hold_memory(op)
        op.erase()
    _erase_globals_nothing_reads(top)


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
