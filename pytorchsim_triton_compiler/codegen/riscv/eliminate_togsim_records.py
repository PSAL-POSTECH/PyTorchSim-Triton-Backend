"""convert-eliminate-togsim-records: every togsim.transfer and togsim.wait erased, the records the TOG reads (a pytorchsim
transfer or wait never gets here: convert-pytorchsim-extern-to-vcix refuses it). timing=True also erases the DMA the
target wrote (dma_code) and keeps what its stores read, for the one-tile binary gem5 times. A module
global nothing reads after them goes too."""
from ...dialect.pytorchsim import RECORD_TRANSFER, RECORD_WAIT, is_load
from ...passes.utils.dma_code import dma_code
from ...targets import target
from ...passes.utils.descriptor import TransferFacts
from ...passes.utils.ir_utils import walk_ops


def run(module, timing=False, subtarget=None, **_):
    """Each record erased; timed, the DMA ops first, each buffer a transfer reads kept alive where it stood."""
    top = module.operation.regions[0].blocks[0]
    ops = [o.operation for o in walk_ops(top)]
    transfers = [o for o in ops if o.name == RECORD_TRANSFER]
    records = transfers + [o for o in ops if o.name == RECORD_WAIT]
    if timing:
        for op in reversed(dma_code(module, target(subtarget))):
            op.erase()
        for op in transfers:
            _keep_read(op)
    for op in records:
        op.erase()
    _erase_globals_nothing_reads(top)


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
