"""convert-eliminate-togsim-records: every togsim.transfer, togsim.wait and togsim.access erased, the records the TOG
reads (a pytorchsim transfer or wait never gets here: convert-pytorchsim-extern-to-vcix refuses it). A transfer's code is moved out to
where it stood; timing=True erases it with the record instead and keeps what its stores read, for the one-tile binary
gem5 times. A wait leaves a barrier to memory accesses, and so does the read of one element a longer vector was stored
over: llc would take it out of that vector, into a scalar register, which the lanes share. A module
global nothing reads after them goes too, but the slot of a scratchpad argument, which the driver reads."""
import functools

from ....dialect.pytorchsim import RECORD_ACCESS, RECORD_TRANSFER, RECORD_WAIT, is_load, ops_named
from ....support.descriptor import TransferFacts
from ....support.ir_utils import walk
from ....support.scratchpad_arguments import argument_slots


def run(module, timing=False, **_):
    """Each record erased; the code of a transfer first moved out in order, or, timed, each buffer it reads kept
    alive where it stood."""
    transfers = ops_named(module, RECORD_TRANSFER)
    records = transfers + ops_named(module, RECORD_WAIT, RECORD_ACCESS)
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
    for op in _elements_of_stored_vectors(module):
        _hold_memory(op)
    _erase_globals_nothing_reads(module.operation.regions[0].blocks[0], argument_slots(module))


def _elements_of_stored_vectors(module):
    """The reads of one element of a buffer that a store of a longer vector before them in their block wrote."""
    from mlir.ir import VectorType
    from ...target_specific.tpu.schedule_unit_instructions import _get_buffers, _get_forms, _get_stored_range
    found, stored, memo, named = [], {}, {}, functools.cache(_get_buffers)
    ops = walk(module.operation, "vector.transfer_read", "vector.transfer_write", "affine.vector_load",
               "affine.vector_store")
    for op, form in zip(ops, _get_forms(ops)):
        at = _get_stored_range(op, memo, form, named)
        if at is None:
            continue
        buffer, terms, start, vec = at
        runs = stored.setdefault((op.block, buffer, terms), [])
        if not op.results:
            runs.append((start, start + vec.shape[0]))
        elif VectorType(op.results[0].type).shape == [1] and any(lo <= start < hi and hi - lo > 1 for lo, hi in runs):
            found.append(op)
    return found


def _hold_memory(op):
    """An empty asm that writes memory where `op` stands. For a wait: the wait is no instruction, and without it llc
    may read a transfer's buffer before the place that waits for it. The timed binary has its markers there."""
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
