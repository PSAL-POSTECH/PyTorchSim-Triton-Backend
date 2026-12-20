"""host-lower-runtime-attributes: each runtime attribute record a call of the wrapper's write
(pipeline/common/runtime_attribute_lowering.py), a gather's index tile read at its coordinate from the plain tile
materialize-scratchpad-buffers made the buffer of, a pointer tile's index counted from the machine's DRAM base."""
from mlir.dialects import arith, memref
from mlir.ir import (
    InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation, StringAttr, SymbolTable, TypeAttr)

from ....dialect.pytorchsim import DRAM_ARG_POINTER_TILE, POINTER_TILE_BASE
from ....support.ir_utils import elem_bytes
from ....support.passes import pass_name
from ...target_independent.mark_runtime_attributes import RECORDS
from ...common.runtime_attribute_lowering import lower

NAME = pass_name(__name__)
MARKERS = RECORDS

DRAM_BUFFER = "pytorchsim_dram_buffer"
"""The host driver's i64 global holding where its buffer in place of DRAM starts (codegen/host/tensor_placement.c)."""


def run(module, *, timing=False, subtarget=None, **_):
    """Lower every record of `module`; the timed binary (`timing`) has none, as if never marked."""
    lower(module, NAME, read_entry, timing=timing, subtarget=subtarget)


def read_entry(module, source, at, subtarget, gather):
    """The entry of `source` at `at`; for a pointer tile's `gather`, rebased to the index QEMU's run records."""
    v = memref.LoadOp(source, at[:MemRefType(source.type).rank]).result
    if IntegerAttr(gather.dram_arg).value != DRAM_ARG_POINTER_TILE:
        return v
    return _rebase_pointer_index(module, v, elem_bytes(MemRefType(gather.sram.type).element_type), subtarget)


def _rebase_pointer_index(module, v, size, subtarget):
    """Pointer-tile index `v` of `size`-byte elements less (DRAM_BUFFER - the machine's dram_base) / size, so it counts
    from dram_base as the RISC-V driver places the tensors; an index whose address is negative (a masked offset, which
    the DMA's [0, 2^63) bound drops) is kept as it is."""
    i64 = IntegerType.get_signless(64)

    def cst(n):
        return arith.ConstantOp(i64, IntegerAttr.get(i64, n)).result

    ref = MemRefType.get([], i64)
    if DRAM_BUFFER not in SymbolTable(module.operation):
        with InsertionPoint.at_block_begin(module.body):
            Operation.create("memref.global", attributes={
                "sym_name": StringAttr.get(DRAM_BUFFER), "sym_visibility": StringAttr.get("public"),
                "type": TypeAttr.get(ref)})
    start = memref.LoadOp(memref.GetGlobalOp(ref, DRAM_BUFFER).result, []).result
    shift = cst(size.bit_length() - 1)
    delta = arith.ShRSIOp(arith.SubIOp(start, cst(subtarget.dram_base)).result, shift).result
    addr = arith.AddIOp(arith.ShLIOp(v, shift).result, cst(POINTER_TILE_BASE)).result
    inside = arith.CmpIOp(arith.CmpIPredicate.sge, addr, cst(0)).result
    return arith.SelectOp(inside, arith.SubIOp(v, delta).result, v).result
