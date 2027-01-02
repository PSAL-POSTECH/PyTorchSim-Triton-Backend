"""tpu-fill-scalar-memory: the function PROLOGUE of a kernel whose scalar instructions read arguments the scratchpad
holds, which they cannot reach: each one's slot moved to the scalar instructions' memory, then the one wait for them all,
as a Pallas kernel's scalar prefetches are. A launch runs it once, before its first program."""
import math

from ....contract.scratchpad import PROLOGUE, argument_symbol, scalar_symbol
from ....dialect.pytorchsim import Direction, TransferOp, WaitOp, direction_attr, transfer_buffers
from ....support.passes import pass_name
from ....support.scratchpad_arguments import ArgumentAccessRefused, argument_slots, scalar_copies, slot_type

NAME = pass_name(__name__)


def run(module, **_):
    from mlir.ir import FunctionType, InsertionPoint, Location, Operation, StringAttr, TypeAttr
    copies = scalar_copies(module)
    if not copies:
        return
    slots = argument_slots(module)
    with InsertionPoint(module.body), Location.unknown():
        func = Operation.create("func.func", regions=1, attributes={
            "sym_name": StringAttr.get(PROLOGUE), "function_type": TypeAttr.get(FunctionType.get([], []))})
        with InsertionPoint(func.regions[0].blocks.append()):
            _fill({k: (copy, slots[argument_symbol(k)]) for k, copy in copies.items()})
            Operation.create("func.return")


def _fill(copies):
    """One transfer for each {k: (the global, the slot's ScratchpadLayout)} of `copies`, on one semaphore, and its wait."""
    from mlir.dialects import arith, memref
    from mlir.ir import ArrayAttr, AttrBuilder, DenseI64ArrayAttr, IndexType, IntegerAttr, IntegerType, MemRefType, TypeAttr
    i64, index = IntegerType.get_signless(64), IndexType.get()
    zero = arith.ConstantOp(index, IntegerAttr.get(index, 0)).result
    moved, buffers = 0, []
    for k, (copy, layout) in copies.items():
        if layout.step not in (1, layout.rows):
            raise ArgumentAccessRefused(f"scratchpad argument {k}, read by the scalar instructions, has a dimension on each "
                                        f"side of the one over the lanes: no one transfer copies it")
        ty = MemRefType(TypeAttr(copy.attributes["type"]).value)
        to = memref.GetGlobalOp(ty, scalar_symbol(k)).result
        slot = memref.GetGlobalOp(slot_type(layout, ty.element_type), argument_symbol(k)).result
        rows = None if layout.rows == layout.padded_rows else ArrayAttr.get(
            [DenseI64ArrayAttr.get([]), DenseI64ArrayAttr.get([0, layout.rows])])
        tx = TransferOp(None, to, zero, slot, zero, zero, [], [], async_=True, subview=rows,
                        direction=direction_attr(Direction.scalar), dram_arg=IntegerAttr.get(i64, k),
                        dram_strides=AttrBuilder.get("I64ArrayAttr")(
                            [layout.step, layout.columns if layout.step == 1 else 1], context=None))
        moved += math.prod(ty.shape)
        buffers += transfer_buffers(tx)
    WaitOp(zero, arith.ConstantOp(index, IntegerAttr.get(index, moved)).result, buffers)
