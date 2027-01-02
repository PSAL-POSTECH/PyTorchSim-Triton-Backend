"""The tensor arguments a kernel finds, or leaves, in the scratchpad: what the attributes of the function's arguments
state of each (frontend.annotate_arguments), and the global that is its slot."""
from ..contract.scratchpad import argument_of_symbol, argument_symbol, scalar_symbol, scratchpad_layout
from ..contract.stop import Reason, Refusal
from .bank_layout import SPAD_SPACE, in_scratchpad
from .ir_utils import (
    LANES_ATTR, elem_bits, funcs, int_array, is_get_global, lanes_of_module, op_of, producer, view_source)
from .tts_access import is_buffer

MEMORY, SIZES, STRIDES = "pytorchsim.memory", "pytorchsim.sizes", "pytorchsim.strides"
ASSIGNED, SAME_AS = "pytorchsim.assigned", "pytorchsim.same_as"


class ArgumentAccessRefused(NotImplementedError, Refusal):
    """An access of a scratchpad argument that is no view of the tensor's slot, whose lanes its layout fixes."""
    reason = Reason.SCRATCHPAD_ARGUMENT


def scratchpad_arguments(func, lanes):
    """{k: ScratchpadLayout} of each tensor argument of `func`, the k-th memref, the scratchpad holds."""
    from mlir.ir import ArrayAttr, BoolAttr, DictAttr, StringAttr
    op = op_of(func)
    if "arg_attrs" not in op.attributes:
        return {}
    stated = [DictAttr(a) for a in ArrayAttr(op.attributes["arg_attrs"])]
    tensors = [s for a, s in zip(op.regions[0].blocks[0].arguments, stated) if is_buffer(a.type)]
    return {k: scratchpad_layout(int_array(s[SIZES]), int_array(s[STRIDES]), lanes, ASSIGNED in s and BoolAttr(s[ASSIGNED]).value)
            for k, s in enumerate(tensors) if MEMORY in s and StringAttr(s[MEMORY]).value == "scratchpad"}


def argument_sizes(func, k):
    """The sizes of the k-th memref among the arguments of `func`; None where nothing states them."""
    from mlir.ir import ArrayAttr, DictAttr
    op = op_of(func)
    if "arg_attrs" not in op.attributes:
        return None
    stated = [DictAttr(a) for a in ArrayAttr(op.attributes["arg_attrs"])]
    said = [s for a, s in zip(op.regions[0].blocks[0].arguments, stated) if is_buffer(a.type)][k]
    return int_array(said[SIZES]) if SIZES in said else None


def argument_slots(module):
    """{symbol: ScratchpadLayout} of the slot of every scratchpad argument in `module`."""
    if LANES_ATTR not in module.operation.attributes:
        return {}
    lanes = lanes_of_module(module)
    return {argument_symbol(k): v for func in funcs(module) for k, v in scratchpad_arguments(func, lanes).items()}


def shared_slots(module):
    """{symbol: the symbol whose slot it shares} of every scratchpad argument in `module` that is the same tensor as an
    earlier one; refused where the two state other sizes, strides or layouts of the one slot."""
    from mlir.ir import BoolAttr, DictAttr, IntegerAttr, StringAttr
    shared = {}
    for func in funcs(module):
        op = op_of(func)
        stated = [DictAttr(a) for a in op.attributes["arg_attrs"]] if "arg_attrs" in op.attributes else []
        tensors = [s for a, s in zip(op.regions[0].blocks[0].arguments, stated) if is_buffer(a.type)]
        for k, s in enumerate(tensors):
            if SAME_AS not in s:
                continue
            j = IntegerAttr(s[SAME_AS]).value
            said, first = ((int_array(a[SIZES]), int_array(a[STRIDES]),
                            MEMORY in a and StringAttr(a[MEMORY]).value == "scratchpad" and BoolAttr(a[ASSIGNED]).value)
                           for a in (s, tensors[j]))
            if said != first:
                raise ArgumentAccessRefused(f"tensor argument {k} is in the slot of argument {j}, and states (sizes, "
                                            f"strides, assigned) {said} where that one states {first}")
            shared[argument_symbol(k)] = argument_symbol(j)
    return shared


def scalar_copies(module):
    """{k: the memref.global} of every scratchpad argument of `module` that the scalar instructions read."""
    from mlir.ir import StringAttr
    named = {StringAttr(o.operation.attributes["sym_name"]).value: o.operation for o in module.body.operations
             if o.operation.name == "memref.global"}
    if LANES_ATTR not in module.operation.attributes:
        return {}
    lanes = lanes_of_module(module)
    return {k: named[scalar_symbol(k)] for func in funcs(module) for k in scratchpad_arguments(func, lanes)
            if scalar_symbol(k) in named}


def held_argument(func, v):
    """The number, among the arguments of `func`, of the one whose slot or whose scalar copy `v` is a view of; None for
    any other value."""
    k = argument_of_symbol(slot_of(v) or "")
    if k is None:
        return None
    return [a.arg_number for a in op_of(func).regions[0].blocks[0].arguments if is_buffer(a.type)][k]


def slot_type(layout, elem):
    """The memref type of the slot of a tensor laid out as `layout`: its columns the lane axis, then its rows; a bool a
    byte, as in DRAM. One with all its rows in lane 0 is of every lane, as no two hold the same."""
    from mlir.ir import IntegerAttr, IntegerType, MemRefType
    elem = elem if elem_bits(elem) >= 8 else IntegerType.get_signless(8)
    across = layout.lanes if layout.columns == 1 != layout.rows else layout.columns
    return MemRefType.get([across, layout.padded_rows], elem,
                          memory_space=IntegerAttr.get(IntegerType.get_signless(64), SPAD_SPACE))


def is_scratchpad_access(transfer):
    """Whether `transfer`, a pytorchsim.transfer before bufferization is over, accesses a scratchpad argument: its DRAM
    side is the argument's slot, and pytorchsim-lower-scratchpad-accesses makes it reads or writes of the slot."""
    return in_scratchpad(op_of(transfer).operands[0].type)


def slot_of(v):
    """The symbol of the global `v` is, or is a view of; None for any other value."""
    from mlir.ir import FlatSymbolRefAttr
    while True:
        o = producer(v)
        if o is None:
            return None
        if is_get_global(o):
            return FlatSymbolRefAttr(o.attributes["name"]).value
        v = view_source(o)
        if v is None:
            return None
