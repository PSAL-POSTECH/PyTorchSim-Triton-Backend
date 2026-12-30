"""pytorchsim-materialize-scratchpad-buffers: each slot of a function's scratchpad buffers (scratchpad_lives: buffers of
one type whose lives do not overlap) becomes a memref.global in space 1, which riscv-reserve-scratchpad reserves in
.spad, read by a get_global where each alloc stood. A scratchpad argument's slot, which is the graph's, is a global
already and shared with none."""

import itertools

from ...dialect.pytorchsim import effects_on, ops_that
from ...support.bank_layout import in_scratchpad, scratchpad_lives_left
from ...support.ir_utils import funcs, op_of
from ...support.passes import pass_name
from ...support.scratchpad_lives import get_slots
from . import verify_scratchpad_containment

NAME = pass_name(__name__)


class ScratchpadAllocRefused(Exception):
    """A scratchpad alloc this pass cannot make a global, or one left after it: a compile error, never
    a heap allocation."""


def run(module, **opts):
    """Every access first checked inside its buffer's slot (verify_scratchpad_containment, before anything is
    placed, unless opts' checked is False), then every function's slots as globals, each named after its first buffer:
    the allocs are numbered from the last to the first."""
    if opts.get("checked", True):
        verify_scratchpad_containment.run(module, **opts)
    taken = _symbols(module)
    names = (name for name in map("spad{}".format, itertools.count()) if name not in taken)
    for func in funcs(module):
        allocs = _allocs_of(func)
        name_of = {op.results[0]: name for op, name in zip(reversed(allocs), names)}
        slots = {slot[0]: slot for slot in get_slots(func.operation)}
        for first, name in name_of.items():
            if first in slots:
                _materialize(module, name, slots[first])
    left = scratchpad_lives_left(module)
    if left:
        raise ScratchpadAllocRefused(f"a scratchpad buffer is still allocated or freed after {NAME}: {left[0]}")
    return module


def _symbols(module):
    from mlir.ir import StringAttr
    return {StringAttr(o.operation.attributes["sym_name"]).value
            for o in module.operation.regions[0].blocks[0].operations
            if "sym_name" in o.operation.attributes}


def _allocs_of(func):
    """`func`'s scratchpad allocs (each op stating it allocates one) in program order; one of a size known only at run
    time is refused."""
    got = []
    for op in ops_that(func, "BOUNDS_SCRATCHPAD"):
        if not any(in_scratchpad(r.type) and "allocate" in effects_on(op, r) for r in op.results):
            continue
        if len(op.results) != 1 or len(op.operands):
            raise ScratchpadAllocRefused(f"a scratchpad alloc that is not one static buffer has no one global to stand "
                                         f"for it: {op}")
        got.append(op)
    return got


def _materialize(module, name, buffers):
    """The allocs of `buffers`, one slot, made one global `name`."""
    from mlir.ir import InsertionPoint, StringAttr, TypeAttr, Operation
    from mlir.dialects import memref
    ty = buffers[0].type
    with InsertionPoint.at_block_begin(module.operation.regions[0].blocks[0]):
        Operation.create("memref.global", results=[], operands=[],
                         attributes={"sym_name": StringAttr.get(name), "type": TypeAttr.get(ty)})
    for buffer in buffers:
        op = op_of(buffer.owner)
        with InsertionPoint(op):
            buffer.replace_all_uses_with(memref.GetGlobalOp(ty, name).result)
        op.erase()
