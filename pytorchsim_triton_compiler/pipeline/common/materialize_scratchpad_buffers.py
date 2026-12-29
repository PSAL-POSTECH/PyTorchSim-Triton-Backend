"""pytorchsim-materialize-scratchpad-buffers: each scratchpad alloc becomes a memref.global in space 1, which
riscv-reserve-scratchpad reserves in .spad, read by a get_global where the alloc stood (its dealloc goes;
the globals keep the module order pytorchsim-bufferize gave them, the last minted first); then buffers of one
type whose lives do not overlap share one, a scratchpad argument's slot, which is the graph's, with none, a buffer each
trip of a loop makes (MADE_IN_LOOP) living within the trip."""

from ...dialect import pytorchsim
from ...dialect.pytorchsim import effects_on, native, ops_named, ops_that
from ...support.bank_layout import MADE_IN_LOOP, in_scratchpad, scratchpad_lives_left
from ...support.ir_utils import bounds_lives_only, const_int, funcs, is_global, op_of
from ...support.passes import pass_name
from ...support.scratchpad_arguments import argument_slots
from . import verify_scratchpad_containment

NAME = pass_name(__name__)

SHARED_NOT = "pytorchsim.spad_shared_not"


class ScratchpadAllocRefused(Exception):
    """A scratchpad alloc this pass cannot make a global, or one left after it: a compile error, never
    a heap allocation."""


def run(module, **opts):
    """Every access first checked inside its buffer's slot (verify_scratchpad_containment, before anything is
    placed, unless opts' checked is False), then every function's scratchpad allocs as globals, the entry's
    last first, each at the module's top, then shared by their lives (share_globals)."""
    if opts.get("checked", True):
        verify_scratchpad_containment.run(module, **opts)
    taken = _symbols(module)
    count = 0
    for func in funcs(module):
        for op in reversed(_allocs_of(func)):
            count = _materialize(module, op, taken, count)
    left = scratchpad_lives_left(module)
    if left:
        raise ScratchpadAllocRefused(f"a scratchpad buffer is still allocated or freed after {NAME}: {left[0]}")
    share_globals(module)
    return module


def share_globals(module):
    """Every function's scratchpad buffers of one type packed by their lives onto the fewest globals; a
    function where a buffer cannot be told shares nothing and says why on SHARED_NOT."""
    from mlir.ir import StringAttr
    top = module.operation.regions[0].blocks[0]
    arguments = argument_slots(module)
    for func in funcs(module):
        why = _share(func.operation, top, arguments)
        if why:
            func.operation.attributes[SHARED_NOT] = StringAttr.get(why)


def _symbols(module):
    from mlir.ir import StringAttr
    return {StringAttr(o.operation.attributes["sym_name"]).value
            for o in module.operation.regions[0].blocks[0].operations
            if "sym_name" in o.operation.attributes}


def _allocs_of(func):
    """`func`'s scratchpad allocs (each op stating it allocates one) in the entry block's order; one
    anywhere else, or of a size known only at run time, is refused."""
    entry = func.operation.regions[0].blocks[0]
    got = []
    for op in ops_that(func, "BOUNDS_SCRATCHPAD"):
        if not any(in_scratchpad(r.type) and "allocate" in effects_on(op, r) for r in op.results):
            continue
        if op.operation.block != entry or len(op.results) != 1 or len(op.operands):
            raise ScratchpadAllocRefused(f"a scratchpad alloc that is not one static buffer at its "
                                   f"function's entry has no one global to stand for it: {op}")
        got.append(op)
    return got


def _materialize(module, op, taken, count):
    from mlir.ir import InsertionPoint, StringAttr, TypeAttr, Operation
    from mlir.dialects import memref
    v = op.results[0]
    ends = [op_of(u.owner) for u in v.uses]
    ends = [e for e in ends if "free" in effects_on(e, v)]
    if any(not bounds_lives_only(e) for e in ends):
        raise ScratchpadAllocRefused(f"an op frees a scratchpad buffer and does more, so it cannot simply "
                               f"go: {ends[0]}")
    while f"spad{count}" in taken:
        count += 1
    name = f"spad{count}"
    taken.add(name)
    with InsertionPoint.at_block_begin(module.operation.regions[0].blocks[0]):
        Operation.create("memref.global", results=[], operands=[],
                         attributes={"sym_name": StringAttr.get(name), "type": TypeAttr.get(v.type)})
    with InsertionPoint(op):
        got = memref.GetGlobalOp(v.type, name).result
    for e in ends:
        e.erase()
    if MADE_IN_LOOP in op.attributes:
        got.owner.attributes[MADE_IN_LOOP] = op.attributes[MADE_IN_LOOP]
    v.replace_all_uses_with(got)
    op.erase()
    return count + 1


def _semaphore(v):
    """What tells the semaphore `v` names from others: its number, or `v` where that is no constant."""
    n = const_int(v)
    return v if n is None else n


def _share(func, top, arguments):
    """Fold `func`'s buffers (scratchpad_lives) but the slots of `arguments` onto shared globals; why not, or None. A
    view makes no use: what touches the buffer is what reads or writes through it, or the wait of a transfer that
    touches it. A global no op reads or writes (a dot's C whose pops feed the epilogue alone) has no life: any global
    of its type takes it."""
    from mlir.dialects.memref import GetGlobalOp
    from mlir.ir import BoolAttr, FlatSymbolRefAttr, StringAttr, TypeAttr
    held = []       # (global, transfer in flight that touches it, a wait for it or None)
    waits = ops_named(func, *pytorchsim.WAIT_OPS)
    for o in ops_named(func, *pytorchsim.TRANSFER_OPS):
        if "async" in o.attributes and BoolAttr(o.attributes["async"]).value:
            touched = [native().scratchpad_global(b) for b in pytorchsim.transfer_buffers(o) if in_scratchpad(b.type)]
            semaphore = _semaphore(o.operands[pytorchsim.operand_number(o, "semaphore")])
            mine = [w for w in waits if _semaphore(w.operands[0]) == semaphore]
            held += [(g, o, w) for g in touched if g is not None for w in mine or [None]]
    untold, lives = native().scratchpad_lives(func, held)
    if untold:
        return f"{untold} holds a scratchpad value whose buffer is not a global's view"
    globals_ = {StringAttr(o.operation.attributes["sym_name"]).value: o.operation
                for o in top.operations if is_global(o)
                and StringAttr(o.operation.attributes["sym_name"]).value not in arguments}
    by_type = {}
    for g, life in lives.items():
        if g in globals_:
            by_type.setdefault(TypeAttr(globals_[g].attributes["type"]).value, []).append((life, g))
    rename, kept = {}, {}
    for ty, members in by_type.items():
        slots = []      # (end of its last life, global it keeps)
        for (lo, hi), g in sorted(members):
            k = next((k for k, (end, _) in enumerate(slots) if end < lo), None)
            if k is None:
                slots.append((hi, g))
            else:
                rename[g] = slots[k][1]
                slots[k] = (hi, slots[k][1])
        kept[ty] = slots[0][1]
    reads = ops_named(func, GetGlobalOp.OPERATION_NAME)
    named = {FlatSymbolRefAttr(o.attributes["name"]).value for o in reads}
    for g in sorted(named - set(lives)):
        if g in globals_ and in_scratchpad(TypeAttr(globals_[g].attributes["type"]).value):
            ty = TypeAttr(globals_[g].attributes["type"]).value
            if ty in kept:
                rename[g] = kept[ty]
            else:
                kept[ty] = g
    if not rename:
        return None
    for o in reads:
        g = FlatSymbolRefAttr(o.attributes["name"]).value
        if g in rename:
            o.attributes["name"] = FlatSymbolRefAttr.get(rename[g])
    for g in rename:
        globals_[g].erase()
    return None
