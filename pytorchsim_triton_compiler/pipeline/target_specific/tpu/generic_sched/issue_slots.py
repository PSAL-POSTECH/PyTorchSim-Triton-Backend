"""The issue slots of a cycle: the kinds there are, which instructions take each, and how many of a kind there are. One
is taken for each register of an instruction's group (a TPU's instruction is one register's). The core's instructions
are listed here, a unit's are found by the instruction in its declaration (scheduler.UNIT_OPTIONAL "slots")."""
from .....support.register_groups import GROUPS

LOAD, STORE, ARITHMETIC = "load", "store", "arithmetic"
PUSH, POP = "push", "pop"       # an input of the matrix or cross-lane units, a result of any unit: all units share them
UNIT_SLOT_KEYS = {PUSH: "vpu_push_slots", POP: "vpu_pop_slots"}
LOADS = {"vector.transfer_read", "affine.vector_load"}
STORES = {"vector.transfer_write", "affine.vector_store", "vector.store"}


def issue_slot(op):
    """The kind of slot `op` takes: a scratchpad access its port, any other vector op of the core the vector ALU, a
    unit's instruction what its unit declares for it (None: a slot of the issue width alone)."""
    from . import scheduler
    if op.name in LOADS | STORES:
        return LOAD if op.name in LOADS else STORE
    role = scheduler.role_of(op) or scheduler.pure_role(op)
    if role is None:
        return ARITHMETIC
    slots, instructions = scheduler.UNITS[role[0]]["slots"], scheduler.instructions_of(op)
    return next((kind for e, kind in slots.items() if any(i.within(e) for i in instructions)), None)


def is_queued(op):
    """Whether `op` gives registers to, or takes them back from, a unit whose pushes take the arithmetic's slots."""
    from . import scheduler
    role = scheduler.role_of(op)
    return role is not None and role[1] in ("push", "pop") and ARITHMETIC in scheduler.UNITS[role[0]]["slots"].values()


def issue_lmul(issue, slot):
    """The widest LMUL whose registers all issue in one cycle on slots of the kind `slot`, by the counts of `issue`
    (scheduler.issue_model); the widest there is where the machine states none."""
    if slot == ARITHMETIC:
        slots = issue.get("valu_slots")
    elif slot in UNIT_SLOT_KEYS:
        slots = issue.get("unit_slots", {}).get(slot)
    else:
        loads, stores, total = issue.get("spad_ports") or (None, None, None)
        slots = total and min(loads if slot == LOAD else stores, total)
    return next(m for m in reversed(GROUPS) if m <= max(1, slots or GROUPS[-1]))
