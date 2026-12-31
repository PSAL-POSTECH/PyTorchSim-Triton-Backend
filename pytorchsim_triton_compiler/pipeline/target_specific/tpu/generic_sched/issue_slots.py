"""The issue slots of a cycle: the kinds there are, which instructions take each, and how many of a kind there are. One
is taken for each register of an instruction's group (a TPU's instruction is one register's). The core's instructions
are listed here, a unit's are found by the instruction in its declaration (scheduler.UNIT_OPTIONAL "slots")."""

LOAD, STORE, ARITHMETIC = "load", "store", "arithmetic"
PUSH, POP = "push", "pop"       # an input of the matrix or cross-lane units, a result of any unit: all units share them
UNIT_SLOT_KEYS = {PUSH: "vpu_push_slots", POP: "vpu_pop_slots"}
LOADS = {"vector.transfer_read", "affine.vector_load", "vector.load"}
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
