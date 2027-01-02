"""llc's instructions once its vectors have their registers (PASS), on their way through its rest: put in the order the
core is through with them soonest (OrderRun.cpp), what llc spilled there laid out (SpillSlots.cpp), and each address
made just before what reads it (AddressRematerialization.cpp). The scalars are virtual there still, and llc has put in
no vsetvli: both come after, for the instructions as they are left here. What llc spills of the scalars then is loaded
back ahead of its readers once they have their registers too (PLACED, ScalarReloads.cpp).

The work is dialect/src/lib/OrderAllocated.cpp's, and holds no Python lock but to ask the units' declarations; what the
machine states is read here."""
import functools
import math

from ....dialect.pytorchsim import native
from ...target_specific.tpu.generic_sched import allocated_units
from ...target_specific.tpu.generic_sched.scheduler import core_model, issue_model, latency_model

PASS = "virtregrewriter,0"
"""The llc pass that writes the vectors' registers, the first of its name. llc stops behind it and goes on from it: it
has nothing left to write then, but computes the live intervals by which llc sees that two instructions read one length,
and sets that length once."""

PLACED = "postmisched"
"""The llc pass before which every register is given and the frame laid out."""


def _core(machine):
    """How the core of `machine` issues (OrderRun.h, CoreIssue); None for what it does not state."""
    core, issue = core_model(machine)[0], issue_model(machine)
    loads, stores, _ = issue["spad_ports"] or (None, None, None)    # a store takes its port once it has ended
    ends = issue["load_commit"]
    scalars, scalar_memory = issue["scalar_slots"] or (0, 0)
    return {"width": core["issue_width"], "arithmetic": issue["valu_slots"], "loads": loads, "stores": stores,
            "load_to_use": ends and min(ends, math.ceil(core["load_to_use"])), "load_ends": ends,
            "vset_cycles": issue["vset_cycles"], "stages": issue["valu_stages"], "integers": issue["scalar_ints"],
            "scalars": scalars, "scalar_memory": scalar_memory,
            "scalar_load_to_use": latency_model(machine)["scalar_load"][0] or 1}


def applies(machine):
    """Whether `machine` states how its core issues."""
    return None not in _core(machine).values()


def order(mir, machine):
    """The MIR text `mir` as this pass leaves it, for a machine it applies to."""
    classes = {c: cycles or 0 for c, (cycles, _) in latency_model(machine).items()}     # one not stated: ready at once
    core = _core(machine)
    return native().order_allocated(mir, machine.vlen_bits, **core, together=core["stores"], classes=classes,
                                    units=functools.partial(allocated_units.facts, machine=machine))


def advance_reloads(mir, machine):
    """The MIR text `mir`, as llc has it before PLACED, with the reloads of its spilled scalars ahead of their readers."""
    core = _core(machine)
    # a slot that is in the scratchpad and not in the frame: llc prints `noalloc` and refuses to read it
    mir = mir.replace("stack-id: noalloc", "stack-id: default")
    return native().advance_reloads(mir, machine.vlen_bits,
                                    **{k: core[k] for k in ("width", "scalars", "scalar_memory", "scalar_load_to_use")})
