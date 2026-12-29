"""llc's instructions once its vectors have their registers (PASS), on their way through its rest: put in the order the
core is through with them soonest (OrderRun.cpp), what llc spilled there laid out (SpillSlots.cpp), and each address
made just before what reads it (AddressesAtReaders.cpp). The scalars are virtual there still, and llc has put in no
vsetvli: both come after, for the instructions as they are left here.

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


def _core(machine):
    """How the core of `machine` issues (OrderRun.h, CoreIssue); None for what it does not state."""
    core, issue = core_model(machine)[0], issue_model(machine)
    loads, stores, _ = issue["spad_ports"] or (None, None, None)    # a store takes its port once it has ended
    ends = issue["load_commit"]
    return {"width": core["issue_width"], "arithmetic": issue["valu_slots"], "loads": loads, "stores": stores,
            "load_to_use": ends and min(ends, math.ceil(core["load_to_use"])), "load_ends": ends,
            "vset_cycles": issue["vset_cycles"], "stages": issue["valu_stages"], "integers": issue["scalar_ints"]}


def applies(machine):
    """Whether `machine` states how its core issues."""
    return None not in _core(machine).values()


def stored_at_once(machine):
    """The registers of the widest group (1, 2, 4 or 8) the scratchpad's ports store in one cycle."""
    ports = issue_model(machine)["spad_ports"]
    return max(g for g in (1, 2, 4, 8) if g <= max(1, ports[1])) if ports else 8


def order(mir, machine):
    """The MIR text `mir` as this pass leaves it, for a machine it applies to."""
    classes = {c: cycles or 0 for c, (cycles, _) in latency_model(machine).items()}     # one not stated: ready at once
    return native().order_allocated(mir, machine.vlen_bits, **_core(machine), together=stored_at_once(machine),
                                    classes=classes, units=functools.partial(allocated_units.facts, machine=machine))
