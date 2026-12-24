"""The instructions of a register-allocated function ordered for the core that runs them. The order the IR gives is
made before the registers are: the spills, the reloads, their addresses and every false dependence of a register given
twice come after it. Between two instructions that stay in place this gives the scalar registers again, so that one is
reused as late as it can be, and places the instructions by a list schedule on the core's in-order issue; and it makes
at its readers what need not be kept in a register or spilled, where the block is then the shorter (Rematerialize.cpp).

It reads and writes llc's MIR as it stands before llc's last scheduler (PASS). An instruction moves only if everything
it touches is known: its registers (the units' state is one, $sf_vcix_state, so their instructions keep their order;
the vector configuration is two) and the bytes of its memory operands. Any other -- a DMA, a wait, a marker, a call, a
branch, a CSR access, the frame's own -- stays, and nothing passes it.

The work is dialect/src/lib/OrderAllocated.cpp's, and holds no Python lock; what the machine states is read here."""
import math

from ....dialect.pytorchsim import native

PASS = "postmisched"


def order(mir, machine):
    """The MIR text `mir` with every function's instructions ordered; as it was for a machine that states no issue."""
    from ...target_specific.tpu.generic_sched.scheduler import core_model, issue_model, latency_model
    # a slot with no place left in the frame: llc prints `noalloc` and refuses to read it
    mir = mir.replace("stack-id: noalloc", "stack-id: default")
    core, issue, latency = core_model(machine)[0], issue_model(machine), latency_model(machine)
    width, valu, ports, vset = core["issue_width"], issue["valu_slots"], issue["spad_ports"], issue["vset_cycles"]
    if None in (width, valu, ports, vset):
        return mir
    classes = {c: cycles or 0 for c, (cycles, _) in latency.items()}        # one not stated: ready at once
    return native().order_allocated(mir, machine.vlen_bits, width, valu, *ports, vset,
                                    math.ceil(core["load_to_use"] or 0), classes)
