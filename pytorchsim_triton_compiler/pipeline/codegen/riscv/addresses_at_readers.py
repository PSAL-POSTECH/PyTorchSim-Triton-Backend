"""An address made just before each instruction that reads it, in a block that is short of registers. llc's
instruction selection makes an address once a block and keeps its register from the first instruction that reads it to
the last. The body of an unrolled loop has an address an access, hundreds of them: those the core has no register for
are stored in the frame, and the core, which issues in order, waits for each it reads back.

It reads and writes llc's MIR as it stands before llc's first scheduler (PASS), where every register is still virtual.
An address there is a global's and a constant, so one ADDI makes it of a base near it, and a block has few of those.
The ADDI stands as many micro-ops before its reader as the core issues while its result gets ready: the reader does not
wait for it, and it holds its register no longer than that. A block that never holds more scalars of its own instructions
at once than there are registers for stays as it is, and so does an address whose register is written twice, or that a
branch reads.

The work is dialect/src/lib/AddressesAtReaders.cpp's, and holds no Python lock; what the machine states is read here."""
from ....dialect.pytorchsim import native

PASS = "machine-scheduler"


def rewrite(mir, machine):
    """The MIR text `mir` with every function's addresses made at their readers; as it was for a machine that states no
    issue."""
    from ...target_specific.tpu.generic_sched.scheduler import core_model, latency_model
    width = core_model(machine)[0]["issue_width"]
    if width is None:
        return mir
    classes = {c: cycles or 0 for c, (cycles, _) in latency_model(machine).items()}     # one not stated: ready at once
    return native().addresses_at_readers(mir, machine.vlen_bits, width, classes)
