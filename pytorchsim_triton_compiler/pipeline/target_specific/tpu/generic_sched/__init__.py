"""generic_sched: the unit scheduler -- one scheduler for every push/pop unit the machine declares. It is what
schedule_unit_instructions runs to place a module's instructions:
  - the kernel's generic unit calls (pytorchsim_extern.vcix) are written as instructions first, then one pass
    places every unit op of the module together;
  - a constant-trip loop that drives a unit is unrolled, so its trips are placed with the rest of its block;
  - llc gives the placed order its registers with its own instruction schedulers off, and codegen/riscv/order_allocated.py
   then orders what it allocated, spills and addresses included, for the core; what is kept there of the units' order
   given here, allocated_units.py asks of the same declarations.
Not here: a register cap lowered by a rebuild after llc spilled (the compile builds a kernel once).

Design. The body (scheduler.py) names no unit. A unit is a declaration (units/<name>.py, scheduler.UNIT_FIELDS):
  name, doc, machines   which accelerators (the machine's isa pytorchsim_<model>) have it: the machine's units are
                        the declarations that name its accelerator (machine_units);
  encodings, ops        the instructions it occupies (encoding.Encoding: form, opcode and the fields its model's
                        encoding mask reads, e.g. the field at 19:15 that tells sf.vc.v.iv 2's vsin from misc's
                        unpack_lo), and its ops -- dialect ops by name, generic-call instructions by Encoding -- each
                        with a role (scheduler.ROLE_DOC): push, pop, sync (one instruction, operands in, result
                        register out, its Step reading the unit's state) or pure (a function of its operands);
  start, step           the unit as a state machine: its starting state, and the Step of an op in a state (the next
                        state, what it holds more or less, the results made and when, whose data a pop takes, what
                        the op does that another order could change, a fault, its result's delay and the interval
                        it holds the unit's issue: scheduler.STEP_KEYS);
  resources             what it is guaranteed to hold whatever the timing (a budget, or queues and the share a
                        stalled pipeline holds, unitkit.stalling_line);
  cells                 the parts of its state each role uses, one op at a time (a FIFO's two ends:
                        unitkit.FIFO_CELLS); a unit that declares none is one cell, its ops in program order;
  instance              which of several identical units behind the declaration an op is for: each has its own cells;
  optional: results_may_stay, state_faults, forgotten, the unit's rates (a capacity a cycle the ops of a
                        cycle share, by the amount each uses: capacity.py), and the slots of the core's vector ALU its
                        instructions take beside it -- scheduler.UNIT_OPTIONAL.
Principle: two ops keep their order when one reads the other's result or both touch one resource -- a buffer, a cell of
a unit, a semaphore, a runtime record -- in ways that do not commute (order.py); a pop also follows the pushes whose
data it takes, as the Steps pair them. So work that shares nothing with a load passes its wait. No unit is asked to
hold more than its budget. The ordinary ops and the unit ops are placed together by critical.py's two stages (critical
path first on the core's in-order issue clock, a vtype change charged its vsetvli, then values moved toward their
users), within each unit's room. Before any placement the program order is walked through the declarations: a fault, a
budget passed or a unit left holding results at a function's exit (less what `forgotten` says the model throws away) is
a compile error; the placed order is walked again (verify) under the same rules.

The body names no op of a unit and no unit: what an op touches is what it states through MLIR's memory effects, and
its unit's declaration.

Scope. Units whose model is a set of FIFOs and a state that decides faults: the tpu model's MXU (several arrays,
vpop.add), the SFU (its EUP's pushes and pops, and its special functions as sync ops), the XLU and the misc unit's
compute instructions (pure) (units/mxu.py, eup.py, xlu.py, misc.py: machines pytorchsim_tpuv6e), and a unit a kernel
drives through the generic call (the MXU, the XLU, the special functions and the misc unit's vlane_idx /
unpacks can be driven through it too). A unit op no declaration of the run names is not refused: it touches what it
states it touches. One whose effects are not known is opaque, not guessed (scheduler.OPAQUE_DOC): it keeps program
order against every op that touches anything, its cost is unknown (the clock charges it an ordinary op's, a block that
holds one has no lower bound), a loop that holds one is not pipelined or carried, and the
compile log lists them. One that clashes with a declaration -- its instruction (its own, or the one to_vcix writes a
dialect op as: to_vcix.INSTRUCTIONS) within what a loaded unit occupies, with no role there -- is refused
(scheduler.clash).

Limits.
  - Its clock (scheduler.CORE) is an uncalibrated table: it ranks orders, it is not measured. A sync op's result
    delay and a unit's interval are the declarations' (read from the C++ model),
    but the clock does not model what a special function and the EUP's pushes do to each other's timing in the
    shared line (a special's registers enter only when the input queue is empty), and loops that hold a sync op
    are unrolled, never pipelined or carried.
  - The declarations are checked against the C++ models offline, not at compile time; a model that changes needs its
    declaration checked again. That check drove one MXU array with no vpop.add: the declaration's several arrays
    and vpop.add are not covered by it.
  - verify() walks the units' states, not the values: an order that leaves every state, fault and bind as program
    order's is taken as the same program. A declaration whose bind misses what an order changes in a unit's data
    compiles a wrong value with no error (the XLU's forgotten slots were such a miss: units/xlu.py binds their count).
"""


def run(module, subtarget, report, **kw):
    """scheduler.run (see there)."""
    from . import scheduler
    return scheduler.run(module, subtarget, report, **kw)
