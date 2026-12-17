"""generic_sched: one scheduler for every push/pop unit the machine declares, in place of the tpu target's per-unit
schedules -- a yardstick for how far those schedules are from what the declared units allow, not the default.

Turned on by the machine file, `compiler: {unit_scheduler: generic}` (contract/target.py; absent, the target's own
passes run as they always did). On:
  - every unit is lowered mechanically, each pop right behind its push: lower_matmul pops an input one input behind
    its push (lag 1), schedule_vpu_stream does not pipeline the EUP, lower_xlu_moves is told of no queue;
  - schedule_mxu_stream leaves its blocks unplaced and runs this scheduler (scheduler.run) over the module, right
    there: the kernel's generic unit calls (pytorchsim_extern.vcix) are written as instructions first, then one
    pass places every unit op of the module together;
  - llc builds the placed order with its instruction schedulers off (codegen.build.FIXED_ORDER, set on the module);
  - the spill feedback (pressure.py) lowers the scheduler's register cap after a build llc spilled in and judges the
    step on gem5's tile cycles;
  - every gem5 run goes through the no-progress watchdog (contract/gem5_watch.py).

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
  optional: results_may_stay, state_faults, forgotten, and the unit's rates (a capacity a cycle the ops of a
                        cycle share, by the amount each uses: capacity.py) -- scheduler.UNIT_OPTIONAL.
Principle: the units' order is the push/pop rule alone (pushes keep their order, pops keep theirs, a pop follows the
pushes whose data it takes, as the Steps pair them), and no unit is asked to hold more than its budget. The ordinary
ops are placed around the unit ops by a goal-driven loop that fills a pop's wait with later pushes' work, within the
register cap and each unit's room. Before any placement the program order is walked through the declarations: a
fault, a budget passed or a unit left holding results at a function's exit (less what `forgotten` says the model
throws away) is a compile error; the placed order is walked again (verify) under the same rules.

The body names no op of a unit and no unit: which unit ops have no state is the declarations' (role pure), which ops
are views the dialect's (Sched.is_view: ViewLikeOpInterface with no memory effect).

Scope. Units whose model is a set of FIFOs and a state that decides faults: the tpu model's MXU (several arrays,
vpop.add), the SFU (its EUP's pushes and pops, and its special functions as sync ops), the XLU and the misc unit's
compute instructions (pure) (units/mxu.py, eup.py, xlu.py, misc.py: machines pytorchsim_tpuv6e), and a unit a kernel
drives through the generic call (units/rdu.py, an example reduce unit of a machine pytorchsim_tpurdu whose model is
kept under tools/sched_oracle/rdu_model/; the MXU, the XLU, the special functions and the misc unit's vlane_idx /
unpacks can be driven through it too). A unit op no declaration of the run names is opaque, not refused and not
guessed (scheduler.OPAQUE_DOC): it keeps program order against every unit op with state, every op that touches memory
and every other opaque op, its cost is unknown (the clock charges it an ordinary op's, a block that holds one has no
lower bound in tools/sched_oracle), a loop that holds one is not pipelined or carried, and the compile log lists
them. One that clashes with a declaration -- its instruction (its own, or the one convert-to-vcix writes a dialect op
as: to_vcix.INSTRUCTIONS) within what a loaded unit occupies, with no role there -- is refused (scheduler.clash).

Limits.
  - Its clock (scheduler.CORE) is an uncalibrated table: it ranks orders, it is not measured. A sync op's result
    delay and a unit's interval are the declarations' (read from the C++ model, checked by declcheck's timing.tsv),
    but the clock does not model what a special function and the EUP's pushes do to each other's timing in the
    shared line (a special's registers enter only when the input queue is empty), and loops that hold a sync op
    are unrolled, never pipelined or carried.
  - The declarations are checked against the C++ models offline (tools/sched_oracle/declcheck), not at compile time;
    a model that changes needs its declaration checked again. declcheck's MXU spec drives one array with no
    vpop.add: the declaration's several arrays and vpop.add are not checked by it.
  - verify() walks the units' states, not the values: an order that leaves every state, fault and bind as program
    order's is taken as the same program. A declaration whose bind misses what an order changes in a unit's data
    compiles a wrong value with no error (the XLU's forgotten slots were such a miss: units/xlu.py binds their count).
  - The run-time deadlock watch is a window of cycles with no committed instruction (gem5_watch.WINDOW): it
    proves a hang, it cannot prove the absence of one beyond the run it watched.
  - The register cap judges a step on gem5's tile cycles summed over every call (a tie within the samples' resolution
    goes to fewer spills); a schedule's effect at TOGSim's level (DMA overlap) is not seen by it.
"""

UNIT_SCHEDULER = "generic"
"""The value of the machine file's compiler.unit_scheduler that turns this scheduler on."""


def enabled(subtarget):
    """Whether the machine asks for this scheduler (its compiler.unit_scheduler)."""
    return getattr(subtarget, "unit_scheduler", None) == UNIT_SCHEDULER


def run(module, subtarget, report, **kw):
    """scheduler.run (see there)."""
    from . import scheduler
    return scheduler.run(module, subtarget, report, **kw)
