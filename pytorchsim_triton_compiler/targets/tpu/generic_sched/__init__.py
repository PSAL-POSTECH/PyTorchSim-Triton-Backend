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
  encodings, ops        its VCIX encodings and its ops, each a push or a pop;
  start, step           the unit as a state machine: its starting state, and the Step of an op in a state (the next
                        state, what it holds more or less, the results made and when, whose data a pop takes, what
                        the op does that another order could change, a fault);
  resources             what it is guaranteed to hold whatever the timing (a budget, or queues and the share a
                        stalled pipeline holds, unitkit.stalling_line);
  optional: results_may_stay, state_faults, forgotten (scheduler.UNIT_OPTIONAL).
Principle: the units' order is the push/pop rule alone (pushes keep their order, pops keep theirs, a pop follows the
pushes whose data it takes, as the Steps pair them), and no unit is asked to hold more than its budget. The ordinary
ops are placed around the unit ops by a goal-driven loop that fills a pop's wait with later pushes' work, within the
register cap and each unit's room. Before any placement the program order is walked through the declarations: a
fault, a budget passed or a unit left holding results at a function's exit (less what `forgotten` says the model
throws away) is a compile error; the placed order is walked again (verify) under the same rules.

Scope. Units whose model is a set of FIFOs and a state that decides faults: the tpu model's MXU (several arrays,
vpop.add), the SFU's EUP and the XLU (units/mxu.py, eup.py, xlu.py: machines pytorchsim_tpuv6e), and a unit a kernel
drives through the generic call (units/rdu.py, an example reduce unit of a machine pytorchsim_tpurdu whose model is
kept under tools/sched_oracle/rdu_model/). The special functions (sfu.<function>) and any unit op no declaration
names are refused (check_declared), not guessed.

Limits.
  - Its clock (scheduler.CORE) is an uncalibrated table: it ranks orders, it is not measured.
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
