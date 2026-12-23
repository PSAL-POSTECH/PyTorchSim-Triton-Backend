# sched_oracle: offline checks of the generic unit scheduler

Tools for `pytorchsim_triton_compiler/targets/tpu/generic_sched` (on with a machine file's
`compiler: {unit_scheduler: generic}`). None of them runs in a compile; none decides anything there.

## Block oracle and bounds (`cpsolve.py`, `bounds.py`, `clock.py`)

A compile with `PYTORCHSIM_UNIT_SCHED_DUMP=<dir>` writes every block the scheduler places as JSON
(`scheduler.Sched.dump_block`: the dependency graph, each op's clock cost, unit amounts and delays, registers, the
order placed). On one such file:

- `python3 clock.py <dump.json>` replays the placed order on a replica of the scheduler's clock (it must give the
  dump's `est`): the fixed-cost clock, or the in-order issue clock when the dump's core states `issue_width` (each
  op's slot, an ordinary op's result latency, the units' rates; a dump from before those were recorded is refused).
- `python3 bounds.py <dump.json>` gives lower bounds of the block's makespan on that clock: the work (single issue),
  the critical path with the units' declared delays, and head + tail work around each pop.
- `python3 cpsolve.py <dump.json> [--time S] [--cap R]` solves the block with CP-SAT on the same clock and
  constraints (precedence, each pop after its push's delay, each unit resource within its declared budget, live
  vector registers within the cap) and replays its order; it needs ortools (`pip install .[sched-oracle]`).

A block that holds an opaque op (a unit op no declaration of the run names: `scheduler.OPAQUE_DOC`, marked
`"opaque"` in the dump) has no lower bound: its cost is not known, so `bounds.py` gives None for every bound and
`cpsolve.py` does not solve it; both say `no_bound` and why. `clock.py` still replays it, at the ordinary op's cost
the scheduler ranks with.

What they measure is the scheduler's model clock (an uncalibrated table: `scheduler.CORE`), not gem5 or TOGSim
cycles; vtype changes are left out of the CP model and charged in its replay.

## The two-stage ordering on dumped blocks (`critical_check.py`)

`python3 critical_check.py <dump.json | directory> ... [--set name=value] [--detail] [--json out.json]` runs the
placement `compiler: {unit_scheduler: generic-critical}` (`generic_sched/critical.py`, the module the compiler
runs) on dumped blocks and reports, per block and per order (program order, the dumped list placement, stage 1
alone, stages 1 + 2): whether the order is valid (a permutation, every dependence forward, each pop behind its
producer, each unit's pushes / pops / sync ops in program order, no unit resource above its budget), the peak of
live vector registers, stage 2's forced placements and its virtual length; with `--detail`, what is live at the peak
and the distance in instructions from a pop or a load to its first user. `--set` states any of
`critical.SETTINGS` (what the machine file's `compiler.critical_scheduler` may state); the two that are this
compiler's own reading and no part of the reference are `one_vector_configuration_a_cycle` (off) and
`async_dependents_close_segment` (on): report a block with both values of each. A dump written under
generic-critical holds the block's model and is ordered from it; an older dump is read into one, and what it does
not record (result types, binds) is listed in the script's doc. It needs no docker and no MLIR bindings.

## Declarations against the C++ models (`declcheck/`)

`declcheck/declcheck.sh <out> name:lib:decl:spec ...` runs each unit declaration (`generic_sched/units/<name>.py`, or
a path) and the unit's C++ model (a Coprocessor library, through `diffh.cc`) on the same random op sequences
(`declcheck/specs/<unit>.py`), and classes every sequence: the gate is a sequence the declaration accepts and the
model hangs or faults on (UNSAFE_*), a declaration that raises, or an exit holding the declaration calls forgotten
that the model still shows. Run it where the compiler's tree and a Coprocessor build are (the compiler image).

## The example reduce unit (`rdu_model/`)

`rdu.hpp`, `tpurdu.cc`: the model behind `generic_sched/units/rdu.py`, a unit a kernel drives through the generic
call. It is not in the Coprocessor checkout; build it against `third_party/Coprocessor/include` into a
`libtpurdu.so` to run a machine whose isa names `pytorchsim_tpurdu`.

## The example attention unit (`sau_model/`)

`sau.hpp`, `tpusau.cc`: the model behind `generic_sched/units/sau.py`, a systolic attention unit (after
SystolicAttention / FSA) a kernel drives through the generic call. Like the reduce unit it is not in the Coprocessor
checkout; build it the same way into a `libtpusau.so` to run a machine whose isa names `pytorchsim_tpusau`.
