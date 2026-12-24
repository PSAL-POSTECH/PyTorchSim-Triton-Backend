# Cycle gap report

`validation/cycle_gap.py` sets one workload's simulated cycles beside its measured time in one fixed form, so two
people looking at the same files read the same numbers. It states differences and limits. It names no cause, suggests
no next step, runs nothing, and lists what was not recorded instead of estimating it.

## Handing in a gap

A workload of the validation suites needs no form: its run's artifact holds everything.

    python3 validation/cycle_gap.py --run <suite>-validation --workload attention_decode_16x8x1024_bf16

For any other kernel, compile it with `--timing --workdir DIR`, then fill in a submission file:

    python3 validation/cycle_gap.py --template > gap.yaml
    python3 validation/cycle_gap.py --submission gap.yaml --out gap.md --json gap.json

| Key | Needed | What it is |
|---|---|---|
| `title` | yes | the symptom in one line, without a cause |
| `workdir` | yes | the compile's `--workdir`; paths are relative to the file |
| `measured` | yes | the time with its unit: `134.7us`, `1200ns`, `235860cycles` |
| `measured_scope` | yes | `kernel`: the kernel alone, transfers included. `module`: also time outside it |
| `measured_source` | yes | where the measurement is recorded |
| `versions` | yes | compiler commit and changes on top; simulator and machine file if not the defaults |
| `spread` | no | ± percent over repeats. Leave it empty when the measurement was not repeated |
| `measured_compute` | no | the compute sections alone, summed |
| `trace` | no | TOGSim's log of the same timing with `--log_level trace` |
| `gem5` | no | a `--debug-flags=Exec` record of tiles of the same `cycle_bin` |
| `target` | no | accepted error in percent of the measured total; 5 when empty |
| `notes` | no | what was already tried, guesses included; printed as unchecked |

Hand over the file with the directory it names. After a change, run it again with `--against` the earlier `--json`; a
report of a kernel with other arguments is refused, also when an int32 or int64 input holds other values (lengths, page
tables) and both reports have them from the workdir's `runtime/`; the report names the arguments compared that way. One
with another measured time is not taken for the same workload. Two compiles of different kernels are still set side by
side, under a line that says so: it compares the kernel before this compiler's passes (`passes/1-frontend/01-ttir.mlir`,
source positions left out), so a change to the kernel shows and one to the compiler does not. Several workloads go in one table with `--table a.json b.json ...`.
A `trace` is read for a workload of one kernel, a `gem5` record with a `workdir`. Files that do not belong together (a
trace of another run, a gem5 record or `togsim.json` of another compile, a cut log) are refused where the files show it.

## Reading it

- **Error.** The difference is simulated − measured, and every percentage is of the measured total, so compute and rest
  add up to the total. Rest is the total less compute: transfers, waits and launches not hidden behind compute.
- **Verdict.** `inside` or `outside` the target only when that holds for every value the measurement can stand for:
  the spread on both sides and, for a `module` time, anything below it, since it also holds time outside the kernel.
  Otherwise `cannot tell`. The range beside it is what the percentage can be. A spread left empty is taken as none, and
  the report says up to which spread the verdict holds. The suites' spread is p10 to p90 where their table has it, so
  some repeats lie beyond it. The spread given for the total is also taken for the compute.
- **Limits.** What the simulated time cannot go below while the program and the machine description stay as they are:
  the compute alone, and each tile's work at the capacity of its most loaded unit. They rely on the simulator's own
  capacities. The vector unit is not among them: its count is the cycles in which any of its pipes was occupied, which
  another order can change.
- **Tiles.** Simulated cycles from `togsim.json`. A tile has no measured time here, so a long tile is not an error.
  Under a tile's cycles is what tells it from the others: the work one run gave the accelerator's units, and the kernel
  arguments its buffers are loaded from or stored to (`togsim.mlir`, so with `--workdir` only).
- **Timeline** (`trace`). Four cases that add up to the simulated total.
- **Instructions** (`gem5`). Cycles between consecutive events go to the later one, so they add up to the tile. A wait
  shows at the instruction that waited, not at the one it waited for. `spill` is a load or store of the kernel's
  `.vspill` area. The record is tied to a tile by the markers around it, so it needs the opening one. An accelerator's
  instructions have no names in the record: they are told apart by opcode, which the target's unit declarations list.

## What it cannot say

It does not know which source lines a tile is; the tile's code is in the compile's `codegen/`. It does not know
whether the kernel computes the right values: it repeats the compile's `failure.json` when there is one, and its
absence is no proof. It does not read the TPU's instructions, so it cannot say whether the chip does the same work, and it does not know
whether the measured program and the compiled one are the same program: check that first. A limit below the measured
time shows only that nothing is ruled out.
