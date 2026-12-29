# Cycle gap report

`validation/cycle_gap.py` sets one workload's simulated cycles beside its measured time in one fixed form, so two
people looking at the same files read the same numbers. It states differences and limits. It names no cause, suggests
no next step, runs nothing, and lists what was not recorded instead of estimating it.

## Handing in a gap

A workload of the validation suites needs no form: its run's artifact holds the errors and the tiles. A suite the tool
does not know needs a `basis` column (`kernel` or `module`) in its `results.csv`, or `--measured` with its scope and source.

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
| `measured_program` | no | the measured program's reads, writes, waits and computes in order; needs `trace`. See below |
| `target` | no | accepted error in percent of the measured total; 5 when empty |
| `notes` | no | what was already tried, guesses included; printed as unchecked |

Hand over the file with the directory it names. After a change, run it again with `--against` the earlier `--json`; a
report of a kernel with other arguments is refused, also when an int32 or int64 input holds other values (lengths, page
tables) and both reports have them from the workdir's `runtime/`; the report names the arguments compared that way. One
with another measured time is not taken for the same workload. Two compiles of different kernels are still set side by
side, under a line that says so: it compares the kernel before this compiler's passes (`passes/1-frontend/01-ttir.mlir`,
source positions left out), so a change to the kernel shows and one to the compiler does not. Several workloads go in one table with `--table a.json b.json ...`.
A `trace` is read for a workload of one kernel, a `gem5` record with a `workdir`. Files that do not belong together (a
trace of another run, a gem5 record or `togsim.json` of another compile, a cut log, totals that do not add up) are refused where the files show it.

## Is the measured program the same program?

An error between two different programs also holds what their difference costs. `measured_program` sets the measured one's
steps beside this compile's trace, item by item: `same`, `differs` or `cannot tell`. A difference is printed as a warning
above the error and stops nothing. The file is JSON:

    {"format": 1, "source": "where the steps are from", "work_items": 1, "steps": [
      {"op": "read", "id": 1, "of": "arg_A", "at": 0, "bytes": 131072}, {"op": "wait", "for": 1}, {"op": "compute"},
      {"op": "write", "of": "out_ptr0", "at": 0, "bytes": 131072}]}

- `steps` are what one launch runs, loops written out, in program order. `of` is the compiled kernel's argument; `at` is the
  byte offset in it. A `wait` names the read it waits for. Computes that follow one another are one.
- `work_items` is how many blocks the grid has. `only_measured` lists arguments the compiled kernel does not have, and
  `not_recorded` those whose steps the file leaves out. What is not there (`at`, `work_items`) is `cannot tell`, never a guess.
- Compared: the work items; for each argument the number and size of its reads and writes, their bytes and how many repeat
  a range (the same start and bytes); the most bytes issued and not yet waited for; whether a read waits for another one;
  whether compute begins before its reads are waited for; and the order the arguments are first read in.

How the steps are got from a chip's dump or a kernel's source is not part of this tool; `source` says it, unchecked. This
side's steps are the trace's, in the order issued; its arguments go by the simulator's placing of them.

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
- **Timeline** (`trace`). Four cases that add up to the simulated total. A write is in flight until the machine's
  `dma_store_ready_cycles` after its last request, the earliest the simulator lets a kernel end; what a run takes beyond that counts as
  neither. The bytes are of the
  elements a transfer names, a broadcast one once; beside them is what the simulated memory answered.
- **Instructions** (`gem5`). Cycles between consecutive events go to the later one, and those after the last to a line of
  their own, so they add up to the tile. A wait shows at the instruction that waited, not at the one it waited for.
  `spill` is a load or store of the kernel's `.vspill` area. The record is tied to a tile by the markers around it, so it
  needs the opening one. An accelerator's instructions have no names in the record: they are told apart by opcode, which
  the target's unit declarations list.

## What it cannot say

It does not know which source lines a tile is; the tile's code is in the compile's `codegen/`. It does not know
whether the kernel computes the right values: it repeats the compile's `failure.json` when there is one, and its
absence is no proof. It does not read the TPU's instructions. Without a `measured_program` it does not know whether the
measured program and the compiled one are the same: check that first. With one it compares what is moved and waited for,
not what is computed. A limit below the measured
time shows only that nothing is ruled out.
