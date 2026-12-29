# tpu2rv

Runs a TPU v6e compute kernel, as libtpu's compiler scheduled it, on our RISC-V core and coprocessor model, to compare the two
machines on the same schedule.
Input: a `*final_bundles.txt` listing of libtpu's compiler dump (none is kept here). Output: its compute tiles as RISC-V programs
for gem5 (cycles) and QEMU (values), and its transfers as a TOG for TOGSim.

    utility/tpu2rv/bin/tpu2rv check  LISTING...   # which can be translated, and what stops the others
    utility/tpu2rv/bin/tpu2rv build  LISTING -o DIR [--order tpu|ours] [--scalars JSON] [--inputs NPZ] [--one-each]
    utility/tpu2rv/bin/tpu2rv run    DIR...       # cycles and values; also written to DIR/report.json

It needs Python with numpy and yaml, the submodules, and the compiler's image: `build` and `run` start a container of it with
docker, or run in place inside it. `TPU2RV_IMAGE` names the image (default: main's; one of this checkout's commit fits its pins),
`COPROCESSOR` another Coprocessor checkout, `TPU2RV_DOCKER` what starts the container. The machine is TOGSim's `tpuv6e`, written
as the compiler writes it for a kernel; `--machine` takes another.

A kernel whose loops depend on its operands (an attention kernel over a cache) needs `--scalars`, the integers of those operands;
`--inputs` gives the others.
`--order tpu` keeps the listing's order in a tile. `--order ours` makes a list schedule for our core from the machine.

## How
The scalar half of the listing is run (`scalars.py`): loops and branches are taken and every address is known. The vector
operations that run between two transfers or waits are one compute tile. Tiles of the same code, up to where their buffers
are, are built and run once. The TOG is the listing's order of tiles, loads, stores and waits, with gem5's cycles for the tiles.

## What a run says
- **compute**: gem5, the tiles' second calls. No transfers.
- **e2e**: TOGSim, one work-item. Not in it: scalar bundles between tiles, a wait for a store (TOGSim's API has none), and what
  runs before and after the kernel.
- **values**: QEMU's output of each tile against the listing's own operations on numpy (`emulate.py`), for random bf16
  operands. Wrong is more than one bf16 step (1e-5 for an f32) and more than 1e-6 of the largest output. A listing read
  wrongly would be wrong in both.

## What the translation adds, and options against it
A TPU operation our core has no instruction for becomes several (`expand.py`), and 32 registers stand for the TPU's 64: the extra
spills and reloads are part of the cycles, and `report.json` counts them. Off by default:
- `--reload-early N`: a reload goes up to N vector instructions before its reader.
- `--bases`: s0..s11 hold the scratchpad's 4 KB pieces, so an address is one instruction, or none.
- `--bf16-units`: the exponential unit and the lane sum take bf16 registers. The model must have them (PSAL-POSTECH/Coprocessor#92).
- `--f32-mxu`: the matrix unit takes f32 inputs. The machine must state `tpu_mxu_single_inputs: 1`.
- `--zvfbfa`: bf16 add, subtract, multiply and maximum as one instruction (vtype 0x1c8). The image's gem5 and QEMU do not have them:
  `SIMULATORS` names a directory with a `gem5.opt` and a `qemu-riscv64` that do.
- `--one-each`: one instruction of the same unit in the place of each TPU operation, for time only: its values are wrong.

## Limits
- Operations without a rule in `trace.py`, and a wait while results are in a unit's queue, stop with their bundle number.
- One mask register (v0) for the TPU's sixteen. A register live across a cut goes through memory.
- A load of part of a register reads all of it: the words the listing has as zero differ, also where it spills them.
- `vmax.f32` becomes `vfmax`, which drops a NaN.
- `--order ours` stops if 32 registers do not hold it.
- `run` has been used on x86_64 only.

## Where things are
`scalars.py` and `trace.py` read, `tiles.py` cuts, `tog.py` writes the TOG, `expand.py` splits what has no instruction, `lower.py`
allocates registers and writes the instructions, `order.py` schedules, `emulate.py` runs on numpy. `runtime/` has the program's
`main.c` and the container's steps.
