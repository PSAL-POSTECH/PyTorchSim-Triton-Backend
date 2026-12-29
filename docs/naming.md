# Naming

The compiler's identifiers, docstrings and comments use one glossary: the MLIR or compiler standard term
first, a term of our own only where no standard one exists. New code follows this page.

## Memory

| Concept | Name | Replaces |
|---|---|---|
| Accelerator-internal memory | `scratchpad` | `spad` |
| The scratchpad side of a DMA, paired with `dram` (a transfer's operand, descriptor fields, `sram`/`dram` variables) | `sram` | -- |
| External memory | `dram` | -- |
| A kernel block's value in the scratchpad | `tile` | -- |
| The memory allocation holding a tile | `buffer` | -- |
| A per-lane scratchpad partition | `bank` | -- |
| A scratchpad argument's place in every lane's bank | `slot` | -- |
| A one-bank tile every lane reads the same | `uniform` | `one_bank` |

`tile` is the value, `buffer` the memory. `scratchpad` names the memory and its address space; `sram` is only
the scratchpad side of a transfer, beside `dram`.

## Lanes

| Concept | Name | Replaces |
|---|---|---|
| Vector processing unit | `lane` | -- |
| Lanes a tile actually uses | `active_lanes` | `lanes_used` |
| Rows one lane holds | `rows_per_lane` | `depth` (in that sense), `bank_depth` |
| Which of a lane's rows | `lane_row` | `trip`, `slot` (in that sense) |
| One pass of rows over all lanes when rows exceed lanes | `lane_round` | `lap`, `lane_full` |
| The loop over lanes / over a row's vector | lane loop / vector loop | vlane loop |

"Trip count" stays for a loop's iteration count only. The stopwatch `lap` in `pipeline/stage.py` stays.

## Transfer

| Concept | Name | Replaces |
|---|---|---|
| Start positions | `dram_offset` / `sram_offset` | `dram_idx` / `sram_idx` |
| Per-axis valid range `[low, high)` | `bounds` | `clamp` |
| An `i1` value | `mask` | -- |
| Axes that have bounds | `bounded_dims` | `masked_axes` |
| Value outside the bounds | `pad` (`dyn_pad` when a runtime value) | `fill`, `masked_fill`, `dyn_fill` |
| Where a masked-off element is pointed | `masked_offset` | `park`, `parked` |
| The rectangle of a tile that moves | `subview` (offsets and sizes) | `box`, `piece_box` |
| One of the parts a transfer is divided into | `chunk` | `piece` |
| An axis's address as mixed-radix digits | delinearize, with a `basis` (one `BasisElement` per digit) | `cut`, `digit(s)` |
| A range of consecutive elements | `contiguous_range` | `run` (in that sense) |
| One period of a wrapping address map | `wrap` | `lap` (in that sense) |
| Narrow a tile to the part its readers read | `trim` | `cut` (in that sense) |
| Keep only the first positions of a layout | `truncate` (`truncate_lanes`) | `cut` (in that sense) |
| Gather / scatter | `gather` / `scatter` | `indirect` (kept only as the DMA mode's name) |
| Buffer of gather indices | `gather_indices` | `index_buf`, `offset_buf` |
| Stride between gather offsets | `offset_stride` | -- |
| A tile of pointers | `pointer_tile` | -- |

## Execution and TOG

| Concept | Name | Replaces |
|---|---|---|
| Grid instance | `program` | `work_item` (kept only where TOGSim's API names it: `tog_work_item`, `WorkItemArgs`) |
| OS process running programs | `worker` | -- |
| A TOG compute interval | `compute_node` | `segment` |
| A value known only at run time | runtime attribute | -- |
| Its IR op / file entry | `record` | -- |
| DMA completion signal | `semaphore` | `sem` |
| Buffers still in flight | `in_flight_buffers` | `landing` |

## Shapes

| Concept | Name | Replaces |
|---|---|---|
| Per-axis sizes | `shape` / `sizes` | `extent(s)`, `span` (in that sense) |
| `[low, high)` | `bounds` | `span` (in that sense) |

## Function verbs

| Verb | Meaning | Replaces |
|---|---|---|
| `build_` | creates new ops (a method that does so is `build`) | `emit_`, `make_`, `take_`, `emit` (in that sense) |
| `_pop_` | reads and removes stamped attributes | `_take_` |
| `lower_` | turns an op into lower-level ops | -- |
| `rewrite_` | changes an op's form within its layer | -- |
| `expand_` | unfolds a function into primitive ops | `derive_` (math derivations) |
| `get_` / `find_` | reads / searches what exists | -- |
| `is_` / `has_` | predicates | -- |
| `verify_` | raises a compiler error on a broken invariant | `check_` (in that sense) |
| `refuse_` | rejects an unsupported input to the user | -- |

`emit_` stays for writing text (C++, MLIR text): `emit_cpp`, `emit_tog`.

## Kept

- `tile id`, `tile_id`, `tile_types`: a rename to node id crosses gem5, TOGSim and PyTorchSim and is deferred.
- `pytorchsim.spad_shared_not` and its constant `SHARED_NOT`.
- The ELF section `.spad`, the LLVM attribute `spad-vector-memory` (`SPAD_VECTOR_MEMORY`), `SPAD_SPACE`.
- TOGSim API names, and every public name of `contract/` that PyTorchSim reads.
- Test case file names under `tests/cases/` and the kernels in them.

## Renamed IR and file names

The IR, pass and manifest names follow the same glossary:

| Where | Old | New |
|---|---|---|
| `pytorchsim.transfer` / `togsim.transfer` | `dram_idx`, `sram_idx` | `dram_offset`, `sram_offset` |
| | `dram_stride` | `dram_strides` |
| | `clamp`, `masked_axes` | `bounds`, `bounded_dims` |
| | `masked_fill`, `dyn_fill` | `pad`, `dyn_pad` |
| | `piece_box`, `subtile_size` | `subview`, `chunk_sizes` |
| | `cut` | `delinearize` |
| | `index`, `indirect_dim` | `gather_indices`, `gather_dim` |
| | `sem` | `semaphore` |
| `pytorchsim.wait` / `togsim.wait` | `sem`, `landing` | `semaphore`, `in_flight_buffers` |
| `togsim.dma` / `togsim.memory_barrier` | `dram_idx`, `sem` | `dram_offset`, `semaphore` |
| IR attribute | `pytorchsim.vlane_loop` | `pytorchsim.lane_loop` |
| Pass | `materialize-spad-buffers`, `verify-spad-containment` | `materialize-scratchpad-buffers`, `verify-scratchpad-containment` |
| | `riscv-reserve-spad`, `host-lower-vlane-accesses` | `riscv-reserve-scratchpad`, `host-lower-lane-loop-accesses` |
| `kernel.json` (format 16) | `spad_bytes_per_lane` | `scratchpad_bytes_per_lane` |

`sram`, `dram`, `dram_arg`, `dram_bound` and `offset_stride` stay.
