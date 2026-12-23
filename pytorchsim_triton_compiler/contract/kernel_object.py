"""What the compiler hands a device, declared instead of guessed from filenames."""
import json
import math
import os

from . import cp_model
from . import placement as placements
from .stop import Reason, Refused

MANIFEST = "kernel.json"

FORMAT = 14
"""14: no buffer ids (no copy node's `held_buffer`, no `on_chip.buffers`), and no `skippable_dmas` in tile_types.json; 12: the driver is a static Linux program (musl), no longer newlib for pk; 11: `on_chip`; 10: `spad_bytes_per_lane`, and each copy node's; 9: `copy_nodes`; 8: runtime attributes streamed as record files, their `table_hash`, the build's `widths`;
7: `runtime_attributes`; 6: no `run`; 5 made `subtarget` the machine file's keys and `file`, 4 named the
accelerator in `run`, 3 added `run`."""

COPY_NODES = "copy_nodes"
"""The TOGs a launch runs before the kernel's, in order, each {arg, bytes, spad_bytes_per_lane, tog_so}: a copy
node loads argument `arg` whole, and the kernel's TOG loads none of it (an operand the kernel holds, or a
prefetched input, KernelSpec.prefetch)."""

GATHER_POSITIONS = "gather_positions"
"""What turns each gather's (or scatter's) index snapshot into the positions its TOG Desc reads (togsim::Offsets),
one {id, trips, dims, strides, axis, scale} per G runtime attribute the TOG stage stated: element i of the tile
(row-major over `dims`) sits at sum_k strides_k * i_k + scale * row[i_axis] past the DMA's offset (`axis` -1:
row[i], the snapshot one entry per element). `scale` is an int, or {attribute, casts}: the rank-0 runtime
attribute the run reads it from, or {scalar, casts}: the kernel's scalar argument of that name, its value the
launch's (scalar_value), each through apply_casts. Not in the hashed runtime_attributes table: the records
ELF writes the raw snapshot, and the launch writes the positions (gather_positions)."""

ON_CHIP = "on_chip"
"""What the TOG takes the graph to keep in the scratchpad, {args}: KernelSpec.on_chip's and KernelSpec.prefetch's
arguments, which the TOG moves none of."""

RESIDENTS = "residents"
"""KernelSpec.residents as the ELF and its TOG were built for them, each {arg, dir, cost, placement}, and for a
copy `bytes_per_lane`, its region of every bank; no key when it has none. Never an address: that is the launch's
(RESIDENT_ADDRS_FILE)."""

STACK = "stack_bytes_per_lane"
"""The stack the ELF needs on the top of each bank, stated beside residents, which it must stay clear of."""

SPAD = "spad_bytes_per_lane"
"""The ELF's .spad section, the bytes per lane its work-items hold in the scratchpad at once: what every
dispatch of the kernel's TOG states as its `.spad`."""

MACHINE_CONFIG = "machine.yml"

TRAILING_GRID_PARAMS = ("gridX", "gridY", "gridZ", "pidX", "pidY", "pidZ")

PROGRAM_KEY_SHIFT = {"x": 0, "y": 21, "z": 42}

CYCLE_CALLS = 2
"""The cycle binary calls its one program this many times and gem5 times every call: call c of tile t
of n is row t + n * c of TOGSim's cycle and unit tables. The TOG computes on the last call
(variant CYCLE_CALLS - 1), since every tile but the first runs on a warm front end."""

CYCLE_CALL_GLOBAL = "__pytorchsim_cycle_call"
"""The cycle binary's call index, 0..CYCLE_CALLS-1: set by the wrapper before each call, passed by
every start marker to gem5 beside the tile id."""

NP_DTYPE = {
    "float64": "float64", "float32": "float32", "float16": "float16",
    "bfloat16": "uint16", "float8_e5m2": "uint8", "float8_e4m3fn": "uint8",
    "int64": "int64", "int32": "int32", "int16": "int16", "int8": "int8",
    "uint64": "uint64", "uint32": "uint32", "uint16": "uint16", "uint8": "uint8",
    "bool": "int8",
}

ITEMSIZE = {
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2, "float8_e5m2": 1, "float8_e4m3fn": 1,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1,
    "uint64": 8, "uint32": 4, "uint16": 2, "uint8": 1,
    "bool": 1,
}


_undeclared = set(NP_DTYPE) ^ set(ITEMSIZE)
if _undeclared:
    raise ImportError(f"NP_DTYPE and ITEMSIZE disagree about {sorted(_undeclared)}: "
                      f"both answer for every dtype a manifest may name")


class ObjectError(RuntimeError):
    pass


def numel(arg):
    """Elements in one manifest argument."""
    return math.prod(arg["shape"])


def nbytes(arg):
    """Bytes one manifest argument occupies as a .raw file."""
    return numel(arg) * ITEMSIZE[arg["dtype"]]


def grid3(grid):
    """The launch grid padded to three axes, as the wrapper expects it."""
    g = list(grid) + [1, 1, 1]
    return g[0], g[1], g[2]


def launch_shape(manifest, grid=None):
    """The grid (the launch's, else the manifest's default) as a TOG is run with it, the head of
    shape_args: one extent per parallel axis, in the order of abi.parallel_axes, outermost first -- the
    order its grid loops read them in."""
    extent = dict(zip("xyz", grid3(manifest["grid"] if grid is None else grid)))
    return [extent[a] for a in manifest["abi"]["parallel_axes"]]


def refuse_grid_past_bound(manifest, grid):
    """Refuse a launch `grid` the compile did not assume: an axis past the extent kernel.json's
    grid_bound says its program ids were bounded by, an axis the TOG has no loop over that is not 1,
    or a program id the dma_index_key cannot name. Returns `grid` padded to three axes."""
    got = grid3(grid)
    bound = manifest.get("grid_bound")
    over = [f"{a}={g} (bound {b})" for a, g, b in zip("xyz", got, bound or [None] * 3)
            if b is not None and g > b]
    loose = [f"{a}={g}" for a, g in zip("xyz", got) if a not in manifest.get("abi", {}).get("parallel_axes", "xyz") and g != 1]
    if over or loose or not program_key_fits(got):
        raise ObjectError(
            f"{manifest.get('name')}: launch grid {tuple(got)} is refused; it was compiled for grids within "
            f"{tuple(bound) if bound else None} (kernel.json grid_bound) and default {tuple(grid3(manifest['grid']))}"
            f": {', '.join(over + [x + ' is on an axis with no program loop' for x in loose]) or 'a program id past the key'}")
    return got


def launch_scalars(scalars):
    """The entries of a manifest's `scalars` a TOG is handed after the grid extents: every integer
    parameter, in signature order. A float is never an extent, offset or bound."""
    return [s for s in scalars if s["ctype"] not in FLOAT_CTYPES]


def shape_args(manifest, values=None, grid=None):
    """What a TOG is run with (shape_args, tog_shape_args.txt): launch_shape (or `grid`, one extent per
    parallel axis), then the value of every launch_scalars parameter -- `values` by name, else the
    manifest's defaults. A launch refuses its grid first (refuse_grid_past_bound); this does not."""
    ext = launch_shape(manifest) if grid is None else [int(g) for g in grid]
    return ext + [int(scalar_value(manifest, s, values))
                  for s in launch_scalars(manifest.get("scalars", []))]


def program_key_fits(grid):
    """Whether every program id of `grid` packs into its PROGRAM_KEY_SHIFT field -- the key
    the wrapper's dma_index_key and the TOG's togsim_dispatch both name a program by."""
    return all(g <= 1 << PROGRAM_KEY_SHIFT["y"] for g in grid3(grid))


def argv_order(manifest):
    """The .raw names in the order main() expects them on the command line."""
    return [a["name"] for a in manifest["args"]]


TENSOR_ADDRS_FILE = "tog_tensor_addrs.txt"
"""Where a launch's tensors sit in DRAM, a tensor_addr_line per argument in argument order: TOGSim reads it
beside tog.so, the wrapper in its working directory, and puts each tensor at address_map.dram_base plus it."""

FROM_ZERO_ALIGNMENT = 16 * 1024
"""With no TENSOR_ADDRS_FILE the wrapper lays the tensors back to back from 0 at this alignment, as TOGSim does."""


def tensor_addr_line(name, addr, nbytes, align, role):
    """One argument's line of TENSOR_ADDRS_FILE, `name addr bytes align role`."""
    return f"{name} {addr} {nbytes} {align} {role}\n"


RESIDENT_ADDRS_FILE = "resident_addrs.txt"
"""Where a launch's resident tensors sit in the banks, in its working directory: write_resident_addrs' lines
`name lane_offset lane_bytes image`, one per resident_regions, which the wrapper reads."""


def left_out(manifest):
    """The (argument, direction) pairs whose transfers the kernel's TOG leaves out: both directions of ON_CHIP's
    arguments and each resident use charged nothing."""
    return ({(a, d) for a in on_chip(manifest)["args"] for d in ("in", "out")}
            | {(r["arg"], r["dir"]) for r in manifest.get(RESIDENTS, ()) if r["cost"] == "free"})


def resident_regions(residents):
    """The regions of the banks `residents` (a manifest's RESIDENTS) copy from or to, one per argument in
    argument order: {arg, placement, bytes_per_lane, read, written}."""
    out = {}
    for r in sorted((r for r in residents if r["cost"] == "copy"), key=lambda r: r["arg"]):
        got = out.setdefault(r["arg"], {k: r[k] for k in ("arg", "placement", "bytes_per_lane")}
                             | {"read": False, "written": False})
        got["read" if r["dir"] == "in" else "written"] = True
    return list(out.values())


def refuse_residents(manifest, at, live=()):
    """Refuse (Refused) a launch whose residents, `at` {argument name: lane offset}, with `live` [(name, lane
    offset, bytes a lane)] the others the graph holds meanwhile, do not each sit apart from the others and
    between the kernel's own buffers -- `.spad` once per copy of it in flight -- and its stack on the bank top."""
    regions = resident_regions(manifest.get(RESIDENTS, ()))
    names = [manifest["args"][r["arg"]]["name"] for r in regions]
    who = manifest["name"]
    if sorted(names) != sorted(at):
        raise Refused(Reason.RESIDENT_LAUNCH, f"{who}: the launch places {sorted(at)}; its residents are {names}")
    if manifest.get(COPY_NODES) and (regions or live):
        raise Refused(Reason.RESIDENT_WINDOW, f"{who}: a copy node holds an operand of it, so its budget is the "
                                              f"whole bank, and residents are live")
    held = sorted([(at[n], r["bytes_per_lane"], n) for n, r in zip(names, regions)]
                  + [(a, b, n) for n, a, b in live])
    target = manifest["target"]
    own = manifest[SPAD] * target["vpu_spad_buffers"]
    top = target["vpu_spad_size_kb_per_lane"] * 1024 - manifest.get(STACK, 0)
    for a, size, n in held:
        if a % placements.BANK_ROW:
            raise Refused(Reason.RESIDENT_WINDOW, f"{who}: resident {n} at {a} is on no {placements.BANK_ROW}-byte row")
        if a < own:
            raise Refused(Reason.RESIDENT_WINDOW,
                          f"{who}: resident {n} at {a} overlaps the kernel's own buffers, {manifest[SPAD]} bytes a "
                          f"lane x {target['vpu_spad_buffers']} in flight")
        if a + size > top:
            raise Refused(Reason.RESIDENT_WINDOW, f"{who}: resident {n} at {a}, {size} bytes, passes {top}, its bank "
                                                  f"less the kernel's stack")
    for (a, size, n), (b, _, m) in zip(held, held[1:]):
        if a + size > b:
            raise Refused(Reason.RESIDENTS_OVERLAP, f"{who}: residents {n} at {a}, {size} bytes, and {m} at {b} overlap")


def write_resident_addrs(runtime, manifest, at, images, live=()):
    """The launch's RESIDENT_ADDRS_FILE in `runtime`, refused first by refuse_residents: `at` as there, `images`
    {argument name: path from `runtime`} the flat storage of each resident the kernel reads."""
    refuse_residents(manifest, at, live)
    lines = []
    for r in resident_regions(manifest.get(RESIDENTS, ())):
        name = manifest["args"][r["arg"]]["name"]
        if r["read"] != (name in images):
            raise Refused(Reason.RESIDENT_LAUNCH, f"{manifest['name']}: resident {name} is "
                          + ("read and the launch gives it no contents" if r["read"] else "not read, and given contents"))
        lines.append(f"{name} {at[name]} {r['bytes_per_lane']} {images.get(name, '-')}\n")
    with open(os.path.join(runtime, RESIDENT_ADDRS_FILE), "w") as fh:
        fh.write("".join(lines))


RUNTIME_ATTRIBUTE_DIR = "runtime_attribute"
"""Where, under a launch's runtime dir, the records go as files: each worker's record file, then what a
TOG's attributes read."""

RUNTIME_ATTRIBUTE_WRITE = "pytorchsim_runtime_attribute_write"
"""The wrapper's function a record is written by: (uint32 id, data, uint64 nbytes), data the record's
extents (rank i64) then its values row-major."""

RUNTIME_ATTRIBUTE_TABLE_HASH = "pytorchsim_runtime_attribute_table_hash"
"""The wrapper's uint64 the record file's header states: the hash of the lowered module's attribute table."""

RUNTIME_ATTRIBUTE_PROGRAM_ID = 0xFFFFFFFF
"""The id of the record the wrapper writes, with no data, before each program: the program marker."""

RECORD_FILE_MAGIC = b"TSRA"

PROGRAMS_FILE = "programs.bin"
TOGSIM_VERSION = (2, 1, 0)
"""The TOGSim version this compiler writes TOGs and runtime attribute records for. TOGSim takes a TOG or
a record file of its own major version and no newer than itself."""
TOGSIM_VERSION_NUMBER = TOGSIM_VERSION[0] << 16 | TOGSIM_VERSION[1] << 8 | TOGSIM_VERSION[2]
"""TOGSIM_VERSION as togsim_runtime.h encodes it (TOGSIM_VERSION), the u32 every record header carries."""
PROGRAMS_MAGIC, ATTRIBUTE_FILE_MAGIC = 0x50415354, 0x41525354


def record_file(worker):
    """The record file of QEMU worker `worker`, relative to the launch's runtime dir."""
    return os.path.join(RUNTIME_ATTRIBUTE_DIR, f"{worker}.rec")


def argv_records(manifest, worker):
    """The record file's path, which main() expects right after the tensor paths, or none."""
    return [record_file(worker)] if manifest.get("runtime_attributes") else []


SCALAR_CTYPE = {"i32": "int32_t", "i64": "int64_t", "fp32": "float"}

FLOAT_CTYPES = ("float", "double", "_Float16")


def parameters(spec):
    """The kernel function's parameters before the grid, in signature order: ("tensor", k) for the
    k-th pointer (spec.args[k]) and ("scalar", k) for the k-th runtime_scalars entry. The one
    statement of where each sits, as the ELF calls the kernel and the TOG reads its arguments."""
    out, t, k = [], 0, 0
    for sig in spec.signature.values():
        if sig == "constexpr":
            continue
        if sig.startswith("*"):
            out.append(("tensor", t))
            t += 1
        else:
            out.append(("scalar", k))
            k += 1
    return out


def runtime_scalars(spec):
    """The kernel's scalar parameters in signature order, as (name, C type, default or None).

    The kernel takes them where `parameters` says, and main() reads their values off argv after
    the tensor paths; a launch that passes none (gem5's cycle run) gets the spec's
    `scalar_values`, else 0."""
    values = spec.extra.get("scalar_values", {})
    declared = dict(spec.extra.get("scalar_args", []))
    out = []
    for name, sig in spec.signature.items():
        if sig == "constexpr" or sig.startswith("*"):
            continue
        ctype = declared.get(name) or SCALAR_CTYPE.get(sig)
        if ctype is None:
            raise ValueError(
                f"kernel {spec.name}: no C type known for scalar '{name}: {sig}'")
        out.append((name, ctype, values.get(name)))
    return out


def scalar_entries(spec):
    """The manifest's `scalars`: runtime_scalars(spec) as {name, ctype, default}."""
    return [{"name": n, "ctype": c, "default": d} for n, c, d in runtime_scalars(spec)]


def scalar_value(manifest, s, values=None):
    """The value of scalar entry `s` for a launch: `values` by name, else the manifest's default."""
    v = (values or {}).get(s["name"], s["default"])
    if v is None:
        raise ObjectError(
            f"{manifest['name']}: scalar '{s['name']}' has no value for this launch "
            f"and the spec gave it no default")
    return v


def argv_tail(manifest, values=None):
    """The scalar values a launch appends to the tensor paths, as strings in parameter order:
    `values` by name, else the manifest's defaults. All or none: main() counts them."""
    return [repr(float(v)) if s["ctype"] in FLOAT_CTYPES else str(int(v))
            for s in manifest.get("scalars", []) for v in [scalar_value(manifest, s, values)]]


def writable(manifest):
    """The arguments the kernel writes -- out and inout."""
    return [a for a in manifest["args"] if a["role"] in ("out", "inout")]


def splittable(manifest):
    """Whether the launch grid may be cut into ranges across processes."""
    return not any(a["role"] == "inout" for a in manifest["args"])


def _prefetch_list(graph_prefetch):
    """KernelSpec.graph_prefetch as the manifest states it: a list, or None (a manifest without it too)
    for the compiler's own choice."""
    return None if graph_prefetch is None else list(graph_prefetch)


def _lists(placement):
    return None if placement is None else [list(a) for a in placement]


def resident_entries(spec, subtarget):
    """The manifest's RESIDENTS for `spec` on `subtarget`; a spec that states no residents has none."""
    out = []
    for r in getattr(spec, "residents", ()):
        out.append({"arg": r.arg, "dir": r.dir, "cost": r.cost, "placement": _lists(r.placement)})
        if r.cost == "copy":
            out[-1]["bytes_per_lane"] = placements.lane_bytes(r.placement, ITEMSIZE[spec.args[r.arg].dtype],
                                                              subtarget.vector_lanes)
    return out


def disagreements(manifest, spec):
    """Every question BOTH sides answer, asked of both."""
    return [what for what, mine, theirs in (
        ("argv_order", argv_order(manifest), [a.name for a in spec.args]),
        ("scalars", [x["name"] for x in manifest.get("scalars", [])],
                    [n for n, _, _ in runtime_scalars(spec)]),
        ("grid3", grid3(manifest["grid"]), grid3(spec.grid)),
        ("numel", [numel(a) for a in manifest["args"]],
                  [a.numel for a in spec.args]),
        ("writable", [a["name"] for a in writable(manifest)],
                     [a.name for a in spec.outputs()]),
        ("graph_prefetch", [manifest.get("graph_prefetch")], [_prefetch_list(spec.graph_prefetch)]),
        ("residents", [[r[k] for k in ("arg", "dir", "cost", "placement")] for r in manifest.get(RESIDENTS, ())],
                      [[r.arg, r.dir, r.cost, _lists(r.placement)] for r in spec.residents]),
    ) if list(mine) != list(theirs)]


def refuse_if_it_disagrees(manifest, spec):
    """Refuse a manifest that answers differently from `spec`."""
    bad = disagreements(manifest, spec)
    if bad:
        raise ObjectError(
            f"{spec.name}: the manifest in this kernel object and the spec "
            f"disagree about {', '.join(bad)}. It was written by a different "
            f"compile; see disagreements().")


QEMU_OPTIONS = ("model", "machine_config")


def run_options(subtarget, workdir, cp_build, manifest=None, keys=None, **instead):
    """How a device runs the object in `workdir` compiled for `subtarget`: the model library in
    `cp_build`, its machine config, the model's gem5 script; only `keys` of them when given, so a QEMU run
    needs no gem5 machine. A truthy `instead` is taken unasked."""
    answers = {
        "model": lambda: _model(subtarget, cp_build),
        "machine_config": lambda: artifact(workdir, "machine_config", manifest=manifest),
        # a build a unit scheduler of the compiler placed (compiler.unit_scheduler) runs under the watchdog
        "gem5_script": lambda: cp_model.gem5_script(subtarget.accel,
                                                   watched=getattr(subtarget, "unit_scheduler", None) is not None),
    }
    wanted = list(answers) if keys is None else list(keys)
    unknown = sorted((set(instead) | set(wanted)) - set(answers))
    if unknown:
        raise ValueError(f"run_options answers {', '.join(answers)}; not {', '.join(unknown)}")
    return {k: instead.get(k) or answers[k]() for k in wanted}


def _model(subtarget, cp_build):
    """`subtarget`'s model in `cp_build`, refused unless its units include systolic_array_unit's rows where the
    machine file names one (the unit the power model counts the array's rows from; TOGSim reads neither
    systolic_array_unit nor num_systolic_array_per_core, and a machine that names no array unit needs none)."""
    path = cp_model.find(cp_build, subtarget.accel)
    have = cp_model.units(path, subtarget.model_settings())
    if subtarget.togsim_unit is not None and f"{subtarget.togsim_unit}.rows" not in have:
        raise cp_model.ModelError(f"{subtarget.file or subtarget.name}: systolic_array_unit is "
                                    f"{subtarget.togsim_unit or '(unsaid)'}, and the model "
                                    f"{os.path.basename(path)} holds {', '.join(have)}")
    return path


def source_names(spec, numbers):
    """The spec.args names of the kernel function's arguments `numbers`, as `parameters` places them; a
    number that is no tensor's is a ValueError."""
    params = parameters(spec)
    bad = [n for n in numbers if not 0 <= n < len(params) or params[n][0] != "tensor"]
    if bad:
        raise ValueError(f"{spec.name}: runtime attribute sources {bad} are no tensor argument of {params}")
    return [spec.args[params[n][1]].name for n in numbers]


def describe(spec, subtarget, kernel_addr, artifacts, spad_bytes_per_lane, runtime_attributes=None,
             widths=None, grid_bound=None, stack=0):
    """The manifest for one compiled kernel, as a dict: `spad_bytes_per_lane` its ELF's .spad (SPAD), `stack` its
    STACK; `runtime_attributes` the lowered module's attribute table, its hash and each attribute's `sources` (tensor
    args); `widths` the spill decision the ELF was built at, which the cycle binary is held to; `grid_bound` the extent per
    axis (None: unbounded) the compile assumed of a launch, whose default is `spec.grid`."""
    residents = resident_entries(spec, subtarget)
    out = {
        "format": FORMAT,
        "name": spec.name,
        SPAD: int(spad_bytes_per_lane),
        "grid": list(spec.grid),
        "grid_bound": None if grid_bound is None else list(grid_bound),
        "target": dict(subtarget.as_dict(), name=subtarget.name, file=subtarget.file),
        "args": [{"name": a.name, "role": a.role, "dtype": a.dtype,
                  "shape": list(a.shape)} for a in spec.args],
        "scalars": scalar_entries(spec),
        "abi": {"parallel_axes": list(spec.parallel_axes),
                "kernel_addr": list(kernel_addr)},
        "artifacts": {k: v for k, v in artifacts.items() if v},
        "graph_prefetch": _prefetch_list(spec.graph_prefetch),
        **({RESIDENTS: residents, STACK: int(stack)} if residents else {}),
    }
    if widths is not None:
        out["widths"] = widths
    if runtime_attributes:
        attributes = [dict(a, sources=source_names(spec, a["sources"])) for a in runtime_attributes["attributes"]]
        out["runtime_attributes"] = dict(runtime_attributes, attributes=attributes)
    return out


def write(workdir, spec, subtarget, kernel_addr, artifacts, spad_bytes_per_lane, runtime_attributes=None,
          widths=None, grid_bound=None, stack=0):
    """Write the manifest and the model's machine.yml into `workdir`; return the manifest's path."""
    subtarget.write_model_yaml(os.path.join(workdir, MACHINE_CONFIG))
    artifacts = dict(artifacts, machine_config=MACHINE_CONFIG)
    path = os.path.join(workdir, MANIFEST)
    with open(path, "w") as fh:
        json.dump(describe(spec, subtarget, kernel_addr, artifacts, spad_bytes_per_lane, runtime_attributes,
                           widths, grid_bound, stack), fh, indent=2)
        fh.write("\n")
    return path


def copy_nodes(manifest):
    """The manifest's COPY_NODES, none when it states none (a build without the TOG stage)."""
    return list(manifest.get(COPY_NODES, ()))


def set_copy_nodes(workdir, nodes):
    """State `nodes` as the existing manifest's COPY_NODES, replacing what a previous TOG stage stated."""
    _restate(workdir, COPY_NODES, list(nodes))


def set_gather_positions(workdir, positions):
    """State `positions` as the existing manifest's GATHER_POSITIONS, replacing what a previous TOG stage
    stated."""
    _restate(workdir, GATHER_POSITIONS, list(positions))


def apply_casts(value, casts):
    """`value` through `casts`, in order: ["trunc", n] keeps its low n bits as a signed number, ["zext", n] its
    low n bits as an unsigned one -- what a C cast chain of integers makes of it."""
    for kind, n in casts:
        low = int(value) & ((1 << n) - 1)
        if kind == "trunc":
            value = low - (1 << n) if low >> (n - 1) else low
        elif kind == "zext":
            value = low
        else:
            raise ObjectError(f"a cast {kind!r}, neither trunc nor zext")
    return value


def gather_positions(entry, extents, rows, scale):
    """(extents, values) of the positions attribute for one key: the snapshot's trip `extents` (its leading
    `trips`) then the tile's dims, and per trip row of `rows` (the raw snapshot, one row a trip, stacked) the
    position of each tile element, row-major (GATHER_POSITIONS); ObjectError where the snapshot's row is not
    the one `entry` states."""
    import numpy as np
    dims, strides, axis, trips = entry["dims"], entry["strides"], entry["axis"], entry["trips"]
    n = math.prod(dims)
    row_shape = list(extents[trips:])
    want = [dims[axis]] if axis >= 0 else None
    if (axis >= 0 and row_shape != want) or (axis < 0 and math.prod(row_shape) != n):
        raise ObjectError(f"attribute {entry['id']}: a snapshot row of {row_shape} for a {dims} tile on axis {axis}")
    coords = np.indices(dims, dtype=np.int64).reshape(len(dims), n)
    base = (np.array(strides, dtype=np.int64)[:, None] * coords).sum(axis=0)
    rows = np.asarray(rows, dtype=np.int64).reshape(math.prod(extents[:trips]), math.prod(row_shape))
    taken = rows[:, coords[axis]] if axis >= 0 else rows
    return list(extents[:trips]) + list(dims), (base[None, :] + scale * taken).ravel()


def on_chip(manifest):
    """The manifest's ON_CHIP, nothing kept when it states none."""
    return manifest.get(ON_CHIP) or {"args": []}


def set_on_chip(workdir, args):
    """State `args` as the existing manifest's ON_CHIP, replacing what a previous TOG stage stated."""
    _restate(workdir, ON_CHIP, {"args": list(args)})


def _restate(workdir, key, value):
    """The existing manifest with `key` set to `value`, written back."""
    got = read(workdir)
    got[key] = value
    with open(os.path.join(workdir, MANIFEST), "w") as fh:
        json.dump(got, fh, indent=2)
        fh.write("\n")


def add_artifact(workdir, kind, relpath):
    """Name one more output in an existing manifest, and return its path."""
    got = read(workdir)
    got.setdefault("artifacts", {})[kind] = relpath
    path = os.path.join(workdir, MANIFEST)
    with open(path, "w") as fh:
        json.dump(got, fh, indent=2)
        fh.write("\n")
    return path


def read(workdir):
    """The manifest in `workdir`."""
    path = os.path.join(workdir, MANIFEST)
    try:
        with open(path) as fh:
            got = json.load(fh)
    except OSError as e:
        raise ObjectError(
            f"{path}: {e.strerror}. A kernel object carries its own manifest -- "
            f"a directory without one was not produced by a compile that "
            f"reached the binary stage.")
    except json.JSONDecodeError as e:
        raise ObjectError(f"{path}: not valid JSON ({e})")
    if got.get("format") != FORMAT:
        raise ObjectError(
            f"{path}: this kernel object is stale -- its manifest is format "
            f"{got.get('format')!r} and this compiler reads and writes format {FORMAT}. "
            f"Rebuild it: compile the kernel again, into an empty workdir or cache entry.")
    return got


def artifact(workdir, kind, required=True, manifest=None):
    """One artifact's absolute path, by the name the manifest gives it."""
    got = read(workdir) if manifest is None else manifest
    rel = got.get("artifacts", {}).get(kind)
    if not rel:
        if not required:
            return None
        have = ", ".join(sorted(got.get("artifacts", {}))) or "none"
        raise ObjectError(
            f"{workdir}: this kernel object has no `{kind}`. It has: {have}.")
    return os.path.join(workdir, rel)
