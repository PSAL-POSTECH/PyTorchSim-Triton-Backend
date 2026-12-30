"""Record the TOG the compiler emitted, and check what it says.

Building a `.so` proves the C++ compiles; it says nothing about whether the
TOG describes the kernel that was compiled. This dlopens it, records every
`togsim_*` call, and holds the result against kernel.json and the post-vcix IR.
"""
import itertools
import json
import math
import operator
import os
import subprocess
import tempfile

import numpy as np

from pytorchsim_triton_compiler.pipeline import toolchain
from pytorchsim_triton_compiler.contract import kernel_object
from pytorchsim_triton_compiler.contract.kernel_object import (
    CYCLE_CALLS, ITEMSIZE, PROGRAM_KEY_SHIFT, RUNTIME_ATTRIBUTE_DIR)

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "tog_record.cpp")

#: What one element of each manifest dtype costs, for the `elem_bits` a dma
#: carries. The contract states it in bytes; absent means "do not check".
ELEM_BITS = {k: v * 8 for k, v in ITEMSIZE.items()}
SCALAR = 2      # a dma's `dir`: to the memory the scalar instructions read

#: Enumerating a transfer's element footprint is how coverage is checked; past this many elements
#: the arg is left unjudged. Set when a footprint cost seconds, and kept so no verdict moves.
FOOTPRINT_CAP = 4 << 20



def binary():
    """The recorder, compiled on first use and cached outside the repo.

    Keyed by the mtime of the source AND of this file, so changing either the
    recorder or the flags below rebuilds it; written under a unique name then
    renamed, so two sweeps racing here cannot hand one a half-written file.
    """
    root = os.path.join(tempfile.gettempdir(), "pytorchsim-tog-record")
    header = os.path.join(toolchain.TOGSIM_INCLUDE, "togsim_runtime.h")
    exe = os.path.join(root, "%d-%d-%d" % (os.path.getmtime(SOURCE), os.path.getmtime(__file__),
                                           os.path.getmtime(header)))
    if os.path.isfile(exe):
        return exe
    os.makedirs(root, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=root)
    os.close(fd)
    # -rdynamic, WITHOUT WHICH NOTHING LOADS: the TOG leaves every togsim_*
    # undefined for its host to resolve, and a host that does not export its own
    # dynamic symbols cannot be that host.
    proc = subprocess.run(["g++", "-std=gnu++20", "-O1", "-rdynamic", "-I", toolchain.TOGSIM_INCLUDE,
                           "-o", tmp, SOURCE, "-ldl"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        os.unlink(tmp)
        raise RuntimeError("could not build the TOG recorder:\n" + proc.stderr)
    os.replace(tmp, exe)
    return exe


def attributes_of(runtime_dir):
    """Where a launch's runtime attributes are, under its runtime dir: what the recorder reads."""
    return os.path.join(runtime_dir, RUNTIME_ATTRIBUTE_DIR)


def record(workdir, shape_args, timeout=600, attributes=None):
    """Every callback the kernel's TOG (tog_so) makes, in order, one dict each, reading the runtime
    attributes under `attributes` (the workdir's runtime/ when not given) when the run left them."""
    so = kernel_object.artifact(workdir, "tog_so")
    attributes = attributes or attributes_of(os.path.join(workdir, "runtime"))
    flag = ["--attributes", attributes] if os.path.isdir(attributes) else []
    return _recorded(so, flag, shape_args, timeout)


def _recorded(so, flag, shape_args, timeout):
    proc = subprocess.run([binary()] + flag + [so] + [str(s) for s in shape_args],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"the TOG recorder exited {proc.returncode}: "
                           f"{proc.stderr.strip()[:400]}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def ir_transfers(workdir):
    """Every togsim.transfer in the post-vcix IR, as the tuple a dma should be.

    THE IR IS WHAT THE ELF WAS BUILT FROM, so a TOG naming other transfers is
    describing a different kernel than the one that ran. `masked` rides along
    because the ABI has no field for it -- see check().

    READ THROUGH THE BINDINGS, NOT A REGEX. This parsed the text once, and all
    three of its patterns aged out of the IR at once -- the op name, the scratchpad
    memref's layout and the dense spelling of dram_strides -- so it reported an
    empty IR and every dma the TOG emitted looked invented. The transfer's ODS
    owns the operand and attribute names; asking it cannot go stale.
    """
    path = os.path.join(workdir, "3-target-specific.mlir")
    if not os.path.isfile(path):
        return None
    import mlir.ir as ir
    from pytorchsim_triton_compiler.dialect import pytorchsim
    from pytorchsim_triton_compiler.support.descriptor import read_subview
    from pytorchsim_triton_compiler.support.bank_layout import lane_row_bytes
    from pytorchsim_triton_compiler.support.ir_utils import elem_bits, elem_bytes, lanes_of_module, walk
    ctx = ir.Context()
    # The post-vcix IR may carry ops of a dialect this LLVM does not register
    # -- the same flag pipeline.py parses it with.
    ctx.allow_unregistered_dialects = True
    out = []
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(open(path).read())
        for op in walk(module.operation):
            if op.name != pytorchsim.RECORD_TRANSFER:
                continue
            attrs = op.attributes
            if "direction" not in attrs or "dram_arg" not in attrs:
                continue
            if pytorchsim.direction_of(op) == pytorchsim.Direction.scalar:
                elem = ir.MemRefType(op.operation.opview.sram.type).element_type
                out.append({"dir": SCALAR, "bytes": lane_row_bytes(pytorchsim.moved_shape(op), elem_bytes(elem),
                                                                   lanes_of_module(module))})
                continue
            tx = op.operation.opview
            spad = ir.MemRefType(tx.sram.type)
            dims, strides, lead = ([ir.IntegerAttr(a).value for a in tx.dims],
                                   [ir.IntegerAttr(a).value for a in tx.strides], ir.IntegerAttr(tx.lead).value)
            masked = [ir.IntegerAttr(a).value for a in tx.bounded_dims] if tx.bounded_dims is not None else []
            sized = masked
            bound_values, moved = list(tx.bounds), pytorchsim.moved_shape(op)
            top = (op.parent is not None and op.parent.operation.name == "func.func"
                   and len(bound_values) == 2 * len(masked))
            subview = read_subview(op) or {}
            bounds = [(_get_subview_expr(bound_values[2 * masked.index(a)], subview, a),
                       _get_subview_expr(bound_values[2 * masked.index(a) + 1], subview, a), moved[a])
                      for a in sized] if len(bound_values) == 2 * len(masked) else []
            live = bounds if top else []
            out.append({
                "nargs": len(op.parent.regions[0].blocks[0].arguments) if top else None,
                "live": None if any(lo is None or hi is None for lo, hi, _ in live) else live,
                "empty": _is_statically_empty(bounds),
                "dir": 0 if pytorchsim.is_load(op) else 1,
                "arg": ir.IntegerAttr(attrs["dram_arg"]).value,
                "dims": tuple(dims),
                "strides": tuple(strides),
                "lane_dim": ir.IntegerAttr(tx.lane_dim).value,
                "elem_bits": elem_bits(spad.element_type),
                "masked": "bounded_dims" in attrs,
                "clamped_axes": tuple(lead + a for a in sized),
                "runtime_strides": tx.dyn_stride_axes is not None,
                "indirect": tx.gather_indices is not None,
            })
    return out


def descriptor_counts(workdir):
    """The element counts the DMA descriptors of 4-codegen.mlir walk (_descriptor_count),
    decoded through the bindings in the tpu target's own word layout (lower_dma); None without the file."""
    path = os.path.join(workdir, "4-codegen.mlir")
    if not os.path.isfile(path):
        return None
    import mlir.ir as ir
    from pytorchsim_triton_compiler.support.ir_utils import walk
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_dma as dma
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    out = set()
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(open(path).read())
        for op in walk(module.operation):
            if (op.name != "llvm.mlir.global"
                    or not ir.StringAttr(op.attributes["sym_name"]).value.startswith("dma_desc_")):
                continue
            slots = ir.DenseIntElementsAttr(op.attributes["value"])
            width = ir.IntegerType(ir.ShapedType(slots.type).element_type).width
            word = [(int(slots[i]) >> (32 * h)) & 0xFFFFFFFF
                    for i in range(len(slots)) for h in range(width // 32)]
            out.add(_descriptor_count(word, dma))
    return out


def _descriptor_count(word, dma):
    """prod(high - low) over the descriptor's dims; a fill chunk, a subview of skipped dims with a
    dim no skip names empty, fills its whole subview, so that dim counts at its size."""
    from pytorchsim_triton_compiler.support.descriptor import DMA_DIMS
    skip = (word[2 * dma.S_FLAGS + 1] >> (16 + dma.F_SKIP_SHIFT)) & 0xF
    lo = [word[dma.W_DIM_LOW + d] for d in range(DMA_DIMS)]
    hi = [word[dma.W_DIM_HIGH + d] for d in range(DMA_DIMS)]
    fill = skip and any(h == l and not skip >> d & 1 for d, (l, h) in enumerate(zip(lo, hi)))
    return math.prod(word[d] if fill and h == l and not skip >> d & 1 else h - l
                     for d, (l, h) in enumerate(zip(lo, hi)))


def ir_branch_tiles(workdir):
    """The tile ids the post-vcix IR stamps on an op inside a branch's region: a tile the TOG emits
    only when the run's data or ids take that arm."""
    path = os.path.join(workdir, "tog-stamped.mlir")
    if not os.path.isfile(path):
        return set()
    import mlir.ir as ir
    from pytorchsim_triton_compiler.dialect import pytorchsim
    from pytorchsim_triton_compiler.support.ir_utils import walk
    from pytorchsim_triton_compiler.pipeline.tog.tog_builder import TILE_ID
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    out = set()
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(open(path).read())
        for op in walk(module.operation):
            if TILE_ID not in op.attributes:
                continue
            p = op.parent
            while p is not None and pytorchsim.branch_controls(p) is None:
                p = p.parent
            if p is not None:
                out.add(ir.IntegerAttr(op.attributes[TILE_ID]).value)
    return out


def ir_scalar_dram(workdir):
    """Manifest arg -> the directions a SCALAR access reaches it in, outside any
    dma. A memref.load/store straight to a DRAM argument is real traffic that
    togsim_dma never carries, so an arg the TOG leaves untouched may be moved
    after all -- by an access the TOG cannot express."""
    path = os.path.join(workdir, "3-target-specific.mlir")
    if not os.path.isfile(path):
        return {}
    import mlir.ir as ir
    from pytorchsim_triton_compiler.support.ir_utils import walk

    def dram(v):
        try:
            return ir.MemRefType(v.type).memory_space is None
        except Exception:
            return False

    def arg_of(v):
        while not isinstance(v, ir.BlockArgument):
            op = v.owner if isinstance(v.owner, ir.Operation) else \
                 getattr(v.owner, "operation", None)
            if op is None or not op.operands:
                return None
            v = op.operands[0]
        return v.arg_number

    out = {}
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(open(path).read())
        for op in walk(module.operation):
            if op.name in ("memref.store", "affine.store"):
                v, d = op.operands[1], 1
            elif op.name in ("memref.load", "affine.load"):
                v, d = op.operands[0], 0
            else:
                continue
            if not dram(v):
                continue
            i = arg_of(v)
            if i is not None:
                out.setdefault(i, set()).add(d)
    return out


def _footprint(event):
    """Element indices the event touches, as an array that may repeat one, or None past the cap.
    Dims pair with strides as zip() pairs them; a zero size touches nothing. An index past int64
    (offset is a uint64) stays a Python int, in an object array, so no bound wraps."""
    dims = event["dims"] or [1]
    strides = event["strides"] or [1] * len(dims)
    if math.prod(dims) > FOOTPRINT_CAP:
        return None
    if any(d <= 0 for d in dims):
        return np.empty(0, np.int64)
    pairs = list(zip(dims, strides))
    base = event["offset"]
    wide = abs(base) + sum(abs((d - 1) * s) for d, s in pairs) >= 1 << 63
    dtype = object if wide else np.int64
    idx = np.array([base], dtype)
    for d, s in pairs:
        idx = (idx[:, None] + np.arange(d, dtype=dtype) * s).ravel()
    return idx


def _key(t):
    """A transfer's identity, from the IR or from a dma, in one spelling.

    TUPLES ON BOTH SIDES: the IR side builds them, the TOG side comes back
    from JSON as lists, and a list cannot go in the set that compares them.
    """
    indirect = bool(t["indirect"] if "indirect" in t else "offsets" in t)
    return (t["dir"], t["arg"], tuple(t["dims"]), () if indirect else tuple(t["strides"]),
            t["elem_bits"], indirect, t["lane_dim"])


def _handed_sizes(workdir, manifest, types, axes, grid, events):
    """Problems with what a program is handed after its ids: the sizes of the axes
    tile_types.json names, then the values of the scalars it names, the same in every dispatch, on
    `grid` and on a grid one program longer on every axis -- the shape the TOG is run with, not the
    one it was compiled for."""
    names = types.get("dispatch_extents", [])
    scalars = types.get("dispatch_scalars", [])
    value = {s["name"]: int(kernel_object.scalar_value(manifest, s))
             for s in kernel_object.launch_scalars(manifest.get("scalars", []))}
    keyed = any(e["op"] == "attributes" and e["ranks"] for e in events)
    bad = []
    for shape in [grid] + ([[g + 1 for g in grid]] if names and not keyed else []):
        evs = events if shape == grid else record(workdir, kernel_object.shape_args(manifest, grid=shape))
        want = [shape[axes.index(a)] for a in names] + [value[n] for n in scalars]
        got = [e["iv"][len(grid):] for e in _split_prologue(evs)[1] if e["op"] == "dispatch"]
        odd = [t for t in got if t != want]
        if odd:
            bad.append(f"run on the grid {shape}, a work-item is handed {odd[0]} after its ids; "
                       f"tile_types.json says the extents of {names} and the scalars {scalars}, "
                       f"{want}")
        if len(got) != math.prod(shape):
            bad.append(f"run on the grid {shape}, {len(got)} work items are dispatched")
    return bad


def waits_for_a_run(workdir):
    """Whether the TOG in `workdir` reads runtime attributes that no functional run has left there yet."""
    with open(os.path.join(workdir, "kernel.json")) as fh:
        needs = json.load(fh).get("runtime_attributes")
    return bool(needs) and not os.path.isdir(attributes_of(os.path.join(workdir, "runtime")))


def check(workdir):
    """(problems, notes) for the TOG in `workdir`. Empty problems is a pass.

    A NOTE IS NOT A NEAR-MISS: it names an approximation the TOG ABI cannot
    express (a bounded mask, a lapped cut), which is why the coverage checks
    below stand down for the args that carry one; every non-gather dma still stays inside its tensor.
    """
    manifest = json.load(open(os.path.join(workdir, "kernel.json")))
    types = json.load(open(os.path.join(workdir, "tile_types.json")))
    args = manifest["args"]
    axes = manifest["abi"]["parallel_axes"]
    grid = kernel_object.launch_shape(manifest)
    bad, notes = [], []

    prologue, events = _split_prologue(record(workdir, kernel_object.shape_args(manifest)))
    moves = ir_transfers(workdir)
    transfers = [t for t in moves or [] if t["dir"] != SCALAR]
    if moves is not None:
        bad += _prologue_problems([t["bytes"] for t in moves if t["dir"] == SCALAR], prologue)
    held = {i for i, a in enumerate(args) if a["memory"] == "scratchpad"}
    bad += [f"the TOG moves arg {e['arg']}, which is in the scratchpad" for e in events
            if e["op"] == "dma" and e["arg"] in held]

    bad += scratchpad_problems(manifest, events, manifest[kernel_object.SCRATCHPAD], "the TOG")

    # 1. one dispatch per program, and the ids enumerate the grid
    want = [list(reversed(w))
            for w in itertools.product(*[range(g) for g in reversed(grid)])]
    got = [e["iv"][:len(grid)] for e in events if e["op"] == "dispatch"]
    if len(got) != len(want):
        bad.append(f"{len(got)} work items dispatched, the grid {grid} says "
                   f"{len(want)}")
    elif sorted(got) != sorted(want):
        bad.append(f"the work-item ids do not enumerate the grid {grid}: "
                   f"{got[:4]}...")
    for e in (e for e in events if e["op"] == "dispatch"):
        key = sum(i << PROGRAM_KEY_SHIFT[a] for i, a in zip(e["iv"], axes))
        if e["key"] != key:
            bad.append(f"work item {e['iv']} is dispatched under key {e['key']}, and the "
                       f"wrapper names that program {key}: its runtime attribute records would not be found")
            break
    bad += _handed_sizes(workdir, manifest, types, axes, grid, events)

    # 2. the TOG names the same transfers the IR does. A bounded axis may be sized at run
    # time, so there a dma matches a transfer whose size is at least its own.
    def matches(t, k):
        d, a, dims, *rest = k
        if ((d, a, *rest) != _key(t)[:2] + _key(t)[3:]
                or len(dims) != len(t["dims"])):
            return False
        return all(1 <= x <= y if i in t["clamped_axes"] else x == y
                   for i, (x, y) in enumerate(zip(dims, t["dims"])))

    in_tog = {_key(e) for e in events if e["op"] == "dma"}
    items = [it for it in _programs(events) if it[0]["op"] == "dispatch"]
    skipped = {id(t): [True if t.get("empty")
                       else _is_skipped(t, _get_item_env(manifest, t.get("nargs"), it[0]["iv"]))
                       if t.get("live") else None for it in items] for t in transfers}
    seen = set()
    for t in transfers:
        hits = {k for k in in_tog if matches(t, k)}
        seen |= hits
        for it, gone in zip(items, skipped[id(t)]):
            if gone is False and not any(e["op"] == "dma" and matches(t, _key(e)) for e in it):
                bad.append(f"work item {it[0]['iv']} runs no dma of dir={t['dir']} arg={t['arg']}, and its "
                           f"clamp moves elements there")
                break
        if not hits and items and all(skipped[id(t)]):
            k = _key(t)
            notes.append(f"the TOG never runs the dma of dir={k[0]} arg={k[1]} dims={list(k[2])}: "
                         f"its run-time size on axes {list(t['clamped_axes'])} is empty in every work item")
        elif not hits:
            k = _key(t)
            bad.append(f"the IR has a transfer the TOG never emits: dir={k[0]} "
                       f"arg={k[1]} dims={list(k[2])} strides={list(k[3])} indirect={k[5]}")
    for t in sorted(in_tog - seen):
        bad.append(f"the TOG emits a dma the IR does not have: dir={t[0]} "
                   f"arg={t[1]} dims={list(t[2])} strides={list(t[3])} indirect={t[5]}")

    walks = descriptor_counts(workdir)
    sized = {k for k in in_tog if any(matches(t, k) and tuple(k[2]) != tuple(t["dims"]) for t in transfers)}
    for k in sorted(in_tog - sized) if walks is not None else ():
        if math.prod(k[2]) not in walks:
            bad.append(f"the TOG states {math.prod(k[2])} elements for dir={k[0]} "
                       f"arg={k[1]} dims={list(k[2])}, and no descriptor in "
                       f"4-codegen.mlir walks that many: {sorted(walks)}")

    approximate = _get_approximate(transfers, items, manifest, matches, notes)

    numel = []
    for a in args:
        n = 1
        for d in a["shape"]:
            n *= d
        numel.append(n)

    # 3. every dma names a tensor the manifest has, in the manifest's own dtype
    #: UNLESS THE IR SAYS OTHERWISE. `tl.bitcast` reads a buffer at another
    #: element width and the transfer states it; check 2 already holds the TOG
    #: to the IR's elem_bits, so disagreeing with the MANIFEST here is the
    #: kernel's doing and not the TOG's.
    ir_bits = {(t["arg"], t["elem_bits"]) for t in transfers}
    from pytorchsim_triton_compiler.dialect.pytorchsim import DRAM_ARG_POINTER_TILE
    moved, covered, unjudged = {i: False for i in range(len(args))}, {}, set()
    pointers = 0
    for e in events:
        if e["op"] != "dma":
            continue
        i = e["arg"]
        if i == DRAM_ARG_POINTER_TILE:
            pointers += 1
            continue
        if not 0 <= i < len(args):
            bad.append(f"a dma names arg {i}; the manifest has {len(args)}, so "
                       f"the simulator resolves it to address 0")
            continue
        want_bits = ELEM_BITS.get(args[i]["dtype"])
        if want_bits and e["elem_bits"] != want_bits:
            (notes if (i, e["elem_bits"]) in ir_bits else bad).append(
                f"arg {i} ({args[i]['name']}) is {args[i]['dtype']} and "
                f"the dma says elem_bits={e['elem_bits']}")
        if args[i]["role"] == "in" and e["dir"] == 1:
            bad.append(f"arg {i} ({args[i]['name']}) is `in` and a dma stores to it")
        if _key(e)[5]:
            continue
        fp = _footprint(e)
        if fp is None:
            unjudged.add(i)
            continue
        out = (fp < 0) | (fp >= numel[i])
        if out.any():
            past = fp[out]
            bad.append(f"arg {i} ({args[i]['name']}) has {numel[i]} elements and "
                       f"a dma reaches {int(past.min())}..{int(past.max())}")
        if i in approximate:
            continue
        moved[i] |= fp.size > 0
        inside = fp[~out]
        if args[i]["role"] == "out" and inside.size:
            if i not in covered:
                covered[i] = np.zeros(numel[i], bool)
            covered[i][inside.astype(np.int64)] = True

    if pointers:
        notes.append(f"{pointers} dma(s) go through a tile of pointers, addressed "
                     f"over all of memory rather than from one argument")

    # 4. what the launch never moves, the simulator never sees. A NOTE AND NOT
    # A PROBLEM, for two reasons. NOT EVERY ARG IS FULLY MOVED, and that is the
    # kernel's business: an oversized output written in part is a correct kernel
    # (ops_shape stores 40 of 64), and check 2 already proves the TOG names
    # the transfers the IR has. AND SCALAR TRAFFIC IS NOT MODELLED AT ALL --
    # a memref.load/store straight to DRAM is outside what this backend times,
    # by decision, so an arg reached only that way is named, not failed.
    scalar = ir_scalar_dram(workdir)
    for i, a in enumerate(args):
        if i in approximate or i in unjudged or i in held:
            continue
        why = (" -- a scalar DRAM access reaches it, and scalar traffic is not "
               "modelled") if i in scalar else ""
        if not moved[i]:
            notes.append(f"arg {i} ({a['name']}) is never moved by any dma, so "
                         f"the simulator sees no traffic for it{why}")
        elif a["role"] == "out":
            missing = numel[i] - (int(np.count_nonzero(covered[i])) if i in covered else 0)
            if missing:
                notes.append(f"arg {i} ({a['name']}) is `out` and {missing} of "
                             f"its {numel[i]} elements are never stored{why}")

    # 5. the tiles agree with the table that was written beside them: a compute names row
    # t + n * c of the cycle table, call c of tile t, and every compute the last call
    table = types["compute_types"]
    seen = set()
    for e in events:
        if e["op"] != "compute":
            continue
        t, call = (e["tile"] % len(table), e["tile"] // len(table)) if table else (e["tile"], 0)
        seen.add(t)
        if e["tile"] >= len(table) * CYCLE_CALLS:
            bad.append(f"a compute names row {e['tile']}; tile_types.json has {len(table)} "
                       f"tile(s) of {CYCLE_CALLS} call(s)")
        elif call != CYCLE_CALLS - 1:
            bad.append(f"a compute names row {e['tile']}, call {call} of tile {t}; the TOG "
                       f"computes on call {CYCLE_CALLS - 1}")
    armed = ir_branch_tiles(workdir)
    for t in range(len(table)):
        if t not in seen and t in armed:
            notes.append(f"tile {t} sits in a branch arm this run never took")
        elif t not in seen:
            bad.append(f"tile {t} is in tile_types.json and never emitted")

    # 6. what TOGSim refuses as it builds a program: a DMA with a dim of 0 or less, and the semaphores'
    # rules (every wait the compiler emits is the full wait)
    bad += list(dict.fromkeys(f"a dma of dir={e['dir']} arg={e['arg']} has dims {e['dims']}: TOGSim refuses a DMA "
                              f"with a dim of 0 or less" for e in events
                              if e["op"] == "dma" and any(d <= 0 for d in e["dims"])))
    bad += list(dict.fromkeys(f"work item {item[0].get('iv')}: {p}" for item in items
                              for p in semaphore_problems(item)))

    return bad, sorted(set(notes))


def semaphore_problems(item):
    """What TOGSim refuses in the calls of one program, in its words, and a wait that is not the full
    wait (the compiler emits only full waits): a load adds its "bytes" (togsim_bytes of its elements) to its
    semaphore, a wait holds until it counts `bytes` and takes `consume`; a semaphore waited at least once holds
    nothing at the end. What a call reads is not in the record: togsim-verify-reads judges it at compile time."""
    held, waited, bad = {}, set(), []
    for e in item:
        if e["op"] == "dma" and e["dir"] != 1:
            held[e["sem"]] = held.get(e["sem"], 0) + e["bytes"]
        elif e["op"] == "barrier":
            s, n, c = e["sem"], e["bytes"], e["consume"]
            have = held.get(s, 0)
            if n < 1 or not 0 <= c <= n:
                bad.append(f"wait out of range: sem {s} waits for {n} bytes and consumes {c}")
            elif n > have:
                bad.append(f"wait never reached: sem {s} waits for {n} bytes, and the loads before it add {have} "
                           f"that no wait consumed")
            elif n != have or c != n:
                bad.append(f"sem {s} waits for {n} bytes and consumes {c}, not the full wait on the {have} its "
                           f"loads add")
            held[s] = have - c
            waited.add(s)
    bad += [f"semaphore not 0 at the end: sem {s} holds {held[s]} bytes its waits did not consume"
            for s in sorted(waited) if held.get(s)]
    return bad


def _get_approximate(transfers, items, manifest, matches, notes):
    """The args whose footprint is not the kernel's, each noted: a masked transfer whose dmas do not move its
    bounds' live subview (_is_unsized), a runtime stride (stated as 0), a gather (its index snapshot is not followed)."""
    approximate = set()
    for t in transfers:
        if t["masked"] and _is_unsized(t, items, manifest, matches):
            approximate.add(t["arg"])
            notes.append(f"arg {t['arg']}: the transfer is masked and the TOG does not move "
                         f"its clamp's live box of {list(t['dims'])}")
        if t["runtime_strides"]:
            approximate.add(t["arg"])
            notes.append(f"arg {t['arg']}: the transfer has a runtime stride, which the TOG states as 0")
        if t["indirect"]:
            approximate.add(t["arg"])
    return approximate


def _is_unsized(t, items, manifest, matches):
    """Whether some program's dma of masked transfer `t` moves other than min(high, tile) - max(low, 0) on
    each axis its bounds may size, by togcheck's own evaluation of the bounds; bounds it cannot evaluate counts."""
    for it in items:
        dmas = [e for e in it if e["op"] == "dma" and matches(t, _key(e))]
        if not dmas:
            continue
        env = _get_item_env(manifest, t.get("nargs"), it[0]["iv"]) if t.get("live") else {}
        got = [(_get_value(lo, env), _get_value(hi, env), n) for lo, hi, n in t.get("live") or []]
        if not got or any(lo is None or hi is None for lo, hi, _ in got):
            return True
        want = [max(min(hi, n) - max(lo, 0), 0) for lo, hi, n in got]
        if any([e["dims"][d] for d in t["clamped_axes"]] != want for e in dmas):
            return True
    return False


_EVAL = {"arith.addi": lambda a, b: a + b, "arith.subi": lambda a, b: a - b, "arith.muli": lambda a, b: a * b,
         "arith.maxsi": max, "arith.minsi": min,
         "arith.divsi": lambda a, b: abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1),
         "arith.floordivsi": lambda a, b: a // b,
         "arith.remsi": lambda a, b: a - b * (abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)),
         "arith.select": lambda holds, a, b: a if holds else b,
         **{("arith.cmpi", i): f for i, f in enumerate((operator.eq, operator.ne, operator.lt, operator.le,
                                                        operator.gt, operator.ge))}}    # the signed predicates
_CASTS = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui")


def _get_expr(v, depth=0):
    """`v` as a tree togcheck evaluates per program -- ("const", n), ("arg", i) of the kernel's own
    arguments, (op, operands ..) of _EVAL -- or None where it rests on anything else (a load, a loop)."""
    import mlir.ir as ir
    if depth > 64:
        return None
    from pytorchsim_triton_compiler.support.ir_utils import producer
    if isinstance(v, ir.BlockArgument):
        return ("arg", v.arg_number) if v.owner.owner.operation.name == "func.func" else None
    o = producer(v)
    if o.name == "arith.constant":
        try:
            return ("const", ir.IntegerAttr(o.attributes["value"]).value)
        except (TypeError, ValueError):
            return None
    if o.name in _CASTS:
        return _get_expr(o.operands[0], depth + 1)
    op = (o.name, ir.IntegerAttr(o.attributes["predicate"]).value) if o.name == "arith.cmpi" else o.name
    if op in _EVAL:
        operands = [_get_expr(x, depth + 1) for x in o.operands]
        return None if None in operands else (op, *operands)
    return None


def _is_statically_empty(bounds):
    """Whether some axis of `bounds` [(low, high, size)] is empty whatever the launch: both its bounds
    constant and min(high, size) - max(low, 0) <= 0."""
    got = [(_get_value(lo, {}), _get_value(hi, {}), n) for lo, hi, n in bounds
           if lo is not None and hi is not None]
    return any(lo is not None and hi is not None and min(hi, n) - max(lo, 0) <= 0 for lo, hi, n in got)


def _get_subview_expr(v, subview, axis):
    """`v`, bounds bound in tile coordinates, as _get_expr's tree in the coordinates of a chunk's `subview` on
    `axis`, where the chunk's moved size starts."""
    e, lo = _get_expr(v), subview.get(axis, (0,))[0]
    return e if e is None or not lo else ("arith.subi", e, ("const", lo))


def _get_value(e, env):
    """The tree `e` evaluated with the kernel's arguments `env` (number -> int); None if one is unknown."""
    if e[0] == "const":
        return e[1]
    if e[0] == "arg":
        return env.get(e[1])
    operands = [_get_value(x, env) for x in e[1:]]
    if None in operands or (operands[-1] == 0 and e[0] in ("arith.divsi", "arith.floordivsi", "arith.remsi")):
        return None
    return _EVAL[e[0]](*operands)


def _get_item_env(manifest, nargs, iv):
    """The kernel's integer arguments as one program runs it: the launch's scalars, then the trailing
    grid sizes and this item's program ids (TRAILING_GRID_PARAMS), by argument number."""
    axes = manifest["abi"]["parallel_axes"]
    grid = dict(zip("xyz", kernel_object.grid3(manifest["grid"])))
    trail = [grid["x"], grid["y"], grid["z"]] + [iv[axes.index(a)] if a in axes else 0 for a in "xyz"]
    env = {nargs - len(trail) + k: v for k, v in enumerate(trail)}
    scalars = manifest.get("scalars", [])
    first = nargs - len(trail) - len(scalars)
    for k, sc in enumerate(scalars):
        if sc["ctype"] not in kernel_object.FLOAT_CTYPES:
            env[first + k] = int(kernel_object.scalar_value(manifest, sc))
    return env


def _is_skipped(t, env):
    """Whether the sized transfer `t` moves nothing in a program of `env`: some sized axis's
    min(high, tile) - max(low, 0) <= 0; None where its bounds are no value togcheck can compute."""
    if not t.get("live"):
        return None
    got = [(_get_value(lo, env), _get_value(hi, env), n) for lo, hi, n in t.get("live")]
    if any(lo is None or hi is None for lo, hi, _ in got):
        return None
    return any(min(hi, n) - max(lo, 0) <= 0 for lo, hi, n in got)


def scratchpad_problems(manifest, events, want, who):
    """What is wrong with the `.spad` each dispatch of `events` states, as TOGSim takes it: `want` bytes per
    lane, no more than a lane's scratchpad."""
    lane = manifest["target"]["vpu_spad_size_kb_per_lane"] * 1024
    said = sorted({e["spad"] for e in events if e["op"] == "dispatch"})
    bad = [f"{who} dispatches with .spad {s} bytes/lane, not the {want} it holds" for s in said if s != want]
    bad += [f"{who} dispatches with .spad {s} bytes/lane, more than a lane's {lane}" for s in said if s > lane]
    return bad


def _split_prologue(events):
    """(the calls of the work-item before the barrier between dispatches, all the others)."""
    ops = [e["op"] for e in events]
    if "dispatch_barrier" not in ops:
        return [], events
    first, end = ops.index("dispatch"), ops.index("dispatch_barrier")
    return events[first:end], events[:first] + events[end + 1:]


def _prologue_problems(want, item):
    """What is wrong with `item`, the calls of the work-item that fills the scalar instructions' memory, none without
    one, where the IR's prologue moves `want` bytes by its transfers: it makes the same ones and one wait, for them all,
    and holds no scratchpad."""
    if not want and not item:
        return []
    bad = [f"the prologue makes the call {e}" for e in item
           if e["op"] not in ("dispatch", "dma", "barrier") or e["op"] == "dma" and e["dir"] != SCALAR]
    moved, waits = [e["bytes"] for e in item if e["op"] == "dma"], sum(e["op"] == "barrier" for e in item)
    if sorted(moved) != sorted(want) or waits != 1:
        bad.append(f"the prologue makes transfers of {moved} bytes and {waits} waits, not the IR's of {want} and one")
    bad += [f"the prologue is dispatched with .spad {e['spad']}" for e in item if e["op"] == "dispatch" and e["spad"]]
    return bad + [f"the prologue: {p}" for p in semaphore_problems(item)]


def _programs(events):
    """The event stream cut at each dispatch, one list per program."""
    item, out = [], []
    for e in events:
        if e["op"] == "dispatch" and item:
            out.append(item)
            item = []
        item.append(e)
    if item:
        out.append(item)
    return out
