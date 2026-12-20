"""The tile-operation-graph (TOG) TOGSim simulates, as C++ and a .so, and the compute type of every
tile."""
import json
import os
import sys

from ...contract import machine
from ...contract import kernel_object
from ...contract.kernel_object import PROGRAM_KEY_SHIFT, TRAILING_GRID_PARAMS
from .. import timer

TOGSIM_MLIR = "togsim.mlir"
STAMPED_MLIR = "tog-stamped.mlir"
TOG_CPP = "tog.cpp"
TOG_SO = "tog.so"
TILE_TYPES = "tile_types.json"

FILENAME = "timing-tog.json"


def program(spec):
    """The Program describing where this kernel's program ids and numbers of programs are; an
    axis the launch does not spread over has the size 1 (a launch past it is refused), a constant;
    the other sizes are the TOG's run-time shape, `example` the default launch's."""
    from .emit_cpp import Program

    params = kernel_object.parameters(spec)
    entries = kernel_object.scalar_entries(spec)
    handed = kernel_object.launch_scalars(entries)
    axes = spec.parallel_axes
    at = {name: len(params) + i for i, name in enumerate(TRAILING_GRID_PARAMS)}
    size = dict(zip("xyz", kernel_object.grid3(spec.grid)))
    return Program(parallel_args=[at[f"pid{a.upper()}"] for a in axes],
                    scalar_args=[(params.index(("scalar", entries.index(s))), s["name"], s["default"] or 0)
                                 for s in handed],
                    grid=[None] * len(axes),
                    key_shifts=[PROGRAM_KEY_SHIFT[a] for a in axes],
                    grid_args=[at[f"grid{a.upper()}"] for a in axes],
                    fixed_args={**{at[f"grid{a.upper()}"]: 1 for a in size if a not in axes},
                                # an axis the launch has one program on: its program id is 0, as the
                                # wrapper's loop hands it (a kernel reading program_id(2) on a 2D grid)
                                **{at[f"pid{a.upper()}"]: 0 for a in size if a not in axes}},
                    kernel=spec.name, axes=list(axes), example=[size[a] for a in axes])


def emit_tog(spec, workdir, manifest, pending=None, dump_dir=None, dump=False):
    """Write togsim.mlir, tog.cpp, tog.so and tile_types.json and tog-stamped.mlir (3-target-specific.mlir with the
    tile ids stamped) into the kernel object, and state them in `manifest` (the caller writes it); with `pending` (a list), tog.so's compile is appended to it running, for finish_so;
    with `dump` each T-layer pass's IR goes to `dump_dir`."""
    from . import emit_cpp as l2e
    ctx, module, types = _skeleton(workdir, manifest, spec.on_chip, dump_dir, dump)
    with ctx:
        with open(os.path.join(workdir, TOGSIM_MLIR), "w") as fh:
            fh.write(str(module))
        chip = _pop_on_chip_ids(module)
        skippable = _pop_skippable(module)
        positions = _name_scalar_strides(spec, _pop_positions(module))
        item = program(spec)
        scratchpad = manifest[kernel_object.SCRATCHPAD]
        cpp = l2e.emitc_to_cpp(l2e.lower_to_emitc(module, scratchpad, program=item))

    cpp_path = os.path.join(workdir, TOG_CPP)
    with open(cpp_path, "w") as fh:
        fh.write(cpp)
    started = l2e.start_so(cpp_path, os.path.join(workdir, TOG_SO))
    if pending is None:
        l2e.finish_so(started)
    else:
        pending.append(started)
    so_path = started[2]
    types_path = _write_tile_types(spec, workdir, types, item, skippable)

    kernel_object.add_artifact(manifest, "stamped_ir", STAMPED_MLIR)
    kernel_object.add_artifact(manifest, "tog_so", TOG_SO)
    kernel_object.add_artifact(manifest, "tile_types", TILE_TYPES)
    kernel_object.set_gather_positions(manifest, positions)
    kernel_object.set_on_chip(manifest, spec.on_chip, chip)
    return so_path, types_path


def _skeleton(workdir, manifest, on_chip=(), dump_dir=None, dump=False):
    """The kernel object's 3-target-specific IR through the T layer (Tog.PASSES), moving no argument
    `on_chip` names, the tile ids stamped into tog-stamped.mlir: (context, module, compute types)."""
    import pytorchsim_triton_compiler  # noqa: F401

    from ..stage import run_passes
    from . import Tog
    from .tog_builder import ir
    from .tog_state import TogState

    postvcix = kernel_object.artifact(workdir, "target_specific_ir", manifest=manifest)
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx:
        module = ir.Module.parse(open(postvcix).read(), ctx)
        state = TogState(machine.subtarget(), on_chip, os.path.join(workdir, STAMPED_MLIR))
        run_passes(module, Tog.PASSES, dict(state=state, subtarget=state.subtarget), stage="tog",
                   artifact=postvcix, dump_dir=dump_dir, dump=dump)
        types = _compute_types(module)
    return ctx, module, types


def _compute_types(skeleton_module):
    """The compute type of every tile of `skeleton_module`, in tile id order."""
    from ...dialect import togsim as ts
    from ...support.ir_utils import walk_ops
    from .tog_builder import ir
    items = []
    for op in walk_ops(skeleton_module.body):
        if op.operation.name != ts.COMPUTE:
            continue
        tid = ir.IntegerAttr(op.operation.attributes[ts.ATTR_TILE_ID]).value
        ct = ir.IntegerAttr(op.operation.attributes[ts.ATTR_COMPUTE_TYPE]).value
        items.append((tid, ct))
    items.sort()
    return [t for _, t in items]


def _write_tile_types(spec, workdir, types, item, skippable):
    """tile_types.json: `dispatch_extents` names the axes whose sizes a program is handed after its
    program ids, `dispatch_scalars` the scalar parameters it is handed after those, and `skippable_dmas`
    [dir, arg, dims, strides, written buffers] of each DMA the TOG runs only when it moves something."""
    types_path = os.path.join(workdir, TILE_TYPES)
    with open(types_path, "w") as fh:
        json.dump({"compute_types": types,
                   "dispatch_extents": [spec.parallel_axes[i] for i in item.sizes_handed],
                   "dispatch_scalars": list(item.scalars_handed),
                   "skippable_dmas": skippable},
                  fh, indent=2)
        fh.write("\n")
    return types_path


def main(argv):
    """Command line: emit the TOG for one spec, and time the build."""
    import argparse

    from ...contract.kernel_spec import load_spec

    ap = argparse.ArgumentParser(prog="pytorchsim_triton_compiler.pipeline.tog.emit_tog",
                                 description=__doc__)
    ap.add_argument("spec", help="kernel spec .py")
    ap.add_argument("workdir")
    args = ap.parse_args(argv[1:])

    spec = load_spec(args.spec)
    timer.PROF.label = spec.name
    try:
        with timer.PROF.stage("tog"):
            manifest = kernel_object.read(args.workdir)
            so, types = emit_tog(spec, args.workdir, manifest)
            kernel_object.save(args.workdir, manifest)
            for p in (so, types):
                print(p)
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(args.workdir), FILENAME))
        if timer.want_report():
            print(timer.PROF.report())
    return 0


def _pop_on_chip_ids(module):
    """The on-chip buffer ids the T layer stamped on the kernel, removed from it; none when it stamped
    none."""
    from ...dialect import togsim as ts
    from .tog_builder import _find_kernel, ir
    attr = ts.ATTR_ON_CHIP_BUFFERS
    attrs = _find_kernel(module).operation.attributes
    if attr not in attrs:
        return []
    got = list(ir.DenseI64ArrayAttr(attrs[attr]))
    del attrs[attr]
    return got


def _pop_skippable(module):
    """What the T layer stamped of the DMAs it runs only when non-empty (_guard_live_sizes), removed
    from the kernel; [] when it stamped nothing."""
    from ...dialect import togsim as ts
    from .tog_builder import _find_kernel, ir
    attrs = _find_kernel(module).operation.attributes
    if ts.ATTR_SKIPPABLE not in attrs:
        return []
    got = json.loads(ir.StringAttr(attrs[ts.ATTR_SKIPPABLE]).value)
    del attrs[ts.ATTR_SKIPPABLE]
    return got


def _pop_positions(module):
    """Each gather's positions entry the T layer stamped on the kernel (kernel_object.GATHER_POSITIONS),
    removed from it; [] when it stamped none."""
    from ...dialect import togsim as ts
    from .tog_builder import _find_kernel, ir
    attrs = _find_kernel(module).operation.attributes
    if ts.ATTR_GATHER_POSITIONS not in attrs:
        return []
    got = json.loads(ir.StringAttr(attrs[ts.ATTR_GATHER_POSITIONS]).value)
    del attrs[ts.ATTR_GATHER_POSITIONS]
    return got


def _name_scalar_strides(spec, positions):
    """`positions` with each offset stride the T layer read from a kernel argument ({arg}) stated by the scalar's
    name ({scalar}), which the launch has the value of; one read from any other argument (a program id, a number
    of programs, a float) is refused: the host knows no value of it per program."""
    from ...contract.stop import Reason, Refused
    params = kernel_object.parameters(spec)
    entries = kernel_object.scalar_entries(spec)
    for p in positions:
        stride = p["offset_stride"]
        if not isinstance(stride, dict) or "arg" not in stride:
            continue
        n = stride["arg"]
        kind, k = params[n] if n < len(params) else (None, None)
        if kind != "scalar" or entries[k]["ctype"] in kernel_object.FLOAT_CTYPES:
            raise Refused(Reason.RUNTIME_ATTRIBUTE,
                          f"a gather's offset stride is the kernel's argument {n}, which is not an integer scalar of "
                          f"{spec.name}'s signature: the host has no value of it to state the positions with")
        p["offset_stride"] = {"scalar": entries[k]["name"], "casts": stride["casts"]}
    return positions


if __name__ == "__main__":
    sys.exit(main(sys.argv))
