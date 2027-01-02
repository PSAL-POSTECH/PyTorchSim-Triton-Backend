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


def emit_tog(spec, workdir, manifest, skeleton, pending=None):
    """Write togsim.mlir, tog.cpp, tog.so and tile_types.json of `skeleton` (skeleton()'s) into the kernel object, and
    state them and tog-stamped.mlir in `manifest` (the caller writes it); with `pending` (a list), tog.so's compile is
    appended to it running, for finish_so."""
    from . import emit_cpp as l2e
    ctx, module, types = skeleton
    with ctx:
        with open(os.path.join(workdir, TOGSIM_MLIR), "w") as fh:
            fh.write(str(module))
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
    types_path = _write_tile_types(spec, workdir, types, item)

    kernel_object.add_artifact(manifest, "stamped_ir", STAMPED_MLIR)
    kernel_object.add_artifact(manifest, "tog_so", TOG_SO)
    kernel_object.add_artifact(manifest, "tile_types", TILE_TYPES)
    kernel_object.set_gather_positions(manifest, positions)
    return so_path, types_path


def skeleton(workdir, postvcix, dump_dir=None, dump=False, when_stamped=None):
    """The 3-target-specific IR in file `postvcix` through the T layer (Tog.PASSES), the tile ids stamped into
    tog-stamped.mlir, when_stamped(module, its TogBuilder) called once that is written: (context, module, compute
    types). The context runs no threads: when_stamped may fork, and a fork has none of them. With `dump` each pass's IR
    goes to `dump_dir`."""
    import pytorchsim_triton_compiler  # noqa: F401

    from ..stage import run_passes
    from . import Tog
    from .tog_builder import ir
    from .tog_state import TogState

    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    ctx.enable_multithreading(False)
    with ctx:
        module = ir.Module.parse(open(postvcix).read(), ctx)
        state = TogState(machine.subtarget(), os.path.join(workdir, STAMPED_MLIR), when_stamped)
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


def _write_tile_types(spec, workdir, types, item):
    """tile_types.json: `dispatch_extents` names the axes whose sizes a program is handed after its
    program ids, and `dispatch_scalars` the scalar parameters it is handed after those."""
    types_path = os.path.join(workdir, TILE_TYPES)
    with open(types_path, "w") as fh:
        json.dump({"compute_types": types,
                   "dispatch_extents": [spec.parallel_axes[i] for i in item.sizes_handed],
                   "dispatch_scalars": list(item.scalars_handed)},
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
            so, types = emit_tog(spec, args.workdir, manifest, skeleton(
                args.workdir, kernel_object.artifact(args.workdir, "target_specific_ir", manifest=manifest)))
            kernel_object.save(args.workdir, manifest)
            for p in (so, types):
                print(p)
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(args.workdir), FILENAME))
        if timer.want_report():
            print(timer.PROF.report())
    return 0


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
