"""The tile-operation-graph (TOG) TOGSim simulates, as C++ and a .so, and the compute type of every
tile."""
import json
import os
import sys

from ..driver import machine
from . import copy_node
from ..contract import kernel_object
from ..contract.kernel_object import PROGRAM_KEY_SHIFT, TRAILING_GRID_PARAMS
from ..driver import timer

TOG_CPP = "tog.cpp"
TOG_SO = "tog.so"
TILE_TYPES = "tile_types.json"

FILENAME = "timing-tog.json"


def program(spec):
    """The Program describing where this kernel's program ids and numbers of programs are; an
    axis the launch does not spread over has the size 1 (a launch past it is refused), a constant;
    the other sizes are the TOG's run-time shape, `example` the default launch's."""
    from .lower_to_emitc import Program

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


def emit_tog(spec, workdir, pending=None):
    """Write tog.cpp, tog.so and tile_types.json into the kernel object, and the tile ids into its
    post-vcix IR; with `pending` (a list), tog.so's compile is appended to it running, for finish_so."""
    from . import lower_to_emitc as l2e
    ctx, module, types, held, why = _skeleton(workdir, spec.on_chip + spec.prefetch)
    with ctx:
        ids = _take_ids(module, "held")
        chip = _take_ids(module, "on_chip")
        skippable = _pop_skippable(module)
        positions = _name_scalar_scales(spec, _pop_positions(module))
        item = program(spec)
        scratchpad = kernel_object.read(workdir)[kernel_object.SCRATCHPAD]
        cpp = l2e.emitc_to_cpp(l2e.lower_to_emitc(module, scratchpad, program=item))
        nodes = [copy_node.emit(workdir, h.arg, h.element_type, h.numel, h.bytes, i) for h, i in zip(held, ids)]
        nodes += [copy_node.emit(workdir, a, spec.args[a].dtype, spec.args[a].numel, spec.args[a].nbytes, None)
                  for a in spec.prefetch]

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

    kernel_object.add_artifact(workdir, "tog_cpp", TOG_CPP)
    kernel_object.add_artifact(workdir, "tog_so", TOG_SO)
    kernel_object.add_artifact(workdir, "tile_types", TILE_TYPES)
    kernel_object.set_copy_nodes(workdir, nodes)
    kernel_object.set_gather_positions(workdir, positions)
    kernel_object.set_on_chip(workdir, spec.on_chip + spec.prefetch, chip)
    return so_path, types_path, why


def emit_tile_types(spec, workdir):
    """The tile ids into the post-vcix IR and tile_types.json, without the TOG: what the cycle binary and
    the rows of its gem5 run need (the spill retry's timing)."""
    ctx, module, types, _, _ = _skeleton(workdir, spec.on_chip + spec.prefetch)
    with ctx:
        skippable = _pop_skippable(module)
        _pop_positions(module)
    _write_tile_types(spec, workdir, types, program(spec), skippable)
    kernel_object.add_artifact(workdir, "tile_types", TILE_TYPES)


def _skeleton(workdir, on_chip=()):
    """The kernel object's 09-custom IR, its unit ops encoded, with its program ids lowered and its skeleton built, moving no argument
    `on_chip` names, the tile ids stamped into the file: (context, module, compute types, held loads, what the
    copy-node plan said)."""
    import pytorchsim_triton_compiler  # noqa: F401

    from . import build_skeleton as bs
    from . import cycle_table as ct
    from .build_tog import ir
    from ..passes.conversion.to_vcix import encode
    from ..passes.utils.liveness import lower_program_ids

    postvcix = kernel_object.artifact(workdir, "post_vcix_ir")
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx:
        module = ir.Module.parse(open(postvcix).read(), ctx)
        encode(module, machine.subtarget())
        lower_program_ids(module)
        why = copy_node_why(module)
        held = bs.held_loads(module)
        bs.build_skeleton(module, stamped=postvcix, on_chip=on_chip)
        types = ct._compute_types(module)
    return ctx, module, types, held, why


def _write_tile_types(spec, workdir, types, item, skippable):
    """tile_types.json: `dispatch_extents` names the axes whose sizes a program is handed after its
    program ids, `dispatch_scalars` the scalar parameters it is handed after those, and `skippable_dmas`
    [dir, arg, dims, strides, written buffers] of each DMA the TOG runs only when it moves something."""
    from . import cycle_table as ct
    types_path = os.path.join(workdir, TILE_TYPES)
    with open(types_path, "w") as fh:
        json.dump({"compute_types": types,
                   "overlap_offset": [ct.overlap_offset(t, machine.VECTORLANE_SIZE) for t in types],
                   "parallel_axes": list(spec.parallel_axes),
                   "dispatch_extents": [spec.parallel_axes[i] for i in item.sizes_handed],
                   "dispatch_scalars": list(item.scalars_handed),
                   "skippable_dmas": skippable},
                  fh, indent=2)
        fh.write("\n")
    return types_path


def main(argv):
    """Command line: emit the TOG for one spec, and time the build."""
    import argparse

    from ..contract.kernel_spec import load_spec

    ap = argparse.ArgumentParser(prog="pytorchsim_triton_compiler.togsim.emit_tog",
                                 description=__doc__)
    ap.add_argument("spec", help="kernel spec .py")
    ap.add_argument("workdir")
    args = ap.parse_args(argv[1:])

    spec = load_spec(args.spec)
    timer.PROF.label = spec.name
    try:
        with timer.PROF.stage("tog"):
            so, types, why = emit_tog(spec, args.workdir)
            print(f"copy node: {why}")
            for p in (so, types):
                print(p)
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(args.workdir), FILENAME))
        if timer.want_report():
            print(timer.PROF.report())
    return 0


def copy_node_why(module):
    """What the plan pass said of the module's copy node (pytorchsim-plan-copy-node's COPY_NODE), or why it
    said nothing."""
    from ..passes.transforms.plan_copy_node import COPY_NODE, NAME
    from .build_tog import ir
    attrs = module.operation.attributes
    if COPY_NODE not in attrs:
        return f"no copy node: {NAME} did not run"
    return ir.StringAttr(ir.DictAttr(attrs[COPY_NODE])["why"]).value


def _take_ids(module, kind):
    """The `kind` ("held" or "on_chip") buffer ids build_skeleton stamped on the kernel, removed from it; none
    when it stamped none."""
    from . import togsim_ops as ts
    from .build_tog import _find_kernel, ir
    attr = {"held": ts.ATTR_HELD_BUFFERS, "on_chip": ts.ATTR_ON_CHIP_BUFFERS}[kind]
    attrs = _find_kernel(module).operation.attributes
    if attr not in attrs:
        return []
    got = list(ir.DenseI64ArrayAttr(attrs[attr]))
    del attrs[attr]
    return got


def _pop_skippable(module):
    """What build_skeleton stamped of the DMAs it runs only when non-empty (_guard_live_sizes), removed
    from the kernel; [] when it stamped nothing."""
    from . import togsim_ops as ts
    from .build_tog import _find_kernel, ir
    attrs = _find_kernel(module).operation.attributes
    if ts.ATTR_SKIPPABLE not in attrs:
        return []
    got = json.loads(ir.StringAttr(attrs[ts.ATTR_SKIPPABLE]).value)
    del attrs[ts.ATTR_SKIPPABLE]
    return got


def _pop_positions(module):
    """Each gather's positions entry build_skeleton stamped on the kernel (kernel_object.GATHER_POSITIONS),
    removed from it; [] when it stamped none."""
    from . import togsim_ops as ts
    from .build_tog import _find_kernel, ir
    attrs = _find_kernel(module).operation.attributes
    if ts.ATTR_GATHER_POSITIONS not in attrs:
        return []
    got = json.loads(ir.StringAttr(attrs[ts.ATTR_GATHER_POSITIONS]).value)
    del attrs[ts.ATTR_GATHER_POSITIONS]
    return got


def _name_scalar_scales(spec, positions):
    """`positions` with each scale build_skeleton read from a kernel argument ({arg}) stated by the scalar's name
    ({scalar}), which the launch has the value of; a scale read from any other argument (a program id, a number of
    programs, a float) is refused: the host knows no value of it per program."""
    from ..contract.stop import Reason, Refused
    params = kernel_object.parameters(spec)
    entries = kernel_object.scalar_entries(spec)
    for p in positions:
        scale = p["scale"]
        if not isinstance(scale, dict) or "arg" not in scale:
            continue
        n = scale["arg"]
        kind, k = params[n] if n < len(params) else (None, None)
        if kind != "scalar" or entries[k]["ctype"] in kernel_object.FLOAT_CTYPES:
            raise Refused(Reason.RUNTIME_ATTRIBUTE,
                          f"a gather's scale is the kernel's argument {n}, which is not an integer scalar of "
                          f"{spec.name}'s signature: the host has no value of it to state the positions with")
        p["scale"] = {"scalar": entries[k]["name"], "casts": scale["casts"]}
    return positions


if __name__ == "__main__":
    sys.exit(main(sys.argv))
