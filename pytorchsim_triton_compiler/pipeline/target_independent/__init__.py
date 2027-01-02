"""Step target-independent: 1-frontend.mlir -> 2-target-independent.mlir, TargetIndependent's PASSES in order. Every
pass's IR goes to passes/2-target-independent/ as NN-<name>, NN its place in PASSES, and is held to three checks:
no memref stride of zero, nothing left the pass FORBIDS, and -- on the input -- no element type the machine does not
run."""
import os

from ...contract import machine
from .. import toolchain
from ...contract.stop import Reason, Refusal
from .. import stats
from ...contract.stage_error import StageError
from ..stage import Stage, dumps_passes, pass_dir_for, run_passes
from . import (
    expand_unsupported_ops, materialize_layouts, fuse_elementwise_ops, eliminate_unread_padding, bufferize, vectorize,
    lower_scratchpad_accesses, peel_partial_iterations, resolve_masks, mark_runtime_attributes, hoist_above_dots,
    split_dot_rows, merge_dot_rows, alternate_carried_buffers, read_tables_whole,
    hoist_invariant_transfers, split_row_gathers)
from . import tts_to_pytorchsim
from ...support.passes import names
from ...support.ir_utils import LANES_ATTR, elem_type, funcs, lanes_of_module, values, walk
from ...support.linear_layout import get_bases

# The 8-bit floats among them: each target's legalize-float-types decides what of them its machine converts.
SUPPORTED_DTYPES = frozenset((
    "i1", "i8", "i16", "i32", "i64",
    "f16", "f32", "f64", "bf16", "f8E5M2", "f8E4M3FN",
))


class TargetIndependent(Stage):
    PASSES = (peel_partial_iterations, resolve_masks, expand_unsupported_ops, tts_to_pytorchsim,
              hoist_invariant_transfers, materialize_layouts,
              hoist_above_dots, fuse_elementwise_ops, split_dot_rows, eliminate_unread_padding, merge_dot_rows,
              read_tables_whole, bufferize, lower_scratchpad_accesses, alternate_carried_buffers, vectorize,
              split_row_gathers,
              mark_runtime_attributes)

    def run(self, ctx):
        """the DMA and move counts of the module (stats.json), logged"""
        counts = stats.count(ctx.module)
        uniform = stats.count_uniform(ctx.module)
        stats.write(ctx.workdir, counts, uniform)
        moves = counts["moves"]
        ctx.log(f"[target-independent] DMA: {counts['loads']} loads, {counts['stores']} stores; "
                f"moves on the target's units and lane reduces: {sum(moves.values())}"
                + (" (" + ", ".join(f"{k} {n}" for k, n in sorted(moves.items()))
                   + ")" if moves else ""))


def _set_grid_bound(ctx, module):
    """ctx.grid_bound: the size per axis the compile assumes of a launch (liveness.grid_bound), read once
    from the IR the passes start from and kept for the target-specific step and kernel.json. The launch of one program is
    1 on the axes with no id too: the program is compiled as one with nobody beside it (Ctx.subtarget). The ids of an
    axis of one program are 0 from here on."""
    from ...contract.kernel_object import grid3
    from ...support.liveness import fold_lone_program_ids, grid_bound
    ctx.grid_bound = grid_bound(module, ctx.spec.grid, ctx.spec.grid_rule)
    if ctx.spec.grid and all((b or g) == 1 for b, g in zip(ctx.grid_bound, grid3(ctx.spec.grid))):
        ctx.grid_bound = (1, 1, 1)
    fold_lone_program_ids(module, ctx.grid_bound)


def step(ctx):
    """2-target-independent.mlir keeps its locations. No pass here reads a vector width."""
    src, out = ctx.path("1-frontend.mlir"), ctx.path("2-target-independent.mlir")
    toolchain.ensure_bindings()
    from mlir.ir import Context, Module, Location

    with open(src) as f:
        text = f.read()

    mlir_ctx = Context()
    mlir_ctx.allow_unregistered_dialects = True
    pass_dir = pass_dir_for(ctx, "passes/2-target-independent")
    stage = TargetIndependent()
    with mlir_ctx, Location.unknown():
        module = Module.parse(text)
        _set_grid_bound(ctx, module)
        opts = dict(arg_numels={i: a.numel for i, a in enumerate(ctx.spec.args)}, grid=ctx.grid_bound,
                    lanes=machine.VECTORLANE_SIZE, subtarget=ctx.subtarget)
        _verify_no_zero_stride("input", module, os.path.join(pass_dir, "input.mlir"))
        _refuse_other_lane_count(module, src)
        _refuse_unsupported_dtypes(module)
        run_passes(module, stage.PASSES, opts, stage="target-independent", artifact=src,
                   dump_dir=pass_dir, dump=dumps_passes(ctx),
                   checks=(_verify_no_zero_stride,))
        ctx.module = module
        result = module.operation.get_asm(enable_debug_info=True)
        if dumps_passes(ctx):
            ctx.log(f"[target-independent] per-pass IR in {pass_dir}/")
        ctx.log("[target-independent] " + " -> ".join(names(stage.PASSES)))
        stage.run(ctx)
    with open(out, "w") as f:
        f.write(result)
    return out


def _refuse_other_lane_count(module, src):
    """The one place the IR's lane count meets the machine's: the module's LANES_ATTR, and the lane
    bases of every #ttg.linear in it, must say the machine's lanes, since below here passes read the
    lane count from either (an 07 kept from another subtarget, or edited out of step, stops here)."""
    from mlir.ir import RankedTensorType
    try:
        said = lanes_of_module(module)
    except ValueError as e:
        raise StageError("target-independent", str(e), artifact=src) from None
    if said != machine.VECTORLANE_SIZE:
        raise StageError("target-independent", f"the module was made for {said} lanes ({LANES_ATTR}) and "
                         f"the machine has {machine.VECTORLANE_SIZE}", artifact=src)
    for v in values(module.operation):
        if not isinstance(v.type, RankedTensorType) or v.type.encoding is None:
            continue
        bases = get_bases(v.type.encoding)
        if bases is not None and 1 << len(bases[1]) != said:
            raise StageError("target-independent", f"a tile of {1 << len(bases[1])} lanes in a module made for "
                             f"{said} ({LANES_ATTR}): {v.type}", artifact=src)


class DtypeNotRun(NotImplementedError, Refusal):
    """An element type this machine does not run."""
    reason = Reason.DTYPE_NOT_RUN


def _refuse_unsupported_dtypes(module):
    from mlir.ir import FloatType, IntegerType, Type
    allowed = {Type.parse(name, context=module.context) for name in SUPPORTED_DTYPES}
    for func in funcs(module):
        for op in walk(func.operation):
            for v in list(op.operands) + list(op.results):
                t = elem_type(v)
                for cls in (IntegerType, FloatType):
                    try:
                        cls(t)
                    except (TypeError, ValueError):
                        continue
                    if t not in allowed:
                        raise DtypeNotRun(
                            f"{t} is not an element type this machine runs -- SUPPORTED_DTYPES lists what was "
                            f"measured, and nothing lowers the rest: {op}")


def _verify_no_zero_stride(name, module, artifact):
    from mlir.ir import MemRefType, StridedLayoutAttr
    for v in values(module.operation):
        ty = v.type
        if not (isinstance(ty, MemRefType) and isinstance(ty.layout, StridedLayoutAttr)):
            continue
        strides = list(ty.layout.strides)
        if 0 in strides:
            raise StageError(
                "target-independent",
                f"{name} left a memref type with a zero stride: "
                f"{ty}. Our own MLIR parses that back and the "
                f"one reading the file may not -- PyTorchSim's says 'strides "
                f"must not be zero' -- so the refusal lands a stage later in "
                f"another repository. A unit axis does not move, which is what "
                f"the zero means; write 1, which names the same address. The IR "
                f"it produced is {artifact}.",
                artifact=artifact)
