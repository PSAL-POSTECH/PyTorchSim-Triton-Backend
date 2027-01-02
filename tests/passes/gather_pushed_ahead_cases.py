"""The elements pytorchsim-lower-gather pushes ahead of its pops where the output slots hold less than an unrolled trip:
on a machine of 512-bit registers no trip walks past the last lane.
    python3 tests/passes/gather_pushed_ahead_cases.py        exit 0 iff every case holds"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_gather, lower_step  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()


def a_scatter_of_64_bits_keeps_its_indices_within_the_lanes():
    """Two indices a lane are copied for each lane: 256 of them, not those of a 132nd lane."""
    wide = copy.copy(machine.subtarget())
    wide.isa = type(wide.isa)(extension.replace("zvl256b", "zvl512b") for extension in wide.isa)
    assert wide.vlen_bits == 512
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("""
func.func @f(%s: memref<256xi64, 1>, %i: memref<256xi32, 1>, %o: memref<2048xi64, 1>) {
  "pytorchsim.scatter"(%s, %i, %o) : (memref<256xi64, 1>, memref<256xi32, 1>, memref<2048xi64, 1>) -> ()
  return
}""")
        for stage in (lower_step, lower_gather):
            stage.run(m, subtarget=wide)
        held = [ir.MemRefType(o.results[0].type).shape for o in walk(m.operation, "memref.alloc")]
        longest = max(shape[-1] for shape in held if len(shape) == 2 and shape[0] == 1)
        assert longest <= wide.vector_lanes * 2, held


if __name__ == "__main__":
    for name, case in list(globals().items()):
        if callable(case) and case.__module__ == __name__:
            case()
            print("ok", name)
