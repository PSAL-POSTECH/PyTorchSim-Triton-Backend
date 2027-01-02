"""The reduce-output bytes a loop is left with after both lowerings of its reductions: those across the lanes and those
within them, each output buffer once.
    python3 tests/passes/reduce_output_bytes_cases.py        exit 0 iff every case holds"""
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
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_distributed_reduction, lower_reduction  # noqa
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()


def a_loop_with_both_kinds_counts_both():
    """16 f32 folded across the lanes (2 chunks) and 128 by 8 reduced within them (128 chunks), 4096 bytes a chunk."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("""
func.func @f(%d: memref<2x16xf32, 1>, %u: memref<1x16xf32, 1>, %x: memref<128x8xf32, 1>, %p: memref<128x8xf32, 1>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    "pytorchsim.distributed_reduction"(%d, %u) ({
      ^bb0(%a: f32, %b: f32):
        %c = arith.maxnumf %a, %b : f32
        "pytorchsim.yield"(%c) : (f32) -> ()
    }) : (memref<2x16xf32, 1>, memref<1x16xf32, 1>) -> ()
    %v = vector.transfer_read %x[%c0, %c0], %c0f {in_bounds = [true]} : memref<128x8xf32, 1>, vector<8xf32>
    %r = vector.reduction <add>, %v : vector<8xf32> into f32
    %s = vector.broadcast %r : f32 to vector<1xf32>
    vector.transfer_write %s, %p[%c0, %c0] {in_bounds = [true]} : vector<1xf32>, memref<128x8xf32, 1>
  }
  return
}""".replace("  scf.for", "  %c0f = arith.constant 0.0 : f32\n  scf.for"))
        for stage in (lower_distributed_reduction, lower_reduction):
            stage.run(m, subtarget=machine.subtarget())
        noted = [ir.IntegerAttr(o.attributes["ptb.reduce_output_bytes"]).value for o in walk(m.operation, "scf.for")
                 if "ptb.reduce_output_bytes" in o.attributes]
        assert noted[0] == (2 + 128) * 4096, noted


if __name__ == "__main__":
    for name, case in list(globals().items()):
        if callable(case) and case.__module__ == __name__:
            case()
            print("ok", name)
