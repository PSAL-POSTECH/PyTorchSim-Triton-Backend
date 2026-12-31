"""tpu-legalize-vectors on a loop that converts bf16 to f32: a trip loads a whole register of bf16, its f32 values are two
registers unpacked from it, and an f32 sum over it is as many partial sums.
    python3 tests/passes/register_parts_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_vectors  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import (  # noqa: E402
    MiscUnpackHiOp, MiscUnpackLoOp)
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

VLEN = 256
MARKS = "{pytorchsim.vector_loop, pytorchsim.reduce_loop}"


def _legalized(step):
    """The module, its legalized loop over a row of `step` bf16 that stores its double and sums it in f32, and the loop's ops."""
    m = ir.Module.parse(f"""module {{ func.func @f(%a: memref<{step}xbf16>, %b: memref<{step}xf32>) -> vector<{step}xf32> {{
  %zero = arith.constant dense<0.0> : vector<{step}xf32>
  %two = arith.constant dense<2.0> : vector<{step}xf32>
  %sum = affine.for %i = 0 to {step} step {step} iter_args(%s = %zero) -> (vector<{step}xf32>) {{
    %x = affine.vector_load %a[%i] : memref<{step}xbf16>, vector<{step}xbf16>
    %w = arith.extf %x : vector<{step}xbf16> to vector<{step}xf32>
    %y = arith.mulf %w, %two : vector<{step}xf32>
    affine.vector_store %y, %b[%i] : memref<{step}xf32>, vector<{step}xf32>
    %t = arith.addf %s, %y : vector<{step}xf32>
    affine.yield %t : vector<{step}xf32>
  }} {MARKS}
  %r = vector.reduction <add>, %sum : vector<{step}xf32> into f32
  affine.vector_store %sum, %b[0] : memref<{step}xf32>, vector<{step}xf32>
  return %zero : vector<{step}xf32>
}} }}""")
    legalize_vectors.run(m, vlen=VLEN)
    loop, = [o for o in walk(m.operation) if o.name == "affine.for"]
    return m, loop, list(walk(loop))


def a_trip_takes_whole_registers():
    """Breaks if a load takes half a register of bf16, or an instruction more than one register."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        _m, _, ops = _legalized(128)
        loads = [ir.VectorType(o.results[0].type).shape[0] for o in ops if o.name == "affine.vector_load"]
        assert loads and set(loads) == {VLEN // 16}, loads
        stores = [ir.VectorType(o.operands[0].type).shape[0] for o in ops if o.name == "affine.vector_store"]
        assert len(stores) == 2 * len(loads) and set(stores) == {VLEN // 32}, stores
        for unpack in (MiscUnpackLoOp, MiscUnpackHiOp):
            assert sum(o.name == unpack.OPERATION_NAME for o in ops) == len(loads), [o.name for o in ops]


def an_f32_sum_is_a_partial_sum_a_part():
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        _m, loop, ops = _legalized(16)
        assert [ir.VectorType(r.type).shape[0] for r in loop.results] == [VLEN // 32] * 2, loop
        assert sum(o.name == "arith.addf" for o in ops) == 2, [o.name for o in ops]


def a_loop_in_a_trip_carries_its_sum_in_parts():
    """Breaks if a trip that folds a tile's rounds in a loop of its own stores their bf16 half a register at a time."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("""module { func.func @f(%a: memref<8x64xf32>, %b: memref<8x64xbf16>, %c: memref<64xf32>) {
  affine.for %i = 0 to 64 step 64 {
    %from = affine.vector_load %c[%i] : memref<64xf32>, vector<64xf32>
    %sum = affine.for %r = 0 to 8 iter_args(%s = %from) -> (vector<64xf32>) {
      %x = affine.vector_load %a[%r, %i] : memref<8x64xf32>, vector<64xf32>
      %y = arith.truncf %x : vector<64xf32> to vector<64xbf16>
      affine.vector_store %y, %b[%r, %i] : memref<8x64xbf16>, vector<64xbf16>
      %t = arith.addf %s, %x : vector<64xf32>
      affine.yield %t : vector<64xf32>
    }
    affine.vector_store %sum, %c[%i] : memref<64xf32>, vector<64xf32>
  } {pytorchsim.vector_loop}
  return
} }""")
        legalize_vectors.run(m, vlen=VLEN)
        assert m.operation.verify()
        trips, rounds = [o for o in walk(m.operation) if o.name == "affine.for"]
        assert [ir.VectorType(r.type).shape[0] for r in rounds.results] == [VLEN // 32] * 2, rounds
        packed, = [o for o in walk(rounds) if o.name == "affine.vector_store"]
        assert ir.VectorType(packed.operands[0].type).shape[0] == VLEN // 16, packed
        assert sum(o.name == "affine.vector_store" for o in walk(trips)) == 3, trips


CASES = [a_trip_takes_whole_registers, an_f32_sum_is_a_partial_sum_a_part, a_loop_in_a_trip_carries_its_sum_in_parts]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", repr(e))
    sys.exit(1 if failed else 0)
