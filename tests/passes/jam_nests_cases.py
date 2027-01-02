"""schedule_unit_instructions makes as many trips of a loop around one other as the matrix units take registers at once
one trip of the loop inside, where the trips read the same registers there; not where they read what the nest writes,
nor where two trips may write one place, nor where they share no read. Trips left over stay a nest of their own.
    python3 tests/passes/jam_nests_cases.py        exit 0 iff every case holds"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions as svs  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.lower_dot import UNITS_KEY  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import trip_count, walk  # noqa: E402

pytorchsim.register()

SCALE = "affine.vector_load %s[0, %j] : memref<1x64xf32, 1>, vector<8xf32>"
OWN = "affine.vector_load %x[%i, %j] : memref<32x64xf32, 1>, vector<8xf32>"
ROW = "affine.vector_store %p, %y[%i, %j] : memref<32x64xf32, 1>, vector<8xf32>"


def _nest(rows, scale=SCALE, store=ROW):
    """The loops' trips, outer first, after _jam_nests on a machine of two matrix units, and how often a trip of each
    inner loop reads %s."""
    text = f'''func.func @f() {{
  %s = memref.alloc() : memref<1x64xf32, 1>
  %x = memref.alloc() : memref<32x64xf32, 1>
  %y = memref.alloc() : memref<32x64xf32, 1>
  affine.for %i = 0 to {rows} {{
    affine.for %j = 0 to 64 step 8 {{
      %a = {OWN}
      %b = {scale}
      %p = arith.mulf %a, %b : vector<8xf32>
      {store}
    }}
  }}
  return
}}'''
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(text)
        svs._jam_nests(module, SimpleNamespace(cp={UNITS_KEY: 2}))
        assert module.operation.verify()
        assert "pytorchsim.jammed" not in str(module)
        loops = [o for o in walk(module.operation) if o.name == "affine.for"]
        return [trip_count(o) for o in loops], str(module).count("arith.mulf")


CASES = {
    "four trips are one": (_nest, (32,), ([8, 8], 4)),
    "trips left over stay a nest": (_nest, (30,), ([7, 8, 2, 8], 5)),
    "fewer trips than that are one": (_nest, (3,), ([8], 3)),
    "no read is shared": (_nest, (32, OWN), ([32, 8], 1)),
    "what is written is read": (_nest, (32, SCALE.replace("%s[0, %j] : memref<1x", "%y[0, %j] : memref<32x")),
                                ([32, 8], 1)),
    "two trips may write one place": (_nest, (32, SCALE, ROW.replace("[%i, %j]", "[0, %j]")), ([32, 8], 1)),
}


if __name__ == "__main__":
    bad = 0
    for name, (check, args, want) in CASES.items():
        got = check(*args)
        bad += got != want
        print("PASS" if got == want else f"FAIL got {got}, want {want}", name)
    sys.exit(bool(bad))
