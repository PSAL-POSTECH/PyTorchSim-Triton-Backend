"""A vector load that reads the same elements every trip of its loop moves before it, with the elementwise ops that
take only such values (tpu-hoist-invariant-loads): a row's scale is read once a row, where lower-dot takes it.
    python3 tests/passes/hoist_invariant_loads_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import hoist_invariant_loads  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

_MOD = """
func.func @f(%x: memref<128x64xf32, 1>, %s: memref<128x1xf32, 1>, %o: memref<128x64xf32, 1>) {{
  affine.for %l = 0 to 128 {{
    affine.for %r = 0 to {trips} step 32 {{
      %a = affine.vector_load %x[%l, %r] : memref<128x64xf32, 1>, vector<32xf32>
      %b = affine.vector_load {read} : memref<128x{of}xf32, 1>, vector<1xf32>
      %c = math.absf %b : vector<1xf32>
      %e = vector.extract %c[0] : f32 from vector<1xf32>
      %w = vector.broadcast %e : f32 to vector<32xf32>
      %m = arith.mulf %a, %w : vector<32xf32>
      affine.vector_store %m, {into}[%l, %r] : memref<128x64xf32, 1>, vector<32xf32>
    }}
  }}
  return
}}"""


def _depths(read="%s[%l, 0]", of=1, into="%o", trips=64):
    """{the op: how many loops hold it after the pass} of the loads, the abs and the product."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = ir.Module.parse(_MOD.format(read=read, of=of, into=into, trips=trips))
        hoist_invariant_loads.run(m)
        assert m.operation.verify()
        out = {}
        for o in walk(m.operation):
            if o.name in ("affine.vector_load", "math.absf", "arith.mulf"):
                depth, at = 0, o.parent
                while at.name == "affine.for":
                    depth, at = depth + 1, at.parent
                wide = ir.VectorType(o.results[0].type).shape[0]
                out[o.name.split(".")[1] + str(wide)] = depth
        return out


def a_value_of_the_row_is_read_once_a_row():
    """Breaks if the scale stays in the loop over the row, read again every trip."""
    assert _depths() == {"vector_load32": 2, "vector_load1": 1, "absf1": 1, "mulf32": 2}, _depths()


def a_load_that_moves_with_the_loop_stays():
    got = _depths(read="%x[%l, %r]", of=64)
    assert got["vector_load1"] == 2 and got["absf1"] == 2, got


def a_load_of_what_the_loop_writes_stays():
    """Breaks if a buffer the loop stores to is read once, before the stores."""
    got = _depths(read="%x[%l, 0]", of=64, into="%x")
    assert got["vector_load1"] == 2 and got["absf1"] == 2, got


def a_loop_that_never_runs_keeps_its_loads():
    """Breaks if a load that ran no time runs once."""
    assert _depths(trips=0)["vector_load1"] == 2, _depths(trips=0)


CASES = [a_value_of_the_row_is_read_once_a_row, a_load_that_moves_with_the_loop_stays,
         a_load_of_what_the_loop_writes_stays, a_loop_that_never_runs_keeps_its_loads]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:400]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
