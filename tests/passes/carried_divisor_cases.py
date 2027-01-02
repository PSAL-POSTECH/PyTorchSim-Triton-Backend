"""What divisor makes of a value a loop carries through a division.
    python3 tests/passes/carried_divisor_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent.materialize_layouts import divisor  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402


def _carried(body):
    """divisor of the value a loop carries from 6, each trip's by `body` of %v."""
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(f"""
func.func @f() {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c6 = arith.constant 6 : index
  %c8 = arith.constant 8 : index
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%v = %c6) -> (index) {{
    {body}
    scf.yield %n : index
  }}
  return
}}""")
        loop = next(iter(walk(m.operation, "scf.for")))
        return divisor(loop.regions[0].blocks[0].arguments[1])


def a_quotient_of_it_keeps_no_factor():
    """6, then 3."""
    got = _carried("%s = arith.addi %v, %c8 : index\n    %n = arith.divui %s, %c4 : index")
    assert got == 1, got


def a_sum_of_it_keeps_the_factor():
    got = _carried("%n = arith.addi %v, %c8 : index")
    assert got == 2, got


if __name__ == "__main__":
    for name, case in list(globals().items()):
        if callable(case) and case.__module__ == __name__ and not name.startswith("_"):
            case()
            print("ok", name)
