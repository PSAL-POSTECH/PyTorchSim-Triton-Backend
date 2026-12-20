"""Which math a vector unit has is its lowering's to say: shared passes neither list nor choose by it,
a math op stays a pytorchsim.math op until the target's PASSES, which lower it onto a unit or back to
the standard op, and what is left after it is refused by name. python3 tests/passes/math_late_cases.py        exit 0 iff every case holds"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math as v6_vf  # noqa: E402
from pytorchsim_triton_compiler.support import math_ops
from pytorchsim_triton_compiler.support.math_ops import unlowered_math
from pytorchsim_triton_compiler.pipeline.common import verify_lowered_ops
from pytorchsim_triton_compiler.support.ir_utils import ops_held
from pytorchsim_triton_compiler.pipeline.target_independent import expand_unsupported_ops

_EXP = "mechanism/ops/ops_exp_on_the_eup.py"

_COMPILE = r"""
import copy, json, os, sys, tempfile
sys.path.insert(0, sys.argv[1])
from pytorchsim_triton_compiler import cli
from pytorchsim_triton_compiler.contract import machine
from pytorchsim_triton_compiler.contract import failure
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math
from pytorchsim_triton_compiler.support.ir_utils import ops_held
from mlir.ir import Context, Module
t = copy.copy(machine.subtarget())
lower_math.SFU_FUNCTIONS.pop(sys.argv[3])
machine._LAZY["SUBTARGET"] = t
d = tempfile.mkdtemp()
got = {"target-independent": cli.main([sys.argv[2], "--workdir", d, "--to", "target-independent"])}
ctx = Context()
ctx.allow_unregistered_dialects = True
with ctx, open(os.path.join(d, "2-target-independent.mlir")) as f:
    got["math"] = sorted(n for n in ops_held(Module.parse(f.read())) if "math." in n)
cli.main([sys.argv[2], "--workdir", d, "--from", "target-specific", "--to", "target-specific"])
failed = failure.read(d)
if failed:
    got["refused"] = failed["message"]
print("COMPILED " + json.dumps(got))
"""


def _compile(kernel, how):
    """transform, then TO_CUSTOM, of `kernel` on the subtarget with one math op taken out of the SFU's
    table."""
    out = subprocess.run([sys.executable, "-c", _COMPILE, ROOT,
                          os.path.join(ROOT, "tests", "cases", *kernel.split("/")), how],
                         capture_output=True, text=True)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("COMPILED ")), None)
    assert line, out.stdout[-2000:] + out.stderr[-2000:]
    return json.loads(line[9:])


def shared_code_names_no_function_of_a_vector_unit():
    assert not hasattr(math_ops, "VCIX_MATH") and not hasattr(math_ops, "NATIVE_MATH")
    assert not any(o.startswith("math.") for o in verify_lowered_ops.FORBIDS)
    assert set(v6_vf.SFU_FUNCTIONS) <= set(v6_vf.FORBIDS) <= set(v6_vf.MARKERS)
    assert set(v6_vf.SFU_FUNCTIONS) <= set(verify_lowered_ops.FORBIDS)
    assert unlowered_math(v6_vf.SFU_FUNCTIONS) == []
    assert unlowered_math(math_ops.STANDARD) == []
    assert unlowered_math(math_ops.RVV_MATH) == []


def convert_unsupported_ops_derives_what_derive_builds_and_leaves_the_rest():
    toolchain.ensure_bindings()
    from mlir.ir import Context, Location, Module
    src = """func.func @f(%a: tensor<8xf32>) -> (tensor<8xi1>, tensor<8xf32>, tensor<8xf32>) {
      %0 = math.isfinite %a : tensor<8xf32>
      %1 = math.exp %a : tensor<8xf32>
      %2 = math.log2 %a : tensor<8xf32>
      return %0, %1, %2 : tensor<8xi1>, tensor<8xf32>, tensor<8xf32>
    }"""
    with Context() as ctx, Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = Module.parse(src)
        expand_unsupported_ops.run(m)
        names = ops_held(m)
    assert "math.isfinite" in names and "pytorchsim.math.exp" in names and "math.exp" not in names, names
    assert "math.log2" not in names and "pytorchsim.math.log" in names, names


def an_sfu_without_a_function_leaves_it_to_be_refused_naming_its_lowering():
    got = _compile(_EXP, math_ops.FUNCTIONS["math.exp"])
    assert got["target-independent"] == 0 and got["math"] == ["pytorchsim.math.exp"], got
    said = got.get("refused", "")
    assert "math.exp" in said and "PASSES" in said, got
    assert "do not lower it" in said, said


def a_remainder_the_isa_has_no_instruction_for_is_refused_by_name():
    """Breaks if arith.remf leaves RVV_NO_INSTRUCTION: llc then makes each element a fmodf call and the
    compile dies in ld, naming nothing."""
    assert unlowered_math(["arith.remf", "arith.addf", "math.absf", "math.exp"]) == ["arith.remf", "math.exp"]


CASES = [shared_code_names_no_function_of_a_vector_unit,
         convert_unsupported_ops_derives_what_derive_builds_and_leaves_the_rest,
         an_sfu_without_a_function_leaves_it_to_be_refused_naming_its_lowering,
         a_remainder_the_isa_has_no_instruction_for_is_refused_by_name]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", type(e).__name__, e)
    sys.exit(1 if failed else 0)
