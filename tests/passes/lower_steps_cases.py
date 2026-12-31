"""tpu-lower-step (a vector.step that fits a register group becomes vid.v, in a loop as out of one); exits 0 iff every
case holds."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from mlir.dialects import arith, llvm, vector  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_step  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()
T = machine.subtarget()
VLEN = T.vlen_bits
E = VLEN // 32


def _module(body, globals_=""):
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        return ctx, ir.Module.parse("module {\n" + globals_ + "\n  func.func @f(%x: f32) {\n" + body
                                    + "\n    return\n  }\n}")


def _steps(n, looped=False):
    use = f"""    %s = vector.step : vector<{n}xindex>
    %c = arith.index_cast %s : vector<{n}xindex> to vector<{n}xi32>
    "test.use"(%c) : (vector<{n}xi32>) -> ()"""
    ctx, m = _module(f"    affine.for %i = 0 to 4 {{\n{use}\n    }}" if looped else use)
    with ctx, ir.Location.unknown():
        lower_step.run(m, subtarget=T)
        return m, [o for o in walk(m.operation)]


def a_power_of_two_step_is_vid_at_its_casts_width():
    m, ops = _steps(E)
    vids = [o for o in ops if isinstance(o.opview, llvm.CallIntrinsicOp)
            and ir.StringAttr(o.attributes["intrin"]).value == "llvm.riscv.vid"]
    left = [o for o in ops if isinstance(o.opview, (vector.StepOp, arith.IndexCastOp))]
    assert len(vids) == 1 and not left, left
    assert ir.VectorType(ir.VectorType(vids[0].results[0].type)).element_type == ir.IntegerType.get_signless(
        32, context=m.context), str(vids[0].results[0].type)


def a_step_inside_a_loop_is_vid_in_the_loop():
    _, ops = _steps(E, looped=True)
    loop = next(o for o in ops if o.operation.name == "affine.for")
    inside = [o for o in walk(loop.operation) if isinstance(o.opview, llvm.CallIntrinsicOp)]
    assert len(inside) == 1 and not [o for o in ops if isinstance(o.opview, vector.StepOp)], inside


def a_step_of_no_power_of_two_length_is_the_first_elements_of_vid():
    n = E + E // 2
    _, ops = _steps(n)
    vids = [o for o in ops if isinstance(o.opview, llvm.CallIntrinsicOp)
            and ir.StringAttr(o.attributes["intrin"]).value == "llvm.riscv.vid"]
    use = next(o for o in ops if o.name == "test.use")
    assert len(vids) == 1 and not [o for o in ops if isinstance(o.opview, vector.StepOp)], vids
    assert ir.VectorType(use.operands[0].type).shape == [n], str(use.operands[0].type)


def a_step_wider_than_one_lmul_8_group_stays():
    """Breaks if vid.v is built past the widest register group (LMUL 16 is no instruction's)."""
    _, ops = _steps(2 * E * machine.ISA_MAX_LMUL)
    assert any(isinstance(o.opview, vector.StepOp) for o in ops)


CASES = [a_power_of_two_step_is_vid_at_its_casts_width,
         a_step_inside_a_loop_is_vid_in_the_loop,
         a_step_of_no_power_of_two_length_is_the_first_elements_of_vid,
         a_step_wider_than_one_lmul_8_group_stays]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
