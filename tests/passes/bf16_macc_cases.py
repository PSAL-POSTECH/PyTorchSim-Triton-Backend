"""pytorchsim_tpu.bf16.macc, Zvfbfwma's vfwmaccbf16: the instruction the op is written as.
    python3 tests/passes/bf16_macc_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import to_vcix  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, producer, walk  # noqa: E402

MACC = "pytorchsim_tpu.bf16.macc"


def _named(m, *names):
    return [o for o in walk(m.operation) if o.name in names]


def _what(v):
    """An argument of the function by its name, any other value by the op that makes it."""
    return producer(v).name if producer(v) is not None else ("%x", "%a", "%b")[v.arg_number]


def the_op_is_vfwmaccbf16_over_its_elements():
    """Breaks if an operand changes places, the elements or the rounding mode are said wrong, or a register group is
    filled up with work past elements that are no power of two."""
    m = ir.Module.parse(f"""
func.func @f(%x: vector<24xf32>, %a: vector<24xbf16>, %b: vector<24xbf16>) -> vector<24xf32> {{
  %y = "{MACC}"(%x, %a, %b) : (vector<24xf32>, vector<24xbf16>, vector<24xbf16>) -> vector<24xf32>
  return %y : vector<24xf32>
}}""")
    to_vcix.run(m)
    assert m.operation.verify()
    call, = _named(m, "llvm.call_intrinsic")
    assert ir.StringAttr(call.attributes["intrin"]).value == "llvm.riscv.vfwmaccbf16", m
    groups = [producer(v) for v in list(call.operands)[:3]]
    assert [str(g.results[0].type) for g in groups] == ["vector<[8]xf32>", "vector<[8]xbf16>", "vector<[8]xbf16>"], m
    padded = [producer(g.operands[1]) for g in groups]
    assert [_what(p.operands[0]) for p in padded] == ["%x", "%a", "%b"], m
    assert all(list(ir.DenseI32ArrayAttr(p.attributes["mask"])) == [*range(24), *[-1] * 8] for p in padded), m
    assert [const_int(v) for v in list(call.operands)[3:]] == [7, 24, 3], m      # frm, the elements, the policy


CASES = [the_op_is_vfwmaccbf16_over_its_elements]


def main():
    pytorchsim.register()
    failed = 0
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = False
        for case in CASES:
            try:
                case()
                print(f"PASS  {case.__name__}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:600]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
