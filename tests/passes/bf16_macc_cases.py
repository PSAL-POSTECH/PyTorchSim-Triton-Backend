"""pytorchsim_tpu.bf16.macc, Zvfbfwma's vfwmaccbf16: the instruction the op is written as, the sums that become it
(generic_sched.fuse_products: those that go on in bf16 alone), and what the core's clock takes it for. What it computes
is the kernel case ops_bf16_products_added's.
    python3 tests/passes/bf16_macc_cases.py        exit 0 iff every case holds"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import to_vcix  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import fuse_products, scheduler  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, producer, walk  # noqa: E402

MACC = "pytorchsim_tpu.bf16.macc"
PRODUCT = "    %p = arith.mulf %af, %bf : F\n"
SUM = PRODUCT + "    %s = arith.addf %x, %p : F\n"


def _fused(body, isa=("zvfbfwma",), n=32):
    """The module of `body` after the pass, F and H the vectors of `n` f32 and bf16: %x is f32, %a and %b are bf16, %af
    and %bf these two widened; @f32 and @bf16 store."""
    text = f"""module {{
  func.func private @f32(F)
  func.func private @bf16(H)
  func.func @f(%x: F, %a: H, %b: H) {{
    %af = arith.extf %a : H to F
    %bf = arith.extf %b : H to F
{body}
    return
  }}
}}
"""
    m = ir.Module.parse(text.replace("F", f"vector<{n}xf32>").replace("H", f"vector<{n}xbf16>"))
    fuse_products.run(m, types.SimpleNamespace(isa=list(isa), vlen_bits=256, max_lmul=8))
    assert m.operation.verify()
    return m


def _stored(v, rounded=True):
    """The f32 `v` stored rounded to bf16, or as it is."""
    if not rounded:
        return f"    call @f32({v}) : (F) -> ()\n"
    return f"    {v}h = arith.truncf {v} : F to H\n    call @bf16({v}h) : (H) -> ()\n"


def _by_f16(v):
    """The f32 `v` rounded to f16 and widened again, `v`w."""
    return f"    {v}g = arith.truncf {v} : F to vector<32xf16>\n    {v}w = arith.extf {v}g : vector<32xf16> to F\n"


def _named(m, *names):
    return [o for o in walk(m.operation) if o.name in names]


def _what(v):
    """An argument of the function by its name, any other value by the op that makes it."""
    return producer(v).name if producer(v) is not None else ("%x", "%a", "%b")[v.arg_number]


def _operands(m):
    """What each multiply-accumulate reads: (start, a, b)."""
    return [tuple(map(_what, o.operands)) for o in _named(m, MACC)]


def _is_left(m):
    """Whether the module has its product and its sum still, and no multiply-accumulate."""
    return not _named(m, MACC) and _named(m, "arith.mulf") and _named(m, "arith.addf", "arith.subf")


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


def a_product_whose_sum_is_rounded_is_one_instruction():
    """Breaks if a factor is still widened, or changes places with the start value, whichever term the product is."""
    for total in (SUM, SUM.replace("%x, %p", "%p, %x")):
        m = _fused(total + _stored("%s"))
        assert _operands(m) == [("%x", "%a", "%b")] and not _named(m, "arith.extf", "arith.mulf", "arith.addf"), m


def a_sum_stored_as_f32_is_left():
    """Breaks if a sum that stays f32 is made the instruction, one that one reader rounds and another does not, or one
    that is rounded to f16."""
    assert _is_left(_fused(SUM + _stored("%s", rounded=False)))
    assert _is_left(_fused(SUM + _stored("%s") + _stored("%s", rounded=False)))
    assert _is_left(_fused(SUM + _by_f16("%s") + _stored("%sw", rounded=False)))


def a_sum_of_two_products_is_two_instructions():
    """Breaks if the first sum, which the second reads, is taken for one that stays f32, or is made the instruction
    though the second is stored as f32."""
    total = SUM + "    %q = arith.mulf %af, %af : F\n    %t = arith.addf %s, %q : F\n"
    m = _fused(total + _stored("%t"))
    assert _operands(m) == [("%x", "%a", "%b"), (MACC, "%a", "%a")], m
    assert not _named(m, "arith.extf", "arith.mulf", "arith.addf"), m
    assert _is_left(_fused(total + _stored("%t", rounded=False)))


def a_sum_a_loop_carries_as_f32_is_left():
    """Breaks if a sum the loop's next trip reads in f32 is made the instruction because the last one is rounded."""
    f32 = """    %t = affine.for %i = 0 to 4 iter_args(%acc = %x) -> (F) {
      %p = arith.mulf %af, %bf : F
      %s = arith.addf %acc, %p : F
      affine.yield %s : F
    }
"""
    assert _is_left(_fused(f32 + _stored("%t")))
    bf16 = """    %t = affine.for %i = 0 to 4 iter_args(%acc = %a) -> (H) {
      %w = arith.extf %acc : H to F
      %p = arith.mulf %af, %bf : F
      %s = arith.addf %w, %p : F
      %r = arith.truncf %s : F to H
      affine.yield %r : H
    }
    call @bf16(%t) : (H) -> ()
"""
    assert _operands(_fused(bf16)) == [("arith.extf", "%a", "%b")]


def what_the_instruction_does_not_save_or_say_is_left():
    """Breaks if a product goes that another op reads, is taken away from the start value (RISC-V has no such form), or
    has a factor that is no bf16 value."""
    assert _is_left(_fused(SUM + _stored("%s") + _stored("%p")))
    assert _is_left(_fused(SUM.replace("addf", "subf") + _stored("%s")))
    assert _is_left(_fused(SUM.replace("%af, %bf", "%x, %bf") + _stored("%s")))
    assert _is_left(_fused(_by_f16("%x") + SUM.replace("%af, %bf", "%xw, %bf") + _stored("%s")))


def a_widened_value_read_elsewhere_stays():
    """Breaks if the widening of a factor goes that is the start value too."""
    m = _fused(SUM.replace("%x, %p", "%af, %p") + _stored("%s"))
    assert _operands(m) == [("arith.extf", "%a", "%b")] and len(_named(m, "arith.extf")) == 1, m


def a_sum_wider_than_a_register_group_is_left():
    """Breaks if a sum on more than eight registers is made the instruction: llc cuts a sum in two, and not a call."""
    assert _named(_fused(SUM + _stored("%s"), n=64), MACC) and _is_left(_fused(SUM + _stored("%s"), n=128))


def a_machine_without_the_extension_keeps_every_sum():
    """Breaks if the instruction is made for a machine whose isa does not name it."""
    assert _is_left(_fused(SUM + _stored("%s"), isa=("zfbfmin", "zvfbfmin")))


def the_clock_counts_the_registers_of_the_sum():
    """Breaks if the core's clock takes a micro-op a register of the bf16 factors, the vector configuration of the f32
    sum, or another latency than a multiply's."""
    m = _fused(SUM + _stored("%s"))
    op, = _named(m, MACC)
    subtarget = machine.subtarget()
    scheduler.load_units(scheduler.machine_units(subtarget.accel))
    sched = scheduler.Sched(subtarget, {"models": []})
    sched.resolve_core()
    assert sched.slot_class(op) == "valu" and sched.micro_ops(op) == 32 * 32 // subtarget.vlen_bits
    assert sched.vtype(op) == (16, 32 * 16 // subtarget.vlen_bits, 32), sched.vtype(op)
    assert scheduler.op_class(MACC, True) == scheduler.op_class("arith.mulf", True)


CASES = [the_op_is_vfwmaccbf16_over_its_elements,
         a_product_whose_sum_is_rounded_is_one_instruction,
         a_sum_stored_as_f32_is_left,
         a_sum_of_two_products_is_two_instructions,
         a_sum_a_loop_carries_as_f32_is_left,
         what_the_instruction_does_not_save_or_say_is_left,
         a_widened_value_read_elsewhere_stays,
         a_sum_wider_than_a_register_group_is_left,
         a_machine_without_the_extension_keeps_every_sum,
         the_clock_counts_the_registers_of_the_sum]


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
