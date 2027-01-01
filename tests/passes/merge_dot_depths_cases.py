"""merge_dot_depths: dots that add into one C over few K go side by side on the lanes, as many as the machine is done
with soonest, where their weights follow each other and the copies of their inputs fit.
    python3 tests/passes/merge_dot_depths_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import merge_dot_depths  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import DOT_OP, walk  # noqa: E402


def _depths(count, k, m=3072, step=None, held=0):
    """The K of the dots that `count` bf16 dots of K `k` become, in program order: the inputs of dot t `m` rows from t
    on of one buffer, its weights `k` rows from t * `step` (`k` unsaid) of another, beside C and `held` KB a lane."""
    step, rows = step or k, m + count
    dots = "".join(f"""
    %x{t} = memref.reinterpret_cast %x to offset: [{t}], sizes: [{k}, {m}], strides: [{rows}, 1]
      : memref<{k}x{rows}xbf16, 1> to memref<{k}x{m}xbf16, strided<[{rows}, 1], offset: {t}>, 1>
    %w{t} = memref.reinterpret_cast %w to offset: [{t * step}], sizes: [128, {k}], strides: [{count * step}, 1]
      : memref<128x{count * step}xbf16, 1> to memref<128x{k}xbf16, strided<[{count * step}, 1], offset: {t * step}>, 1>
    "pytorchsim.dot"(%x{t}, %w{t}, %c) <{{indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
      affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (n, m)>]}}> : (
      memref<{k}x{m}xbf16, strided<[{rows}, 1], offset: {t}>, 1>,
      memref<128x{k}xbf16, strided<[{count * step}, 1], offset: {t * step}>, 1>, memref<128x{m}xf32, 1>) -> ()"""
                   for t in range(count))
    module = ir.Module.parse(f"""module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  func.func @f(%x: memref<{k}x{rows}xbf16, 1>, %w: memref<128x{count * step}xbf16, 1>) {{
    %c = memref.alloc() : memref<128x{m}xf32, 1>
    %held = memref.alloc() : memref<128x{held * 1024}xi8, 1>{dots}
    return
  }}
}}""")
    merge_dot_depths.run(module, subtarget=_target.load("tpuv6e"))
    assert module.operation.verify()
    return [ir.MemRefType(o.operands[0].type).shape[0] for o in walk(module.operation) if o.name == DOT_OP]


def as_many_go_side_by_side_as_the_units_are_done_with_soonest():
    """A panel is two K tiles, and the unit takes one in the cycles a copy of its inputs crosses the lanes. Nine dots of
    64 are five panels, or three and one copy, the odd dot first, its panel read without the copy. Seven are four, or
    two and one. Seventeen of 32 are nine, or five and one copy, or three and two. Two are one panel as they are."""
    assert _depths(9, 64) == [64, 128, 128, 128, 128], _depths(9, 64)
    assert _depths(7, 64) == [128, 128, 128, 64], _depths(7, 64)
    assert _depths(17, 32) == [96] * 5 + [64], _depths(17, 32)
    assert _depths(2, 64) == [64, 64], _depths(2, 64)


def dots_stay_apart_whose_weights_are():
    """Weights 64 rows of each 72: side by side, the dots' would hold the rows between."""
    assert _depths(9, 64, step=72) == [64] * 9, _depths(9, 64, step=72)


def _depths_from(first, last):
    """The K of the dots that nine bf16 dots of K 64 become, whose inputs are rows of one buffer from the row `first`
    on, those of the last from `last`, both values known only at run time."""
    dots = "".join(f"""
    %v{t} = "pytorchsim.padded_view"(%{"b" if t == 8 else "a"}) <{{starts = array<i64: {t}>, strides = array<i64: 1>,
      bounds = array<i64: 0, 3072>}}>
      : (memref<64x3080xbf16, strided<[6160, 1], offset: ?>, 1>) -> memref<64x3072xbf16, 1>
    %w{t} = memref.reinterpret_cast %w to offset: [{t * 64}], sizes: [128, 64], strides: [576, 1]
      : memref<128x576xbf16, 1> to memref<128x64xbf16, strided<[576, 1], offset: {t * 64}>, 1>
    "pytorchsim.dot"(%v{t}, %w{t}, %c) <{{indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
      affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (n, m)>]}}> : (memref<64x3072xbf16, 1>,
      memref<128x64xbf16, strided<[576, 1], offset: {t * 64}>, 1>, memref<128x3072xf32, 1>) -> ()"""
                   for t in range(9))
    module = ir.Module.parse(f"""module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  func.func @f(%x: memref<64x6160xbf16, 1>, %w: memref<128x576xbf16, 1>, %p: index, %q: index) {{
    %a = memref.reinterpret_cast %x to offset: [%{first}], sizes: [64, 3080], strides: [6160, 1]
      : memref<64x6160xbf16, 1> to memref<64x3080xbf16, strided<[6160, 1], offset: ?>, 1>
    %b = memref.reinterpret_cast %x to offset: [%{last}], sizes: [64, 3080], strides: [6160, 1]
      : memref<64x6160xbf16, 1> to memref<64x3080xbf16, strided<[6160, 1], offset: ?>, 1>
    %c = memref.alloc() : memref<128x3072xf32, 1>{dots}
    return
  }}
}}""")
    merge_dot_depths.run(module, subtarget=_target.load("tpuv6e"))
    assert module.operation.verify()
    return [ir.MemRefType(o.operands[0].type).shape[0] for o in walk(module.operation) if o.name == DOT_OP]


def dots_go_side_by_side_from_a_row_known_only_at_run_time():
    """Nine dots as above, their inputs from a program's own row on. One whose inputs start elsewhere keeps all
    apart."""
    assert _depths_from("p", "p") == [64, 128, 128, 128, 128], _depths_from("p", "p")
    assert _depths_from("p", "q") == [64] * 9, _depths_from("p", "q")


def dots_stay_apart_where_the_copy_does_not_fit():
    """A copy is 6 KB a lane, C 12, and a kernel may claim 512. Breaks if the pass makes a kernel over it of one
    under."""
    assert _depths(9, 64, held=488)[1:] == [128] * 4, _depths(9, 64, held=488)
    assert _depths(9, 64, held=498) == [64] * 9, _depths(9, 64, held=498)


CASES = [as_many_go_side_by_side_as_the_units_are_done_with_soonest, dots_stay_apart_whose_weights_are,
         dots_go_side_by_side_from_a_row_known_only_at_run_time, dots_stay_apart_where_the_copy_does_not_fit]


def main():
    failed = 0
    for case in CASES:
        try:
            with ir.Context(), ir.Location.unknown():
                case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:600]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
