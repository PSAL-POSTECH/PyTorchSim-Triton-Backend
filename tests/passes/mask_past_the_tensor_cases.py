"""An element-masked load whose tile runs past its tensor's last element ends there (resolve_masks): from the first
element its window reads, a mask's low corner counted, at every program where the start is one address over the grid.
    python3 tests/passes/mask_past_the_tensor_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_independent import resolve_masks  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import int_array, walk  # noqa: E402

_MOD = """
func.func @f(%x: memref<*xf32>, %m: memref<64x128xi1>) {{
  %z = arith.constant 0.0 : f32
  %c = arith.constant {start} : index
  %step = arith.constant 8192 : index
  %p = "pytorchsim.program_id"() <{{axis = 0 : i32}}> : () -> i32
  %i = arith.index_cast %p : i32 to index
  %b = arith.muli %i, %step : index
  %at = arith.addi %b, %c : index
  %q = builtin.unrealized_conversion_cast %x : memref<*xf32> to !tt.ptr<f32>
  %t = "tts.make_tptr"(%q, %at) <{{operandSegmentSizes = array<i32: 1, 0, 0, 0, 1, 0>, order = array<i32>,
      sizes = array<i64: 64, 128>, static_offsets = array<i64: 0, 0>, static_shape = array<i64: 0, 0>,
      static_strides = array<i64: 128, 1>}}> : (!tt.ptr<f32>, index) -> memref<64x128xf32>
  %r = "tts.load"(%t, %z, %m) <{{operandSegmentSizes = array<i32: 1, 0, 0, 1, 1>,
      static_mask_dims = array<i64: {rows}, 128>{lows}}}>
      : (memref<64x128xf32>, f32, memref<64x128xi1>) -> memref<64x128xf32>
  return
}}
"""


def _ends(rows, grid, start=0, low=0):
    """The ends of the load's window over a tensor of `rows` rows of 128, on a grid of `grid` programs."""
    lows = f", static_mask_lows = array<i64: {low}, 0>" if low else ""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(_MOD.format(start=start, rows=64 - low, lows=lows))
        resolve_masks._rewrite_subviews_into_their_tensors(module, {0: rows * 128}, (grid, 1, 1))
        load = next(o for o in walk(module.operation) if o.name == "tts.load")
        dims = int_array(load.attributes["static_mask_dims"])
        return [low + dims[0], dims[1]]


def a_window_of_one_program_ends_at_the_tensor():
    """Breaks if a start read from the program id, 0 on a grid of one, is taken for one that moves."""
    assert _ends(rows=40, grid=1) == [40, 128], _ends(rows=40, grid=1)


def a_window_that_starts_before_the_tensor_ends_at_it_from_its_low_corner():
    """Three rows of pad above the image, masked off: rows 3 .. 42 hold its 40."""
    assert _ends(rows=40, grid=1, start=-3 * 128, low=3) == [43, 128], _ends(rows=40, grid=1, start=-3 * 128, low=3)


def a_window_whose_start_moves_with_the_program_is_left():
    assert _ends(rows=100, grid=2) == [64, 128], _ends(rows=100, grid=2)


def a_window_inside_the_tensor_is_left():
    assert _ends(rows=64, grid=1) == [64, 128], _ends(rows=64, grid=1)


def a_window_that_reads_before_the_tensor_is_left():
    """The window's own first element is before the tensor: no end makes it one inside it."""
    assert _ends(rows=40, grid=1, start=-3 * 128) == [64, 128], _ends(rows=40, grid=1, start=-3 * 128)


CASES = [a_window_of_one_program_ends_at_the_tensor,
         a_window_that_starts_before_the_tensor_ends_at_it_from_its_low_corner,
         a_window_whose_start_moves_with_the_program_is_left, a_window_inside_the_tensor_is_left,
         a_window_that_reads_before_the_tensor_is_left]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
