"""The programs a kernel's masks leave alive (liveness.grid_bound), read from its loads and stores: a load masked
element by element, whose mask says nothing of the program, asks no bound where every store has one.
    python3 tests/passes/grid_bound_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.support.liveness import grid_bound  # noqa: E402

GRID = (8, 1, 1)
DYN = -(1 << 63)

_MOD = """
func.func @f(%x: memref<100x128xf32>, %y: memref<100x128xf32>, %v: memref<64x128xf32>, %m: memref<64x128xi1>) {{
  %z = arith.constant 0.0 : f32
  %c128 = arith.constant 128 : index
  %step = arith.constant {step} : index
  %rows = arith.constant {rows} : index
  %c = arith.constant {per_row} : index
  %p = "pytorchsim.program_id"() <{{axis = 0 : i32}}> : () -> i32
  %i = arith.index_cast %p : i32 to index
  %b = arith.muli %i, %step : index
  %e = arith.addi %b, %step : index
  %t = arith.minsi %e, %rows : index
  %u = arith.maxsi %t, %b : index
  %n = arith.subi %u, %b : index
  %live = arith.divsi %n, %c : index
  %px = "tts.make_tptr"(%x, %b) : (memref<100x128xf32>, index) -> memref<64x128xf32>
  %py = "tts.make_tptr"(%y, {to}) : (memref<100x128xf32>, index) -> memref<64x128xf32>
  {load}
  {store}
  return
}}
"""

BY_ELEMENT = (""""tts.load"(%px, %z, %m) <{operandSegmentSizes = array<i32: 1, 0, 0, 1, 1>,
      static_mask_dims = array<i64: 64, 128>}> : (memref<64x128xf32>, f32, memref<64x128xi1>) -> memref<64x128xf32>""")
WHOLE = (""""tts.load"(%px) <{operandSegmentSizes = array<i32: 1, 0, 0, 0, 0>,
      static_mask_dims = array<i64: 64, 128>}> : (memref<64x128xf32>) -> memref<64x128xf32>""")
GATHERED = f"""%r = tensor.from_elements %p : tensor<1xi32>
  %g = "tts.make_gather_scatter_tptr"(%y, %r, %m) <{{gather_scatter_dim = 0 : i32,
      operandSegmentSizes = array<i32: 1, 1, 0, 0, 0, 1, 0>, sizes = array<i64: 64, 128>,
      static_offsets = array<i64: 0, 0>, static_shape = array<i64: 0, 0>, static_strides = array<i64: 1, 1>}}>
      : (memref<100x128xf32>, tensor<1xi32>, memref<64x128xi1>) -> memref<64x128xf32>
  "tts.store"(%g, %v) <{{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>,
      static_mask_dims = array<i64: 0, 128>}}> : (memref<64x128xf32>, memref<64x128xf32>) -> ()"""
CUT = f""""tts.store"(%py, %v, %live) <{{operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>,
      static_mask_dims = array<i64: {DYN}, 128>}}> : (memref<64x128xf32>, memref<64x128xf32>, index) -> ()"""
KEPT = """"tts.store"(%py, %v) <{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>,
      static_mask_dims = array<i64: 64, 128>}> : (memref<64x128xf32>, memref<64x128xf32>) -> ()"""


def _bound(load, store, to="%b", step=64, rows=100, per_row=1):
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(_MOD.format(load=load, store=store, to=to, step=step, rows=rows, per_row=per_row))
        return grid_bound(module, GRID)[0]


def a_load_masked_by_element_asks_no_bound_where_the_store_has_one():
    """Breaks if the load keeps the launch's grid: past the store's last row nothing uses what it reads."""
    assert _bound(BY_ELEMENT, CUT) == 2, _bound(BY_ELEMENT, CUT)


def a_store_with_no_bound_keeps_the_launch_grid():
    assert _bound(BY_ELEMENT, KEPT) == 8, _bound(BY_ELEMENT, KEPT)


def a_store_every_program_makes_at_one_place_keeps_the_launch_grid():
    """Breaks if the load is let go where a store does not move with the program: its value is still used."""
    assert _bound(BY_ELEMENT, CUT + "\n  " + KEPT.replace("%py", "%v")) == 8


def an_unmasked_load_keeps_the_launch_grid():
    """Its address moves with the program and no mask cuts it, so every program reads it."""
    assert _bound(WHOLE, CUT) == 8, _bound(WHOLE, CUT)


def a_store_whose_row_mask_its_pointer_holds_keeps_the_launch_grid():
    """A 1x1 convolution's output, row % width: breaks if the 0 its mask size then holds is read as no rows."""
    assert _bound(BY_ELEMENT, GATHERED) == 8, _bound(BY_ELEMENT, GATHERED)


def loads_alone_keep_the_launch_grid():
    assert _bound(BY_ELEMENT, "") == 8, _bound(BY_ELEMENT, "")


def a_size_divided_without_a_remainder_is_followed():
    """Rows counted in elements and divided by a row's: (min(64 * 128 * (pid + 1), 100 * 128) - ...) / 128."""
    assert _bound(BY_ELEMENT, CUT, step=64 * 128, rows=100 * 128, per_row=128) == 2


def a_size_divided_with_a_remainder_is_not():
    assert _bound(BY_ELEMENT, CUT, step=64 * 128, rows=100 * 128 + 1, per_row=128) == 8


CASES = [a_load_masked_by_element_asks_no_bound_where_the_store_has_one, a_store_with_no_bound_keeps_the_launch_grid,
         a_store_every_program_makes_at_one_place_keeps_the_launch_grid, an_unmasked_load_keeps_the_launch_grid,
         a_store_whose_row_mask_its_pointer_holds_keeps_the_launch_grid, loads_alone_keep_the_launch_grid,
         a_size_divided_without_a_remainder_is_followed, a_size_divided_with_a_remainder_is_not]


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
