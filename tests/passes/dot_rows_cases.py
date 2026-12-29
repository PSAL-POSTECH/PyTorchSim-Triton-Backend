"""A dot whose rows are several axes of its tiles merged into one (a convolution's height and width): split-dot-rows
takes them apart, eliminate-unread-padding cuts each to what is read in whole pops, merge-dot-rows makes them one again.
    python3 tests/passes/dot_rows_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_independent import (  # noqa: E402
    eliminate_unread_padding, merge_dot_rows, split_dot_rows)
from pytorchsim_triton_compiler.support.ir_utils import DOT_OP, FUSED_DOT_OP, indexing_maps, walk  # noqa: E402

LOAD = "operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>"
BOXED = "operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 4, 0, 0, 0>"

_MOD = f"""#a = affine_map<(d0, d1, d2) -> (d2, d0)>
#b = affine_map<(d0, d1, d2) -> (d1, d2)>
#c = affine_map<(d0, d1, d2) -> (d1, d0)>
#t = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
module attributes {{"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32}} {{
  func.func @f(%x: memref<65536xbf16>, %w: memref<65536xbf16>, %y: memref<65536xf32>) {{
    %c0 = arith.constant 0 : index
    %rows = arith.constant ROWS : index
    %cols = arith.constant COLS : index
    %z = arith.constant 0.0 : f32
    %0 = bufferization.alloc_tensor() : tensor<16x4x32xbf16>
    %1 = "pytorchsim.transfer"(%x, %c0, %0, %c0, %c0) <{{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 512, 16], {LOAD}}}> : (memref<65536xbf16>, index, tensor<16x4x32xbf16>, index, index) -> tensor<16x4x32xbf16>
    %2 = tensor.collapse_shape %1 [[0], [1, 2]] : tensor<16x4x32xbf16> into tensor<16x128xbf16>
    %3 = bufferization.alloc_tensor() : tensor<16x16xbf16>
    %4 = "pytorchsim.transfer"(%w, %c0, %3, %c0, %c0) <{{async = true, direction = #pytorchsim<direction load>, dram_arg = 1 : i64, dram_strides = [16, 1], {LOAD}}}> : (memref<65536xbf16>, index, tensor<16x16xbf16>, index, index) -> tensor<16x16xbf16>
    %5 = tensor.empty() : tensor<16x128xf32>
    %6 = linalg.fill ins(%z : f32) outs(%5 : tensor<16x128xf32>) -> tensor<16x128xf32>
    %7 = "pytorchsim.dot"(%2, %4, %6) <{{indexing_maps = [#a, #b, #c]}}> : (tensor<16x128xbf16>, tensor<16x16xbf16>, tensor<16x128xf32>) -> tensor<16x128xf32>
    MORE
    return
  }}
}}"""
STORE = f""""pytorchsim.transfer"(%y, %c0, SRC, %c0, %c0, %c0, %rows, %c0, %cols) <{{async = true, direction = #pytorchsim<direction store>, dram_arg = 2 : i64, dram_strides = [1, 512, 16], bounded_dims = [1, 2], pad = 0 : i64, {BOXED}}}> : (memref<65536xf32>, index, tensor<16x4x32xf32>, index, index, index, index, index, index) -> ()"""
EXPAND = "%9 = tensor.expand_shape SRC [[0], [1, 2]] output_shape [16, 4, 32] : tensor<16x128xf32> into tensor<16x4x32xf32>\n    "
SECOND = """%8 = "pytorchsim.dot"(%2, %4, %7) <{indexing_maps = [#a, #b, #c]}> : (tensor<16x128xbf16>, tensor<16x16xbf16>, tensor<16x128xf32>) -> tensor<16x128xf32>
    """
WALK = """%10 = tensor.empty() : tensor<16x4x32xf32>
    %11 = linalg.generic {indexing_maps = [#t, #t], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<16x4x32xf32>) outs(%10 : tensor<16x4x32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %12 = arith.maximumf %in, %z : f32
      linalg.yield %12 : f32
    } -> tensor<16x4x32xf32>
    """
ONE = EXPAND.replace("SRC", "%7") + STORE.replace("SRC", "%9")
TWO = SECOND + EXPAND.replace("SRC", "%8") + STORE.replace("SRC", "%9")
WALKED = EXPAND.replace("SRC", "%7") + WALK + STORE.replace("SRC", "%11")

ALL = (split_dot_rows, eliminate_unread_padding, merge_dot_rows)


def _shapes(more, passes, rows=4, cols=32):
    """({op name: [each one's operand shapes]} of the dots and the walks after `passes`, the dots' map ranks)."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = ir.Module.parse(_MOD.replace("MORE", more).replace("ROWS", str(rows)).replace("COLS", str(cols)))
        for p in passes:
            p.run(m, grid=())
            assert m.operation.verify()
        out = {DOT_OP: [], "linalg.generic": []}
        for o in walk(m.operation):
            name = DOT_OP if o.name == FUSED_DOT_OP else o.name
            if name in out:
                out[name].append([list(ir.RankedTensorType(v.type).shape) for v in o.operands
                                    if isinstance(v.type, ir.RankedTensorType)])
        return out[DOT_OP], out["linalg.generic"], [indexing_maps(o)[0].n_dims for o in walk(m.operation)
                                                     if o.name == DOT_OP]


def a_dot_read_as_height_and_width_walks_both():
    """Breaks if the dot keeps one row axis of 128: neither axis could then be cut on its own."""
    dots, _, ranks = _shapes(ONE, ALL[:1])
    assert dots == [[[16, 4, 32], [16, 16, 1], [16, 4, 32]]] and ranks == [4], (dots, ranks)


def each_row_axis_is_cut_to_what_is_read_in_whole_pops():
    """24 of 32 columns are read: 4 rows of 24 are whole pops of the array, and the input is loaded so. Breaks if the
    padding is computed, or if the 20 read of 32 are cut to 20, whose 80 rows leave a pop part full."""
    dots, _, _ = _shapes(ONE, ALL, cols=24)
    assert dots == [[[16, 96], [16, 16], [16, 96]]], dots
    dots, _, _ = _shapes(ONE, ALL, cols=20)
    rows = dots[0][0][1]
    from pytorchsim_triton_compiler.pipeline.target_specific import target
    pop = target().dot_rows(ir.BF16Type.get(ir.Context()))
    assert rows % pop == 0 and 80 <= rows < 128, (rows, pop)


def merging_undoes_the_split():
    """Breaks if a dot nothing cut comes out other than it went in: the matmul lowering takes one row axis."""
    dots, _, ranks = _shapes(ONE, ALL)
    assert dots == [[[16, 128], [16, 16], [16, 128]]] and ranks == [3], (dots, ranks)


def dots_that_add_to_one_result_are_split_together():
    """Breaks if the second dot's accumulator, the first's result, keeps merged rows the second has apart."""
    dots, _, _ = _shapes(TWO, ALL[:1])
    assert dots == [[[16, 4, 32], [16, 16, 1], [16, 4, 32]]] * 2, dots
    dots, _, _ = _shapes(TWO, ALL, cols=24)
    assert dots == [[[16, 96], [16, 16], [16, 96]]] * 2, dots


def a_dot_whose_result_two_ops_read_is_left():
    """Breaks if a result something else (here a dot nothing reads, erased after) reads merged is taken apart."""
    dots, _, ranks = _shapes(SECOND + ONE, ALL[:1])
    assert dots == [[[16, 128], [16, 16], [16, 128]]] and ranks == [3], (dots, ranks)


def a_walk_over_the_result_walks_the_dots_own_axes():
    """Breaks if the walk after the dot keeps height and width apart: it is fused into the dot where both take the
    same axes."""
    dots, walks, _ = _shapes(WALKED, ALL, cols=24)
    assert dots == [[[16, 96], [16, 16], [16, 96], [16, 96]]] and not walks, (dots, walks)


CASES = [a_dot_read_as_height_and_width_walks_both, each_row_axis_is_cut_to_what_is_read_in_whole_pops,
         merging_undoes_the_split, dots_that_add_to_one_result_are_split_together,
         a_dot_whose_result_two_ops_read_is_left, a_walk_over_the_result_walks_the_dots_own_axes]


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
