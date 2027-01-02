"""pytorchsim-eliminate-unread-padding cuts each tile on tensors, before bufferize, so bufferize allocates the cut
buffers; a copy its mask no longer cuts goes into its readers, which read the tile as it was at the copy.
    python3 tests/passes/eliminate_unread_padding_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from mlir.dialects import linalg, memref  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import eliminate_unread_padding as fit  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import bufferize  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import view_root, walk  # noqa: E402

# a bf16 softmax at eliminate-unread-padding's input: a 384-row tile on 512-row tiles
_REDUCE = """#map = affine_map<(d0, d1) -> (d1, d0)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @reduce_bf16_tile_cast_in_its_readers_kernel(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %cst = arith.constant 0xFF800000 : f32
    %c384_i32 = arith.constant 384 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c384 = arith.constant 384 : index
    %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [3072], strides: [1] : memref<*xbf16> to memref<3072xbf16>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [3072], strides: [1] : memref<*xbf16> to memref<3072xbf16>
    %0 = bufferization.alloc_tensor() : tensor<512x8xbf16>
    %1 = "pytorchsim.transfer"(%reinterpret_cast_1, %c0, %0, %c0, %c0, %c0, %c384) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 384], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<3072xbf16>, index, tensor<512x8xbf16>, index, index, index, index) -> tensor<512x8xbf16>
    %2 = tensor.empty() : tensor<512x8xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%1 : tensor<512x8xbf16>) outs(%2 : tensor<512x8xf32>) {
    ^bb0(%in: bf16, %out: f32):
      %17 = linalg.index 1 : index
      %18 = arith.index_cast %17 : index to i32
      %19 = arith.cmpi slt, %18, %c384_i32 : i32
      %20 = arith.extf %in : bf16 to f32
      %21 = arith.select %19, %20, %cst : f32
      linalg.yield %21 : f32
    } -> tensor<512x8xf32>
    %4 = tensor.empty() : tensor<1x8xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<1x8xf32>) -> tensor<1x8xf32>
    %expanded = tensor.expand_shape %3 [[0, 1, 2], [3]] output_shape [128, 1, 4, 8] : tensor<512x8xf32> into tensor<128x1x4x8xf32>
    %6 = tensor.empty() : tensor<128x1x8xf32>
    %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<128x1x8xf32>) -> tensor<128x1x8xf32>
    %reduced = linalg.reduce ins(%expanded : tensor<128x1x4x8xf32>) outs(%7 : tensor<128x1x8xf32>) dimensions = [2] 
      (%in: f32, %init: f32) {
        %17 = arith.maxnumf %in, %init : f32
        linalg.yield %17 : f32
      }
    %reduced_2 = linalg.reduce ins(%reduced : tensor<128x1x8xf32>) outs(%5 : tensor<1x8xf32>) dimensions = [0] 
      (%in: f32, %init: f32) {
        %17 = arith.maxnumf %in, %init : f32
        linalg.yield %17 : f32
      }
    %8 = tensor.empty() : tensor<512x1x8xf32>
    %9 = "pytorchsim.convert_layout"(%reduced_2, %8) <{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1, 2>, src_perm = array<i64: 0, 1>}> : (tensor<1x8xf32>, tensor<512x1x8xf32>) -> tensor<512x1x8xf32>
    %collapsed = tensor.collapse_shape %9 [[0, 1], [2]] : tensor<512x1x8xf32> into tensor<512x8xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%1, %collapsed : tensor<512x8xbf16>, tensor<512x8xf32>) outs(%2 : tensor<512x8xf32>) {
    ^bb0(%in: bf16, %in_7: f32, %out: f32):
      %17 = arith.extf %in : bf16 to f32
      %18 = arith.subf %17, %in_7 : f32
      %19 = math.exp %18 : f32
      linalg.yield %19 : f32
    } -> tensor<512x8xf32>
    %11 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<512x8xf32>) outs(%2 : tensor<512x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %17 = linalg.index 1 : index
      %18 = arith.index_cast %17 : index to i32
      %19 = arith.cmpi slt, %18, %c384_i32 : i32
      %20 = arith.select %19, %in, %cst_0 : f32
      linalg.yield %20 : f32
    } -> tensor<512x8xf32>
    %12 = linalg.fill ins(%cst_0 : f32) outs(%4 : tensor<1x8xf32>) -> tensor<1x8xf32>
    %expanded_3 = tensor.expand_shape %11 [[0, 1, 2], [3]] output_shape [128, 1, 4, 8] : tensor<512x8xf32> into tensor<128x1x4x8xf32>
    %13 = linalg.fill ins(%cst_0 : f32) outs(%6 : tensor<128x1x8xf32>) -> tensor<128x1x8xf32>
    %reduced_4 = linalg.reduce ins(%expanded_3 : tensor<128x1x4x8xf32>) outs(%13 : tensor<128x1x8xf32>) dimensions = [2] 
      (%in: f32, %init: f32) {
        %17 = arith.addf %in, %init : f32
        linalg.yield %17 : f32
      }
    %reduced_5 = linalg.reduce ins(%reduced_4 : tensor<128x1x8xf32>) outs(%12 : tensor<1x8xf32>) dimensions = [0] 
      (%in: f32, %init: f32) {
        %17 = arith.addf %in, %init : f32
        linalg.yield %17 : f32
      }
    %14 = "pytorchsim.convert_layout"(%reduced_5, %8) <{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1, 2>, src_perm = array<i64: 0, 1>}> : (tensor<1x8xf32>, tensor<512x1x8xf32>) -> tensor<512x1x8xf32>
    %collapsed_6 = tensor.collapse_shape %14 [[0, 1], [2]] : tensor<512x1x8xf32> into tensor<512x8xf32>
    %15 = tensor.empty() : tensor<512x8xbf16>
    %16 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%10, %collapsed_6 : tensor<512x8xf32>, tensor<512x8xf32>) outs(%15 : tensor<512x8xbf16>) {
    ^bb0(%in: f32, %in_7: f32, %out: bf16):
      %17 = arith.divf %in, %in_7 : f32
      %18 = arith.truncf %17 : f32 to bf16
      linalg.yield %18 : bf16
    } -> tensor<512x8xbf16>
    "pytorchsim.transfer"(%reinterpret_cast, %c0, %16, %c0, %c0, %c0, %c384) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [1, 384], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<3072xbf16>, index, tensor<512x8xbf16>, index, index, index, index) -> ()
    return
  }
}"""


def _parsed(text):
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        return ctx, ir.Module.parse(text)


def _fresh_shapes(m):
    """The shape of each tile the module makes (fit._is_fresh), in walk order."""
    return [list(ir.RankedTensorType(o.results[0].type).shape) for o in walk(m.operation)
            if fit._is_fresh(o)]


def bufferize_allocates_the_cut_tiles():
    """Breaks if eliminate-unread-padding leaves a tile bufferize allocates at its Triton block: a 512-row buffer
    is left where the store keeps 384."""
    ctx, m = _parsed(_REDUCE)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        bufferize.run(m)
        rows = [ir.MemRefType(o.results[0].type).shape[0] for o in walk(m.operation)
                if isinstance(o.opview, memref.AllocOp)]
    assert 512 not in rows and rows.count(384) == 4, rows


# writes over the loaded tile of _REDUCE after the cast copy that reads it: all of it, and its first 4 columns
_ALL = """    %zero = arith.constant 0.0 : bf16
    %over = linalg.fill ins(%zero : bf16) outs(%1 : tensor<512x8xbf16>) -> tensor<512x8xbf16>
"""
_PART = """    %zero = arith.constant 0.0 : bf16
    %c4 = arith.constant 4 : index
    %over = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel", "parallel"]}
      outs(%1 : tensor<512x8xbf16>) {
    ^bb0(%old: bf16):
      %17 = linalg.index 0 : index
      %18 = arith.cmpi slt, %17, %c4 : index
      %19 = arith.select %18, %zero, %old : bf16
      linalg.yield %19 : bf16
    } -> tensor<512x8xbf16>
"""


def _overwritten(write):
    """_REDUCE through bufferize, `write` ahead of the reduce of the cast copy and the exp reading what it wrote:
    (buffer the load fills, the reduce reads, the exp reads; who else writes the load's; tile copies, from and to)."""
    first = "    %4 = tensor.empty() : tensor<1x8xf32>\n"
    exp = "ins(%1, %collapsed :"
    assert _REDUCE.count(first) == _REDUCE.count(exp) == 1
    ctx, m = _parsed(_REDUCE.replace(first, write + first).replace(exp, "ins(%over, %collapsed :"))
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        bufferize.run(m)
        ops = [o for o in walk(m.operation) if o.name in ("linalg.generic", "linalg.fill", "linalg.reduce")]
        allocs = [o.results[0] for o in walk(m.operation) if isinstance(o.opview, memref.AllocOp)]

        def buffer(v):
            return allocs.index(view_root(v))

        def reads(math):
            return next(buffer(o.operands[0]) for o in ops if any(i.name == math for i in walk(o)))

        load = next(o for o in walk(m.operation) if o.name == "pytorchsim.transfer")
        loaded = buffer(load.operands[2])
        writers = [o.name for o in ops if buffer(o.operands[len(o.operands) - 1]) == loaded]
        copies = [tuple(buffer(v) for v in o.operands) for o in ops
                  if o.name == "linalg.generic" and len(list(o.regions[0].blocks[0].operations)) == 1]
        return loaded, reads("arith.maxnumf"), reads("math.exp"), writers, copies


def a_copy_with_one_input_left_alone_goes_into_its_readers():
    """Breaks if eliminate-unread-padding keeps a cast copy no mask cuts any more, or stamps a reason on none."""
    ctx, m = _parsed(_REDUCE)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        gens = [o for o in walk(m.operation) if isinstance(o.opview, linalg.GenericOp)]
        kept = [str(o.attributes[fit.COPY_KEPT]) for o in gens if fit.COPY_KEPT in o.attributes]
    assert len(gens) == 2 and not kept, (len(gens), kept)


def a_reduce_reads_the_loaded_tile_a_later_write_goes_beside():
    """Breaks if the reduce its cast copy is fused into reads the tile written after that copy, or if the tile is
    copied (a generic that only yields its input) though the write replaces all of it."""
    loaded, reduced, exp, writers, copies = _overwritten(_ALL)
    assert reduced == loaded != exp and not writers and not copies, (loaded, reduced, exp, writers, copies)


def a_reduce_reads_the_loaded_tile_a_later_write_of_a_part_goes_beside():
    """As above with a write of 4 of the 8 columns: the tile is copied once, for the write and the exp, and the reduce
    reads the one loaded."""
    loaded, reduced, exp, writers, copies = _overwritten(_PART)
    assert reduced == loaded != exp and not writers and copies == [(loaded, exp)], (
        loaded, reduced, exp, writers, copies)


# ops_dot_cut_to_numel at eliminate-unread-padding's input: a 128x384 @ 384x384 dot on blocks of 512, both loads
# filling 0 past 384
_DOT = """#map = affine_map<(d0, d1, d2) -> (d2, d0)>
#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d0)>
#map3 = affine_map<(d0, d1) -> (d1, d0)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @ops_dot_cut_to_numel_kernel(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: memref<*xbf16>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c384 = arith.constant 384 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [49152], strides: [1] : memref<*xbf16> to memref<49152xbf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [147456], strides: [1] : memref<*xbf16> to memref<147456xbf16>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [49152], strides: [1] : memref<*xbf16> to memref<49152xbf16>
    %0 = bufferization.alloc_tensor() : tensor<512x128xbf16>
    %1 = "pytorchsim.transfer"(%reinterpret_cast_1, %c0, %0, %c0, %c0, %c0, %c384) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 384], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<49152xbf16>, index, tensor<512x128xbf16>, index, index, index, index) -> tensor<512x128xbf16>
    %2 = bufferization.alloc_tensor() : tensor<512x512xbf16>
    %3 = "pytorchsim.transfer"(%reinterpret_cast_0, %c0, %2, %c0, %c0, %c0, %c384, %c0, %c384) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 1 : i64, dram_strides = [1, 384], bounded_dims = [1, 0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 4, 0, 0, 0>}> : (memref<147456xbf16>, index, tensor<512x512xbf16>, index, index, index, index, index, index) -> tensor<512x512xbf16>
    %4 = tensor.empty() : tensor<512x128xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<512x128xf32>) -> tensor<512x128xf32>
    %6 = "pytorchsim.dot"(%1, %3, %5) <{indexing_maps = [#map, #map1, #map2]}> : (tensor<512x128xbf16>, tensor<512x512xbf16>, tensor<512x128xf32>) -> tensor<512x128xf32>
    %7 = tensor.empty() : tensor<512x128xbf16>
    %8 = linalg.generic {indexing_maps = [#map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<512x128xf32>) outs(%7 : tensor<512x128xbf16>) {
    ^bb0(%in: f32, %out: bf16):
      %9 = arith.truncf %in : f32 to bf16
      linalg.yield %9 : bf16
    } -> tensor<512x128xbf16>
    "pytorchsim.transfer"(%reinterpret_cast, %c0, %8, %c0, %c0, %c0, %c384) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 2 : i64, dram_strides = [1, 384], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<49152xbf16>, index, tensor<512x128xbf16>, index, index, index, index) -> ()
    return
  }
}"""


def _dot_fit(fill):
    """The dot's operand shapes after the pass, both loads' pad set to `fill` (bf16 bits)."""
    ctx, m = _parsed(_DOT)
    with ctx, ir.Location.unknown():
        for o in walk(m.operation):
            if isinstance(o.opview, pytorchsim.TransferOp) and "pad" in o.attributes and \
                    pytorchsim.is_load(o):
                o.attributes["pad"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), fill)
        fit.run(m, grid=())
        assert m.operation.verify()
        (dot,) = [o for o in walk(m.operation) if isinstance(o.opview, pytorchsim.DotOp)]
        return [list(ir.RankedTensorType(v.type).shape) for v in dot.operands]


def a_dot_is_cut_to_what_its_store_keeps_and_its_product_reaches():
    """Breaks if eliminate-unread-padding takes a dot as a reader of all of its tiles: N stays at the 512 of the
    block where the store keeps 384, and K at 512 where both loads fill 0 past 384."""
    assert _dot_fit(0) == [[384, 128], [384, 384], [384, 128]], _dot_fit(0)


def a_dot_keeps_k_where_no_padding_is_0():
    """Breaks if the K cut ignores the fill: with both loads filling 1.0 past 384 the product there is not 0.
    """
    one = 0x3F80
    assert _dot_fit(one) == [[512, 128], [384, 512], [384, 128]], _dot_fit(one)


# ops_broadcast_copy_cut_to_numel at eliminate-unread-padding's input: x - max(x, axis 0) on 128x16 holding 8
# columns, the max broadcast back over the rows by a pytorchsim.convert_layout
_BROADCAST = """#map = affine_map<(d0, d1) -> (d0, d1)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @ops_broadcast_copy_cut_to_numel_kernel(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %cst = arith.constant 0xFF800000 : f32
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1024], strides: [1] : memref<*xbf16> to memref<1024xbf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1024], strides: [1] : memref<*xbf16> to memref<1024xbf16>
    %0 = bufferization.alloc_tensor() : tensor<128x16xbf16>
    %1 = "pytorchsim.transfer"(%reinterpret_cast_0, %c0, %0, %c0, %c0, %c0, %c8) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [8, 1], bounded_dims = [1], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<1024xbf16>, index, tensor<128x16xbf16>, index, index, index, index) -> tensor<128x16xbf16>
    %2 = tensor.empty() : tensor<128x16xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%1 : tensor<128x16xbf16>) outs(%2 : tensor<128x16xf32>) {
    ^bb0(%in: bf16, %out: f32):
      %10 = arith.extf %in : bf16 to f32
      linalg.yield %10 : f32
    } -> tensor<128x16xf32>
    %4 = tensor.empty() : tensor<1x16xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<1x16xf32>) -> tensor<1x16xf32>
    %expanded = tensor.expand_shape %3 [[0, 1], [2]] output_shape [128, 1, 16] : tensor<128x16xf32> into tensor<128x1x16xf32>
    %reduced = linalg.reduce ins(%expanded : tensor<128x1x16xf32>) outs(%5 : tensor<1x16xf32>) dimensions = [0] 
      (%in: f32, %init: f32) {
        %10 = arith.maxnumf %in, %init : f32
        linalg.yield %10 : f32
      }
    %6 = tensor.empty() : tensor<128x1x16xf32>
    %7 = "pytorchsim.convert_layout"(%reduced, %6) <{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1, 2>, src_perm = array<i64: 0, 1>}> : (tensor<1x16xf32>, tensor<128x1x16xf32>) -> tensor<128x1x16xf32>
    %collapsed = tensor.collapse_shape %7 [[0, 1], [2]] : tensor<128x1x16xf32> into tensor<128x16xf32>
    %8 = tensor.empty() : tensor<128x16xbf16>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%1, %collapsed : tensor<128x16xbf16>, tensor<128x16xf32>) outs(%8 : tensor<128x16xbf16>) {
    ^bb0(%in: bf16, %in_1: f32, %out: bf16):
      %10 = arith.extf %in : bf16 to f32
      %11 = arith.subf %10, %in_1 : f32
      %12 = arith.truncf %11 : f32 to bf16
      linalg.yield %12 : bf16
    } -> tensor<128x16xbf16>
    "pytorchsim.transfer"(%reinterpret_cast, %c0, %9, %c0, %c0, %c0, %c8) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [8, 1], bounded_dims = [1], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<1024xbf16>, index, tensor<128x16xbf16>, index, index, index, index) -> ()
    return
  }
}"""


def a_broadcast_copy_is_cut_through():
    """Breaks if eliminate-unread-padding takes a broadcast copy as a reader of all of its source: the 1x16 max and
    every tile cut with it keep 16 columns where the store keeps 8."""
    ctx, m = _parsed(_BROADCAST)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        shapes = _fresh_shapes(m)
    assert all(s[-1] == 8 for s in shapes), shapes


# the conv template's dot at eliminate-unread-padding's input, cut down: A is a collapse of a [K, 4, 16] tile (its
# M merged), K on the lanes; B's load fills 0 past K = 8 of its block of 16
_DOT_MERGED = """#map = affine_map<(d0, d1, d2) -> (d2, d0)>
#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d0)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @dot_merged_operand_kernel(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1024], strides: [1] : memref<*xf32> to memref<1024xf32>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [384], strides: [1] : memref<*xf32> to memref<384xf32>
    %0 = tensor.empty() : tensor<16x4x16xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<16x4x16xf32>) -> tensor<16x4x16xf32>
    %collapsed = tensor.collapse_shape %1 [[0], [1, 2]] : tensor<16x4x16xf32> into tensor<16x64xf32>
    %2 = bufferization.alloc_tensor() : tensor<16x16xf32>
    %3 = "pytorchsim.transfer"(%reinterpret_cast_2, %c0, %2, %c0, %c0, %c0, %c8) <{direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [24, 1], bounded_dims = [1], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<384xf32>, index, tensor<16x16xf32>, index, index, index, index) -> tensor<16x16xf32>
    %4 = tensor.empty() : tensor<16x64xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<16x64xf32>) -> tensor<16x64xf32>
    %6 = "pytorchsim.dot"(%collapsed, %3, %5) <{indexing_maps = [#map, #map1, #map2]}> : (tensor<16x64xf32>, tensor<16x16xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
    "pytorchsim.transfer"(%reinterpret_cast, %c0, %6, %c0, %c0, %c0, %c16) <{direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [64, 1], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<1024xf32>, index, tensor<16x64xf32>, index, index, index, index) -> ()
    return
  }
}"""


def a_dot_operand_through_a_merging_collapse_keeps_k_with_the_other():
    """Breaks if eliminate-unread-padding loses a dot operand viewed through a collapse that merges axes: B alone
    is cut to
    the 8 of K its load fills, A keeps 16, and the matmul reads past B's slot (a conv1d template)."""
    ctx, m = _parsed(_DOT_MERGED)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        (dot,) = [o for o in walk(m.operation) if isinstance(o.opview, pytorchsim.DotOp)]
        a, b, _ = [list(ir.RankedTensorType(v.type).shape) for v in dot.operands]
    assert a[0] == b[1], (a, b)


# a layer-norm epilogue's stats gathered into a [lanes, 8, 2, 2] tile the generic reads through a
# collapse to the block of 4096; the store keeps the first N
_GATHER_MERGED = """#map = affine_map<(d0) -> (d0)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @gather_merged_kernel(%arg0: memref<*xf32>, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) {
    %c0 = arith.constant 0 : index
    %cN = arith.constant N : index
    %cst = arith.constant 1.000000e+00 : f32
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [N], strides: [1] : memref<*xf32> to memref<Nxf32>
    %0 = bufferization.alloc_tensor() : tensor<4096xf32>
    %1 = "pytorchsim.transfer"(%reinterpret_cast, %c0, %0, %c0, %c0, %c0, %cN) <{direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<Nxf32>, index, tensor<4096xf32>, index, index, index, index) -> tensor<4096xf32>
    %2 = tensor.empty() : tensor<128x8x2x2xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<128x8x2x2xf32>) -> tensor<128x8x2x2xf32>
    %collapsed = tensor.collapse_shape %3 [[0, 1, 2, 3]] : tensor<128x8x2x2xf32> into tensor<4096xf32>
    %4 = tensor.empty() : tensor<4096xf32>
    %5 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%1, %collapsed : tensor<4096xf32>, tensor<4096xf32>) outs(%4 : tensor<4096xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %6 = arith.addf %in, %in_2 : f32
      linalg.yield %6 : f32
    } -> tensor<4096xf32>
    "pytorchsim.transfer"(%reinterpret_cast, %c0, %5, %c0, %c0, %c0, %cN) <{direction = #pytorchsim<direction store>, dram_arg = 0 : i64, dram_strides = [1], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<Nxf32>, index, tensor<4096xf32>, index, index, index, index) -> ()
    return
  }
}"""


def _gather_merged_fit(n):
    """(the tiles' shapes after the pass, what it logged) with the store keeping the first `n`."""
    import logging
    logged = []
    handler = logging.Handler()
    handler.emit = lambda r: logged.append(r.getMessage())
    fit.LOG.addHandler(handler)
    try:
        ctx, m = _parsed(_GATHER_MERGED.replace("N", str(n)))
        with ctx, ir.Location.unknown():
            fit.run(m, grid=())
            assert m.operation.verify()
            shapes = _fresh_shapes(m)
    finally:
        fit.LOG.removeHandler(handler)
    return shapes, logged


def a_merged_view_is_cut_on_its_outermost_axis_below_the_lanes():
    """Breaks if eliminate-unread-padding cuts the 1-D operands of a generic and not the merged view beside it
    (verify refuses the generic, ConvNeXtV2's layer norm), or cuts the merged tile's lane axis (its rows land
    in other lanes)."""
    shapes, logged = _gather_merged_fit(3072)
    assert shapes == [[3072], [128, 6, 2, 2], [3072]], shapes
    assert not logged, logged


def a_merged_view_with_no_subview_keeps_its_class_and_says_so():
    """Breaks if a class whose numel is no whole number of the merged view's rows is cut, or kept silently."""
    shapes, logged = _gather_merged_fit(3600)
    assert shapes == [[4096], [128, 8, 2, 2], [4096]], shapes
    assert any("no box" in m for m in logged), logged


# the mm of mllama's vision attention (M 96 on a 128-row block) at eliminate-unread-padding's input: its A, the head
# transpose fused into the load, is a pointer-tile gather whose index tile a generic makes
_GATHER_A = """#map = affine_map<(d0, d1) -> (d1, d0)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d0)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map3 = affine_map<(d0, d1, d2) -> (d1, d0)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @pytorchsim_triton_compiler_fused_clone_mm_t_transpose_view_id4mnrro(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: memref<*xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
    %c96_i32 = arith.constant 96 : i32
    %c64_i32 = arith.constant 64 : i32
    %c96 = arith.constant 96 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index
    %c512_i32 = arith.constant 512 : i32
    %c128_i32 = arith.constant 128 : i32
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c6144_i32 = arith.constant 6144 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0 = arith.constant 0 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [49152], strides: [1] : memref<*xf32> to memref<49152xf32>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [49152], strides: [1] : memref<*xf32> to memref<49152xf32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [262144], strides: [1] : memref<*xf32> to memref<262144xf32>
    %0 = tensor.empty() : tensor<512x128xi32>
    %1 = "pytorchsim.program_id"() <{axis = 0 : i32}> : () -> i32
    %2 = arith.divsi %1, %c8_i32 : i32
    %3 = arith.muli %2, %c8_i32 : i32
    %4 = arith.subi %c1_i32, %3 : i32
    %5 = arith.minsi %4, %c8_i32 : i32
    %6 = arith.remsi %1, %5 : i32
    %7 = arith.addi %3, %6 : i32
    %8 = arith.remsi %1, %c8_i32 : i32
    %9 = arith.divsi %8, %5 : i32
    %10 = arith.muli %7, %c128_i32 : i32
    %11 = arith.index_cast %10 : i32 to index
    %12 = arith.muli %9, %c512_i32 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel", "parallel"]} outs(%0 : tensor<512x128xi32>) {
    ^bb0(%out: i32):
      %37 = linalg.index 0 : index
      %38 = arith.index_cast %37 : index to i32
      %39 = arith.addi %10, %38 : i32
      %40 = arith.cmpi slt, %39, %c96_i32 : i32
      %41 = linalg.index 1 : index
      %42 = arith.muli %39, %c512_i32 : i32
      %43 = arith.index_cast %41 : index to i32
      %44 = arith.addi %43, %42 : i32
      %45 = arith.divsi %44, %c64_i32 : i32
      %46 = arith.remsi %45, %c8_i32 : i32
      %47 = arith.muli %46, %c6144_i32 : i32
      %48 = arith.muli %39, %c64_i32 : i32
      %49 = arith.remsi %44, %c64_i32 : i32
      %50 = arith.addi %49, %48 : i32
      %51 = arith.addi %50, %47 : i32
      %52 = arith.select %40, %51, %c0_i32 : i32
      linalg.yield %52 : i32
    } -> tensor<512x128xi32>
    %15 = bufferization.alloc_tensor() copy(%14) : tensor<512x128xi32>
    %16 = bufferization.alloc_tensor() : tensor<512x128xf32>
    %17 = "pytorchsim.transfer"(%reinterpret_cast_0, %c0, %16, %c0, %c0, %15) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 1 : i64, dram_strides = [0, 0], offset_stride = 1 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}> : (memref<49152xf32>, index, tensor<512x128xf32>, index, index, tensor<512x128xi32>) -> tensor<512x128xf32>
    %18 = tensor.empty() : tensor<512x128xf32>
    %19 = linalg.fill ins(%cst : f32) outs(%18 : tensor<512x128xf32>) -> tensor<512x128xf32>
    %20 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%17 : tensor<512x128xf32>) outs(%18 : tensor<512x128xf32>) {
    ^bb0(%in: f32, %out: f32):
      %37 = linalg.index 0 : index
      %38 = arith.index_cast %37 : index to i32
      %39 = arith.addi %10, %38 : i32
      %40 = arith.cmpi slt, %39, %c96_i32 : i32
      %41 = arith.select %40, %in, %cst : f32
      linalg.yield %41 : f32
    } -> tensor<512x128xf32>
    %21 = arith.muli %13, %c512 : index
    %22 = arith.addi %13, %c512 : index
    %23 = arith.minsi %22, %c512 : index
    %24 = arith.maxsi %23, %13 : index
    %25 = arith.subi %24, %13 : index
    %26 = bufferization.alloc_tensor() : tensor<512x512xf32>
    %27 = "pytorchsim.transfer"(%reinterpret_cast_1, %21, %26, %c0, %c0, %c0, %25) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [512, 1], bounded_dims = [0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}> : (memref<262144xf32>, index, tensor<512x512xf32>, index, index, index, index) -> tensor<512x512xf32>
    %28 = "pytorchsim.dot"(%20, %27, %19) <{indexing_maps = [#map1, #map2, #map3]}> : (tensor<512x128xf32>, tensor<512x512xf32>, tensor<512x128xf32>) -> tensor<512x128xf32>
    %29 = arith.muli %11, %c512 : index
    %30 = arith.addi %13, %29 : index
    %31 = arith.addi %11, %c128 : index
    %32 = arith.minsi %31, %c96 : index
    %33 = arith.maxsi %32, %11 : index
    %34 = arith.subi %33, %11 : index
    %35 = arith.minsi %34, %c128 : index
    %36 = arith.minsi %25, %c512 : index
    "pytorchsim.transfer"(%reinterpret_cast, %30, %28, %c0, %c0, %c0, %35, %c0, %36) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 2 : i64, dram_strides = [1, 512], bounded_dims = [1, 0], pad = 0 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 4, 0, 0, 0>}> : (memref<49152xf32>, index, tensor<512x128xf32>, index, index, index, index, index, index) -> ()
    return
  }
}
"""


def a_gather_keeps_its_index_tile_with_its_tile():
    """Breaks if eliminate-unread-padding cuts a pointer-tile gather's tile apart from its index tile: the gather
    reads index element i for tile element i, so a 512x96 tile on a 512x128 index reads every row but the first
    through another's index (mllama's mm_3, wrong values)."""
    ctx, m = _parsed(_GATHER_A)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=(1, 1, 1))
        assert m.operation.verify()
        slot = pytorchsim.operand_number
        gathers = [o for o in walk(m.operation) if isinstance(o.opview, pytorchsim.TransferOp)
                   and slot(o, "bounds") > slot(o, "gather_indices")]
        shapes = [(list(ir.ShapedType(o.operands[slot(o, "sram")].type).shape),
                   list(ir.ShapedType(o.operands[slot(o, "gather_indices")].type).shape)) for o in gathers]
    assert shapes and all(a == b for a, b in shapes), shapes


# a softmax times its values at eliminate-unread-padding's input, cut down: a [1024, 8] tile holding 7 columns is turned
# into rows, broadcast to the lanes and summed along its 1024, of which the store keeps 7
_BROADCAST_ROWS = """#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @broadcast_rows_kernel(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c7 = arith.constant 7 : index
    %c7_i32 = arith.constant 7 : i32
    %0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [7168], strides: [1] : memref<*xf32> to memref<7168xf32>
    %1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [896], strides: [1] : memref<*xf32> to memref<896xf32>
    %2 = tensor.empty() : tensor<1024x8xf32>
    %3 = "pytorchsim.transfer"(%0, %c0, %2, %c0, %c0, %c0, %c7) <{async = true, bounded_dims = [1], direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 1024], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<7168xf32>, index, tensor<1024x8xf32>, index, index, index, index) -> tensor<1024x8xf32>
    %4 = tensor.empty() : tensor<1x8x1024xf32>
    %expanded = tensor.expand_shape %3 [[0, 1], [2]] output_shape [1024, 1, 8] : tensor<1024x8xf32> into tensor<1024x1x8xf32>
    %5 = "pytorchsim.convert_layout"(%expanded, %4) <{dst_perm = array<i64: 0, 1, 2>, src_perm = array<i64: 2, 0, 1>}> : (tensor<1024x1x8xf32>, tensor<1x8x1024xf32>) -> tensor<1x8x1024xf32>
    %6 = tensor.empty() : tensor<128x1x8x1024xf32>
    %7 = "pytorchsim.convert_layout"(%5, %6) <{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1, 2, 3>, src_perm = array<i64: 0, 1, 2>}> : (tensor<1x8x1024xf32>, tensor<128x1x8x1024xf32>) -> tensor<128x1x8x1024xf32>
    %collapsed = tensor.collapse_shape %7 [[0, 1], [2], [3]] : tensor<128x1x8x1024xf32> into tensor<128x8x1024xf32>
    %8 = tensor.empty() : tensor<128x8xf32>
    %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<128x8xf32>) -> tensor<128x8xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "reduction"]} ins(%collapsed : tensor<128x8x1024xf32>) outs(%9 : tensor<128x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %11 = linalg.index 1 : index
      %12 = arith.index_cast %11 : index to i32
      %13 = arith.cmpi slt, %12, %c7_i32 : i32
      %14 = arith.select %13, %in, %cst : f32
      %15 = arith.addf %14, %out : f32
      linalg.yield %15 : f32
    } -> tensor<128x8xf32>
    "pytorchsim.transfer"(%1, %c0, %10, %c0, %c0, %c0, %c7) <{async = true, bounded_dims = [1], direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<896xf32>, index, tensor<128x8xf32>, index, index, index, index) -> ()
    return
  }
}
"""


def broadcast_rows_are_cut_to_the_rows_read():
    """Breaks if the 8 columns the loaded tile keeps, a vector each lane row, are 8 rows to broadcast where 7 are read:
    the copy out of the tile takes a window of it, and the mask on the 7 folds."""
    ctx, m = _parsed(_BROADCAST_ROWS)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        shapes = _fresh_shapes(m)
        windows = [list(ir.DenseI64ArrayAttr(o.attributes["static_sizes"])) for o in walk(m.operation)
                   if o.name == "pytorchsim.convert_layout" and "static_sizes" in o.attributes]
    assert sorted(shapes) == [[1, 7, 1024], [128, 1, 7, 1024], [128, 7], [1024, 8]], shapes
    assert windows == [[1, 7, 1024]], windows
    assert "arith.select" not in str(m)


# the sum over an expert mixture's outputs at eliminate-unread-padding's input, cut down: 16 rows of indices, 10 of them
# read, laid out as the 2048 entries of one row, gather windows of a table, which are split into the 16 again and summed
_GATHERED_ROWS = """#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
module attributes {"ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @gathered_rows_kernel(%arg0: memref<*xi32>, %arg1: memref<*xf32>, %arg2: memref<*xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c10 = arith.constant 10 : index
    %c0 = arith.constant 0 : index
    %0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1280], strides: [1] : memref<*xi32> to memref<1280xi32>
    %1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [5242880], strides: [1] : memref<*xf32> to memref<5242880xf32>
    %2 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [65536], strides: [1] : memref<*xf32> to memref<65536xf32>
    %3 = bufferization.alloc_tensor() : tensor<16x128xi32>
    %4 = "pytorchsim.transfer"(%0, %c0, %3, %c0, %c0, %c0, %c10) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [128, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<1280xi32>, index, tensor<16x128xi32>, index, index, index, index) -> tensor<16x128xi32>
    %5 = tensor.expand_shape %4 [[0, 1], [2]] output_shape [16, 1, 128] : tensor<16x128xi32> into tensor<16x1x128xi32>
    %6 = bufferization.alloc_tensor() : tensor<1x16x128xi32>
    %7 = "pytorchsim.convert_layout"(%5, %6) <{dst_perm = array<i64: 0, 1, 2>, src_perm = array<i64: 1, 0, 2>}> : (tensor<16x1x128xi32>, tensor<1x16x128xi32>) -> tensor<1x16x128xi32>
    %8 = tensor.collapse_shape %7 [[0], [1, 2]] : tensor<1x16x128xi32> into tensor<1x2048xi32>
    %9 = bufferization.alloc_tensor() : tensor<128x10240x4xf32>
    %10 = "pytorchsim.transfer"(%1, %c0, %9, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 1 : i64, dram_strides = [1, 512, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<5242880xf32>, index, tensor<128x10240x4xf32>, index, index) -> tensor<128x10240x4xf32>
    %11 = bufferization.alloc_tensor() : tensor<128x2048x4xf32>
    %12 = "pytorchsim.gather"(%10, %8, %11) <{axis = 1 : i64}> : (tensor<128x10240x4xf32>, tensor<1x2048xi32>, tensor<128x2048x4xf32>) -> tensor<128x2048x4xf32>
    %13 = tensor.expand_shape %12 [[0], [1, 2], [3]] output_shape [128, 16, 128, 4] : tensor<128x2048x4xf32> into tensor<128x16x128x4xf32>
    %14 = tensor.empty() : tensor<128x128x4xf32>
    %15 = linalg.fill ins(%cst : f32) outs(%14 : tensor<128x128x4xf32>) -> tensor<128x128x4xf32>
    %16 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "reduction", "parallel", "parallel"]} ins(%13 : tensor<128x16x128x4xf32>) outs(%15 : tensor<128x128x4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %17 = linalg.index 1 : index
      %18 = arith.cmpi slt, %17, %c10 : index
      %19 = arith.select %18, %in, %cst : f32
      %20 = arith.addf %19, %out : f32
      linalg.yield %20 : f32
    } -> tensor<128x128x4xf32>
    "pytorchsim.transfer"(%2, %c0, %16, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 2 : i64, dram_strides = [1, 512, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<65536xf32>, index, tensor<128x128x4xf32>, index, index) -> ()
    return
  }
}
"""

# a bias of 640 in a tile of 1024, its 8 lane rounds broadcast to 256 rows, turned to lie along the rows, and back to be
# stored
_LANE_ROUNDS = """#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @lane_rounds_kernel(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %c0 = arith.constant 0 : index
    %c640 = arith.constant 640 : index
    %0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [640], strides: [1] : memref<*xbf16> to memref<640xbf16>
    %1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [163840], strides: [1] : memref<*xbf16> to memref<163840xbf16>
    %2 = bufferization.alloc_tensor() : tensor<1024xbf16>
    %3 = "pytorchsim.transfer"(%0, %c0, %2, %c0, %c0, %c0, %c640) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<640xbf16>, index, tensor<1024xbf16>, index, index, index, index) -> tensor<1024xbf16>
    %expanded = tensor.expand_shape %3 [[0, 1]] output_shape [128, 8] : tensor<1024xbf16> into tensor<128x8xbf16>
    %4 = tensor.empty() : tensor<128x256x8xbf16>
    %5 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded : tensor<128x8xbf16>) outs(%4 : tensor<128x256x8xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      linalg.yield %in : bf16
    } -> tensor<128x256x8xbf16>
    %6 = bufferization.alloc_tensor() : tensor<256x8x128xbf16>
    %7 = "pytorchsim.convert_layout"(%5, %6) <{dst_perm = array<i64: 0, 1, 2>, src_perm = array<i64: 2, 0, 1>}> : (tensor<128x256x8xbf16>, tensor<256x8x128xbf16>) -> tensor<256x8x128xbf16>
    %collapsed = tensor.collapse_shape %7 [[0], [1, 2]] : tensor<256x8x128xbf16> into tensor<256x1024xbf16>
    %8 = bufferization.alloc_tensor() : tensor<1024x256xbf16>
    %9 = "pytorchsim.convert_layout"(%collapsed, %8) <{dst_perm = array<i64: 1, 0>, src_perm = array<i64: 0, 1>}> : (tensor<256x1024xbf16>, tensor<1024x256xbf16>) -> tensor<1024x256xbf16>
    "pytorchsim.transfer"(%1, %c0, %9, %c0, %c0, %c0, %c640) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [1, 640], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<163840xbf16>, index, tensor<1024x256xbf16>, index, index, index, index) -> ()
    return
  }
}
"""


def a_gather_of_windows_is_cut_to_the_rows_summed():
    """Breaks if the pass stops at the gather, or at the split of its 2048 windows into the 16 rows summed: 6 of them, all
    padding, are gathered too."""
    ctx, m = _parsed(_GATHERED_ROWS)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        (gather,) = [o for o in walk(m.operation) if o.name == "pytorchsim.gather"]
        shapes = [list(ir.RankedTensorType(v.type).shape) for v in gather.operands]
    assert shapes == [[128, 10240, 4], [1, 1280], [128, 1280, 4]], shapes


def lane_rounds_broadcast_to_rows_are_cut_to_those_read():
    """Breaks if the 8 lane rounds of a broadcast tile are cut to a vector's 8 alone: every tile that goes with it keeps
    the 1024 columns where 640, 5 lane rounds, are read."""
    ctx, m = _parsed(_LANE_ROUNDS)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        shapes = _fresh_shapes(m)
    assert sorted(shapes) == [[128, 256, 5], [256, 5, 128], [640], [640, 256]], shapes


# 3 steps of 768 of a dot's 2304, each in a tile of 1024, its bound the loop's: min(2304 - 768 k, 768)
_WINDOWED_DOT = """#map = affine_map<(d0, d1, d2) -> (d2, d0)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d0)>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @windowed_dot_kernel(%arg0: memref<*xbf16>, %arg1: memref<*xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c3_i32 = arith.constant 3 : i32
    %c768_i32 = arith.constant 768 : i32
    %c768 = arith.constant 768 : index
    %c2304 = arith.constant 2304 : index
    %0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [294912], strides: [1] : memref<*xbf16> to memref<294912xbf16>
    %1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [65536], strides: [1] : memref<*xf32> to memref<65536xf32>
    %2 = tensor.empty() : tensor<512x128xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<512x128xf32>) -> tensor<512x128xf32>
    %4 = scf.for %arg8 = %c0_i32 to %c3_i32 step %c1_i32 iter_args(%arg9 = %3) -> (tensor<512x128xf32>)  : i32 {
      %5 = arith.muli %arg8, %c768_i32 : i32
      %6 = arith.index_cast %5 : i32 to index
      %7 = arith.subi %c2304, %6 : index
      %8 = arith.minsi %7, %c768 : index
      %9 = bufferization.alloc_tensor() : tensor<1024x128xbf16>
      %10 = "pytorchsim.transfer"(%0, %6, %9, %c0, %c0, %c0, %8) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 2304], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<294912xbf16>, index, tensor<1024x128xbf16>, index, index, index, index) -> tensor<1024x128xbf16>
      %11 = bufferization.alloc_tensor() : tensor<1024x512xbf16>
      %12 = "pytorchsim.transfer"(%0, %6, %11, %c0, %c0, %c0, %8) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 2304], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<294912xbf16>, index, tensor<1024x512xbf16>, index, index, index, index) -> tensor<1024x512xbf16>
      %13 = "pytorchsim.dot"(%10, %12, %arg9) <{indexing_maps = [#map, #map1, #map2]}> : (tensor<1024x128xbf16>, tensor<1024x512xbf16>, tensor<512x128xf32>) -> tensor<512x128xf32>
      scf.yield %13 : tensor<512x128xf32>
    }
    "pytorchsim.transfer"(%1, %c0, %4, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [128, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<65536xf32>, index, tensor<512x128xf32>, index, index) -> ()
    return
  }
}
"""


def a_dot_is_cut_to_the_steps_of_its_loop():
    """Breaks if a bound that ends where a loop's step does, known once the trips are, leaves a dot's K at the block."""
    ctx, m = _parsed(_WINDOWED_DOT)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        shapes = _fresh_shapes(m)
    assert sorted(shapes) == [[512, 128], [768, 128], [768, 512]], shapes


# 3072 features of 256 rows in a tile of 4096, turned to lie along the rows and split in 32 heads of 64 pairs, whose two
# halves are stored apart, 24 heads of them
_SPLIT_AXIS = """module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @split_axis_kernel(%arg0: memref<*xbf16>, %arg1: memref<*xbf16>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
    %c0 = arith.constant 0 : index
    %c24 = arith.constant 24 : index
    %c3072 = arith.constant 3072 : index
    %0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [786432], strides: [1] : memref<*xbf16> to memref<786432xbf16>
    %1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [786432], strides: [1] : memref<*xbf16> to memref<786432xbf16>
    %2 = bufferization.alloc_tensor() : tensor<4096x256xbf16>
    %3 = "pytorchsim.transfer"(%0, %c0, %2, %c0, %c0, %c0, %c3072) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1, 3072], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<786432xbf16>, index, tensor<4096x256xbf16>, index, index, index, index) -> tensor<4096x256xbf16>
    %4 = bufferization.alloc_tensor() : tensor<256x4096xbf16>
    %5 = "pytorchsim.convert_layout"(%3, %4) <{dst_perm = array<i64: 0, 1>, src_perm = array<i64: 1, 0>}> : (tensor<4096x256xbf16>, tensor<256x4096xbf16>) -> tensor<256x4096xbf16>
    %expanded = tensor.expand_shape %5 [[0], [1, 2, 3]] output_shape [256, 32, 64, 2] : tensor<256x4096xbf16> into tensor<256x32x64x2xbf16>
    %6 = bufferization.alloc_tensor() : tensor<256x32x2x64xbf16>
    %7 = "pytorchsim.convert_layout"(%expanded, %6) <{dst_perm = array<i64: 0, 1, 3, 2>, src_perm = array<i64: 0, 1, 2, 3>}> : (tensor<256x32x64x2xbf16>, tensor<256x32x2x64xbf16>) -> tensor<256x32x2x64xbf16>
    "pytorchsim.transfer"(%1, %c0, %7, %c0, %c0, %c0, %c24) <{async = true, bounded_dims = [1], direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [3072, 128, 1, 2], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}> : (memref<786432xbf16>, index, tensor<256x32x2x64xbf16>, index, index, index, index) -> ()
    return
  }
}
"""


def a_split_axis_is_cut_at_its_outermost_part():
    """Breaks if an axis a view splits in more than the lanes and their rounds keeps every tile that goes with it at the
    block of 4096 where 24 of its 32 heads are stored."""
    ctx, m = _parsed(_SPLIT_AXIS)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        shapes = _fresh_shapes(m)
    assert sorted(shapes) == [[256, 24, 2, 64], [256, 3072], [3072, 256]], shapes


# 1024 columns masked past 768, folded a lane round at a time into a tile written by lane rounds and merged again, of
# whose 8192 rows 4608 are stored.
_MERGED_AGAIN = """
module attributes {"ttg.threads-per-warp" = 128 : i32} {
  func.func @f(%dst: memref<?xf32>, %src: memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %n = arith.constant 4608 : index
    %e = tensor.empty() : tensor<1024x8192xf32>
    %t = tensor.empty() : tensor<1024x8192xf32>
    %in = "pytorchsim.transfer"(%src, %c0, %t, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>,
        dram_arg = 1 : i64, dram_strides = [1, 1024], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<?xf32>, index, tensor<1024x8192xf32>, index, index) -> tensor<1024x8192xf32>
    %x = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel"]} ins(%in : tensor<1024x8192xf32>) outs(%e : tensor<1024x8192xf32>) {
      ^bb0(%a: f32, %o: f32):
        linalg.yield %a : f32
    } -> tensor<1024x8192xf32>
    %rounds = tensor.expand_shape %x [[0, 1], [2]] output_shape [128, 8, 8192] : tensor<1024x8192xf32> into tensor<128x8x8192xf32>
    %f = tensor.empty() : tensor<1024x8192xf32>
    %to = tensor.expand_shape %f [[0, 1], [2]] output_shape [128, 8, 8192] : tensor<1024x8192xf32> into tensor<128x8x8192xf32>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
        iterator_types = ["parallel", "parallel", "parallel"]} ins(%rounds : tensor<128x8x8192xf32>) outs(%to : tensor<128x8x8192xf32>) {
      ^bb0(%a: f32, %o: f32):
        %d = arith.addf %a, %a : f32
        linalg.yield %d : f32
    } -> tensor<128x8x8192xf32>
    %whole = tensor.collapse_shape %y [[0, 1], [2]] : tensor<128x8x8192xf32> into tensor<1024x8192xf32>
    "pytorchsim.transfer"(%dst, %c0, %whole, %c0, %c0, %c0, %n) <{async = true, bounded_dims = [1],
        direction = #pytorchsim<direction store>, dram_arg = 0 : i64, dram_strides = [1, 1024],
        operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}>
        : (memref<?xf32>, index, tensor<1024x8192xf32>, index, index, index, index) -> ()
    return
  }
}
"""


# 1024 columns, those past 768 taken as 0 by a mask made as a tile of its own, summed a lane round at a time.
_MASK_TILE = """
module attributes {"ttg.threads-per-warp" = 128 : i32} {
  func.func @f(%dst: memref<?xf32>, %src: memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %n = arith.constant 768 : index
    %z = arith.constant 0.0 : f32
    %m = tensor.empty() : tensor<1024x64xi1>
    %mask = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel"]} outs(%m : tensor<1024x64xi1>) {
      ^bb0(%o: i1):
        %i = linalg.index 0 : index
        %c = arith.cmpi slt, %i, %n : index
        linalg.yield %c : i1
    } -> tensor<1024x64xi1>
    %t = tensor.empty() : tensor<1024x64xf32>
    %in = "pytorchsim.transfer"(%src, %c0, %t, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>,
        dram_arg = 1 : i64, dram_strides = [1, 1024], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<?xf32>, index, tensor<1024x64xf32>, index, index) -> tensor<1024x64xf32>
    %x = tensor.expand_shape %in [[0, 1], [2]] output_shape [128, 8, 64] : tensor<1024x64xf32> into tensor<128x8x64xf32>
    %k = tensor.expand_shape %mask [[0, 1], [2]] output_shape [128, 8, 64] : tensor<1024x64xi1> into tensor<128x8x64xi1>
    %e = tensor.empty() : tensor<128x64xf32>
    %zero = linalg.fill ins(%z : f32) outs(%e : tensor<128x64xf32>) -> tensor<128x64xf32>
    %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
        affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>],
        iterator_types = ["parallel", "reduction", "parallel"]}
        ins(%k, %x : tensor<128x8x64xi1>, tensor<128x8x64xf32>) outs(%zero : tensor<128x64xf32>) {
      ^bb0(%c: i1, %a: f32, %o: f32):
        %s = arith.select %c, %a, %z : f32
        %d = arith.addf %s, %o : f32
        linalg.yield %d : f32
    } -> tensor<128x64xf32>
    "pytorchsim.transfer"(%dst, %c0, %sum, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>,
        dram_arg = 0 : i64, dram_strides = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<?xf32>, index, tensor<128x64xf32>, index, index) -> ()
    return
  }
}
"""


def a_mask_made_as_a_tile_ends_what_a_sum_reads():
    """Breaks if a sum under a mask that is a tile walks the 8 lane rounds of the block where the mask ends after 6."""
    ctx, m = _parsed(_MASK_TILE)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        assert sorted(_fresh_shapes(m)) == [[128, 64], [768, 64], [768, 64]], _fresh_shapes(m)


def an_axis_split_and_merged_again_is_followed():
    """Breaks if a tile written by lane rounds and read whole keeps the block's 8192 rows where 4608 are stored."""
    ctx, m = _parsed(_MERGED_AGAIN)
    with ctx, ir.Location.unknown():
        fit.run(m, grid=())
        assert m.operation.verify()
        assert all(4608 in s and 8192 not in s for s in _fresh_shapes(m)), _fresh_shapes(m)


def _bounds_left(images, loop=False):
    """The bounded axes of the load that copies, a program an image (with `loop`, a trip), the 7 rows of 128 of each of
    `images` images in the scratchpad, one after another, on a tile of 8 rows."""
    slot = f"memref<128x{-(-7 * images // 8) * 8}xbf16, 1>"
    transfer = """<{{async = true, bounded_dims = [1], direction = #pytorchsim<direction {way}>, dram_arg = {arg} : i64,
      dram_strides = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>, pad = 0 : i64}}>"""
    ctx, m = _parsed(f"""module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  memref.global @scratchpad_argument0 : {slot}
  func.func @f(%x: memref<*xbf16> {{pytorchsim.memory = "scratchpad", pytorchsim.sizes = array<i64: {images}, 7, 128>,
      pytorchsim.strides = array<i64: 896, 128, 1>}}, %y: memref<*xbf16>) {{
    %c0 = arith.constant 0 : index
    %c7 = arith.constant 7 : index
    %c896 = arith.constant 896 : i32
    %first_image = arith.constant 0 : i32
    %images = arith.constant {images} : i32
    %step = arith.constant 1 : i32
    %from = memref.get_global @scratchpad_argument0 : {slot}
    %to = memref.reinterpret_cast %y to offset: [0], sizes: [{896 * images}], strides: [1]
      : memref<*xbf16> to memref<{896 * images}xbf16>
    {"scf.for %image = %first_image to %images step %step : i32 {" if loop else
     '%image = "pytorchsim.program_id"() <{axis = 0 : i32}> : () -> i32'}
    %first = arith.muli %image, %c896 : i32
    %at = arith.index_cast %first : i32 to index
    %tile = bufferization.alloc_tensor() : tensor<128x8xbf16>
    %read = "pytorchsim.transfer"(%from, %at, %tile, %c0, %c0, %c0, %c7) {transfer.format(way="load", arg=0)}
      : ({slot}, index, tensor<128x8xbf16>, index, index, index, index) -> tensor<128x8xbf16>
    "pytorchsim.transfer"(%to, %at, %read, %c0, %c0, %c0, %c7) {transfer.format(way="store", arg=1)}
      : (memref<{896 * images}xbf16>, index, tensor<128x8xbf16>, index, index, index, index) -> ()
    {"}" if loop else ""}
    return
  }}
}}""")
    with ctx, ir.Location.unknown():
        fit.run(m, grid=(1 if loop else images, 1, 1))
        assert m.operation.verify()
        (load,) = [o for o in walk(m.operation) if isinstance(o.opview, pytorchsim.TransferOp) and o.results]
    return len(ir.ArrayAttr(load.attributes["bounded_dims"])) if "bounded_dims" in load.attributes else 0


def a_scratchpad_read_keeps_its_bounds_where_the_last_programs_tile_passes_the_slot():
    """The eighth row of the tile, which nothing reads, is one of the slot's for every program of four images, of 32
    rows with the padding, and past the slot for the last of eight, of 56. Breaks if only the first program is seen."""
    assert _bounds_left(4) == 0, _bounds_left(4)
    assert _bounds_left(8) == 1, _bounds_left(8)


def a_scratchpad_read_keeps_its_bounds_where_a_loops_last_tile_passes_the_slot():
    """The same with a trip an image. Breaks if a loop's counter has no range: every read in a loop keeps its bounds."""
    assert _bounds_left(4, loop=True) == 0, _bounds_left(4, loop=True)
    assert _bounds_left(8, loop=True) == 1, _bounds_left(8, loop=True)


CASES = [bufferize_allocates_the_cut_tiles, a_copy_with_one_input_left_alone_goes_into_its_readers,
         a_reduce_reads_the_loaded_tile_a_later_write_goes_beside,
         a_reduce_reads_the_loaded_tile_a_later_write_of_a_part_goes_beside,
         a_scratchpad_read_keeps_its_bounds_where_the_last_programs_tile_passes_the_slot,
         a_scratchpad_read_keeps_its_bounds_where_a_loops_last_tile_passes_the_slot,
         a_dot_is_cut_to_what_its_store_keeps_and_its_product_reaches, a_dot_keeps_k_where_no_padding_is_0,
         a_broadcast_copy_is_cut_through, a_dot_operand_through_a_merging_collapse_keeps_k_with_the_other,
         a_merged_view_is_cut_on_its_outermost_axis_below_the_lanes,
         a_merged_view_with_no_subview_keeps_its_class_and_says_so, a_gather_keeps_its_index_tile_with_its_tile,
         broadcast_rows_are_cut_to_the_rows_read, a_gather_of_windows_is_cut_to_the_rows_summed,
         lane_rounds_broadcast_to_rows_are_cut_to_those_read, a_split_axis_is_cut_at_its_outermost_part,
         a_dot_is_cut_to_the_steps_of_its_loop, an_axis_split_and_merged_again_is_followed,
         a_mask_made_as_a_tile_ends_what_a_sum_reads]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
