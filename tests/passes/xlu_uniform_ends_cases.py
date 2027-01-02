"""A copy from a UNIFORM buffer is each lane's copy from its own bank; a copy into one lists every
lane (lower_convert_layout); a vector broadcast along the lanes is gathered into one UNIFORM row
(materialize_layouts).
    python3 tests/passes/xlu_uniform_ends_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from mlir.dialects import linalg, tensor, vector  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_convert_layout  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.xlu import (  # noqa: E402
    RunsOfRows, XLU_TRANSPOSE, plan_of, shuffle_tiles, shuffle_words)
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import indexing_maps, walk  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import materialize_layouts  # noqa: E402

pytorchsim.register()


def _any(classes, cls):
    return any(issubclass(c, cls) for c in classes)


LANES = 128
U = "memref<1x16xf32, 1>"
B = "memref<128x1x16xf32, 1>"
BROADCAST = f"""
  "pytorchsim.convert_layout"(%u, %b) <{{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1, 2>,
      src_perm = array<i64: 0, 1>}}> : ({U}, {B}) -> ()"""


def _lowered(args, body):
    """`(move mode, rounds)` of every move lowered and the view class of every op,
    after lower_convert_layout ran on a function of `args` and `body`."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f"func.func @f({args}) {{\n{body}\n  return\n}}\n")
        moves, lower_one = [], lower_convert_layout._lower_one_xlu_move

        def record(move, mode, plan, *rest):
            moves.append((mode, plan))
            return lower_one(move, mode, plan, *rest)
        lower_convert_layout._lower_one_xlu_move = record
        try:
            lower_convert_layout.run(m, subtarget=machine.subtarget())
        finally:
            lower_convert_layout._lower_one_xlu_move = lower_one
        assert m.operation.verify()
        return moves, [type(o.opview) for o in walk(m.operation)]


def a_column_into_a_uniform_row_is_no_crossing():
    pairs = [((f, 0), (lane, f)) for f in range(16) for lane in range(LANES)]
    assert plan_of(XLU_TRANSPOSE, pairs, [16], [1, 16], LANES, False) is None
    moves, _ = _lowered(f"%c: memref<16xf32, 1>, %u: {U}", f"""
  "pytorchsim.convert_layout"(%c, %u) <{{dst_perm = array<i64: 0, 1>, src_perm = array<i64: 0>}}>
      : (memref<16xf32, 1>, {U}) -> ()""")
    assert [(k, len(r)) for k, r in moves] == [("shuffle", 1)], moves


def rows_computed_in_parts_cross_at_once():
    pairs = [((c, p * 8 + q), (q * 16 + p, c)) for p in range(16) for q in range(8) for c in range(LANES)]
    assert plan_of(XLU_TRANSPOSE, pairs, [LANES, 16, 8], [LANES, LANES], LANES, False) == [
        (0, RunsOfRows(8, 16, 1), 0, 1, LANES, LANES)]


def parts_of_a_lane_round_cross_in_tiles_of_their_own():
    """[200, 192] out of rows 256 wide: 64 columns past a lane round, 72 rows past one."""
    pairs = [((r % LANES, r // LANES * 256 + c), (c % LANES, c // LANES * 200 + r))
             for r in range(200) for c in range(192)]
    assert plan_of(XLU_TRANSPOSE, pairs, [LANES, 512], [LANES, 400], LANES, False) == [
        (0, 1, 0, 1, LANES, LANES), (128, 1, 200, 1, 64, LANES),
        (256, 1, 128, 1, LANES, 72), (384, 1, 328, 1, 64, 72)]


def a_row_picked_into_a_uniform_buffer_is_one_lane_sent_to_every_lane():
    moves, _ = _lowered(f"%d: memref<8x4xf32, 1>, %u: memref<1x4xf32, 1>", """
  "pytorchsim.convert_layout"(%d, %u) <{src_perm = array<i64: 0, 1>, dst_perm = array<i64: 0, 1>,
      static_offsets = array<i64: 3, 0>, static_sizes = array<i64: 1, 4>,
      static_strides = array<i64: 1, 1>}> : (memref<8x4xf32, 1>, memref<1x4xf32, 1>) -> ()""")
    assert len(moves) == 1, moves
    assert moves == [("shuffle", [((0, 3), (1, 0, 0, None), 0, 4)])], moves


def a_broadcast_of_a_uniform_row_is_copied_in_lane():
    moves, views = _lowered(f"%u: {U}, %b: {B}", BROADCAST)
    assert moves == [] and _any(views, vector.TransferWriteOp), (moves, views)


def a_fold_result_also_stored_is_copied_in_lane():
    moves, views = _lowered(f"%d: memref<2x16xf32, 1>, %u: {U}, %b: {B}, %o: memref<16xf32>", f"""
  %c0 = arith.constant 0 : index
  "pytorchsim.distributed_reduction"(%d, %u) ({{
    ^bb0(%ca: f32, %cb: f32):
      %cc = arith.maximumf %ca, %cb : f32
      "pytorchsim.yield"(%cc) : (f32) -> ()
  }})
      : (memref<2x16xf32, 1>, {U}) -> ()
  "pytorchsim.transfer"(%o, %c0, %u, %c0, %c0) <{{direction = #pytorchsim<direction store>,
      dram_arg = 3 : i64,
      dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}>
      : (memref<16xf32>, index, {U}, index, index) -> (){BROADCAST}""")
    assert moves == [] and _any(views, pytorchsim.DistributedReductionOp), (moves, views)
    assert _any(views, vector.TransferWriteOp), views


def a_uniform_row_into_one_row_of_a_spread_buffer_stays_a_move():
    """Each lane's copy from its own bank would write that row in all 128 lanes, over the rows the
    other lanes hold; the copy writes lane 5's alone."""
    moves, _ = _lowered(f"%u: {U}, %d: memref<128x16xf32, 1>", f"""
  "pytorchsim.convert_layout"(%u, %d) <{{src_perm = array<i64: 0, 1>, dst_perm = array<i64: 0, 1>,
      static_offsets = array<i64: 5, 0>, static_sizes = array<i64: 1, 16>,
      static_strides = array<i64: 1, 1>, into_window}}> : ({U}, memref<128x16xf32, 1>) -> ()""")
    assert len(moves) == 1, moves
    assert moves[0][0] == "shuffle" and {by[3] for _, by, *_ in moves[0][1]} == {(5, 6)}, moves



def _tiles(elt, n, by, widths=()):
    """(first row, rows) of each tile of a shuffle's run of `n` rows of `elt`, and the words each crosses as."""
    vlen = machine.subtarget().vlen_bits
    with ir.Context():
        ty = ir.Type.parse(elt)
        tiles = shuffle_tiles(n, by, ty, vlen, widths)
        return tiles, [shuffle_words(rows, ty, vlen) for _, rows in tiles]


def rows_that_run_on_in_a_lane_cross_a_register_at_a_time():
    """Two bf16 rows a word, as the v6e's vrot.lane.b32; rows from a lane each, or past the last word, a word each."""
    turned, spread = (1, 0, 1, (64, 128)), (0, 1, 0, None)
    assert _tiles("bf16", 20, turned) == ([(0, 16), (16, 4)], [8, 4])
    assert _tiles("bf16", 19, turned) == ([(0, 16), (16, 3)], [8, 3])
    assert _tiles("f32", 20, turned) == ([(0, 8), (8, 8), (16, 4)], [8, 8, 4])
    assert _tiles("bf16", 16, spread) == ([(0, 8), (8, 8)], [8, 8])
    assert _tiles("bf16", 16, turned, [8]) == ([(0, 8), (8, 8)], [8, 8])


GATHER = """
  %r = linalg.broadcast ins(%s : tensor<64xf32>) outs(%i : tensor<512x64xf32>) dimensions = [0]
  %o = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
      affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%r, %w : tensor<512x64xf32>, tensor<512x64xf32>) outs(%i : tensor<512x64xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %m = arith.mulf %a, %b : f32
      linalg.yield %m : f32
  } -> tensor<512x64xf32>"""


def _broadcast_rewritten(tail, check):
    """`check(copies, generics, views)` -- the copies' and the generics' ops and every op's view
    class -- after pytorchsim-materialize-layouts rewrote the lane broadcast of a [64] vector over [512, 64]
    that GATHER and `tail` read."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(
            "func.func @f(%s: tensor<64xf32>, %i: tensor<512x64xf32>, %w: tensor<512x64xf32>,"
            " %v: tensor<64xf32>) {"
            f"{GATHER}{tail}\n  return\n}}\n")
        materialize_layouts._rewrite_broadcast_across_lanes(
            next(o for o in walk(m.operation) if o.name == "linalg.broadcast"))
        assert m.operation.verify()
        ops = list(walk(m.operation))
        check([o for o in ops if o.name == pytorchsim.ConvertLayoutOp.OPERATION_NAME],
              [o for o in ops if o.name == "linalg.generic"], [type(o.opview) for o in ops])


def _row_ty():
    return ir.RankedTensorType.get([1, 64], ir.F32Type.get())


def _reads_the_row(gen, k=0):
    """Whether operand `k` of `gen` is the [1, 64] row, read through a map of axis 0 at 0, then d1."""
    exprs = list(indexing_maps(gen)[k].results)
    return (gen.operands[k].type == _row_ty() and isinstance(exprs[0], ir.AffineConstantExpr)
            and ir.AffineConstantExpr(exprs[0]).value == 0 and isinstance(exprs[1], ir.AffineDimExpr)
            and ir.AffineDimExpr(exprs[1]).position == 1)


def a_vector_broadcast_along_the_lanes_is_one_uniform_row_read_through_maps():
    def check(copies, gens, _views):
        assert [c.results[0].type for c in copies] == [_row_ty()], copies
        assert len(gens) == 1 and _reads_the_row(gens[0]), gens
    _broadcast_rewritten("", check)


def a_reader_that_states_no_map_takes_the_row_copied_in_lane():
    """Breaks if a reader of no LinalgOp maps is handed the [1, 64] row it cannot read."""
    def check(copies, gens, views):
        assert [c.results[0].type for c in copies] == [
            _row_ty(), ir.RankedTensorType.get([512, 64], ir.F32Type.get())], copies
        assert _reads_the_row(gens[0]) and _any(views, tensor.CollapseShapeOp), views
    _broadcast_rewritten("\n  %x = tensor.extract_slice %r[0, 0] [8, 64] [1, 1]"
                         " : tensor<512x64xf32> to tensor<8x64xf32>", check)


def a_named_reader_reads_the_row_as_the_generic_of_its_maps():
    """Breaks if a reader is chosen by its op name: linalg.reduce and linalg.map state their maps
    through LinalgOp, so each becomes a generic reading the row, and nothing is copied in lane."""
    def check(copies, gens, views):
        assert [c.results[0].type for c in copies] == [_row_ty()], copies
        assert len(gens) == 3 and all(_reads_the_row(g) for g in gens), gens
        assert not _any(views, linalg.ReduceOp) and not _any(views, linalg.MapOp), views
        reds = [g for g in gens if "reduction" in str(g.attributes["iterator_types"])]
        assert len(reds) == 1, gens
    _broadcast_rewritten("""
  %e = tensor.empty() : tensor<512xf32>
  %x = linalg.reduce ins(%r : tensor<512x64xf32>) outs(%e : tensor<512xf32>) dimensions = [1]
    (%a: f32, %b: f32) { %c = arith.addf %a, %b : f32
      linalg.yield %c : f32 }
  %y = linalg.map ins(%r, %w : tensor<512x64xf32>, tensor<512x64xf32>) outs(%i : tensor<512x64xf32>)
    (%a: f32, %b: f32, %c: f32) { %d = arith.subf %a, %b : f32
      linalg.yield %d : f32 }""", check)


def a_fold_over_the_lanes_of_the_broadcast_takes_the_row_copied_in_lane():
    """Breaks if a reader's map drops axis 0 when nothing else bounds the loop over it: a sum over the
    lanes of the broadcast would lose its trip count, so it reads the row copied in every lane."""
    def check(copies, gens, views):
        assert [c.results[0].type for c in copies] == [
            _row_ty(), ir.RankedTensorType.get([512, 64], ir.F32Type.get())], copies
        assert _any(views, linalg.ReduceOp), views
    _broadcast_rewritten("""
  %x = linalg.reduce ins(%r : tensor<512x64xf32>) outs(%v : tensor<64xf32>) dimensions = [0]
    (%a: f32, %b: f32) { %c = arith.addf %a, %b : f32
      linalg.yield %c : f32 }""", check)


def a_gather_into_a_uniform_row_is_one_lane_round():
    moves, _ = _lowered(f"%c: memref<64xf32, 1>, %u: memref<1x64xf32, 1>", """
  "pytorchsim.convert_layout"(%c, %u) <{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1>,
      src_perm = array<i64: 0>}> : (memref<64xf32, 1>, memref<1x64xf32, 1>) -> ()""")
    assert [(k, len(r)) for k, r in moves] == [("shuffle", 1)], moves


CASES = [a_column_into_a_uniform_row_is_no_crossing,
         rows_computed_in_parts_cross_at_once,
         a_row_picked_into_a_uniform_buffer_is_one_lane_sent_to_every_lane,
         a_broadcast_of_a_uniform_row_is_copied_in_lane,
         a_fold_result_also_stored_is_copied_in_lane,
         a_uniform_row_into_one_row_of_a_spread_buffer_stays_a_move,
         rows_that_run_on_in_a_lane_cross_a_register_at_a_time,
         a_vector_broadcast_along_the_lanes_is_one_uniform_row_read_through_maps,
         a_reader_that_states_no_map_takes_the_row_copied_in_lane,
         a_named_reader_reads_the_row_as_the_generic_of_its_maps,
         a_fold_over_the_lanes_of_the_broadcast_takes_the_row_copied_in_lane,
         a_gather_into_a_uniform_row_is_one_lane_round]

if __name__ == "__main__":
    bad = 0
    for c in CASES:
        try:
            c()
            print(f"ok   {c.__name__}")
        except Exception as e:
            bad += 1
            print(f"FAIL {c.__name__}: {type(e).__name__}: {e}")
    sys.exit(1 if bad else 0)
