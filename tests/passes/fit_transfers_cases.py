"""pytorchsim-legalize-transfers on transfers no Triton kernel reaches: bounds on a size-1
axis, a nonzero sram_offset, a uniform tile or a cut of rank > 4, a delinearized axis bounded at run time; and a
folded gather's index tile, one entry per position, folded with its data tile; bounds that take in a whole axis, of a
gather too.
    python3 tests/passes/fit_transfers_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.support.descriptor import DMA_DIMS  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_transfers
from pytorchsim_triton_compiler.support import ir_utils
from pytorchsim_triton_compiler.dialect.pytorchsim import TransferOp, operand_number  # noqa: E402

_MOD = """
module {{
  memref.global "private" @spad : memref<{shape}xf32, 1>
  func.func @f(%x: memref<65536xf32>, %lo: index, %hi: index) {{
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %s = memref.get_global @spad : memref<{shape}xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %s, {sidx}, %c0{clamp}) <{{direction = #pytorchsim<direction {kind}>,
        dram_arg = 0 : i64,
        dram_strides = {dstride}{mask}{cut}, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, {nclamp}, 0, 0, 0>}}>
        : (memref<65536xf32>, index, memref<{shape}xf32, 1>, index, index{bounds_ty}) -> ()
    return
  }}
}}
"""


def _module(shape, dstride, masked=None, sidx="%c0", cut=None, kind="load", bounds="%lo, %hi"):
    axes = [] if masked is None else masked if isinstance(masked, list) else [masked]
    m = bool(axes)
    entries = ", ".join("array<i64" + (": " + ", ".join(map(str, e)) if e else "") + ">"
                        for e in (cut or []))
    return _MOD.format(shape="x".join(map(str, shape)), dstride=list(dstride), sidx=sidx,
                       cut=f", delinearize = [{entries}]" if cut else "",
                       kind=kind, clamp=", " + bounds if m else "", bounds_ty=", index, index" * len(axes),
                       nclamp=2 * len(axes),
                       mask=f", bounded_dims = {axes}, pad = 0 : i64" if m else "")


def _fit(text):
    from mlir.ir import Module
    module = Module.parse(text)
    before = [o for o in ir_utils.walk(module.operation) if o.name == TransferOp.OPERATION_NAME]
    parent_sidx = before[0].operands[operand_number(before[0], "sram_offset")]
    legalize_transfers.fit(module)
    assert module.operation.verify()
    after = [o for o in ir_utils.walk(module.operation) if o.name == TransferOp.OPERATION_NAME]
    return module, after, parent_sidx


def _shape(tx):
    from mlir.ir import MemRefType
    return list(MemRefType(tx.operands[operand_number(tx, "sram")].type).shape)


def _masked(tx):
    from mlir.ir import ArrayAttr, IntegerAttr
    return [IntegerAttr(a).value for a in ArrayAttr(tx.attributes["bounded_dims"])]


def peel_keeps_a_bounded_unit_axis():
    module, after, _ = _fit(_module([4, 1, 2, 2, 2, 8], [4096, 2048, 512, 128, 32, 1], masked=1))
    assert len(after) == 1, after
    shape, masked = _shape(after[0]), _masked(after[0])
    assert len(shape) <= 4 and all(shape[a] == 1 for a in masked) and masked, (shape, masked)


def fold_keeps_a_bounded_unit_axis_apart():
    module, after, _ = _fit(_module([4, 1, 2, 4, 8], [2048, 1024, 256, 32, 2], masked=1))
    shape, masked = _shape(after[0]), _masked(after[0])
    assert len(shape) <= 4 and all(shape[a] == 1 for a in masked) and masked, (shape, masked)


def fold_keeps_a_bounded_unit_axis_after_an_unnamed_one():
    module, after, _ = _fit(_module([4, 1, 1, 2, 4, 8], [256, 64, 64, 32, 8, 1], masked=2))
    assert len(after) == 1, after
    shape, masked = _shape(after[0]), _masked(after[0])
    assert len(shape) <= 4 and all(shape[a] == 1 for a in masked) and masked, (shape, masked)


def whole_bounds_leave_an_axis_to_peel():
    tile, steps = [4, 2, 3, 3, 2], [64, 0, 4096, 16, 1]
    module, after, _ = _fit(_module(tile, steps, masked=[2, 3, 1], bounds="%c0, %c3, %c0, %c3, %lo, %hi"))
    assert len(after) == 1 and len(_shape(after[0])) == 4 and len(_masked(after[0])) == 1, after
    try:
        _fit(_module(tile, steps, masked=[2, 3, 1], bounds="%lo, %hi, %lo, %hi, %lo, %hi"))
    except legalize_transfers.DescriptorCannotState:
        return
    raise AssertionError("an axis bounded at run time was peeled")


def peel_offsets_a_nonzero_sram_idx():
    module, after, parent = _fit(_module([4, 2, 2, 2, 8], [4096, 512, 128, 32, 1], sidx="%c3"))
    sidx = after[0].operands[operand_number(after[0], "sram_offset")]
    apply = sidx.owner
    assert apply.name == "affine.apply" and apply.operands[0] == parent, apply


def uniform_fold_keeps_its_lane_mark():
    module, after, _ = _fit(_module([1, 1, 2, 4, 8, 16], [0, 0, 512, 128, 16, 1]))
    shape = _shape(after[0])
    assert len(shape) <= 4 and shape[0] == 1, shape


def uniform_peel_is_refused():
    try:
        _fit(_module([1, 2, 2, 2, 2, 8], [0, 1024, 256, 64, 16, 1]))
    except NotImplementedError as e:
        assert "uniform tile" in str(e), e
        return
    raise AssertionError("a uniform tile was peeled")


def _subviews(after):
    from mlir.ir import ArrayAttr
    return [[ir_utils.int_array(a) for a in ArrayAttr(t.attributes["subview"])] for t in after]


def cut_fold_carries_the_digits():
    from mlir.ir import AffineAddExpr, AffineConstantExpr, AffineMapAttr
    cut = [[], [0, 32, 64, 32], [], [], []]
    module, after, parent = _fit(_module([4, 2, 2, 2, 8], [64, 32, 16, 8, 1], cut=cut))
    assert [_shape(t) for t in after] == [[4, 64]] * 2, [_shape(t) for t in after]
    assert _subviews(after) == [[[], [0, 32]], [[], [32, 64]]], _subviews(after)
    second = after[1].operands[operand_number(after[1], "dram_offset")].owner
    assert second.name == "affine.apply" and second.operands[0] == parent, second
    expr = AffineAddExpr(AffineMapAttr(second.attributes["map"]).value.results[0])
    assert AffineConstantExpr(expr.rhs).value == -32, expr


def cut_axis_is_never_peeled():
    from mlir.ir import Module
    cut = [[], [0, 2048, 4096, 2048], [], [], []]
    module = Module.parse(_module([4, 2, 2, 2, 8], [8192, 2048, 512, 64, 1], cut=cut))
    op = next(o for o in ir_utils.walk(module.operation) if o.name == TransferOp.OPERATION_NAME)
    tx = legalize_transfers.TransferFacts(op)
    fit = legalize_transfers.choose_fit(tx, DMA_DIMS)
    assert 1 not in fit.peeled and len(fit.peeled) == 1 and fit.dmas == 4, fit
    module, after, _ = _fit(_module([4, 2, 2, 2, 8], [8192, 2048, 512, 64, 1], cut=cut))
    assert _subviews(after) == [[[], [0, 1], [], []], [[], [1, 2], [], []]], _subviews(after)


def _masked_or_none(tx):
    return _masked(tx) if "bounded_dims" in tx.attributes else None


def cut_bounds_meet_each_subview():
    cut = [[0, 1, 6, 2]]
    module, after, _ = _fit(_module([8], [1], masked=0, cut=cut, bounds="%c0, %c3"))
    assert _subviews(after) == [[[0, 3]], [[3, 8]]], _subviews(after)
    assert [_masked_or_none(t) for t in after] == [None, [0]], [_masked_or_none(t) for t in after]
    module, after, _ = _fit(_module([8], [1], masked=0, cut=cut, bounds="%c0, %c3", kind="store"))
    assert _subviews(after) == [[[0, 3]]] and _masked_or_none(after[0]) is None, _subviews(after)


def cut_bounds_at_run_time_is_refused():
    try:
        _fit(_module([8], [1], masked=0, cut=[[0, 1, 6, 2]]))
    except NotImplementedError as e:
        assert "runtime bound" in str(e), e
        return
    raise AssertionError("a cut axis clamped at run time was split into static boxes")


_CHUNK = """
module {{
  memref.global "private" @spad : memref<8xf32, 1>
  func.func @f(%x: memref<64xf32>) {{
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %s = memref.get_global @spad : memref<8xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %s, %c0, %c0, %c0, %c3) <{{direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64,
        dram_strides = [1], bounded_dims = [0], pad = 0 : i64, subview = [array<i64: {subview}>],
        operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}}>
        : (memref<64xf32>, index, memref<8xf32, 1>, index, index, index, index) -> ()
    return
  }}
}}
"""


def verifier_takes_a_bounds_only_when_it_misses_the_subview():
    from mlir.ir import Module
    Module.parse(_CHUNK.format(subview="3, 8"))
    try:
        Module.parse(_CHUNK.format(subview="2, 8"))
    except Exception as e:  # noqa: BLE001
        assert "has a subview and bounds" in str(e), e
        return
    raise AssertionError("the verifier took a piece whose clamp meets its box")


_GATHER = """
module {
  memref.global "private" @spad : memref<8x2x8x2x8xf32, 1>
  memref.global "private" @idx : memref<8x2x8x2x8xi64, 1>
  func.func @f(%x: memref<9264xf32>) {
    %c0 = arith.constant 0 : index
    %s = memref.get_global @spad : memref<8x2x8x2x8xf32, 1>
    %i = memref.get_global @idx : memref<8x2x8x2x8xi64, 1>
    "pytorchsim.transfer"(%x, %c0, %s, %c0, %c0, %i) <{direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64,
        dram_strides = [0, 0, 0, 4640, 0], offset_stride = 1 : i64,
        operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}>
        : (memref<9264xf32>, index, memref<8x2x8x2x8xf32, 1>, index, index, memref<8x2x8x2x8xi64, 1>) -> ()
    return
  }
}
"""


def gather_fold_folds_its_index_tile():
    """A fold of a gather whose index tile holds one entry per position folds the index tile alike, as
    the runtime-attribute pass reads it beside the data tile (depthwise conv2d's stencil under grad)."""
    from mlir.ir import MemRefType
    module, after, _ = _fit(_GATHER)
    assert len(after) == 1, after
    index = MemRefType(after[0].operands[operand_number(after[0], "gather_indices")].type)
    assert len(_shape(after[0])) <= 4 and list(index.shape) == _shape(after[0]), (index, _shape(after[0]))


def gather_keeps_bounds_that_take_in_a_whole_axis():
    """The record of a gather's index was made before with the bounds the gather had then, a pair for each axis."""
    text = _GATHER.replace("%c0, %i)", "%c0, %i, %c0, %c8)").replace("1, 1, 0, 0, 0, 0>", "1, 1, 2, 0, 0, 0>").replace(
        "offset_stride", "bounded_dims = [4], pad = 0 : i64, offset_stride").replace(
        "xi64, 1>) ->", "xi64, 1>, index, index) ->").replace("%s =", "%c8 = arith.constant 8 : index\n    %s =", 1)
    _, after, _ = _fit(text)
    assert len(after) == 1 and len(_masked(after[0])) == 1, after


CASES = [peel_keeps_a_bounded_unit_axis, fold_keeps_a_bounded_unit_axis_apart,
         fold_keeps_a_bounded_unit_axis_after_an_unnamed_one,
         whole_bounds_leave_an_axis_to_peel, peel_offsets_a_nonzero_sram_idx, uniform_fold_keeps_its_lane_mark,
         uniform_peel_is_refused, cut_fold_carries_the_digits, cut_axis_is_never_peeled,
         cut_bounds_meet_each_subview, cut_bounds_at_run_time_is_refused,
         verifier_takes_a_bounds_only_when_it_misses_the_subview, gather_fold_folds_its_index_tile,
         gather_keeps_bounds_that_take_in_a_whole_axis]


def main():
    from mlir.ir import Context, Location
    bad = 0
    for case in CASES:
        ctx = Context()
        ctx.allow_unregistered_dialects = True
        with ctx, Location.unknown():
            try:
                case()
                print(f"ok    {case.__name__}")
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
