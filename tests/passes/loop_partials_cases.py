"""pytorchsim-fuse-elementwise-ops's _rewrite_loop_partials_into_rows on a loop whose carried tile has unit dims the
body, the yield and the reduce after it see through reshapes: it carries the rows the reduce makes, the units gone.
    python3 tests/passes/loop_partials_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

LOOP = """module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
func.func @f(%x: tensor<128x8x64x{e}>) -> (tensor<128x8x{e}>{more}) {{
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %z = arith.constant {zero} : {e}
  %t = tensor.empty() : {wide}
  %init = linalg.fill ins(%z : {e}) outs(%t : {wide}) -> {wide}
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> ({wide}) : i32 {{
    %a = tensor.collapse_shape %acc {groups} : {wide} into tensor<128x8x64x{e}>
    %o = tensor.empty() : tensor<128x8x64x{e}>
    %g = linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
        affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
        iterator_types = ["parallel", "parallel", "parallel"]}}
        ins(%a, %x : tensor<128x8x64x{e}>, tensor<128x8x64x{e}>) outs(%o : tensor<128x8x64x{e}>) {{
    ^bb0(%p: {e}, %v: {e}, %q: {e}):
      %s = {op} %p, %v : {e}
      linalg.yield %s : {e}
    }} -> tensor<128x8x64x{e}>
    %y = tensor.expand_shape %g {groups} output_shape {shape} : tensor<128x8x64x{e}> into {wide}
    scf.yield %y : {wide}
  }}
  %c = tensor.collapse_shape %r {groups} : {wide} into tensor<128x8x64x{e}>
  %u = tensor.empty() : tensor<128x8x{e}>
  %f = linalg.fill ins(%z : {e}) outs(%u : tensor<128x8x{e}>) -> tensor<128x8x{e}>
  %d = linalg.reduce ins(%c : tensor<128x8x64x{e}>) outs(%f : tensor<128x8x{e}>) dimensions = [2]
    (%in: {e}, %b: {e}) {{
      %s = {op} %in, %b : {e}
      linalg.yield %s : {e}
    }}
  return %d{also} : tensor<128x8x{e}>{more}
}}
}}"""


def _loop(shape, groups, e="f32", op="arith.addf", zero="0.0", read_twice=False):
    """(the carried type, the ops) of the loop above carrying a tile of `shape`, after the rewrite."""
    wide = "tensor<%sx%s>" % ("x".join(map(str, shape)), e)
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(LOOP.format(e=e, op=op, zero=zero, wide=wide, groups=groups, shape=shape,
                                        also=", %r" if read_twice else "", more=", " + wide if read_twice else ""))
        func = next(o for o in walk(m.operation) if o.name == "func.func")
        fuse_elementwise_ops._rewrite_loop_partials_into_rows(m, func)
        assert m.operation.verify()
        ops = list(walk(m.operation))
        return str(next(o for o in ops if o.name == "scf.for").results[0].type), [o.name for o in ops]


def _carries_the_rows(got, e="f32"):
    assert got[0] == f"tensor<128x8x{e}>", got[0]
    assert not {"linalg.reduce", "tensor.collapse_shape", "tensor.expand_shape"} & set(got[1]), got[1]


def a_unit_dim_after_the_lanes_is_seen_through():
    _carries_the_rows(_loop([128, 1, 8, 64], "[[0, 1], [2], [3]]"))


def unit_dims_anywhere_are_seen_through():
    _carries_the_rows(_loop([1, 128, 8, 1, 64, 1], "[[0, 1], [2, 3], [4, 5]]"))


def an_integer_sum_and_a_maximum_are_too():
    _carries_the_rows(_loop([128, 1, 8, 64], "[[0, 1], [2], [3]]", "i32", "arith.addi", "0"), "i32")
    _carries_the_rows(_loop([128, 1, 8, 64], "[[0, 1], [2], [3]]", "bf16", "arith.maxnumf", "0xFF80"), "bf16")


def a_dim_that_is_no_unit_is_left():
    carried, ops = _loop([128, 2, 4, 64], "[[0], [1, 2], [3]]")
    assert carried == "tensor<128x2x4x64xf32>" and "linalg.reduce" in ops, carried


def a_tile_read_again_after_the_loop_is_left():
    carried, ops = _loop([128, 1, 8, 64], "[[0, 1], [2], [3]]", read_twice=True)
    assert carried == "tensor<128x1x8x64xf32>" and "linalg.reduce" in ops, carried


CASES = [a_unit_dim_after_the_lanes_is_seen_through, unit_dims_anywhere_are_seen_through,
         an_integer_sum_and_a_maximum_are_too, a_dim_that_is_no_unit_is_left,
         a_tile_read_again_after_the_loop_is_left]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {e!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
