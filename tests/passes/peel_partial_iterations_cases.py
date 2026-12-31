"""The last iteration of a loop whose step does not divide its range stands after the loop, on the counter's last value
(pytorchsim-peel-partial-iterations), and what `x < N` leaves of a tile is then a constant in the loop and after it
(resolve_masks): the whole tile and its rest.
    python3 tests/passes/peel_partial_iterations_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_independent import peel_partial_iterations, resolve_masks  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, int_array, loop_bounds, walk  # noqa: E402

_MOD = """
module {{
  func.func @f(%x: memref<*xf32>, %n: i32) -> i32 {{
    %c0 = arith.constant 0 : i32
    %c512 = arith.constant 512 : i32
    %end = arith.constant {end} : i32
    %c0_index = arith.constant 0 : index
    %c1_index = arith.constant 1 : index
    %c512_index = arith.constant 512 : index
    %end_index = arith.constant {end} : index
    %sum = scf.for %i = %c0 to {bound} step %c512 iter_args(%acc = %c0) -> (i32) : i32 {{
      %start = arith.index_cast %i : i32 to index
      %last = arith.addi %start, %c512_index : index
      %in = arith.minsi %last, %end_index : index
      %in_or_none = arith.maxsi %in, %start : index
      %live = arith.subi %in_or_none, %start : index
      %p = "tts.make_tptr"(%x, %c1_index, %start, %c0_index) <{{operandSegmentSizes = array<i32: 1, 1, 1, 1>,
        order = array<i32>, sizes = array<i64: 512>, static_offsets = array<i64: {dyn}>,
        static_shape = array<i64: {dyn}>, static_strides = array<i64: {dyn}>}}>
        : (memref<*xf32>, index, index, index) -> !tts.tptr<512xf32>
      %fill = arith.constant dense<0.0> : tensor<512xf32>
      %t = "tts.load"(%p, %live)
        <{{operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>, static_mask_dims = array<i64: {dyn}>}}>
        : (!tts.tptr<512xf32>, index) -> tensor<512xf32>
      "test.use"(%t) : (tensor<512xf32>) -> ()
      %next = arith.addi %acc, %i : i32
      scf.yield %next : i32
    }}
    return %sum : i32
  }}
}}"""


_KEPT = []    # the modules _run parsed, alive while a case walks their ops


def _run(end, bound="%end", resolve=False):
    """(the loops' bounds, the ops of @f) after the pass, and after resolve_masks' ends known over the loops."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(_MOD.format(end=end, bound=bound, dyn=ir.ShapedType.get_dynamic_size()))
        _KEPT.append(module)
        peel_partial_iterations.run(module)
        if resolve:
            resolve_masks._rewrite_subviews_known_over_the_grid(module, None)
        assert module.operation.verify()
        ops = list(walk(module.operation))
        return [loop_bounds(o) for o in ops if o.name == "scf.for"], ops


def a_partial_last_iteration_stands_after_its_loop():
    """Breaks if the loop keeps a trip that runs past its range, or if what is left of one whole trip stays a loop."""
    for end, loops, bodies in ((1600, [(0, 1536, 512)], 2), (1000, [], 2)):
        got, ops = _run(end)
        assert got == loops and sum(o.name == "test.use" for o in ops) == bodies, (end, got)


def a_loop_of_whole_iterations_stays():
    """Breaks if a loop whose step divides its range, or whose end only the run knows, is peeled."""
    for end, bound, loops in ((1536, "%end", [(0, 1536, 512)]), (1600, "%n", [(0, None, 512)])):
        got, ops = _run(end, bound)
        assert got == loops and sum(o.name == "test.use" for o in ops) == 1, (end, bound, got)


def a_value_carried_out_of_the_loop_is_the_last_iterations():
    """Breaks if what reads the loop's result misses the iteration after it: 0 + 512 of 1000."""
    _, ops = _run(1000)
    returned = [o for o in ops if o.name == "func.return"][0]
    assert const_int(returned.operands[0]) == 512, returned


def a_mask_is_the_whole_tile_in_the_loop_and_a_constant_after_it():
    """Breaks if either part of the tile is still masked at run time."""
    for end, parts in ((1600, [512, 64]), (1000, [512, 488]), (1536, [512])):
        _, ops = _run(end, resolve=True)
        got = [list(int_array(o.attributes["static_mask_dims"])) for o in ops if o.name == "tts.load"]
        assert got == [[n] for n in parts], (end, got)


CASES = [a_partial_last_iteration_stands_after_its_loop, a_loop_of_whole_iterations_stays,
         a_value_carried_out_of_the_loop_is_the_last_iterations,
         a_mask_is_the_whole_tile_in_the_loop_and_a_constant_after_it]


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
