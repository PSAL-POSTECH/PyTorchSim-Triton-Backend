"""A reduce over several last dims is one nest: pytorchsim-vectorize builds a loop for each outer dim around the
vector's, all handing one vector of partial results on, folded once a row, and tpu-legalize-vectors cuts that vector.
    python3 tests/passes/reduce_nest_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import vectorize  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_vectors  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import loop_bounds, op_of, walk  # noqa: E402

LANES, VLEN = 128, 256
TILE, ROW = "memref<128x3x2x91xf32, 1>", "memref<128xf32, 1>"
ID, KEPT = "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>", "affine_map<(d0, d1, d2, d3) -> (d0)>"
SUM = f"""func.func @f(%t: {TILE}, %r: {ROW}) {{
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%r : {ROW})
  linalg.reduce ins(%t : {TILE}) outs(%r : {ROW}) dimensions = [1, 2, 3]
    (%a: f32, %o: f32) {{
      %y = arith.addf %a, %o : f32
      linalg.yield %y : f32
    }}
  return
}}
"""
SUM_BESIDE_ITS_TILE = f"""func.func @f(%t: {TILE}, %u: {TILE}, %r: {ROW}) {{
  linalg.generic {{indexing_maps = [{ID}, {ID}, {KEPT}],
                  iterator_types = ["parallel", "reduction", "reduction", "reduction"]}}
      ins(%t : {TILE}) outs(%u, %r : {TILE}, {ROW}) {{
  ^bb0(%a: f32, %p: f32, %o: f32):
    %x = arith.negf %a : f32
    %y = arith.addf %x, %o : f32
    linalg.yield %x, %y : f32, f32
  }}
  return
}}
"""
WIDE = "memref<128x3x128xf32, 1>"
LEAST_AND_MOST = f"""func.func @f(%t: {WIDE}, %l: {ROW}, %m: {ROW}) {{
  linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0)>,
                                   affine_map<(d0, d1, d2) -> (d0)>],
                  iterator_types = ["parallel", "reduction", "reduction"]}}
      ins(%t : {WIDE}) outs(%l, %m : {ROW}, {ROW}) {{
  ^bb0(%a: f32, %o: f32, %p: f32):
    %x = arith.minnumf %a, %o : f32
    %y = arith.maxnumf %a, %p : f32
    linalg.yield %x, %y : f32, f32
  }}
  return
}}
"""
ROUNDS, ROWS = "memref<128x8x32xf32, 1>", "memref<128x32xf32, 1>"
MOST_OF_LIVE_ROWS = f"""func.func @f(%t: {ROUNDS}, %r: {ROWS}) {{
  %n = arith.constant 28 : index
  %z = arith.constant 0.0 : f32
  linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>],
                  iterator_types = ["parallel", "reduction", "parallel"]}}
      ins(%t : {ROUNDS}) outs(%r : {ROWS}) {{
  ^bb0(%a: f32, %o: f32):
    %i = linalg.index 2 : index
    %c = arith.cmpi slt, %i, %n : index
    %x = arith.select %c, %a, %z : f32
    %y = arith.maxnumf %x, %o : f32
    linalg.yield %y : f32
  }}
  return
}}
"""


def _vectorized(text):
    m = ir.Module.parse(text)
    vectorize.run(m, lanes=LANES)
    assert m.operation.verify()
    return m


def _get_loop_carried_types(m):
    """(bounds, type of the first iter_arg) of each loop with iter_args, outermost first."""
    return [(loop_bounds(o), str(o.results[0].type)) for o in walk(m.operation) if o.name == "affine.for" and o.results]


def _widths(m, name, k):
    """The type of operand or result `k` of each op `name`."""
    return [str((list(o.results) or list(o.operands))[k].type) for o in walk(m.operation) if o.name == name]


def one_loop_per_reduced_dim_and_one_horizontal_reduction():
    """Fails if a reduction over several dims is refused, or has a vector.reduction per iteration of an outer loop."""
    m = _vectorized(SUM)
    want = "vector<91xf32>"
    assert _get_loop_carried_types(m) == [((0, 3, 1), want), ((0, 2, 1), want), ((0, 91, 91), want)], str(m)
    assert len(_widths(m, "vector.reduction", 0)) == 1, str(m)


def elementwise_output_is_stored_in_the_innermost_loop():
    """Fails if an elementwise output beside a reduction over several dims is not stored where it is computed."""
    m = _vectorized(SUM_BESIDE_ITS_TILE)
    inner = [o for o in walk(m.operation) if o.name == "affine.for" and vectorize.REDUCE_LOOP in o.attributes]
    assert len(inner) == 1 and len(_get_loop_carried_types(m)) == 3, str(m)
    assert [o.name for o in walk(inner[0]) if o.name.startswith("affine.vector")] == [
        "affine.vector_load", "affine.vector_store"], str(m)
    assert _widths(m, "affine.vector_store", 0) == ["vector<91xf32>", "vector<1xf32>"], str(m)


def enclosing_loops_carry_the_legalized_vector_width():
    """Fails if the enclosing loops keep the width before legalization: 91 elements are eleven iterations of 8 and
    a remainder of 3, whose accumulators the next iteration of the outer loops takes."""
    m = _vectorized(SUM)
    legalize_vectors.run(m, lanes=LANES, vlen=VLEN)
    assert m.operation.verify()
    v8, v3 = "vector<8xf32>", "vector<3xf32>"
    assert _get_loop_carried_types(m) == [
        ((0, 3, 1), v8), ((0, 2, 1), v8), ((0, 88, 8), v8), ((88, 91, 3), v3)], str(m)
    assert "vector<91xf32>" not in str(m), str(m)


def split_accumulators_are_combined_before_the_outer_yield():
    """Fails if the enclosing loop carries the split accumulators separately, or drops one of them."""
    m = _vectorized(LEAST_AND_MOST)
    legalize_vectors.run(m, lanes=LANES, vlen=VLEN)
    assert m.operation.verify()
    outer, inner = [o for o in walk(m.operation) if o.name == "affine.for" and o.results]
    sets = len(inner.results) // 2
    assert sets > 1 and (loop_bounds(outer), len(outer.results)) == ((0, 3, 1), 2), str(m)
    assert loop_bounds(inner) == (0, 128, sets * VLEN // 32) and len(inner.results) == 2 * sets, str(m)
    around = [o.operation for o in outer.regions[0].blocks[0].operations]
    assert [o.name for o in around] == [
        "affine.for", *["arith.minnumf"] * (sets - 1), *["arith.maxnumf"] * (sets - 1), "affine.yield"], str(m)
    for k, ops in enumerate((around[1:sets], around[sets:-1])):
        taken = [v for o in ops for v in o.operands]
        assert all(taken.count(r) == 1 for r in list(inner.results)[k::2]), str(m)


def an_index_of_the_vector_dim_starts_at_its_own_loop():
    """Fails if the row number of a vector beside a reduced dim starts at the reduce's loop: a mask on the rows then
    moves up by one row an iteration."""
    m = _vectorized(MOST_OF_LIVE_ROWS)
    start = [o.operands[0] for o in walk(m.operation) if o.name == "vector.broadcast"
             and any(op_of(u.owner).name == "arith.addi" for u in o.results[0].uses)]
    assert [loop_bounds(v.owner.owner) for v in start] == [(0, 32, 32)], str(m)


CASES = [one_loop_per_reduced_dim_and_one_horizontal_reduction, elementwise_output_is_stored_in_the_innermost_loop,
         enclosing_loops_carry_the_legalized_vector_width,
         split_accumulators_are_combined_before_the_outer_yield, an_index_of_the_vector_dim_starts_at_its_own_loop]


def main():
    failed = 0
    for case in CASES:
        try:
            with ir.Context() as ctx, ir.Location.unknown():
                ctx.allow_unregistered_dialects = True
                case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:1500]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
