"""pytorchsim-fuse-elementwise-ops's reader-into-producer joins on IR no kernel reaches: the order readers
join in is the order of the tile's uses, whatever addresses the ops landed at, and a reduce over several last dims joins
as one over the last dim does.
    python3 tests/passes/fuse_readers_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops
from pytorchsim_triton_compiler.support.ir_utils import op_of, walk  # noqa: E402
from tensor_programs import Program, behind, walks  # noqa: E402

ID = "affine_map<(d0, d1) -> (d0, d1)>"
T = "tensor<4x4xf32>"


def _generic(name, x, init, body):
    return (f"  {name} = linalg.generic {{indexing_maps = [{ID}, {ID}], "
            f'iterator_types = ["parallel", "parallel"]}} ins({x} : {T}) outs({init} : {T}) {{\n'
            f"  ^bb0(%a: f32, %o: f32):\n    {body}\n    linalg.yield %s : f32\n  }} -> {T}\n")


TWO_READERS = (f"func.func @f(%x: {T}, %y: {T}, %w: {T}) -> ({T}, {T}) {{\n"
               f"  %e = tensor.empty() : {T}\n"
               + _generic("%p", "%x", "%e", "%s = arith.negf %a : f32")
               + _generic("%r1", "%p", "%y", "%s = arith.addf %a, %a : f32")
               + _generic("%r2", "%p", "%w", "%s = arith.mulf %a, %a : f32")
               + f"  return %r1, %r2 : {T}, {T}\n}}\n")


def _case(fn):
    def wrapped():
        with ir.Context() as ctx, ir.Location.unknown():
            ctx.allow_unregistered_dialects = True
            fn()
    wrapped.__name__ = fn.__name__
    return wrapped


@_case
def two_elementwise_readers_join_in_the_order_of_the_tiles_uses():
    kept, seen = [], set()
    for k in range(32):
        m = ir.Module.parse(TWO_READERS)
        kept.append(m)
        kept.extend(ir.Module.parse(TWO_READERS) for _ in range(k % 5))
        func = [o for o in walk(m.operation) if o.name == "func.func"][0]
        y, w = func.regions[0].blocks[0].arguments[1:3]
        p = [o for o in walk(m.operation) if o.name == "linalg.generic"][0].results[0]
        first = op_of(next(iter(p.uses)).owner)
        want = [y, w] if first.operands[1] == y else [w, y]
        fuse_elementwise_ops._rewrite_readers_into_producers(func)
        assert m.operation.verify()
        (g,) = [o for o in walk(m.operation) if o.name == "linalg.generic"]
        outs = list(g.operands)[len(g.operands) - len(g.results):]
        assert outs == want, k
        seen.add(tuple(o == y for o in outs))
    assert len(seen) == 1, seen


ROW = "tensor<4xf32>"
ONE_REDUCE = f"""func.func @f(%x: {ROW}, %z: {ROW}) -> {ROW} {{
  %e = tensor.empty() : {T}
  %p = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0)>, {ID}],
                       iterator_types = ["parallel", "parallel"]}} ins(%x : {ROW}) outs(%e : {T}) {{
  ^bb0(%a: f32, %o: f32):
    %i = linalg.index 1 : index
    %n = arith.index_cast %i : index to i32
    %c = arith.sitofp %n : i32 to f32
    %s = arith.addf %a, %c : f32
    linalg.yield %s : f32
  }} -> {T}
  %r = linalg.reduce {{ arith.addf }} ins(%p : {T}) outs(%z : {ROW}) dimensions = [1]
  return %r : {ROW}
}}
"""


@_case
def a_reduce_stays_out_of_an_op_nothing_else_bounds_its_dim_in():
    """A reduce over an axis only an index has: the tile it reads is what bounds the axis, so neither join takes it."""
    m = ir.Module.parse(ONE_REDUCE)
    func = [o for o in walk(m.operation) if o.name == "func.func"][0]
    fuse_elementwise_ops._rewrite_producers_into_reduces(func)
    fuse_elementwise_ops._rewrite_readers_into_producers(func)
    assert [o.name for o in walk(func) if o.name.startswith("linalg.r")] == ["linalg.reduce"], "the reduce is gone"


REDUCE_IN_AN_ARM = (f"func.func @f(%x: {T}, %z: {ROW}, %c: i1) -> ({ROW}, {T}) {{\n"
                    f"  %e = tensor.empty() : {T}\n"
                    + _generic("%p", "%x", "%e", "%s = arith.negf %a : f32")
                    + f"""  %r = scf.if %c -> ({ROW}) {{
    %t = linalg.reduce {{ arith.addf }} ins(%p : {T}) outs(%z : {ROW}) dimensions = [1]
    scf.yield %t : {ROW}
  }} else {{
    scf.yield %z : {ROW}
  }}
  return %r, %p : {ROW}, {T}
}}
""")


@_case
def a_tile_read_behind_the_branch_too_stays_out_of_a_reduce_in_its_arm():
    """The search for the reader's place among the ops of the arm ended past the module, and the process with it."""
    m = ir.Module.parse(REDUCE_IN_AN_ARM)
    func = [o for o in walk(m.operation) if o.name == "func.func"][0]
    fuse_elementwise_ops._rewrite_readers_into_producers(func)
    assert [o.name for o in walk(func) if o.name.startswith("linalg.r")] == ["linalg.reduce"], "the reduce is gone"


WIDE = (2, 3, 4)
SUM, LEAST, MOST = (f"%y = arith.{op} %a0, %o : f32" for op in ("addf", "minnumf", "maxnumf"))
FOLDED = ["parallel", "reduction", "reduction"]


@_case
def a_reduce_over_several_last_dims_joins_its_maker():
    """Breaks if only a reduce over the last dim joins, alone or beside another reader: its tile is then stored. Or if
    one joins an op that repeats a value along one of its dims: the loop of that dim then has no bound."""
    p = Program(x=WIDE)
    p.walk("p", WIDE, "%y = arith.negf %a0 : f32", "x")
    p.fold("l", "p", [1, 2], SUM)
    for returned in (["l"], ["l", "p"]):
        m = behind([fuse_elementwise_ops], p, *returned)
        assert walks(m) == [FOLDED], m
    p = Program(x=WIDE[::2])
    p.walk("p", WIDE, "%y = arith.negf %a0 : f32", ("x", [0, 2]))
    p.fold("l", "p", [1, 2], SUM)
    m = behind([fuse_elementwise_ops], p, "l")
    assert walks(m) == [["parallel"] * 3, "linalg.reduce"], m


@_case
def two_reduces_are_one_walk_when_they_fold_the_same_last_dims():
    """Breaks if a tile is walked once for each of them, or if a reduce of fewer dims is taken into the walk."""
    p = Program(x=WIDE)
    p.fold("lo", "x", [1, 2], LEAST, 9.0)
    p.fold("hi", "x", [1, 2], MOST, -9.0)
    p.fold("last", "x", [2], MOST, -9.0)
    m = behind([fuse_elementwise_ops], p, "lo", "hi")
    assert walks(m) == [FOLDED], m
    m = behind([fuse_elementwise_ops], p, "lo", "hi", "last")
    assert walks(m) == [FOLDED, "linalg.reduce"], m


CASES = [two_elementwise_readers_join_in_the_order_of_the_tiles_uses,
         a_reduce_stays_out_of_an_op_nothing_else_bounds_its_dim_in,
         a_tile_read_behind_the_branch_too_stays_out_of_a_reduce_in_its_arm,
         a_reduce_over_several_last_dims_joins_its_maker,
         two_reduces_are_one_walk_when_they_fold_the_same_last_dims]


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
