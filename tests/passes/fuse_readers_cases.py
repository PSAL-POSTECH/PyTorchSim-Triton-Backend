"""pytorchsim-fuse-elementwise-ops's reader-into-producer joins on IR no kernel reaches: the order readers
join in is the order of the tile's uses, whatever addresses the ops landed at, a reduce over several last dims joins as
one over the last dim does, a tile is not stored beside its cast, and two of one type are made in one walk.
    python3 tests/passes/fuse_readers_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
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


ROWS = (2, 4)
NEG, SCALED = "%y = arith.negf %a0 : f32", "%y = arith.mulf %a0, %a1 : f32"
ROUND = "%y = arith.truncf %a0 : f32 to bf16"
WIDEN, NEG_ROUNDED = "%y = arith.extf %a0 : bf16 to f32", "%n = arith.negf %a0 : f32\n    " + ROUND.replace("%a0", "%n")


def _rounded(**more):
    """A program that rounds %m, the tile of an op, to %c and reads that as %w."""
    p = Program(x=ROWS, **more)
    p.walk("m", ROWS, NEG, "x")
    p.walk("c", ROWS, ROUND, "m", elem="bf16")
    p.walk("w", ROWS, WIDEN, "c")
    return p


def _stored(p, *returned):
    """The element types of the tiles each walk of `p` makes behind the pass, but for a value a row."""
    m = behind([fuse_elementwise_ops], p, *returned)
    return [[str(r.type.element_type) for r in o.results if len(r.type.shape) > 1]
            for o in walk(m.operation) if o.name == "linalg.generic"]


@_case
def a_tile_stored_rounded_is_read_rounded():
    """Breaks if a reader that repeats it, or makes a tile of its type, rounds the f32 tile again, which is then stored
    too."""
    p = _rounded(z=WIDE)
    p.walk("r", WIDE, "%b = arith.extf %a0 : bf16 to f32\n    %y = arith.mulf %b, %a1 : f32", ("c", [0, 2]), "z")
    p.fold("l", "r", [1, 2], SUM)
    assert _stored(p, "c", "l") == [["bf16"], []]
    p = _rounded()
    p.walk("q", ROWS, NEG_ROUNDED, "w", elem="bf16")
    assert _stored(p, "c", "q") == [["bf16", "bf16"]]


@_case
def a_tile_stored_rounded_is_rounded_in_the_loop_that_makes_it():
    """Breaks if that loop does not take the cast for a tile of the cast's type that it makes too: the f32 tile is then
    stored for the cast."""
    p = _rounded()
    p.walk("p", ROWS, SCALED, "w", "x")
    p.walk("q", ROWS, ROUND, "p", elem="bf16")
    p.fold("l", "p", [1], SUM)
    assert _stored(p, "c", "q", "l") == [["bf16", "bf16"]]


@_case
def two_tiles_of_one_type_are_made_in_one_walk():
    """Breaks if a reader stays a walk of its own because its maker makes a tile of the same type: the maker's tile, and
    what both read, is then loaded again."""
    p = Program(x=ROWS, z=ROWS)
    p.walk("m", ROWS, "%y = arith.maxnumf %a0, %a1 : f32", "x", "z")
    p.walk("l", ROWS, "%y = arith.subf %a0, %a1 : f32", "x", "m")
    m = behind([fuse_elementwise_ops], p, "m", "l")
    assert walks(m) == [["parallel"] * 2], m


@_case
def a_walk_in_one_run_and_one_that_goes_row_by_row_stay_two():
    """Breaks if one of them joins the other, whichever makes what the other reads: the first goes row by row then. They
    do become one where a lane has one row, or where the reader is a cast."""
    row = ("r", [0])
    for rounds in (1, 2):
        shape = (rounds * machine.VECTORLANE_SIZE, 4)
        for makes, reads in (((SCALED, "x", row), (NEG, "m")), ((NEG, "x"), (SCALED, "m", row)),
                             ((SCALED, "x", row), (ROUND, "m"))):
            p, elem = Program(x=shape, r=shape[:1]), "bf16" if reads[0] == ROUND else "f32"
            p.walk("m", shape, *makes)
            p.walk("l", shape, *reads, elem=elem)
            m = behind([fuse_elementwise_ops], p, "m", "l")
            assert len(walks(m)) == (rounds if elem == "f32" else 1), m


@_case
def a_walk_writes_no_more_than_a_lane_holds():
    """Breaks if a stored tile's stored reader joins the walk that makes it whatever they take: both are live at once
    there, where apart the reader can be written over the tile."""
    most = machine.subtarget().spad_budget // 8
    for cols, made_in in ((most, 1), (most + 1, 2)):
        shape = (machine.VECTORLANE_SIZE, cols)
        p = Program(x=shape)
        p.walk("m", shape, NEG, "x")
        p.walk("l", shape, NEG, "m")
        m = behind([fuse_elementwise_ops], p, "m", "l")
        assert len(walks(m)) == made_in, m


CASES = [two_elementwise_readers_join_in_the_order_of_the_tiles_uses,
         a_reduce_stays_out_of_an_op_nothing_else_bounds_its_dim_in,
         a_tile_read_behind_the_branch_too_stays_out_of_a_reduce_in_its_arm,
         a_reduce_over_several_last_dims_joins_its_maker,
         two_reduces_are_one_walk_when_they_fold_the_same_last_dims,
         a_tile_stored_rounded_is_read_rounded,
         a_tile_stored_rounded_is_rounded_in_the_loop_that_makes_it,
         two_tiles_of_one_type_are_made_in_one_walk,
         a_walk_in_one_run_and_one_that_goes_row_by_row_stay_two,
         a_walk_writes_no_more_than_a_lane_holds]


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
