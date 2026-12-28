"""pytorchsim-sink-joined-axes on small modules: what reads a tile through a reshape that joins its axes runs in the
loop that makes the tile, no value changes, and the pass leaves everything it says it leaves.
    python3 tests/passes/sink_joined_axes_cases.py        exit 0 iff every case holds"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops, sink_joined_axes  # noqa: E402
from tensor_programs import Program, behind, walks  # noqa: E402

NEG, ADD, MUL = (f"%y = arith.{op} : f32" for op in ("negf %a0", "addf %a0, %a1", "mulf %a0, %a1"))
MUL_ADD = "%s = arith.mulf %a0, %a1 : f32\n    %y = arith.addf %s, %a2 : f32"
SUM, LEAST, MOST, LESS = (f"%y = arith.{op} : f32" for op in (
    "addf %a0, %o", "minnumf %a0, %o", "maxnumf %a0, %o", "subf %o, %a0"))
TIMES_INDEX = ("%i = linalg.index {} : index\n    %n = arith.index_cast %i : index to i32\n"
               "    %f = arith.sitofp %n : i32 to f32\n    %y = arith.mulf %a0, %f : f32")
ROWS, LAST = 2, 64
OWN, JOINED, JOIN = (ROWS, 3, LAST), (ROWS, 3 * LAST), [[0], [1, 2]]
FOLDED = ["parallel", "reduction", "reduction"]


def _program(own=OWN, join=JOIN, **args):
    """A program whose %p an op makes of the argument %x, over the axes `own`, and whose %j is %p with those of `join`
    joined."""
    p = Program(x=own, **args)
    p.walk("p", own, NEG, "x")
    p.join("j", "p", join)
    return p


def _sunk(p, *returned):
    return behind([sink_joined_axes], p, *returned)


def _fused(p, *returned):
    return behind([sink_joined_axes, fuse_elementwise_ops], p, *returned)


def a_sum_and_a_cast_of_a_joined_tile_run_in_the_loop_that_makes_it():
    """Breaks if either reader keeps the joined axis: the tile is then stored for it."""
    p = _program()
    p.fold("l", "j", [1], SUM)
    p.walk("c", JOINED, "%y = arith.truncf %a0 : f32 to bf16", "j", elem="bf16")
    m = _fused(p, "c", "l")
    assert walks(m) == [FOLDED], m


def what_reads_a_reader_runs_there_too():
    """Breaks if the reshape is taken past one reader and not past the next: the largest product is found in a loop of
    its own."""
    p = _program(r=(ROWS,))
    p.walk("q", JOINED, MUL, "j", ("r", [0]))
    p.fold("l", "q", [1], MOST, -99.0)
    m = _fused(p, "l")
    assert walks(m) == [FOLDED], m


def tiles_joined_alike_are_read_over_their_own_axes():
    """Breaks if another tile joined the same way, or the same one read twice, keeps the reader on the joined axis."""
    p = _program(w=OWN)
    p.join("k", "w", JOIN)
    p.walk("l", JOINED, MUL_ADD, "j", "k", "j")
    m = _fused(p, "l")
    assert walks(m) == [["parallel"] * 3], m


def a_stored_tile_is_read_in_the_parts_the_join_has():
    """Breaks if a tile the reader takes beside the joined one, a loaded one, one joined of other axes or one another op
    takes too, keeps the reader on the joined axis: the joined tile is then stored for it."""
    for stored in "fkq":
        p = _program(f=JOINED, w=(ROWS, 6, LAST // 2))
        p.join("k", "w", JOIN)
        p.walk("q", JOINED, NEG, "f")
        p.walk("l", JOINED, ADD, "j", stored)
        m = _fused(p, "q", "l")
        assert walks(m) == [["parallel"] * 2, ["parallel"] * 3], m


def a_reader_of_another_reader_runs_there_too():
    """Breaks if what a reader takes from another of them, for it alone, is taken for a tile to be expanded."""
    p = _program()
    p.walk("q", JOINED, NEG, "j")
    p.walk("l", JOINED, MUL, "j", "q")
    m = _fused(p, "l")
    assert walks(m) == [["parallel"] * 3], m


def every_reader_gets_the_elements_it_had():
    """Breaks if a fold, a row's value or the maker's own index stands for another axis than before: any two readers of
    a tile of four axes, which others may read too, joined in each way that leaves the first alone."""
    own = (2, 3, 2, LAST)
    for join in ([[0], [1, 2], [3]], [[0], [1], [2, 3]], [[0], [1, 2, 3]]):
        joined = _program(own, join).types["j"][0]
        axes = range(len(joined))
        readers = [(body, axes[-n:]) for n in axes[1:] for body in (SUM, MOST, LESS)]
        readers += [(ADD, some) for n in (1, 2) for some in itertools.combinations(axes, n)]
        for index, pair in zip(itertools.cycle(range(4)), itertools.combinations(readers, 2)):
            p = Program(x=own)
            p.walk("p", own, TIMES_INDEX.format(index), "x")
            p.join("j", "p", join)
            for name, (body, some) in zip("lq", pair):
                if body is ADD:
                    p.arg(f"r_{name}", [joined[a] for a in some])
                    p.walk(name, joined, ADD, "j", (f"r_{name}", some))
                else:
                    p.fold(name, "j", some, body, 1.0)
            if pair[0][0] is pair[1][0] is ADD:
                p.walk("n", joined, MUL_ADD, "q", "j", "l")
                _fused(p, "l", "q", "n")
            _fused(p, "l", "q", *["p"] * (index % 2))


def _kept():
    """(what keeps the joined axis of %j, a program that returns %l)."""
    p = _program((ROWS, 8, LAST), [[0, 1], [2]])
    p.walk("l", (ROWS * 8, LAST), NEG, "j")
    yield "the lanes' own axis is joined", p
    p = _program((ROWS, 8, LAST // 2))
    p.fold("l", "j", [1], SUM)
    yield "a row of the tile is shorter than a register group", p
    p = _program(f=JOINED)
    p.walk("q", JOINED, NEG, "f")
    p.walk("l", JOINED, ADD, "j", "q")
    yield "an op makes the other tile for the reader alone", p
    p = _program(a=(4, JOINED[1]), b=(ROWS, 4), z=JOINED)
    p.dot("d", "a", "b", "z")
    p.walk("l", JOINED, ADD, "j", "d")
    yield "a dot makes the other tile for the reader alone", p
    p = _program()
    p.arg("h", JOINED, "bf16")
    p.walk("w", JOINED, "%y = arith.extf %a0 : bf16 to f32", "h")
    p.walk("q", JOINED, NEG, "w")
    p.walk("l", JOINED, ADD, "j", "w")
    yield "a cast makes the other tile for each reader", p
    p = _program()
    p.fill("c", JOINED, 2.0)
    p.walk("q", JOINED, NEG, "c")
    p.walk("l", JOINED, ADD, "j", "c")
    yield "the other tile is one number", p
    p = _program(r=(ROWS,))
    p.repeat("c", "r", JOINED, [1])
    p.walk("l", JOINED, ADD, "j", "c")
    yield "a broadcast makes the other tile for the reader", p
    p = _program(c=(1, JOINED[1]))
    p.walk("l", JOINED, ADD, "j", ("c", ["0", 1]))
    yield "a row all lanes share would be expanded", p
    p = _program(c=(JOINED[1],))
    p.walk("l", JOINED, ADD, "j", ("c", [1]))
    yield "a tile would be expanded along its lanes", p
    p = _program(c=(4,))
    p.walk("l", (*JOINED, 4), ADD, ("c", [2]), ("j", [0, 1]))
    yield "the reader repeats the tile along an axis of its own", p
    p = _program(f=JOINED)
    p.walk("l", JOINED, "%y = arith.addf %a0, %o : f32", "j", into="f")
    yield "the reader adds to the tile it writes", p
    p = _program()
    p.walk("l", JOINED, TIMES_INDEX.format(1), "j")
    yield "the reader takes the joined axis's index", p
    p = _program()
    p.walk("l", JOINED[::-1], NEG, ("j", [1, 0]))
    yield "the reader walks the axes in another order", p
    p = _program((ROWS, ROWS, 3, LAST), [[0], [1], [2, 3]])
    p.walk("l", (ROWS, ROWS, 3 * LAST), MUL, "j", ("j", [1, 0, 2]))
    yield "the reader takes the tile in another order too", p
    p = _program()
    p.fold("l", "j", [1], "%s = arith.mulf %a0, %a0 : f32\n      %y = arith.addf %s, %o : f32")
    yield "a fold of more than one op", p
    p = _program()
    p.fold("l", "j", [1], LESS)
    yield "a fold no vector of partial results can take", p
    p = _program((ROWS, 2, 3, LAST), [[0], [1, 2], [3]])
    p.fold("l", "j", [2], SUM)
    yield "a fold that keeps the joined axis", p
    p = _program()
    p.fold("l", "j", [0, 1], SUM)
    yield "a fold across the lanes too", p
    p = _program()
    p.fold("q", "j", [1], LEAST, 99.0)
    p.fold("l", "j", [1], MOST, -99.0)
    yield "two reduces, neither of which joins the loop that makes the tile", p
    p = _program(f=(*JOINED, 4))
    p.fold("l", "f", [2], SUM, "j")
    yield "a fold that starts from the tile", p
    p = Program(x=OWN)
    p.join("j", "x", JOIN)
    p.fold("l", "j", [1], SUM)
    yield "no elementwise op makes the tile", p


def every_other_joined_tile_stays():
    """Breaks if the pass touches a tile it must leave, or one that another reader needs with its axes joined."""
    for why, p in _kept():
        assert str(_sunk(p, "l")) == str(p.module("l")), why
    p = _program()
    p.fold("l", "j", [1], SUM)
    assert str(_sunk(p, "l", "j")) == str(p.module("l", "j")), "the joined tile itself is returned"
    p = _program()
    p.walk("q", JOINED, "%n = arith.negf %a0 : f32\n    %y = arith.truncf %n : f32 to bf16", "j", elem="bf16")
    p.walk("l", JOINED, "%w = arith.extf %a0 : bf16 to f32\n    %y = arith.mulf %w, %a1 : f32", "q", "j")
    one = behind([fuse_elementwise_ops], p, "q", "l")
    assert str(behind([fuse_elementwise_ops, sink_joined_axes], p, "q", "l")) == str(one), "the reader makes two tiles"


CASES = [a_sum_and_a_cast_of_a_joined_tile_run_in_the_loop_that_makes_it, what_reads_a_reader_runs_there_too,
         tiles_joined_alike_are_read_over_their_own_axes, a_stored_tile_is_read_in_the_parts_the_join_has,
         a_reader_of_another_reader_runs_there_too,
         every_reader_gets_the_elements_it_had, every_other_joined_tile_stays]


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
