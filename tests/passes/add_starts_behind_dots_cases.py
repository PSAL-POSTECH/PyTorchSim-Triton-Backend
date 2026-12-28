"""pytorchsim-add-starts-behind-dots on small modules: a start made for one dot is added behind it, in the loop that
reads the dot's result, which moves there, no value changes, and the pass leaves every other start.
    python3 tests/passes/add_starts_behind_dots_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import (  # noqa: E402
    add_starts_behind_dots, fuse_elementwise_ops)
from pytorchsim_triton_compiler.support.ir_utils import name_of, producer, walk  # noqa: E402
from tensor_programs import Program, behind  # noqa: E402

K, SUM = 3, (2, 32)
NEG, MUL, ADD = (f"%y = arith.{op} : f32" for op in ("negf %a0", "mulf %a0, %a1", "addf %a0, %o"))
WIDEN, ROUND = "%y = arith.extf %a0 : bf16 to f32", "%y = arith.truncf %a0 : f32 to bf16"
ADD_AND_ROUND = ("%x = arith.extf %a1 : bf16 to f32\n    %z = arith.addf %a0, %x : f32\n"
                 "    %y = arith.truncf %z : f32 to bf16")


def _program(elem="bf16", shape=SUM):
    """A program with a dot's inputs %a and %b, two tiles of bf16, %s and %k, one of f32, %f, and a value a row, %r."""
    p = Program(f=shape, r=shape[:-1])
    p.arg("a", (*shape[:-2], K, shape[-1]), elem)
    p.arg("b", (*shape[:-1], K), elem)
    p.arg("s", shape, "bf16")
    p.arg("k", shape, "bf16")
    return p


def _decayed(p, state="s", shape=SUM, **how):
    """The start %start of `p`: `state` times %k."""
    p.walk("ws", shape, WIDEN, state, **how)
    p.walk("wk", shape, WIDEN, "k", **how)
    p.walk("start", shape, MUL, "ws", "wk", **how)
    return p


def _moved(p, *returned):
    return behind([add_starts_behind_dots], p, *returned)


def _starts(m):
    """The op that makes each dot's start."""
    return [name_of(producer(o.operands[2])) for o in walk(m.operation) if o.name == "pytorchsim.dot"]


def a_decayed_sum_joins_the_loop_behind_its_dot():
    """Breaks if the start is still made before the dot, whichever of its axes the loops walk first: a loop then stores
    its f32 tile."""
    for turned in (False, True):
        p = _decayed(_program(), turned=turned)
        p.dot("d", "a", "b", "start")
        p.walk("o", SUM, ROUND, "d", elem="bf16", turned=turned)
        m = behind([add_starts_behind_dots, fuse_elementwise_ops], p, "o")
        assert _starts(m) == ["linalg.fill"], m
        (loop,) = [o for o in walk(m.operation) if o.name == "linalg.generic"]
        assert "pytorchsim.dot" in [name_of(producer(v)) for v in loop.operands], m
        assert sorted(o.operation.name for o in loop.regions[0].blocks[0].operations) == [
            "arith.addf", "arith.extf", "arith.extf", "arith.mulf", "arith.truncf", "linalg.yield"], m


def a_state_a_loop_hands_on_is_decayed_behind_each_steps_dot():
    """Breaks if the state of the step before is taken for a tile no pop can read, or is not the one added."""
    p = _program()

    def step(before):
        _decayed(p, before).dot("d", "a", "b", "start")
        p.walk("after", SUM, ROUND, "d", elem="bf16")
        return "after"
    p.loop("o", 3, "s", step)
    assert _starts(_moved(p, "o")) == ["linalg.fill"]


def a_decay_another_loop_reads_too_is_read_as_the_tile_it_is_stored_in():
    """Breaks if what the decay is made of, a value a row, is taken for what the pops read: it is made once for both."""
    p = _program()
    p.walk("w", SUM, NEG, ("r", [0]))
    p.walk("start", SUM, MUL, "w", "f")
    p.dot("d", "a", "b", "start")
    p.walk("o", SUM, MUL, "d", "w")
    assert _starts(_moved(p, "o")) == ["linalg.fill"]


def an_integer_start_is_added_as_an_integer():
    """Breaks if the start of an int8 dot stays, or is added as a float."""
    p = _program("i8")
    p.arg("n", SUM, "i32")
    for name, v in ("start", "n"), ("o", "d"):
        p.walk(name, SUM, "%y = arith.muli %a0, %a0 : i32", v, elem="i32")
        if name == "start":
            p.dot("d", "a", "b", "start")
    m = _moved(p, "o")
    assert _starts(m) == ["linalg.fill"] and "arith.addi" in str(m), m


def a_dot_from_anothers_sums_keeps_that_start():
    """Breaks if the second start, made of the first dot's sums, moves: its loop runs at the first's pops."""
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.walk("next", SUM, MUL, "d", "f")
    p.dot("e", "a", "b", "next")
    p.walk("o", SUM, NEG, "e")
    assert _starts(_moved(p, "o")) == ["linalg.fill", "linalg.generic"]


def what_is_made_for_the_loop_alone_may_stand_before_it():
    """Breaks if the start stays for ops between the dot and the loop that reads its result that go into that loop."""
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.walk("t", SUM, NEG, "f")
    p.walk("u", SUM, NEG, "d")
    p.repeat("w", "r", SUM, [1])
    p.walk("v", SUM, MUL, "t", "w")
    p.walk("o", SUM, MUL, "u", "v")
    m = behind([add_starts_behind_dots, fuse_elementwise_ops], p, "o")
    assert _starts(m) == ["linalg.fill"] and len([o for o in walk(m.operation) if o.name == "linalg.generic"]) == 1, m


def a_loop_may_read_what_the_pops_make():
    """Breaks if the op in it, in a block of its own, is looked for behind the dot."""
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.walk("u", SUM, NEG, "d")

    def step(before):
        p.walk("t", SUM, MUL, before, "u")
        return "t"
    p.loop("o", 2, "f", step)
    assert _starts(_moved(p, "o")) == ["linalg.fill"]


def _read_further_on():
    """(what stands between the dot and the ops that read its result, a program that returns %o)."""
    def program(*between, takes=()):
        p = _decayed(_program())
        p.dot("d", "a", "b", "start")
        for op, *how in between:
            getattr(p, op)(*how)
        p.walk("u", SUM, MUL if takes else NEG, "d", *takes)
        p.walk("o", SUM, ROUND, "u", elem="bf16")
        return p
    fold = "fold", "q", "f", [1], ADD
    yield "a fold", program(fold)
    yield "another dot", program(("dot", "q", "a", "b", "f"))
    yield "an op whose tile a later dot takes too", program(
        ("walk", "t", SUM, NEG, "f"), ("dot", "q", "a", "b", "t"), takes=["t"])
    yield "a fold they take the result of", program(fold, ("repeat", "w", "q", SUM, [1]), takes=["w"])


def what_reads_the_result_further_on_moves_behind_the_dot():
    """Breaks if it stays there: its loop reads the result from the tile the pops are stored in, and the start stays. Or
    if what it takes does not move ahead of the dot: the program is then not valid."""
    for what, p in _read_further_on():
        assert _starts(_moved(p, "o"))[0] == "linalg.fill", what


def _kept():
    """(what keeps the start, a program that returns %o)."""
    def read(p, start="start"):
        p.dot("d", "a", "b", start)
        p.walk("o", SUM, NEG, "d")
        return p
    p = _decayed(_program())
    p.walk("q", SUM, NEG, "start")
    yield "another op reads the start", read(p)
    p = _program()
    p.fill("start", SUM)
    yield "the start is zero", read(p)
    yield "no loop here makes the start", read(_program(), "f")
    p = _program()
    p.walk("start", SUM, NEG, ("r", [0]))
    yield "the start is one value a row", read(p)
    p = _program()
    p.repeat("w", "r", SUM, [1])
    p.walk("start", SUM, MUL, "f", "w")
    yield "a factor of the start is one value a row", read(p)
    p = _program()
    p.arg("g", SUM)
    p.walk("start", SUM, "%y = arith.addf %a0, %o : f32", "f", into="g")
    yield "the start is added to a tile where it lies", read(p)
    p = _decayed(_program())
    p.dot("o", "a", "b", "start")
    yield "no op reads the result", p
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.walk("q", SUM, NEG, "d")
    p.walk("o", SUM, NEG, "d")
    yield "two ops read the result", p
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.fold("o", "d", [1], ADD)
    yield "a fold reads the result", p
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.walk("o", (*SUM, 4), NEG, ("d", [0, 1]))
    yield "the op that reads the result repeats it", p
    p = _decayed(_program())

    def dot_in_the_loop(before):
        p.dot("d", "a", "b", "start")
        p.walk("t", SUM, ADD_AND_ROUND, "d", before, elem="bf16")
        return "t"
    p.loop("o", 2, "s", dot_in_the_loop)
    yield "the start is made once for all steps of a loop", p
    q = _decayed(_program())
    q.dot("d", "a", "b", "start")

    def reader_in_the_loop(before):
        q.walk("t", SUM, ADD_AND_ROUND, "d", before, elem="bf16")
        return "t"
    q.loop("o", 2, "s", reader_in_the_loop)
    yield "the result is read in each step of a loop", q
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.dot("q", "a", "b", "f")
    p.walk("o", SUM, MUL, "d", "q")
    yield "the op that reads the result takes a later dot's too", p
    p = _decayed(_program())
    p.dot("d", "a", "b", "start")
    p.fold("q", "f", [1], ADD)
    p.walk("u", SUM, NEG, "d")
    p.fold("o", "u", [1], ADD)
    yield "a fold behind another reads what the loop makes", p
    p = _decayed(_program(shape=(2, *SUM)), shape=(2, *SUM))
    p.dot("d", "a", "b", "start")
    p.walk("o", (2, *SUM), NEG, "d")
    yield "a batch of dots", p


def every_other_start_stays():
    """Breaks if a start moves behind its dot where no loop at the pops could add it or its tile is made anyway."""
    for why, p in _kept():
        assert str(_moved(p, "o")) == str(p.module("o")), why


CASES = [a_decayed_sum_joins_the_loop_behind_its_dot, a_state_a_loop_hands_on_is_decayed_behind_each_steps_dot,
         a_decay_another_loop_reads_too_is_read_as_the_tile_it_is_stored_in, an_integer_start_is_added_as_an_integer,
         a_dot_from_anothers_sums_keeps_that_start, what_is_made_for_the_loop_alone_may_stand_before_it,
         a_loop_may_read_what_the_pops_make, what_reads_the_result_further_on_moves_behind_the_dot,
         every_other_start_stays]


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
