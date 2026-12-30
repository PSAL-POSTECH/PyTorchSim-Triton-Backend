"""pytorchsim-fuse-elementwise-ops's sinking of reshapes on small modules: consumers of a reshaped tensor iterate over
the dims of its producer and are fused with it, and no value changes.
    python3 tests/passes/sink_reshapes_cases.py        exit 0 iff every case holds"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops  # noqa: E402
from tensor_programs import Program, behind, walks  # noqa: E402

NEG, ADD, MUL = (f"%y = arith.{op} : f32" for op in ("negf %a0", "addf %a0, %a1", "mulf %a0, %a1"))
MUL_ADD = "%s = arith.mulf %a0, %a1 : f32\n    %y = arith.addf %s, %a2 : f32"
SUM, MIN, MAX, SUB = (f"%y = arith.{op} : f32" for op in (
    "addf %a0, %o", "minnumf %a0, %o", "maxnumf %a0, %o", "subf %o, %a0"))
TIMES_INDEX = ("%i = linalg.index {} : index\n    %n = arith.index_cast %i : index to i32\n"
               "    %f = arith.sitofp %n : i32 to f32\n    %y = arith.mulf %a0, %f : f32")
LANE_DIM, INNER_DIM, REGISTER = 2, 64, 8
SOURCE_SHAPE, COLLAPSED_SHAPE, REASSOCIATION = (LANE_DIM, 3, INNER_DIM), (LANE_DIM, 3 * INNER_DIM), [[0], [1, 2]]
REDUCTION_ITERATORS = ["parallel", "reduction", "reduction"]


class Broadcasts:
    """What fuse-elementwise-ops does ahead of the rewrite."""
    @staticmethod
    def run(m, **_opts):
        for o in m.body.operations:
            fuse_elementwise_ops._rewrite_broadcasts_to_generics(o.operation)


class SinkReshapes:
    """The rewrite of fuse-elementwise-ops alone."""
    @staticmethod
    def run(m, **_opts):
        for o in m.body.operations:
            fuse_elementwise_ops._rewrite_broadcasts_to_generics(o.operation)
            fuse_elementwise_ops._sink_reshapes(o.operation)


def _program(source_shape=SOURCE_SHAPE, reassociation=REASSOCIATION, **args):
    """A program whose %p is computed elementwise from the argument %x of shape `source_shape`, and whose
    %j is %p collapsed with `reassociation`, if given."""
    p = Program(x=source_shape, **args)
    p.walk("p", source_shape, NEG, "x")
    if reassociation:
        p.join("j", "p", reassociation)
    return p


def _run_rewrite(p, *returned):
    return behind([SinkReshapes], p, *returned)


def _run_pass(p, *returned):
    return behind([fuse_elementwise_ops], p, *returned)


def reduction_and_cast_are_fused_through_a_reshape():
    """Fails if either consumer iterates over the reshaped dims: the producer's result is then stored for it."""
    p = _program()
    p.fold("l", "j", [1], SUM)
    p.walk("c", COLLAPSED_SHAPE, "%y = arith.truncf %a0 : f32 to bf16", "j", elem="bf16")
    m = _run_pass(p, "c", "l")
    assert walks(m) == [REDUCTION_ITERATORS], m


def reshape_is_sunk_below_a_chain_of_consumers():
    """Fails if the reshape is sunk below one consumer and not below the next, which then has a loop of its own."""
    p = _program(r=(LANE_DIM,))
    p.walk("q", COLLAPSED_SHAPE, MUL, "j", ("r", [0]))
    p.fold("l", "q", [1], MAX, -99.0)
    m = _run_pass(p, "l")
    assert walks(m) == [REDUCTION_ITERATORS], m


def operands_with_equal_reshapes_need_no_reshape():
    """Fails if another operand with the same reassociation, or the same operand twice, keeps the consumer on the
    reshaped dims."""
    p = _program(w=SOURCE_SHAPE)
    p.join("k", "w", REASSOCIATION)
    p.walk("l", COLLAPSED_SHAPE, MUL_ADD, "j", "k", "j")
    m = _run_pass(p, "l")
    assert walks(m) == [["parallel"] * 3], m


def materialized_operand_is_expanded():
    """Fails if a stored operand (an argument, one reshaped from other dims, or one with another use) keeps the consumer
    on the reshaped dims: the producer's result is then stored for it."""
    for stored in "fkq":
        p = _program(f=COLLAPSED_SHAPE, w=(LANE_DIM, 6, INNER_DIM // 2))
        p.join("k", "w", REASSOCIATION)
        p.walk("q", COLLAPSED_SHAPE, NEG, "f")
        p.walk("l", COLLAPSED_SHAPE, ADD, "j", stored)
        m = _run_pass(p, "q", "l")
        assert walks(m) == [["parallel"] * 2, ["parallel"] * 3], m


def consumer_of_two_sunk_results_is_fused():
    """Fails if a consumer of the reshape and of another of its consumers is not rewritten with them."""
    p = _program()
    p.walk("q", COLLAPSED_SHAPE, NEG, "j")
    p.walk("l", COLLAPSED_SHAPE, MUL, "j", "q")
    m = _run_pass(p, "l")
    assert walks(m) == [["parallel"] * 3], m


def values_are_preserved():
    """Fails if a reduction, a broadcast operand or an index of the producer refers to another dim than before: any two
    consumers of a tensor of four dims, with each reshape that keeps the lane dim."""
    source_shape = (2, 3, 2, INNER_DIM)
    for reassociation in ([[0], [1, 2], [3]], [[0], [1], [2, 3]], [[0], [1, 2, 3]]):
        collapsed_shape = _program(source_shape, reassociation).types["j"][0]
        axes = range(len(collapsed_shape))
        consumers = [(body, axes[-n:]) for n in axes[1:] for body in (SUM, MAX, SUB)]
        consumers += [(ADD, dims) for n in (1, 2) for dims in itertools.combinations(axes, n)]
        for index, pair in zip(itertools.cycle(range(4)), itertools.combinations(consumers, 2)):
            p = Program(x=source_shape)
            p.walk("p", source_shape, TIMES_INDEX.format(index), "x")
            p.join("j", "p", reassociation)
            for name, (body, dims) in zip("lq", pair):
                if body is ADD:
                    p.arg(f"r_{name}", [collapsed_shape[a] for a in dims])
                    p.walk(name, collapsed_shape, ADD, "j", (f"r_{name}", dims))
                else:
                    p.fold(name, "j", dims, body, 1.0)
            if pair[0][0] is pair[1][0] is ADD:
                p.walk("n", collapsed_shape, MUL_ADD, "q", "j", "l")
                _run_pass(p, "l", "q", "n")
            _run_pass(p, "l", "q", *["p"] * (index % 2))


def _get_unsunk_reshapes():
    """(why the reshape %j is not sunk, a program that returns %l)."""
    p = _program((LANE_DIM, 8, INNER_DIM), [[0, 1], [2]])
    p.walk("l", (LANE_DIM * 8, INNER_DIM), NEG, "j")
    yield "the lane dim is collapsed", p
    p = _program((LANE_DIM, 8, REGISTER // 2))
    p.fold("l", "j", [1], SUM)
    yield "the inner dim is shorter than a register", p
    p = _program(f=COLLAPSED_SHAPE)
    p.walk("q", COLLAPSED_SHAPE, NEG, "f")
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", "q")
    yield "the other operand is a single-use elementwise result", p
    p = _program(a=(4, COLLAPSED_SHAPE[1]), b=(LANE_DIM, 4), z=COLLAPSED_SHAPE)
    p.dot("d", "a", "b", "z")
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", "d")
    yield "the other operand is a single-use dot result", p
    p = _program()
    p.arg("h", COLLAPSED_SHAPE, "bf16")
    p.walk("w", COLLAPSED_SHAPE, "%y = arith.extf %a0 : bf16 to f32", "h")
    p.walk("q", COLLAPSED_SHAPE, NEG, "w")
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", "w")
    yield "the other operand is a rematerialized cast", p
    p = _program()
    p.fill("c", COLLAPSED_SHAPE, 2.0)
    p.walk("q", COLLAPSED_SHAPE, NEG, "c")
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", "c")
    yield "the other operand is a fill", p
    p = _program(r=(LANE_DIM,))
    p.repeat("c", "r", COLLAPSED_SHAPE, [1])
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", "c")
    yield "the other operand is a broadcast", p
    p = _program(c=(1, COLLAPSED_SHAPE[1]))
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", ("c", ["0", 1]))
    yield "an operand broadcast over the lanes would be expanded", p
    p = _program(c=(COLLAPSED_SHAPE[1],))
    p.walk("l", COLLAPSED_SHAPE, ADD, "j", ("c", [1]))
    yield "the lane dim of an operand would be expanded", p
    p = _program(c=(4,))
    p.walk("l", (*COLLAPSED_SHAPE, 4), ADD, ("c", [2]), ("j", [0, 1]))
    yield "the consumer broadcasts the tensor", p
    p = _program(f=COLLAPSED_SHAPE)
    p.walk("l", COLLAPSED_SHAPE, "%y = arith.addf %a0, %o : f32", "j", into="f")
    yield "the consumer accumulates onto its init", p
    p = _program()
    p.walk("l", COLLAPSED_SHAPE, TIMES_INDEX.format(1), "j")
    yield "the consumer uses linalg.index", p
    p = _program()
    p.walk("l", COLLAPSED_SHAPE[::-1], NEG, ("j", [1, 0]))
    yield "the consumer transposes the tensor", p
    p = _program()
    p.fold("l", "j", [1], SUB)
    yield "the combiner is not associative", p
    p = _program((LANE_DIM, 2, 3, INNER_DIM), [[0], [1, 2], [3]])
    p.fold("l", "j", [2], SUM)
    yield "the reduction keeps the collapsed dim", p
    p = _program()
    p.fold("l", "j", [0, 1], SUM)
    yield "the reduction includes the lane dim", p
    p = _program(f=(*COLLAPSED_SHAPE, 4))
    p.fold("l", "f", [2], SUM, "j")
    yield "the tensor is the init of the reduction", p
    p = Program(x=SOURCE_SHAPE)
    p.join("j", "x", REASSOCIATION)
    p.fold("l", "j", [1], SUM)
    yield "the producer is not elementwise", p


def reshape_is_not_sunk_where_illegal_or_unprofitable():
    """Fails if the rewrite changes a consumer that needs the reshaped dims, or one whose other operand would then no
    longer be fused into it."""
    for why, p in _get_unsunk_reshapes():
        assert str(_run_rewrite(p, "l")) == str(behind([Broadcasts], p, "l")), why


def reduction_is_sunk_while_the_reshaped_tensor_is_returned():
    """Fails if one use that needs the reshaped dims keeps the other consumers on them."""
    p = _program()
    p.fold("l", "j", [1], SUM)
    assert "dimensions = [1, 2]" in str(_run_rewrite(p, "l", "j"))


def reduction_body_and_sibling_reductions_are_sunk():
    """Fails if only a reduction with a single op in its body, or a single reduction, iterates over the producer's
    dims."""
    p = _program()
    p.fold("l", "j", [1], "%s = arith.mulf %a0, %a0 : f32\n      %y = arith.addf %s, %o : f32")
    m = _run_pass(p, "l")
    assert walks(m) == [REDUCTION_ITERATORS], m
    p = _program()
    p.fold("q", "j", [1], MIN, 99.0)
    p.fold("l", "j", [1], MAX, -99.0)
    assert "collapse_shape" not in str(_run_pass(p, "q", "l"))


def expand_shape_is_sunk():
    """Fails if only a collapse is sunk: consumers of an expanded tensor iterate over the dims it had."""
    for is_reduction in (True, False):
        p = _program(COLLAPSED_SHAPE, None)
        p.split("j", "p", REASSOCIATION, SOURCE_SHAPE)
        if is_reduction:
            p.fold("l", "j", [1, 2], SUM)
        else:
            p.walk("l", SOURCE_SHAPE, MUL, "j", "j")
        m = _run_pass(p, "l")
        assert walks(m) == [["parallel", "reduction"] if is_reduction else ["parallel"] * 2], m


CASES = [reduction_and_cast_are_fused_through_a_reshape,
         reshape_is_sunk_below_a_chain_of_consumers,
         operands_with_equal_reshapes_need_no_reshape,
         materialized_operand_is_expanded,
         consumer_of_two_sunk_results_is_fused,
         values_are_preserved,
         reduction_is_sunk_while_the_reshaped_tensor_is_returned,
         reduction_body_and_sibling_reductions_are_sunk,
         expand_shape_is_sunk,
         reshape_is_not_sunk_where_illegal_or_unprofitable]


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
