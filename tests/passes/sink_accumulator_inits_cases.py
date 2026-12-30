"""pytorchsim-fuse-elementwise-ops's sinking of accumulator inits on small modules: an elementwise init is added after
the dot, where it is fused with the dot's consumers, and no value changes.
    python3 tests/passes/sink_accumulator_inits_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import name_of, op_of, producer, walk  # noqa: E402
from tensor_programs import Program, behind  # noqa: E402

K, SHAPE = 3, (2, 32)
NEG, MUL, ADD = (f"%y = arith.{op} : f32" for op in ("negf %a0", "mulf %a0, %a1", "addf %a0, %o"))
WIDEN, ROUND = "%y = arith.extf %a0 : bf16 to f32", "%y = arith.truncf %a0 : f32 to bf16"
ADD_AND_ROUND = ("%x = arith.extf %a1 : bf16 to f32\n    %z = arith.addf %a0, %x : f32\n"
                 "    %y = arith.truncf %z : f32 to bf16")


class Broadcasts:
    """What fuse-elementwise-ops does ahead of the rewrite."""
    @staticmethod
    def run(m, **_opts):
        for o in m.body.operations:
            fuse_elementwise_ops._rewrite_broadcasts_to_generics(o.operation)


class SinkInits:
    """The rewrite of fuse-elementwise-ops alone."""
    @staticmethod
    def run(m, **_opts):
        Broadcasts.run(m)
        for o in m.body.operations:
            fuse_elementwise_ops._sink_accumulator_inits(o.operation)


def _program(elem="bf16", shape=SHAPE):
    """A program with the operands %a and %b of a dot, bf16 tensors %s and %k, an f32 tensor %f and a vector %r."""
    p = Program(f=shape, r=shape[:-1])
    p.arg("a", (*shape[:-2], K, shape[-1]), elem)
    p.arg("b", (*shape[:-1], K), elem)
    p.arg("s", shape, "bf16")
    p.arg("k", shape, "bf16")
    return p


def _add_scaled_init(p, state="s", shape=SHAPE, **how):
    """`p` with %init, the product of `state` and %k."""
    p.walk("ws", shape, WIDEN, state, **how)
    p.walk("wk", shape, WIDEN, "k", **how)
    p.walk("init", shape, MUL, "ws", "wk", **how)
    return p


def _run_rewrite(p, *returned):
    return behind([SinkInits], p, *returned)


def _get_init_producers(m):
    """The op that defines the init of each dot."""
    return [name_of(producer(o.operands[2])) for o in walk(m.operation) if o.name == "pytorchsim.dot"]


def init_is_fused_with_the_consumer_of_the_dot():
    """Fails if the scaled init is computed before the dot, for either loop order, and stored as an f32 tensor."""
    for turned in (False, True):
        p = _add_scaled_init(_program(), turned=turned)
        p.dot("d", "a", "b", "init")
        p.walk("o", SHAPE, ROUND, "d", elem="bf16", turned=turned)
        m = behind([fuse_elementwise_ops], p, "o")
        assert _get_init_producers(m) == ["linalg.fill"], m
        (loop,) = [o for o in walk(m.operation) if o.name == "linalg.generic"]
        assert "pytorchsim.dot" in [name_of(producer(v)) for v in loop.operands], m
        assert sorted(o.operation.name for o in loop.regions[0].blocks[0].operations) == [
            "arith.addf", "arith.extf", "arith.extf", "arith.mulf", "arith.truncf", "linalg.yield"], m


def init_computed_from_an_iter_arg_is_sunk():
    """Fails if an init computed from a loop-carried value stays the init of the dot."""
    p = _program()

    def step(before):
        _add_scaled_init(p, before).dot("d", "a", "b", "init")
        p.walk("after", SHAPE, ROUND, "d", elem="bf16")
        return "after"
    p.loop("o", 3, "s", step)
    assert _get_init_producers(_run_rewrite(p, "o")) == ["linalg.fill"]


def init_computed_from_a_multi_use_tensor_is_sunk():
    """Fails if a broadcast operand of the init that has another use, and is therefore stored, prevents the rewrite."""
    p = _program()
    p.walk("w", SHAPE, NEG, ("r", [0]))
    p.walk("init", SHAPE, MUL, "w", "f")
    p.dot("d", "a", "b", "init")
    p.walk("o", SHAPE, MUL, "d", "w")
    assert _get_init_producers(_run_rewrite(p, "o")) == ["linalg.fill"]


def integer_init_is_added_with_addi():
    """Fails if the init of an int8 dot is not sunk, or is added as a float."""
    p = _program("i8")
    p.arg("n", SHAPE, "i32")
    for name, v in ("init", "n"), ("o", "d"):
        p.walk(name, SHAPE, "%y = arith.muli %a0, %a0 : i32", v, elem="i32")
        if name == "init":
            p.dot("d", "a", "b", "init")
    m = _run_rewrite(p, "o")
    assert _get_init_producers(m) == ["linalg.fill"] and "arith.addi" in str(m), m


def init_computed_from_another_dot_is_not_sunk():
    """Fails if the second dot's init, computed from the first dot's result, is sunk: it is fused with the first dot."""
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.walk("next", SHAPE, MUL, "d", "f")
    p.dot("e", "a", "b", "next")
    p.walk("o", SHAPE, NEG, "e")
    assert _get_init_producers(_run_rewrite(p, "o")) == ["linalg.fill", "linalg.generic"]


def operands_defined_after_the_dot_are_fused():
    """Fails if operands of the consumer that are computed after the dot leave more than one loop."""
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.walk("t", SHAPE, NEG, "f")
    p.walk("u", SHAPE, NEG, "d")
    p.repeat("w", "r", SHAPE, [1])
    p.walk("v", SHAPE, MUL, "t", "w")
    p.walk("o", SHAPE, MUL, "u", "v")
    m = behind([fuse_elementwise_ops], p, "o")
    assert _get_init_producers(m) == ["linalg.fill"], m
    assert len([o for o in walk(m.operation) if o.name == "linalg.generic"]) == 1, m


def use_in_a_nested_region_does_not_prevent_sinking():
    """Fails if a use of the result in a nested loop is searched for in the block of the dot."""
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.walk("u", SHAPE, NEG, "d")

    def step(before):
        p.walk("t", SHAPE, MUL, before, "u")
        return "t"
    p.loop("o", 2, "f", step)
    assert _get_init_producers(_run_rewrite(p, "o")) == ["linalg.fill"]


def _get_distant_consumers():
    """(the ops between the dot and its consumer, a program that returns %o)."""
    def program(*between, takes=()):
        p = _add_scaled_init(_program())
        p.dot("d", "a", "b", "init")
        for op, *how in between:
            getattr(p, op)(*how)
        p.walk("u", SHAPE, MUL if takes else NEG, "d", *takes)
        p.walk("o", SHAPE, ROUND, "u", elem="bf16")
        return p
    reduction = "fold", "q", "f", [1], ADD
    yield "a reduction", program(reduction)
    yield "another dot", program(("dot", "q", "a", "b", "f"))
    yield "an operand that a later dot also uses", program(
        ("walk", "t", SHAPE, NEG, "f"), ("dot", "q", "a", "b", "t"), takes=["t"])
    yield "a reduction whose result the consumer uses", program(
        reduction, ("repeat", "w", "q", SHAPE, [1]), takes=["w"])


def distant_consumer_does_not_prevent_sinking():
    """Fails if ops between the dot and its consumer keep the init from being computed with the consumer."""
    for uses, p in _get_distant_consumers():
        m = behind([fuse_elementwise_ops], p, "o")
        dot = next(o for o in walk(m.operation) if o.name == "pytorchsim.dot"
                   and any(name_of(op_of(u.owner)) == "linalg.generic" for u in o.results[0].uses))
        assert name_of(producer(dot.operands[2])) == "linalg.fill", (uses, m)


def _get_unsunk_inits():
    """(why the init is not sunk, a program that returns %o)."""
    def add_dot(p, init="init"):
        p.dot("d", "a", "b", init)
        p.walk("o", SHAPE, NEG, "d")
        return p
    p = _add_scaled_init(_program())
    p.walk("q", SHAPE, NEG, "init")
    yield "the init has another use", add_dot(p)
    p = _program()
    p.fill("init", SHAPE)
    yield "the init is zero", add_dot(p)
    yield "the init is an argument", add_dot(_program(), "f")
    p = _program()
    p.walk("init", SHAPE, NEG, ("r", [0]))
    yield "the init is a broadcast", add_dot(p)
    p = _program()
    p.repeat("w", "r", SHAPE, [1])
    p.walk("init", SHAPE, MUL, "f", "w")
    yield "an operand of the init is a broadcast", add_dot(p)
    p = _program()
    p.arg("g", SHAPE)
    p.walk("init", SHAPE, "%y = arith.addf %a0, %o : f32", "f", into="g")
    yield "the producer accumulates onto its own init", add_dot(p)
    p = _add_scaled_init(_program())

    def build_body(before):
        p.dot("d", "a", "b", "init")
        p.walk("t", SHAPE, ADD_AND_ROUND, "d", before, elem="bf16")
        return "t"
    p.loop("o", 2, "s", build_body)
    yield "the init is defined outside the loop of the dot", p
    p = _add_scaled_init(_program(shape=(2, *SHAPE)), shape=(2, *SHAPE))
    p.dot("d", "a", "b", "init")
    p.walk("o", (2, *SHAPE), NEG, "d")
    yield "a batched dot", p


def _get_consumers():
    """(the uses of the dot's result, a program that returns %o)."""
    p = _add_scaled_init(_program())
    p.dot("o", "a", "b", "init")
    yield "no consumer", p
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.walk("q", SHAPE, NEG, "d")
    p.walk("o", SHAPE, NEG, "d")
    yield "two consumers", p
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.fold("o", "d", [1], ADD)
    yield "a reduction", p
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.walk("o", (*SHAPE, 4), NEG, ("d", [0, 1]))
    yield "a consumer that broadcasts it", p
    q = _add_scaled_init(_program())
    q.dot("d", "a", "b", "init")

    def build_body(before):
        q.walk("t", SHAPE, ADD_AND_ROUND, "d", before, elem="bf16")
        return "t"
    q.loop("o", 2, "s", build_body)
    yield "a consumer in a loop", q
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.dot("q", "a", "b", "f")
    p.walk("o", SHAPE, MUL, "d", "q")
    yield "a consumer that also uses a later dot", p
    p = _add_scaled_init(_program())
    p.dot("d", "a", "b", "init")
    p.fold("q", "f", [1], ADD)
    p.walk("u", SHAPE, NEG, "d")
    p.fold("o", "u", [1], ADD)
    yield "a consumer followed by a reduction", p


def init_is_sunk_for_any_consumers():
    """Fails if the rewrite depends on the number, kind or position of the uses of the dot's result."""
    for uses, p in _get_consumers():
        assert _get_init_producers(_run_rewrite(p, "o"))[0] == "linalg.fill", uses


def init_is_not_sunk_where_illegal_or_unprofitable():
    """Fails if an init is sunk that is not computed elementwise for this dot alone."""
    for why, p in _get_unsunk_inits():
        assert str(_run_rewrite(p, "o")) == str(behind([Broadcasts], p, "o")), why


CASES = [init_is_fused_with_the_consumer_of_the_dot, init_computed_from_an_iter_arg_is_sunk,
         init_computed_from_a_multi_use_tensor_is_sunk, integer_init_is_added_with_addi,
         init_computed_from_another_dot_is_not_sunk, operands_defined_after_the_dot_are_fused,
         use_in_a_nested_region_does_not_prevent_sinking, distant_consumer_does_not_prevent_sinking,
         init_is_sunk_for_any_consumers, init_is_not_sunk_where_illegal_or_unprofitable]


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
