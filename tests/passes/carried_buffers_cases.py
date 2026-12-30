"""The buffers a loop hands on in turn as iter_args (support/carried_buffers.py): which ones a value may be, and that two
of them are apart only where each trip hands on every buffer it was handed, once.
    python3 tests/passes/carried_buffers_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.support.carried_buffers import (  # noqa: E402
    are_carried_apart, get_reaching_values, permutes)
from pytorchsim_triton_compiler.support.ir_utils import producer, walk  # noqa: E402

T = "memref<8xf32, 1>"
NEST = f"""
func.func @f() {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %a = memref.alloc() : {T}
  %b = memref.alloc() : {T}
  %r:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%x = %a, %y = SECOND) -> ({T}, {T}) {{
    %s:2 = scf.for %j = %c0 to %c4 step %c1 iter_args(%p = %x, %q = %y) -> ({T}, {T}) {{
      scf.yield INNER : {T}, {T}
    }}
    scf.yield OUTER : {T}, {T}
  }}
  return
}}"""


def _loops(second="%b", inner="%q, %p", outer="%s#0, %s#1"):
    """(module, outer loop, inner loop) of two loops that carry two buffers."""
    from mlir.ir import Module
    module = Module.parse(NEST.replace("SECOND", second).replace("INNER", inner).replace("OUTER", outer))
    return (module, *[o for o in walk(module.operation) if o.name == "scf.for"])


def _args(loop):
    return list(loop.regions[0].blocks[0].arguments)[1:]


def _is_alloc(v):
    p = producer(v)
    return are_carried_apart(v, _is_alloc) if p is None else p.name == "memref.alloc"


def an_iter_arg_of_a_nest_may_be_each_buffer_the_outer_loop_starts_from():
    """Breaks if a loop's iter_arg is taken for its init alone: the second trip has the other buffer."""
    _module, outer, inner = _loops()
    for arg in _args(outer) + _args(inner):
        assert set(get_reaching_values(arg)) == set(list(outer.operands)[3:]), arg


def the_buffers_of_a_nest_that_hands_them_on_in_turn_are_apart():
    _module, outer, inner = _loops()
    assert permutes(outer) and permutes(inner)
    assert all(are_carried_apart(a, _is_alloc) for a in _args(outer) + _args(inner))


def a_buffer_handed_on_twice_or_started_from_twice_is_not_apart():
    """Breaks if the scheduler may move a load past an op on the same buffer under another name."""
    for changed in (dict(inner="%p, %p"), dict(outer="%s#0, %x"), dict(second="%a")):
        _module, outer, inner = _loops(**changed)
        assert not are_carried_apart(_args(outer)[0], _is_alloc), changed
        assert not are_carried_apart(_args(inner)[0], _is_alloc), changed


def main():
    from mlir.ir import Context, Location
    cases = [an_iter_arg_of_a_nest_may_be_each_buffer_the_outer_loop_starts_from,
             the_buffers_of_a_nest_that_hands_them_on_in_turn_are_apart,
             a_buffer_handed_on_twice_or_started_from_twice_is_not_apart]
    failed = 0
    with Context(), Location.unknown():
        for case in cases:
            try:
                case()
                print(f"PASS  {case.__name__}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL  {case.__name__} -- {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
