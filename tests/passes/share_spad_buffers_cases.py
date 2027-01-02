"""pytorchsim-materialize-scratchpad-buffers' sharing: scratchpad buffers of one type whose lives do not overlap
share one global; overlapping ones, or of another type, keep their own.
    python3 tests/passes/share_spad_buffers_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.common import materialize_scratchpad_buffers  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402
from pytorchsim_triton_compiler.support.scratchpad_lives import get_slots  # noqa: E402

_HEAD = """module {
  func.func @f(%x: f32, %d: memref<128xf32>) {
    %c0 = arith.constant 0 : index
    %n = arith.constant 128 : index
    %s = arith.constant 0 : index
    %c = memref.alloc() : memref<8x8xf32, 1>
    %b = memref.alloc() : memref<8x16xf32, 1>
    %a = memref.alloc() : memref<8x16xf32, 1>
"""
_TAIL = """    return
  }
}"""


def _run(body):
    """The globals `body`'s buffers a, b and c lie in after the pass, each named after its first buffer: a's own is
    spad0, b's spad1 and c's spad2."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(_HEAD + body + _TAIL)
        materialize_scratchpad_buffers.run(m, checked=False)
        assert m.operation.verify()
        ops = list(walk(m.operation))
        assert not [o for o in ops if o.name == "memref.alloc"]
        return sorted(ir.StringAttr(o.attributes["sym_name"]).value for o in ops if o.name == "memref.global")


def two_buffers_one_after_the_other_share_one_global():
    left = _run("""
    memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>
    %ra = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
    memref.store %ra, %b[%c0, %c0] : memref<8x16xf32, 1>
    %rb = memref.load %b[%c0, %c0] : memref<8x16xf32, 1>
""")
    assert left == ["spad0", "spad2"], left


def two_buffers_alive_at_once_keep_their_own():
    left = _run("""
    memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>
    memref.store %x, %b[%c0, %c0] : memref<8x16xf32, 1>
    %ra = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
    %rb = memref.load %b[%c0, %c0] : memref<8x16xf32, 1>
""")
    assert left == ["spad0", "spad1", "spad2"], left


def a_buffer_of_another_type_shares_with_none():
    left = _run("""
    memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>
    %ra = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
    memref.store %ra, %c[%c0, %c0] : memref<8x8xf32, 1>
""")
    assert left == ["spad0", "spad2"], left


def a_loop_that_touches_a_buffer_is_its_life_whole():
    """a is written in the loop's first op and read back before b's use there; b is touched later in
    the same loop. Both stand outside the loop, so the next trip finds a as this one left it: a's life is the
    loop and b cannot take its place."""
    left = _run("""
    affine.for %i = 0 to 4 {
      memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>
      %ra = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
      memref.store %ra, %b[%c0, %c0] : memref<8x16xf32, 1>
    }
""")
    assert left == ["spad0", "spad1", "spad2"], left


def two_buffers_a_trip_makes_share_one_global():
    """e and f are made anew by each trip, one after the other: neither lives into the next trip. Numbered from the
    last alloc, f is spad0, e spad1 and c spad4; a and b, which nothing touches, lie in e's."""
    left = _run("""
    affine.for %i = 0 to 4 {
      %e = memref.alloc() : memref<8x16xf32, 1>
      %f = memref.alloc() : memref<8x16xf32, 1>
      memref.store %x, %e[%c0, %c0] : memref<8x16xf32, 1>
      %re = memref.load %e[%c0, %c0] : memref<8x16xf32, 1>
      memref.store %re, %f[%c0, %c0] : memref<8x16xf32, 1>
      %rf = memref.load %f[%c0, %c0] : memref<8x16xf32, 1>
    }
""")
    assert left == ["spad1", "spad4"], left


_TX = ('"pytorchsim.transfer"(%d, %c0, %a, %c0, %s) <{async = true, '
       'direction = #pytorchsim<direction store>, dram_arg = 1 : i64, '
       'dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> '
       ': (memref<128xf32>, index, memref<8x16xf32, 1>, index, index) -> ()')
_WAIT = '"pytorchsim.wait"(%s, %n, %a) : (index, index, memref<8x16xf32, 1>) -> ()'


def a_wait_that_names_a_buffer_keeps_it():
    """Breaks if a store in flight lets go of its buffer: b takes a's place behind the wait, not ahead of it."""
    use_b = """memref.store %x, %b[%c0, %c0] : memref<8x16xf32, 1>
    %rb = memref.load %b[%c0, %c0] : memref<8x16xf32, 1>"""
    for after, want in (((_WAIT, use_b), ["spad0", "spad2"]), ((use_b, _WAIT), ["spad0", "spad1", "spad2"])):
        left = _run("\n    ".join(["", "memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>", _TX, *after, ""]))
        assert left == want, (after, left)


def a_buffer_no_op_touches_takes_anothers_global():
    """b is allocated but only viewed (a dot's C its pops never write): it shares a's global although a
    lives over the whole function."""
    left = _run("""
    memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>
    %vb = memref.subview %b[0, 0] [8, 8] [1, 1] : memref<8x16xf32, 1> to memref<8x8xf32, strided<[16, 1]>, 1>
    %ra = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
""")
    assert left == ["spad0", "spad2"], left


def copies_of_a_buffer_take_the_place_of_one_dead_before_them():
    """What pipeline-loops asks before it gives a loop's tile two buffers: a is dead by then, so one copy of b lies in
    a's place. Breaks if the copies are counted beside every buffer of the kernel."""
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(_HEAD + """
    memref.store %x, %a[%c0, %c0] : memref<8x16xf32, 1>
    memref.store %x, %b[%c0, %c0] : memref<8x16xf32, 1>
""" + _TAIL)
        _, b, a = [o.results[0] for o in walk(m.operation) if o.name == "memref.alloc"]
        writes = next(o for o in walk(m.operation) if o.name == "memref.store" and o.operands[1] == b)
        slots = get_slots(m.operation, {b: [(writes, writes)] * 2})
        assert sorted(len(s) for s in slots if s[0].type == a.type) == [1, 2], slots


CASES = [two_buffers_one_after_the_other_share_one_global, two_buffers_alive_at_once_keep_their_own,
         a_buffer_of_another_type_shares_with_none, a_loop_that_touches_a_buffer_is_its_life_whole,
         two_buffers_a_trip_makes_share_one_global, copies_of_a_buffer_take_the_place_of_one_dead_before_them,
         a_wait_that_names_a_buffer_keeps_it, a_buffer_no_op_touches_takes_anothers_global]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
