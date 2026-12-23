"""What an op does to a buffer is read from the effects it states (effects_on), never its name: a
free ends the buffer's life and neither reads nor writes it, a wait's landing is the state of the
transfers into it and no data, so no walker that asks who reads or writes a buffer sees either.
    python3 tests/passes/buffer_effects_cases.py        exit 0 iff every case holds"""
import os
import sys
from collections import namedtuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from mlir.passmanager import PassManager  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.support import ir_utils  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import mxu  # noqa: E402

pytorchsim.register()

BUF = "memref<8x16xf32, 1>"
_Use = namedtuple("_Use", "operand_number")


def _module(body):
    return ir.Module.parse("module {\n" + body + "\n}\n")


def _op(m, name):
    return next(o for o in walk(m.operation) if o.name == name)


def _neither(o, k=0):
    return (not ir_utils.writes_through_this_operand(o, _Use(k))
            and not ir_utils.reads_through_this_operand(o, _Use(k)))


def a_dealloc_ends_a_life_and_neither_reads_nor_writes():
    """Breaks if ir_utils classifies memref.dealloc by its fallthrough (a writer, so also a reader)."""
    m = _module(f"func.func @f() {{\n  %a = memref.alloc() : {BUF}\n"
                f"  memref.dealloc %a : {BUF}\n  return\n}}")
    free = _op(m, "memref.dealloc")
    assert pytorchsim.effects_on(free, free.operands[0]) == {"free"}
    assert ir_utils.ends_lifetime(free, free.operands[0])
    assert _neither(free)
    alloc = _op(m, "memref.alloc")
    assert pytorchsim.effects_on(alloc, alloc.results[0]) == {"allocate"}


def a_waits_in_flight_buffers_are_neither_read_nor_written():
    """Breaks if pytorchsim.wait loses `in_flight_buffers`, or its effect on it moves onto the buffer's data."""
    m = _module(f"func.func @f(%s: {BUF}) {{\n  %c0 = arith.constant 0 : index\n"
                f"  %c8 = arith.constant 8 : index\n"
                f'  "pytorchsim.wait"(%c0, %c8, %s) : (index, index, {BUF}) -> ()\n  return\n}}')
    w = _op(m, pytorchsim.WaitOp.OPERATION_NAME)
    assert list(w.opview.in_flight_buffers) == [w.operands[2]]
    assert pytorchsim.effects_on(w, w.operands[2]) == {"sync"}
    assert not ir_utils.ends_lifetime(w, w.operands[2])
    assert _neither(w, 2)


_MEMORY = ""
_SEMAPHORE, _IN_FLIGHT = "pytorchsim::Semaphore", "pytorchsim::InFlight"
_DRAM = "memref<128xf32>"


def a_wait_touches_the_transfers_of_its_buffers_and_no_memory():
    """Breaks if a wait states an effect on memory no operand names (it is then a barrier to everything), or loses one
    of its buffers, a DRAM one among them."""
    for name in ("pytorchsim.wait", "togsim.wait"):
        m = _module(f"func.func @f(%s: {BUF}, %d: memref<*xf32>) {{\n  %c0 = arith.constant 0 : index\n"
                    f"  %c8 = arith.constant 8 : index\n"
                    f'  "{name}"(%c0, %c8, %s, %d) : (index, index, {BUF}, memref<*xf32>) -> ()\n  return\n}}')
        w = _op(m, name)
        got = pytorchsim.effects_list(w)
        want = [(mode, _SEMAPHORE, None) for mode in ("read", "write")] + [
            (mode, _IN_FLIGHT, v) for v in list(w.operands)[2:] for mode in ("read", "write")]
        assert len(got) == len(want) and all(_states(got, *e) for e in want), got


def _states(effects, mode, resource, value):
    return any(m == mode and r == resource and (v is None if value is None else v is not None and v == value)
               for m, r, v in effects)


def _gather(dram_arg):
    m = _module(f"func.func @f(%s: {BUF}, %d: {_DRAM}, %x: memref<8xi64, 1>) {{\n"
                f"  %c0 = arith.constant 0 : index\n"
                f'  "pytorchsim.transfer"(%d, %c0, %s, %c0, %c0, %x) <{{async = true, '
                f"direction = #pytorchsim<direction load>, dram_arg = {dram_arg} : i64, dram_strides = [0, 1], "
                f"gather_dim = 0 : i64, offset_stride = 16 : i64, runtime_attribute = 3 : i32, "
                f"operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}}> "
                f": ({_DRAM}, index, {BUF}, index, index, memref<8xi64, 1>) -> ()\n  return\n}}")
    t = _op(m, "pytorchsim.transfer")
    return m, t, pytorchsim.effects_list(t)


def a_gather_states_its_record_and_a_pointer_one_any_dram():
    """Breaks if a gather does not read the record it names (nothing then keeps the next trip's record behind it), or
    if one whose indices are pointers states only the argument it carries for the op's sake."""
    m, t, got = _gather(0)
    for want in (("read", "pytorchsim::RuntimeAttribute", None), ("read", _MEMORY, t.opview.dram),
                 ("write", _MEMORY, t.opview.sram), ("read", _MEMORY, t.opview.gather_indices)):
        assert _states(got, *want), (want, got)
    assert not _states(got, "read", _MEMORY, None), got
    m, t, got = _gather(pytorchsim.DRAM_ARG_POINTER_TILE)
    assert _states(got, "read", _MEMORY, None), got


def what_an_op_does_not_state_is_none_and_not_nothing():
    """Breaks if an op without the effects interface, a unit's push, or an intrinsic of side effects or hidden state
    reads as one that touches nothing, or if an intrinsic LLVM states pure, a loop or a view reads as unknown."""
    v = "vector<[2]xi32>"

    def call(name, types, res=""):
        args = {"i64": "%n", v: "%v", "i1": "%b"}
        return (f'  llvm.call_intrinsic "{name}"({", ".join(args[t] for t in types)}) : ({", ".join(types)}) -> '
                f'{res or "()"}')
    body = [("llvm.riscv.vid", [v, "i64"], v, []), ("llvm.riscv.vrgather.vx", [v, v, "i64", "i64"], v, []),
            ("llvm.assume", ["i1"], "", None), ("llvm.riscv.pause", [], "", None),
            ("llvm.riscv.sf.vc.v.x.se", ["i64", "i64", "i64", "i64"], v, None),
            ("llvm.riscv.no_such", ["i64"], "", None)]
    lines = [("%r{0} = " if res else "").format(k) + call(name, types, res).strip()
             for k, (name, types, res, _) in enumerate(body)]
    m = _module(f"func.func @f(%s: {BUF}, %v: {v}, %n: i64, %b: i1, %w: vector<4xi32>) {{\n"
                + "\n".join(lines) +
                '\n  "test.op"(%s) : (' + BUF + ") -> ()\n"
                '  "pytorchsim_tpu.xlu.push"(%w, %n) <{mode = "permute"}> : (vector<4xi32>, i64) -> ()\n'
                '  %l = "pytorchsim_tpu.misc.lane_idx"(%n) : (i64) -> vector<4xi32>\n'
                f"  affine.for %i = 0 to 4 {{\n    %x = affine.load %s[%i, 0] : {BUF}\n  }}\n  return\n}}")
    calls = [o for o in walk(m.operation) if o.name == "llvm.call_intrinsic"]
    for (name, *_, want), o in zip(body, calls):
        assert pytorchsim.effects_list(o) == want, (name, pytorchsim.effects_list(o))
    for name, want in (("test.op", None), ("pytorchsim_tpu.xlu.push", None), ("affine.for", []),
                       ("pytorchsim_tpu.misc.lane_idx", [])):
        assert pytorchsim.effects_list(_op(m, name)) == want, (name, pytorchsim.effects_list(_op(m, name)))


def an_op_stating_no_effects_is_unknown_and_keeps_its_old_answer():
    """Breaks if effects_on guesses for an op without MemoryEffectOpInterface."""
    m = _module(f"func.func @f(%s: {BUF}) {{\n"
                f'  "test.op"(%s) : ({BUF}) -> ()\n  return\n}}')
    o = _op(m, "test.op")
    assert pytorchsim.effects_on(o, o.operands[0]) == pytorchsim.UNKNOWN
    assert ir_utils.writes_through_this_operand(o, _Use(0))


def a_view_root_is_the_buffer_in_the_same_space():
    """Breaks if view_root stops short of a view chain's buffer or crosses a space cast."""
    m = _module(f"func.func @f(%d: memref<8x16xf32>) {{\n  %a = memref.alloc() : {BUF}\n"
                f"  %v = memref.subview %a[0, 0] [4, 16] [1, 1] : {BUF} to "
                f"memref<4x16xf32, strided<[16, 1]>, 1>\n"
                f"  %c = memref.memory_space_cast %d : memref<8x16xf32> to {BUF}\n"
                f"  return\n}}")
    alloc, sub = _op(m, "memref.alloc"), _op(m, "memref.subview")
    cast = _op(m, "memref.memory_space_cast")
    assert pytorchsim.view_root(sub.results[0]) == alloc.results[0]
    assert pytorchsim.view_root(cast.results[0]) == cast.results[0]


def a_dealloc_stays_after_the_wait_on_its_in_flight_buffer():
    """Breaks if a wait stops naming its buffer: optimize-allocation-liveness then pulls the free
    up to the last read, ahead of the DMA it still waits on."""
    m = _module(f"func.func @f(%d: memref<128xf32>) -> f32 {{\n  %c0 = arith.constant 0 : index\n"
                f"  %c64 = arith.constant 64 : index\n  %a = memref.alloc() : {BUF}\n"
                f'  "pytorchsim.transfer"(%d, %c0, %a, %c0, %c0) <{{async = true, '
                f'direction = #pytorchsim<direction store>, '
                f"dram_arg = 0 : i64, dram_strides = [16, 1], "
                f"operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}> "
                f": (memref<128xf32>, index, {BUF}, index, index) -> ()\n"
                f"  %x = memref.load %a[%c0, %c0] : {BUF}\n"
                f'  "pytorchsim.wait"(%c0, %c64, %a) : (index, index, {BUF}) -> ()\n'
                f"  memref.dealloc %a : {BUF}\n  return %x : f32\n}}")
    PassManager.parse("builtin.module(func.func(optimize-allocation-liveness))").run(m.operation)
    names = [o.name for o in walk(m.operation)]
    assert names.index("memref.dealloc") > names.index(pytorchsim.WaitOp.OPERATION_NAME), names


_PRODUCT = (f"func.func @f(%a: memref<4x4xf32, 1>, %b: memref<4x4xf32, 1>) {{\n"
            f"  %c0 = arith.constant 0 : index\n  %c16 = arith.constant 16 : index\n"
            f"  %z = arith.constant 0.0 : f32\n"
            f"  %c = memref.alloc() : memref<4x4xf32, 1>\n"
            f"  linalg.fill ins(%z : f32) outs(%c : memref<4x4xf32, 1>)\n"
            f'  "pytorchsim.wait"(%c0, %c16, %c) : (index, index, memref<4x4xf32, 1>) -> ()\n'
            f'  "pytorchsim.dot"(%a, %b, %c) : (memref<4x4xf32, 1>, memref<4x4xf32, 1>, '
            f"memref<4x4xf32, 1>) -> ()\n  return\n}}")


def a_wait_between_the_writer_and_the_dot_is_not_its_last_writer():
    """Breaks if mxu's walkers count a wait's landing as a write or a use of the buffer."""
    m = _module(_PRODUCT)
    dot = _op(m, "pytorchsim.dot")
    fill, wait = _op(m, "linalg.fill"), _op(m, pytorchsim.WaitOp.OPERATION_NAME)
    c = dot.operands[2]
    assert mxu.last_writer(dot, c) == fill
    assert mxu.used_between(c, fill, dot) is None
    assert mxu.used_between(c, wait, dot, first=0) is None


CASES = [a_dealloc_ends_a_life_and_neither_reads_nor_writes,
         a_waits_in_flight_buffers_are_neither_read_nor_written,
         a_wait_touches_the_transfers_of_its_buffers_and_no_memory,
         a_gather_states_its_record_and_a_pointer_one_any_dram,
         what_an_op_does_not_state_is_none_and_not_nothing,
         an_op_stating_no_effects_is_unknown_and_keeps_its_old_answer,
         a_view_root_is_the_buffer_in_the_same_space,
         a_dealloc_stays_after_the_wait_on_its_in_flight_buffer,
         a_wait_between_the_writer_and_the_dot_is_not_its_last_writer]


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
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
