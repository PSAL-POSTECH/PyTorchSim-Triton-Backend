"""The order generic_sched keeps inside a block (generic_sched/order.py): two ops keep theirs when one reads the
other's result or both touch one resource in modes that do not commute; a wait is the completion of the transfers
signalled on its semaphore, and takes their accesses.
    python3 tests/passes/unit_order_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import machine, target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import order, scheduler  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()

DRAM, BUF = "memref<4096xf32>", "memref<64xf32, 1>"
FREE = f"memref.dealloc %a : {BUF}"
HEAD = "".join(f"  %c{k} = arith.constant {k} : index\n" for k in (0, 1, 16, 64, 128)) + f"""\
  %z = arith.constant 0.0 : f32
  %v = arith.constant dense<1.0> : vector<16xf32>
  %a = memref.alloc() : {BUF}
  %b = memref.alloc() : {BUF}
"""


def _transfer(sram, offset, semaphore="%c1", direction="load", stride=1):
    return (f'"pytorchsim.transfer"(%d, {offset}, {sram}, %c0, {semaphore}) <{{async = true, '
            f"direction = #pytorchsim<direction {direction}>, dram_arg = 0 : i64, dram_strides = [{stride}], "
            f"operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}> "
            f": ({DRAM}, index, {BUF}, index, index) -> ()")


def _wait(sram, semaphore="%c1"):
    return f'"pytorchsim.wait"({semaphore}, %c64, {sram}, %d) : (index, index, {BUF}, {DRAM}) -> ()'


def _read(name, buffer, at="%c0", type_=BUF):
    return f"%{name} = vector.transfer_read {buffer}[{at}], %z {{in_bounds = [true]}} : {type_}, vector<16xf32>"


def _write(buffer, at="%c0", type_=BUF):
    return f"vector.transfer_write %v, {buffer}[{at}] {{in_bounds = [true]}} : vector<16xf32>, {type_}"


class _Order:
    """The order graph of `lines` ({label: op}) behind HEAD in a function's first block, or, `inside`, of the body of
    the first loop among them, whose ops `inside` labels. `without`: units the machine has and no declaration names."""

    def __init__(self, inside=(), without=(), **lines):
        self.module = ir.Module.parse(f"func.func @k(%d: {DRAM}, %e: {DRAM}, %n: index) {{\n{HEAD}"
                                      + "\n".join(lines.values()) + "\n  return\n}")
        ops = list(walk(self.module.operation))
        owner = next(o for o in ops if o.name == ("affine.for" if inside else "func.func"))
        ops = [o.operation for o in owner.regions[0].blocks[0].operations][:-1]
        subtarget = machine.subtarget()
        scheduler.load_units([u for u in scheduler.machine_units(subtarget.accel) if u not in without])
        self.sched = scheduler.Sched(subtarget, {"models": []})
        self.graph = order.graph(self.sched.effects, ops, not inside, lambda i: ())
        labels = list(inside or lines)
        self.at = {x: len(ops) - len(labels) + k for k, x in enumerate(labels)}
        self.behind = []
        for preds in self.graph.preds:
            self.behind.append(set(preds).union(*(self.behind[p] for p in preds)))

    def keeps(self, first, then):
        """Whether `then` stays behind `first`."""
        return self.at[first] in self.behind[self.at[then]]

    def completes(self, x):
        """The transfers whose time `x` waits for."""
        return {k for k, i in self.at.items() if i in self.graph.completes[self.at[x]]}


def a_load_s_wait_holds_what_the_load_touches_and_nothing_else():
    """Breaks if a wait is a barrier, if it takes its transfer's DRAM whole, or if a buffer the load writes may be read
    or freed ahead of its wait."""
    g = _Order(t=_transfer("%a", "%c0"), w=_wait("%a"), read=_read("r", "%a"), other=_write("%b"),
               moved=_write("%d", "%c0", DRAM), past=_write("%d", "%c64", DRAM), free=FREE)
    assert g.completes("w") == {"t"} and not g.completes("read")
    assert g.keeps("w", "read") and g.keeps("w", "moved") and g.keeps("w", "free")
    assert not g.keeps("t", "other") and not g.keeps("w", "other") and not g.keeps("w", "past")


def a_store_in_flight_is_read_from_and_not_written():
    """Breaks if a store's buffer may be written, or the DRAM it writes read, ahead of its wait, or if a read of the
    buffer waits for it."""
    g = _Order(before=_write("%a"), t=_transfer("%a", "%c0", direction="store"), w=_wait("%a"), read=_read("r", "%a"),
               again=_write("%a"), stored=_read("s", "%d", "%c0", DRAM), past=_read("p", "%d", "%c64", DRAM))
    assert g.keeps("before", "t") and g.keeps("w", "again") and g.keeps("w", "stored")
    assert not g.keeps("t", "read") and not g.keeps("w", "past")


def a_wait_takes_every_transfer_since_the_wait_before_it():
    """Breaks if two transfers on one semaphore keep an order, if their wait takes the last alone, or if the next trip's
    transfer may pass the wait of the trip before."""
    g = _Order(t1=_transfer("%a", "%c0"), t2=_transfer("%b", "%c64"), w=_wait("%a"), read=_read("r", "%b"))
    assert not g.keeps("t1", "t2") and g.completes("w") == {"t1", "t2"} and g.keeps("w", "read")
    g = _Order(t1=_transfer("%a", "%c0"), w1=_wait("%a"), t2=_transfer("%b", "%c64"), w2=_wait("%b"))
    assert g.keeps("w1", "t2") and g.completes("w2") == {"t2"}


_LOOP = "affine.for %i = 0 to 4 {\n" + "\n".join(
    (_wait("%a"), _write("%a"), _transfer("%a", "%c0", direction="store"))) + "\n}"


def a_loop_s_last_transfer_is_in_flight_behind_it_and_at_its_next_trip():
    """Breaks if a loop that waits and then stores leaves nothing in flight (the buffer is then freed under its last
    store), or if its body's first wait, which no transfer of the body precedes, holds nothing."""
    g = _Order(loop=_LOOP, w=_wait("%a"), stored=_read("s", "%d", "%c0", DRAM), free=FREE)
    assert g.keeps("w", "free") and g.keeps("w", "stored")
    g = _Order(loop=_LOOP, inside=("w", "write", "t"))
    assert g.keeps("w", "write")


def a_wait_for_what_began_before_the_block_is_behind_none_of_its_ops():
    """Breaks if such a wait stays behind an op of the block that touches what its transfer does, or if it stands for
    that op: one behind both then no longer keeps its order with it."""
    g = _Order(loop="affine.for %i = 0 to 4 {\n" + "\n".join((
        _write("%a", "%c16"), _wait("%a"), _read("r", "%a", "%c16"), _transfer("%a", "%c0"))) + "\n}",
        inside=("part", "w", "read", "t"))
    assert not g.keeps("part", "w") and g.keeps("w", "read") and g.keeps("part", "read")


def a_wait_on_a_semaphore_a_loop_hands_on_may_come_first_too():
    """Breaks if the wait for a rotating buffer's load, started a trip before, stays behind what the trip computes, or if
    what reads the buffer may pass it."""
    g = _Order(loop="affine.for %i = 0 to 4 iter_args(%s = %c0, %t = %c1) -> (index, index) {\n" + "\n".join((
        _write("%b"), _wait("%a", "%s"), _read("r", "%a"))) + "\naffine.yield %t, %s : index, index\n}",
        inside=("before", "w", "read"))
    assert not g.keeps("before", "w") and g.keeps("w", "read")


def _each(k, buffer, *made):
    """A loop over `buffer`, 16 elements a trip: %p`k` is `made` from %r`k`, what it reads, and written over that."""
    at = f"{buffer}[%j{k}]"
    return "\n".join((f"affine.for %j{k} = 0 to 64 step 16 {{",
                      f"%r{k} = vector.transfer_read {at}, %z {{in_bounds = [true]}} : {BUF}, vector<16xf32>", *made,
                      f"vector.transfer_write %p{k}, {at} {{in_bounds = [true]}} : vector<16xf32>, {BUF}", "}"))


def a_load_starts_ahead_with_the_wait_for_the_last_trip_s_store():
    """Breaks if, on the v6e, whose EUP the first loop needs, the load of a tile the last trip stores starts behind the
    wait for the trip's other load: a round trip to the DRAM later."""
    body = (_transfer("%b", "%c0", "%c16"), _wait("%b", "%c16"),
            _each(1, "%b", '"pytorchsim_tpu.eup.push"(%r1) {fn = "tanh"} : (vector<16xf32>) -> ()',
                  '%p1 = "pytorchsim_tpu.eup.pop"() : () -> vector<16xf32>'),
            _wait("%a", "%c0"), _transfer("%a", "%c0"), _wait("%a"),
            _each(2, "%a", "%p2 = arith.addf %r2, %r2 : vector<16xf32>"),
            _transfer("%a", "%c64", "%c0", "store"))
    m = ir.Module.parse("\n".join((f"func.func @k(%d: {DRAM}, %n: index) {{\n{HEAD}affine.for %i = 0 to %n {{", *body,
                                   "}", _wait("%a", "%c0"), "return\n}")))
    schedule_unit_instructions.schedule(m, target.load("tpuv6e"))
    names = [o.name for o in walk(m.operation)]
    ahead = names[:names.index("vector.transfer_read")]
    assert ahead.count("pytorchsim.transfer") == 2, ahead


def a_negative_stride_reaches_below_the_offset():
    """Breaks if a transfer's bytes are read off its stride's magnitude: from 128 down it moves 65 to 128."""
    g = _Order(t=_transfer("%a", "%c128", stride=-1), w=_wait("%a"), within=_write("%d", "%c64", DRAM),
               first=_write("%d", "%c128", DRAM), below=_write("%d", "%c0", DRAM))
    assert g.keeps("w", "within") and g.keeps("w", "first") and not g.keeps("w", "below")


def a_semaphore_of_no_constant_may_be_any():
    """Breaks if a wait on a semaphore known only at run time takes no transfer, or is a barrier to other buffers."""
    g = _Order(t=_transfer("%a", "%c0", "%n"), w=_wait("%a", "%n"), read=_read("r", "%a"), other=_write("%b"))
    assert g.completes("w") == {"t"} and g.keeps("w", "read") and not g.keeps("w", "other")
    g = _Order(t=_transfer("%a", "%c0"), any=_wait("%a", "%n"), w=_wait("%a"))
    assert g.keeps("t", "any") and g.keeps("any", "w")


def an_op_of_unknown_effects_is_passed_by_values_alone():
    """Breaks if an op that states no effects lets a memory access pass it, or holds an op that touches nothing."""
    g = _Order(first=_write("%a"), x='"foo.bar"() : () -> ()', then=_write("%b"), value="%k = arith.addf %z, %z : f32")
    assert g.keeps("first", "x") and g.keeps("x", "then") and not g.keeps("x", "value")


def an_undeclared_unit_op_that_states_it_touches_nothing_is_a_value():
    """Breaks if a unit's op is a barrier because no declaration names its unit, or if one that states nothing is
    none."""
    g = _Order(without=("misc", "eup"), first=_write("%a"),
               n="%n64 = arith.constant 16 : i64",
               x='%k = "pytorchsim_tpu.misc.lane_idx"(%n64) : (i64) -> vector<16xi32>', then=_write("%b"))
    assert not g.keeps("first", "x") and not g.keeps("x", "then")
    g = _Order(without=("misc", "eup"), first=_write("%a"),
               x='"pytorchsim_tpu.eup.push"(%v) {fn = "exp"} : (vector<16xf32>) -> ()', then=_write("%b"))
    assert g.keeps("first", "x") and g.keeps("x", "then")


def an_asm_s_constraints_are_read_beside_its_flag():
    """Breaks if a memory access passes inline asm that clobbers memory or takes a pointer without has_side_effects, or
    if one over registers alone is a barrier."""
    for constraints, operand, kept in (("r,~{memory}", "%i : (i64)", True), ("r", "%p : (!llvm.ptr)", True),
                                       ("r", "%i : (i64)", False)):
        g = _Order(i="%i = arith.constant 1 : i64", p="%p = llvm.inttoptr %i : i64 to !llvm.ptr", first=_write("%a"),
                   x=f'llvm.inline_asm "nop", "{constraints}" {operand} -> ()', then=_write("%b"))
        assert (g.keeps("first", "x"), g.keeps("x", "then")) == (kept, kept), constraints


def a_scalable_vector_reaches_past_its_least_length():
    """Breaks if the bytes of a scalable vector's access are read off its type's count, the least it holds."""
    g = _Order(s="%s = vector.broadcast %z : f32 to vector<[4]xf32>",
               store="vector.store %s, %b[%c0] : memref<64xf32, 1>, vector<[4]xf32>", past=_read("p", "%b", "%c16"),
               other=_read("o", "%a", "%c16"))
    assert g.keeps("store", "past") and not g.keeps("store", "other")


def the_ops_of_two_xlus_keep_no_order():
    """Breaks if a pop of one XLU waits for a pop of the other, or passes one of its own."""
    def pop(name, unit):
        return (f'%{name} = "pytorchsim_tpu.xlu.pop"(%vl) <{{mode = "transpose", unit = {unit} : i64}}> '
                ": (i64) -> vector<16xi32>")
    g = _Order(vl="%vl = arith.constant 16 : i64", a0=pop("a0", 0), a1=pop("a1", 0), b0=pop("b0", 1), b1=pop("b1", 1))
    assert g.keeps("a0", "a1") and g.keeps("b0", "b1") and not g.keeps("a0", "b0") and not g.keeps("a1", "b0")


def the_pops_of_two_matrix_arrays_keep_no_order():
    """Breaks if a pop of one array waits for a pop of the other, passes one of its own, or passes the one that adds
    the two arrays' rows."""
    def pop(name, of):
        return (f'%{name} = "pytorchsim_tpu.mxu.pop"(%vl) {{format = 0 : i64, upper = false, {of}}} '
                ": (i64) -> vector<16xi32>")
    g = _Order(vl="%vl = arith.constant 16 : i64", a0=pop("a0", "array = 0 : i64"), a1=pop("a1", "array = 0 : i64"),
               b0=pop("b0", "array = 1 : i64"), both=pop("both", "add"), b1=pop("b1", "array = 1 : i64"))
    assert g.keeps("a0", "a1") and g.keeps("b0", "b1") and not g.keeps("a0", "b0") and not g.keeps("a1", "b0")
    assert g.keeps("a1", "both") and g.keeps("b0", "both") and g.keeps("both", "b1")


CASES = [a_load_s_wait_holds_what_the_load_touches_and_nothing_else, a_store_in_flight_is_read_from_and_not_written,
         a_wait_takes_every_transfer_since_the_wait_before_it,
         a_loop_s_last_transfer_is_in_flight_behind_it_and_at_its_next_trip,
         a_wait_for_what_began_before_the_block_is_behind_none_of_its_ops,
         a_wait_on_a_semaphore_a_loop_hands_on_may_come_first_too,
         a_load_starts_ahead_with_the_wait_for_the_last_trip_s_store,
         a_negative_stride_reaches_below_the_offset, a_semaphore_of_no_constant_may_be_any,
         an_op_of_unknown_effects_is_passed_by_values_alone,
         an_undeclared_unit_op_that_states_it_touches_nothing_is_a_value, an_asm_s_constraints_are_read_beside_its_flag,
         a_scalable_vector_reaches_past_its_least_length, the_ops_of_two_xlus_keep_no_order,
         the_pops_of_two_matrix_arrays_keep_no_order]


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
