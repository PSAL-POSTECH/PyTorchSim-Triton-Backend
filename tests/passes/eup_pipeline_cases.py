"""schedule_unit_instructions unrolls an EUP loop and runs a trip's push ahead of earlier trips' pops where the trips
touch their own elements, the EUP never holding more registers than its two queues; a read or a copy of what a trip
writes stays after the write, and the pushes and the pops each keep their order. The tpu target's max_lmul bounds an
exp's loop to the widest LMUL whose groups the EUP holds, carried_lmul the sum it carries to what the vector ALU takes in a cycle.
    python3 tests/passes/eup_pipeline_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent.vectorize import REDUCE_LOOP  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_vectors, lower_divide  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math as lvf  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions as svs  # noqa: E402
from pytorchsim_triton_compiler.support.vector_loops import VECTOR_LOOP  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import producer, walk  # noqa: E402

pytorchsim.register()


def _loop(load, store):
    """One EUP loop over a 256-element buffer: `load` and `store` are the affine accesses of trip %i."""
    return f'''func.func @f(%m: memref<256xf32>) {{
  %c3 = arith.constant 3 : i64
  %c0 = arith.constant 0 : i64
  %c32 = arith.constant 32 : i64
  affine.for %i = 0 to 256 step 32 {{
    %x = {load}
    "pytorchsim_tpu.eup.push"(%x) : (vector<32xf32>) -> ()
    %y = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    {store}
  }}
  return
}}'''


VLEN = 256
IN_PLACE_LOAD = "affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>"
IN_PLACE_STORE = "affine.vector_store %y, %m[%i] : memref<256xf32>, vector<32xf32>"
TRIPS = 256 // 32
READS = ("affine.vector_load", "vector.transfer_read")
WRITES = ("affine.vector_store", "vector.transfer_write")


def _names(ops):
    """(name, ordinal among the ops of that name) of each op."""
    seen, out = {}, []
    for o in ops:
        out.append((o.name, seen.setdefault(o.name, 0)))
        seen[o.name] += 1
    return out


def _accesses(ops):
    """(whether it writes, the elements it touches) of each access, its index worked out of the constants a loop's trips leave."""
    def value(v):
        op = producer(v)
        if op.name == "arith.constant":
            return ir.IntegerAttr(op.attributes["value"]).value
        a, b = (value(x) for x in op.operands)
        return {"arith.addi": a + b, "arith.shrui": a >> b}[op.name]

    def mapped(e, dims):
        if isinstance(e, ir.AffineConstantExpr):
            return e.value
        if isinstance(e, ir.AffineDimExpr):
            return value(dims[e.position])
        assert isinstance(e, ir.AffineAddExpr), e
        return mapped(e.lhs, dims) + mapped(e.rhs, dims)

    out = []
    for o in ops:
        if o.name in READS + WRITES:
            writes = o.name in WRITES
            at = list(o.operands)[1 + writes:]
            first = mapped(ir.AffineMapAttr(o.attributes["map"]).value.results[0], at) if "map" in o.attributes else value(at[0])
            wide = ir.VectorType((o.operands[0] if writes else o.results[0]).type).shape[0]
            out.append((writes, range(first, first + wide)))
    return out


def _scheduled(body, queue=None, of=_names, loops=0):
    """`of` the ops of `body`'s function in the order the pass leaves them on the v6e, or on one whose EUP queues are of
    `queue` registers; `loops` of its loops are to be left."""
    sub = _target.load("tpuv6e")
    if queue is not None:
        sub.cp[svs.QUEUE_KEY] = queue
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("module {\n" + body + "\n}\n")
        svs.schedule(m, sub)
        assert m.operation.verify()
        left = sum(o.name == "affine.for" for o in walk(m.operation))
        assert left == loops, f"{left} loops left, not {loops}"
        return of(list(walk(m.operation)))


def _in_flight(ops):
    """The most pushes any pop finds not yet popped."""
    most = now = 0
    for name, _ in ops:
        now += (name == svs.PUSH) - (name == svs.POP)
        assert now >= 0, "a pop ahead of its push"
        most = max(most, now)
    return most


def _each_read_follows_the_write_of_the_trip_before(body, trips):
    """Every element is read and written in the order `body`'s trips do it, `trips` giving the elements each reads and writes."""
    got = _scheduled(body, of=_accesses)
    program = [(writes, at) for trip in trips for writes, at in zip((False, True), trip)]
    for e in {e for _, at in program for e in at}:
        order, wanted = ([writes for writes, at in ops if e in at] for ops in (got, program))
        assert order == wanted, f"element {e}: writes {order}, the program's {wanted}"


def trips_that_touch_their_own_elements_overlap_in_the_eup():
    ops = _scheduled(_loop(IN_PLACE_LOAD, IN_PLACE_STORE))
    assert sum(name == svs.PUSH for name, _ in ops) == TRIPS, ops
    assert _in_flight(ops) > 1, ops


def the_eup_never_holds_more_than_its_two_queues():
    # A push past the input and the output queue waits for a pop that comes after it (units/eup.py).
    group = 32 * 32 // VLEN
    for queue in (4, 8, 12):
        most = _in_flight(_scheduled(_loop(IN_PLACE_LOAD, IN_PLACE_STORE), queue))
        assert 1 < most * group <= 2 * queue, (most, group, queue)


def _transfer_loop(shift):
    """The bf16-packed form of an in-place EUP loop: vector.transfer of trip %i at `%i >> shift`."""
    return f'''func.func @f(%m: memref<128xi32>) {{
  %c3 = arith.constant 3 : i64
  %c0 = arith.constant 0 : i64
  %c32 = arith.constant 32 : i64
  %p = arith.constant 0 : i32
  affine.for %i = 0 to 256 step 64 {{
    %s = arith.constant {shift} : index
    %j = arith.shrui %i, %s : index
    %r = vector.transfer_read %m[%j], %p {{in_bounds = [true]}} : memref<128xi32>, vector<32xi32>
    %x = arith.bitcast %r : vector<32xi32> to vector<32xf32>
    "pytorchsim_tpu.eup.push"(%x) : (vector<32xf32>) -> ()
    %y = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    %w = arith.bitcast %y : vector<32xf32> to vector<32xi32>
    %t = arith.constant {shift} : index
    %k = arith.shrui %i, %t : index
    vector.transfer_write %w, %m[%k] {{in_bounds = [true]}} : vector<32xi32>, memref<128xi32>
  }}
  return
}}'''


def a_transfer_loop_narrower_than_its_vector_keeps_each_read_after_the_write_before():
    # Shifted by two a trip moves 16 elements and reads 32: a push ahead would read what a pop has yet to write.
    own = lambda k: range(16 * k, 16 * k + 32)
    _each_read_follows_the_write_of_the_trip_before(_transfer_loop(2), [(own(k), own(k)) for k in range(4)])


def a_write_into_a_later_trips_elements_keeps_each_read_after_the_write_before():
    _each_read_follows_the_write_of_the_trip_before(
        _loop(IN_PLACE_LOAD, "affine.vector_store %y, %m[%i + 16] : memref<256xf32>, vector<32xf32>"),
        [(range(32 * k, 32 * k + 32), range(32 * k + 16, 32 * k + 48)) for k in range(TRIPS)])


def a_push_that_reads_its_own_trips_pop_follows_it():
    """exp of a log (lrn's pow): a trip's second push takes its first pop, which run in the order the EUP answers."""
    ops = _scheduled(_loop(IN_PLACE_LOAD, '''"pytorchsim_tpu.eup.push"(%y) : (vector<32xf32>) -> ()
    %z = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    ''' + IN_PLACE_STORE.replace("%y,", "%z,")))
    assert sum(name == svs.PUSH for name, _ in ops) == 2 * TRIPS, ops
    for trip in range(TRIPS):
        assert ops.index((svs.POP, 2 * trip)) < ops.index((svs.PUSH, 2 * trip + 1)) < ops.index((svs.POP, 2 * trip + 1))


_EXP_LOOP = f'''module {{ func.func @f(%m: memref<8192xf32>) {{
  affine.for %i = 0 to 8192 step 8192 {{
    %x = affine.vector_load %m[%i] : memref<8192xf32>, vector<8192xf32>
    %y = "pytorchsim.math.exp"(%x) : (vector<8192xf32>) -> vector<8192xf32>
    affine.vector_store %y, %m[%i] : memref<8192xf32>, vector<8192xf32>
  }} {{{VECTOR_LOOP}}}
  return
}} }}'''


_SUM_LOOP = f'''module {{ func.func @f(%m: memref<8192xf32>, %zero: vector<8192xf32>) -> vector<8192xf32> {{
  %sum = affine.for %i = 0 to 8192 step 8192 iter_args(%s = %zero) -> (vector<8192xf32>) {{
    %x = affine.vector_load %m[%i] : memref<8192xf32>, vector<8192xf32>
    %y = "pytorchsim.math.exp"(%x) : (vector<8192xf32>) -> vector<8192xf32>
    %t = arith.addf %s, %y : vector<8192xf32>
    affine.yield %t : vector<8192xf32>
  }} {{{VECTOR_LOOP}, {REDUCE_LOOP}}}
  return %sum : vector<8192xf32>
}} }}'''


def _carried(text):
    """(the LMUL carried_lmul bounds what `text`'s loop carries to on the machine in use, whether its trips overlap)."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(text)
        loop = next(o for o in walk(m.operation) if o.name == "affine.for")
        return lvf.carried_lmul(loop), lvf.trips_overlap(loop)


def _bound(holds):
    """The LMUL an EUP of `holds` registers bounds a loop holding an f32 exp to (max_lmul)."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(_EXP_LOOP)
        loop = next(o for o in walk(m.operation) if o.name == "affine.for")
        return lvf.eup_lmul(holds) if lvf.is_eup_loop(loop) else None


def the_widest_lmul_the_eup_holds_bounds_an_exp_loop():
    groups = svs.MIN_DEPTH + 1
    assert _bound(groups * 4) == 4 and _bound(groups * 4 + groups - 1) == 4 and _bound(groups) == 1, \
        (_bound(groups * 4), _bound(groups))


def an_eup_that_holds_every_lmul_or_says_nothing_leaves_the_loop_alone():
    from pytorchsim_triton_compiler.contract.machine import ISA_MAX_LMUL
    groups = svs.MIN_DEPTH + 1
    assert _bound(groups * ISA_MAX_LMUL) is None and _bound(None) is None and _bound(groups - 1) is None


class _Machine:
    """What lower_math reads of a subtarget: its VLEN and its coprocessor block."""
    def __init__(self, cp):
        self.vlen_bits, self.cp, self.vector_lanes = VLEN, cp, 128


def _lowered_exp(cp):
    """(pushes, SFU exps, why the function says the EUP is not used, or None) for one f32 exp."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse('''module { func.func @f(%x: vector<32xf32>) -> vector<32xf32> {
  %y = "pytorchsim.math.exp"(%x) : (vector<32xf32>) -> vector<32xf32>
  return %y : vector<32xf32>
} }''')
        lvf.run(m, subtarget=_Machine(cp))
        ops = list(walk(m.operation))
        why = [ir.StringAttr(o.attributes[svs.EUP_PIPELINE]).value for o in ops
               if o.name == "func.func" and svs.EUP_PIPELINE in o.attributes]
        sfu_exp = lvf.SFU_FUNCTIONS[lvf.FUNCTIONS["math.exp"]]
        return (sum(o.name == svs.PUSH for o in ops), sum(o.name == sfu_exp for o in ops), why[0] if why else None)


EXP = '"pytorchsim.math.exp"(%x)'


def _sum_loop(made, lmul=4, masked=False):
    """The elements a trip of the loop that sums `made` of a row of 1024 f32 takes at the kernel's `lmul`, and the partial sums it
    carries; `masked`: of the row's first 700 alone, which the loop tells by their numbers."""
    mask = """%step = vector.step : vector<1024xindex>
    %in = arith.cmpi ult, %step, %end : vector<1024xindex>
    %z = arith.select %in, %y, %zero : vector<1024xi1>, vector<1024xf32>"""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f'''module {{ func.func @f(%m: memref<1024xf32>, %d: memref<1024xf32>) {{
  %zero = arith.constant dense<0.0> : vector<1024xf32>
  %end = arith.constant dense<700> : vector<1024xindex>
  %sum = affine.for %i = 0 to 1024 step 1024 iter_args(%s = %zero) -> (vector<1024xf32>) {{
    %x = affine.vector_load %m[%i] : memref<1024xf32>, vector<1024xf32>
    %y = {made} : (vector<1024xf32>) -> vector<1024xf32>
    {mask if masked else ""}
    %t = arith.addf %s, {"%z" if masked else "%y"} : vector<1024xf32>
    affine.yield %t : vector<1024xf32>
  }} {{{VECTOR_LOOP}, {REDUCE_LOOP}}}
  affine.vector_store %sum, %d[0] : memref<1024xf32>, vector<1024xf32>
  return
}} }}''')
        legalize_vectors.run(m, vlen=VLEN, lmul=lmul)
        loop = next(o for o in walk(m.operation) if o.name == "affine.for")
        load = next(o for o in walk(loop) if o.name == "affine.vector_load")
        return ir.VectorType(load.results[0].type).shape[0], len(loop.results)


def a_softmax_s_sum_is_carried_once():
    """Breaks if a loop through the EUP carries several partial sums, as one the core walks trip by trip does: the scheduler unrolls
    it and overlaps its trips, so the others would only hold registers."""
    with _on("tpuv6e"):
        through, walked = _sum_loop(EXP), _sum_loop('"arith.negf"(%x)')
        assert through == (VLEN * _alu_group() // 32, 1) and walked == (32, 2), (through, walked)


def a_mask_does_not_narrow_a_sum_of_exps():
    """Breaks if what a loop carries is bounded by its widest element: the numbers a mask is made of are 64 bits, so an f32 sum would
    stand in half the registers the vector ALU takes in a cycle, and the loop make twice the trips."""
    with _on("tpuv6e"):
        assert _sum_loop(EXP, 8, True) == _sum_loop(EXP, 8) == (VLEN * _alu_group() // 32, 1), _sum_loop(EXP, 8, True)


def _on(name):
    """The machine file `name` in place of the one in use: tpuv6e's scheduler drives the EUP, tpuv3's does not."""
    from unittest import mock
    from pytorchsim_triton_compiler.contract import machine
    target = _target.load(name)
    return mock.patch.object(machine, "subtarget", lambda: target)


def _alu_group():
    """The registers the vector ALU of the machine in use takes in a cycle."""
    from pytorchsim_triton_compiler.contract import machine
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import issue_slots, scheduler
    return issue_slots.issue_lmul(scheduler.issue_model(machine.subtarget()), issue_slots.ARITHMETIC)


def a_loop_that_sums_exps_takes_a_trip_the_vector_alu_takes_in_a_cycle():
    """Breaks if the sum such a loop carries stands in more registers than the vector ALU takes in a cycle."""
    with _on("tpuv6e"):
        assert _carried(_SUM_LOOP) == (_alu_group(), True) and _alu_group() < 8, (_carried(_SUM_LOOP), _alu_group())


def an_exp_loop_that_carries_nothing_keeps_its_width():
    """Breaks if its trips are narrowed: nothing stands in registers from trip to trip, and twice as many trips are twice as much
    for the scheduler to unroll, which leaves too long a loop alone (UNROLL_MAX), each trip waiting for its own result."""
    with _on("tpuv6e"):
        assert _carried(_EXP_LOOP) == (None, True), _carried(_EXP_LOOP)


def a_long_sum_of_exps_is_unrolled_at_half_the_width():
    """Breaks if the scheduler counts such a loop as any other against the most ops an unrolled body may hold (UNROLL_MAX): at half
    the width its 512 trips are 1024, and a loop left as one waits for each trip's own load and arithmetic."""
    _scheduled("""func.func @f(%m: memref<32768xf32>, %a: vector<32xf32>, %b: vector<32xf32>, %zero: vector<32xf32>) -> vector<32xf32> {
  %sum = affine.for %i = 0 to 32768 step 32 iter_args(%s = %zero) -> (vector<32xf32>) {
    %x = affine.vector_load %m[%i] : memref<32768xf32>, vector<32xf32>
    %d = arith.subf %x, %a : vector<32xf32>
    %e = arith.mulf %d, %b : vector<32xf32>
    "pytorchsim_tpu.eup.push"(%e) : (vector<32xf32>) -> ()
    %y = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    %t = arith.addf %s, %y : vector<32xf32>
    affine.yield %t : vector<32xf32>
  }
  return %sum : vector<32xf32>
}""")


def a_long_loop_that_carries_nothing_stays_a_loop():
    """Breaks if a loop that was given no more trips is unrolled past UNROLL_MAX: each of its ops becomes two or more, and a
    running maximum of 1024 trips compiled ten times as long and had more to store than the scratchpad has room for."""
    _scheduled("""func.func @f(%m: memref<65536xf32>, %a: vector<64xf32>, %b: vector<64xf32>) {
  affine.for %i = 0 to 65536 step 64 {
    %x = affine.vector_load %m[%i] : memref<65536xf32>, vector<64xf32>
    %d = arith.subf %x, %a : vector<64xf32>
    %e = arith.mulf %d, %b : vector<64xf32>
    "pytorchsim_tpu.eup.push"(%e) : (vector<64xf32>) -> ()
    %y = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    affine.vector_store %y, %m[%i] : memref<65536xf32>, vector<64xf32>
  }
  return
}""", loops=1)


def a_loop_whose_exp_waits_for_another_result_keeps_its_width():
    """Breaks if the trips of a loop whose exp takes another's result, or what the trip before leaves, are narrowed as those of a
    loop with one exp are: the EUP takes the pushes trip by trip, so a trip starts behind the first result of the one before,
    and twice as many trips wait twice as long."""
    vector = "(vector<8192xf32>) -> vector<8192xf32>"
    of_another = _SUM_LOOP.replace("%t = arith.addf %s, %y", f'''%n = arith.negf %y : vector<8192xf32>
    %z = "pytorchsim.math.exp"(%n) : {vector}
    %t = arith.addf %s, %z''')
    of_the_trip_before = _SUM_LOOP.replace("%t = arith.addf %s, %y", f'''%z = "pytorchsim.math.exp"(%s) : {vector}
    %t = arith.mulf %z, %y''')
    beside = _SUM_LOOP.replace("%t = arith.addf %s, %y", f'''%n = "pytorchsim.math.exp"(%x) : {vector}
    %z = arith.addf %y, %n : vector<8192xf32>
    %t = arith.addf %s, %z''')
    with _on("tpuv6e"):
        assert _carried(of_another) == (None, False), _carried(of_another)
        assert _carried(of_the_trip_before) == (None, False), _carried(of_the_trip_before)
        assert _carried(beside) == (_alu_group(), True), _carried(beside)


def an_exp_loop_of_a_machine_whose_eup_the_scheduler_does_not_drive_keeps_its_width():
    """Breaks if the trips of such a loop, which stays a loop (pytorchsim_tpuv3), are narrowed: each waits for its own result."""
    with _on("tpuv3"):
        assert _carried(_SUM_LOOP) == (None, False), _carried(_SUM_LOOP)


def an_exp_goes_to_the_eup_on_a_machine_that_states_it():
    pushes, viv, why = _lowered_exp({svs.QUEUE_KEY: 16, svs.LATENCY_KEY: 10})
    assert (pushes, viv, why) == (1, 0, None), (pushes, viv, why)


def an_exp_stays_on_vcix_v_iv_on_a_machine_that_does_not_and_says_why():
    pushes, viv, why = _lowered_exp({})
    assert pushes == 0 and viv == 1 and why and svs.QUEUE_KEY in why, (pushes, viv, why)


def _lowered_divide(**says):
    """The ops' names, in order, after lower_divide of a loop's x / s and sqrt(x), s a lane value made before it."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse('''module { func.func @f(%m: memref<256xf32>, %s: vector<1xf32>) {
  affine.for %i = 0 to 256 step 32 {
    %x = affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>
    %b = vector.broadcast %s : vector<1xf32> to vector<32xf32>
    %y = arith.divf %x, %b : vector<32xf32>
    %z = math.sqrt %y : vector<32xf32>
    affine.vector_store %z, %m[%i] : memref<256xf32>, vector<32xf32>
  }
  return
} }''')
        lower_divide.run(m, subtarget=_Machine({svs.QUEUE_KEY: 16, svs.LATENCY_KEY: 10, **says}))
        assert m.operation.verify()
        return [(o.name, [str(v.type) for v in o.operands]) for o in walk(m.operation)]


def a_divide_and_a_root_go_to_the_eup_on_a_machine_that_has_none():
    """The divisor's reciprocal is taken of the lane value, once, ahead of the loop."""
    ops = _lowered_divide(**{lower_divide.FP_DIVIDE_KEY: 0})
    names = [n for n, _ in ops]
    assert not {"arith.divf", "math.sqrt"} & set(names), names
    assert [t for n, t in ops if n == svs.PUSH] == [["vector<1xf32>"], ["vector<32xf32>"]], ops
    assert names.index(svs.PUSH) < names.index("affine.for") and names.count("arith.mulf") == 2, names


def a_divide_and_a_root_stay_on_a_machine_that_does_not_say():
    names = [n for n, _ in _lowered_divide()]
    assert svs.PUSH not in names and "arith.divf" in names and "math.sqrt" in names, names


def one_over_a_root_uses_rsqrt_directly():
    """Reconstructing the root and taking its reciprocal can change a group norm's bf16 output."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse('''module { func.func @f(%x: vector<16xf32>, %y: vector<16xf32>)
    -> (vector<16xf32>, vector<16xf32>, vector<16xf32>) {
  %one = arith.constant dense<1.0> : vector<16xf32>
  %root = math.sqrt %x : vector<16xf32>
  %inv = arith.divf %one, %root : vector<16xf32>
  %shared = math.sqrt %y : vector<16xf32>
  %other = arith.divf %one, %shared : vector<16xf32>
  return %inv, %other, %shared : vector<16xf32>, vector<16xf32>, vector<16xf32>
} }''')
        machine = _Machine({svs.QUEUE_KEY: 16, svs.LATENCY_KEY: 10, lower_divide.FP_DIVIDE_KEY: 0})
        lower_divide.run(m, subtarget=machine)
        assert m.operation.verify()
        ops = list(walk(m.operation))
        pushed = [ir.StringAttr(o.attributes[lvf.EUP_FUNCTION]).value for o in ops if o.name == svs.PUSH]
        assert set(pushed) == {"rsqrt"}, pushed
        inv, other, shared = next(o for o in ops if o.name == "func.return").operands
        assert producer(inv).name == producer(other).name == svs.POP, m
        assert producer(shared).name == "arith.select" and sum(o.name == "arith.mulf" for o in ops) == 1, m


def _exp_of_a_difference(b_in_loop):
    """The ops' names after lowering exp(a - b) in a loop, b made outside it or (`b_in_loop`) in each trip."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        make_b = "%b = affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>" if b_in_loop else ""
        m = ir.Module.parse(f'''module {{ func.func @f(%m: memref<256xf32>, %bo: vector<32xf32>) {{
  affine.for %i = 0 to 256 step 32 {{
    %a = affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>
    {make_b}
    %d = arith.subf %a, {"%b" if b_in_loop else "%bo"} : vector<32xf32>
    %y = "pytorchsim.math.exp"(%d) : (vector<32xf32>) -> vector<32xf32>
    affine.vector_store %y, %m[%i] : memref<256xf32>, vector<32xf32>
  }}
  return
}} }}''')
        lvf.run(m, subtarget=_Machine({svs.QUEUE_KEY: 16, svs.LATENCY_KEY: 10}))
        loop = next(o for o in walk(m.operation) if o.name == "affine.for")
        return [o.name for o in walk(loop)], [o.name for o in walk(m.operation) if o not in walk(loop)]


def an_exp_of_a_difference_the_loop_does_not_make_is_one_fma_and_no_subtraction():
    """exp(a - b), b made before the loop: a * log2(e) - b * log2(e) in one fma a trip, b's product before the
    loop, the subtraction gone (a dead one read stage 0 and stopped the pipeline)."""
    inside, outside = _exp_of_a_difference(False)
    assert inside.count("math.fma") == 1 and "arith.subf" not in inside and "arith.mulf" not in inside, inside
    assert "arith.mulf" in outside and "arith.negf" in outside, outside


def an_exp_of_a_difference_the_loop_makes_keeps_the_subtraction_and_the_product():
    inside, _ = _exp_of_a_difference(True)
    assert "math.fma" not in inside and "arith.subf" in inside and "arith.mulf" in inside, inside


def a_copy_out_of_what_a_trip_stored_stays_after_the_store():
    # Each trip stores its pop into a staging buffer and copies that out, as a template's epilogue transfers its
    # output: the schedule must keep the copy after the store, or it sends what the store has not written.
    body = """func.func @f(%d: memref<256xf32>) {
  %m = memref.alloc() : memref<256xf32>
  %s = memref.alloc() : memref<32xf32>
  affine.for %i = 0 to 256 step 32 {
    %x = affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>
    "pytorchsim_tpu.eup.push"(%x) : (vector<32xf32>) -> ()
    %y = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    affine.vector_store %y, %s[0] : memref<32xf32>, vector<32xf32>
    %v = memref.subview %d[%i] [32] [1] : memref<256xf32> to memref<32xf32, strided<[1], offset: ?>>
    memref.copy %s, %v : memref<32xf32> to memref<32xf32, strided<[1], offset: ?>>
  }
  return
}"""
    kinds = [name for name, _ in _scheduled(body) if name in ("affine.vector_store", "memref.copy")]
    parts = kinds.index("memref.copy")
    # one staging buffer: a trip's stores, its copy, the next trip's stores, its copy
    assert parts and kinds == (["affine.vector_store"] * parts + ["memref.copy"]) * TRIPS, kinds


def a_read_of_what_a_trip_stored_stays_after_the_store():
    # Each trip stores a partial into a staging buffer and reads it back to add the next, as a template's
    # epilogue sums the K chunks of two MXUs: the schedule must keep that read after the store.
    body = """func.func @f() {
  %m = memref.alloc() : memref<256xf32>
  %s = memref.alloc() : memref<32xf32>
  %d = memref.alloc() : memref<256xf32>
  affine.for %i = 0 to 256 step 32 {
    %x = affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>
    "pytorchsim_tpu.eup.push"(%x) : (vector<32xf32>) -> ()
    %y = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    affine.vector_store %y, %s[0] : memref<32xf32>, vector<32xf32>
    %p = affine.vector_load %s[0] : memref<32xf32>, vector<32xf32>
    %z = arith.addf %p, %y : vector<32xf32>
    affine.vector_store %z, %d[%i] : memref<256xf32>, vector<32xf32>
  }
  return
}"""
    def of_staging(ops):
        staging = [o for o in ops if o.name == "memref.alloc"][1].results[0]
        return _accesses([o for o in ops if staging in list(o.operands)])

    got = _scheduled(body, of=of_staging)
    for e in range(32):
        assert [writes for writes, at in got if e in at] == [True, False] * TRIPS, (e, got)


CASES = [an_exp_goes_to_the_eup_on_a_machine_that_states_it,
         a_divide_and_a_root_go_to_the_eup_on_a_machine_that_has_none,
         a_divide_and_a_root_stay_on_a_machine_that_does_not_say,
         one_over_a_root_uses_rsqrt_directly,
         an_exp_of_a_difference_the_loop_does_not_make_is_one_fma_and_no_subtraction,
         an_exp_of_a_difference_the_loop_makes_keeps_the_subtraction_and_the_product,
         an_exp_stays_on_vcix_v_iv_on_a_machine_that_does_not_and_says_why,
         trips_that_touch_their_own_elements_overlap_in_the_eup,
         the_eup_never_holds_more_than_its_two_queues,
         a_transfer_loop_narrower_than_its_vector_keeps_each_read_after_the_write_before,
         a_write_into_a_later_trips_elements_keeps_each_read_after_the_write_before,
         a_push_that_reads_its_own_trips_pop_follows_it,
         the_widest_lmul_the_eup_holds_bounds_an_exp_loop,
         an_eup_that_holds_every_lmul_or_says_nothing_leaves_the_loop_alone,
         a_loop_that_sums_exps_takes_a_trip_the_vector_alu_takes_in_a_cycle,
         an_exp_loop_that_carries_nothing_keeps_its_width,
         a_long_sum_of_exps_is_unrolled_at_half_the_width,
         a_long_loop_that_carries_nothing_stays_a_loop,
         a_loop_whose_exp_waits_for_another_result_keeps_its_width,
         an_exp_loop_of_a_machine_whose_eup_the_scheduler_does_not_drive_keeps_its_width,
         a_softmax_s_sum_is_carried_once,
         a_mask_does_not_narrow_a_sum_of_exps,
         a_copy_out_of_what_a_trip_stored_stays_after_the_store,
         a_read_of_what_a_trip_stored_stays_after_the_store]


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
