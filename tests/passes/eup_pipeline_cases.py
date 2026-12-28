"""schedule_unit_instructions unrolls an EUP loop and runs a trip's push ahead of earlier trips' pops where the trips
touch their own elements, the EUP never holding more registers than its two queues; a read or a copy of what a trip
writes stays after the write, and the pushes and the pops each keep their order. The tpu target's max_lmul bounds an
exp's loop to the widest LMUL whose groups the EUP holds, and leaves it alone when every LMUL fits.
    python3 tests/passes/eup_pipeline_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_divide  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math as lvf  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions as svs  # noqa: E402
from pytorchsim_triton_compiler.support.vector_loops import VECTOR_LOOP  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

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


def _scheduled(body, queue=None):
    """The ops of `body`'s function in the order the pass leaves them on the v6e, or on one whose EUP queues are of
    `queue` registers, as (name, ordinal among the ops of that name)."""
    sub = _target.load("tpuv6e")
    if queue is not None:
        sub.cp[svs.QUEUE_KEY] = queue
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("module {\n" + body + "\n}\n")
        svs.schedule(m, sub)
        assert m.operation.verify()
        assert not any(o.name == "affine.for" for o in walk(m.operation)), "a loop is left"
        seen, out = {}, []
        for o in walk(m.operation):
            out.append((o.name, seen.setdefault(o.name, 0)))
            seen[o.name] += 1
        return out


def _in_flight(ops):
    """The most pushes any pop finds not yet popped."""
    most = now = 0
    for name, _ in ops:
        now += (name == svs.PUSH) - (name == svs.POP)
        assert now >= 0, "a pop ahead of its push"
        most = max(most, now)
    return most


def _each_read_follows_the_write_of_the_trip_before(ops):
    reads = [k for k, (name, _) in enumerate(ops) if name in READS]
    writes = [k for k, (name, _) in enumerate(ops) if name in WRITES]
    assert len(reads) == len(writes) > 1, (len(reads), len(writes))
    assert all(w < r for w, r in zip(writes, reads[1:])), ops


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
    _each_read_follows_the_write_of_the_trip_before(_scheduled(_transfer_loop(2)))


def a_write_into_a_later_trips_elements_keeps_each_read_after_the_write_before():
    _each_read_follows_the_write_of_the_trip_before(_scheduled(
        _loop(IN_PLACE_LOAD, "affine.vector_store %y, %m[%i + 16] : memref<256xf32>, vector<32xf32>")))


def a_push_that_reads_its_own_trips_pop_follows_it():
    """exp of a log (lrn's pow): a trip's second push takes its first pop, which run in the order the EUP answers."""
    ops = _scheduled(_loop(IN_PLACE_LOAD, '''"pytorchsim_tpu.eup.push"(%y) : (vector<32xf32>) -> ()
    %z = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    ''' + IN_PLACE_STORE.replace("%y,", "%z,")))
    assert sum(name == svs.PUSH for name, _ in ops) == 2 * TRIPS, ops
    for trip in range(TRIPS):
        assert ops.index((svs.POP, 2 * trip)) < ops.index((svs.PUSH, 2 * trip + 1)) < ops.index((svs.POP, 2 * trip + 1))


def _bound(holds):
    """The LMUL the tpu target bounds a loop holding an f32 exp to (max_lmul), for an EUP of `holds`."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f'''module {{ func.func @f(%m: memref<8192xf32>) {{
  affine.for %i = 0 to 8192 step 8192 {{
    %x = affine.vector_load %m[%i] : memref<8192xf32>, vector<8192xf32>
    %y = "pytorchsim.math.exp"(%x) : (vector<8192xf32>) -> vector<8192xf32>
    affine.vector_store %y, %m[%i] : memref<8192xf32>, vector<8192xf32>
  }} {{{VECTOR_LOOP}}}
  return
}} }}''')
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
    ops = _scheduled(body)
    stores = [k for k, (name, _) in enumerate(ops) if name == "affine.vector_store"]
    copies = [k for k, (name, _) in enumerate(ops) if name == "memref.copy"]
    assert len(stores) == len(copies) == TRIPS, ops
    # one staging buffer: store, copy, store, copy
    assert sorted(stores + copies) == [x for pair in zip(stores, copies) for x in pair], ops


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
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("module {\n" + body + "\n}\n")
        staging = [o for o in walk(m.operation) if o.name == "memref.alloc"][1].results[0]
        svs.schedule(m, _target.load("tpuv6e"))
        kinds = [o.name for o in walk(m.operation) if staging in list(o.operands)]
        assert kinds == ["affine.vector_store", "affine.vector_load"] * TRIPS, kinds


CASES = [an_exp_goes_to_the_eup_on_a_machine_that_states_it,
         a_divide_and_a_root_go_to_the_eup_on_a_machine_that_has_none,
         a_divide_and_a_root_stay_on_a_machine_that_does_not_say,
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
