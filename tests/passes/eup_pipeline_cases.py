"""schedule_unit_instructions unrolls a loop that drives the EUP and places its trips together: pushes lead the pops
of the trips before them as far as the EUP holds their results, and no further; what every load, store and pop gives
is program order's (each case runs the code before and after the pass on symbols and compares the memory it leaves),
so a push whose trip reads what an earlier trip writes waits for it. The tpu target's max_lmul bounds an exp's loop to
the widest LMUL whose groups the EUP holds, and leaves it alone when every LMUL fits.
    python3 tests/passes/eup_pipeline_cases.py        exit 0 iff every case holds"""
import copy
import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math as lvf  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions as svs  # noqa: E402
from pytorchsim_triton_compiler.support.vector_loops import VECTOR_LOOP  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, loop_bounds, walk  # noqa: E402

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
# A group here is 32 f32 elements, 4 registers of VLEN bits; an EUP holds its input queue and its output queue
# (units/eup.py), so queues of QUEUE registers hold two groups.
GROUP = 32 * 32 // VLEN
QUEUE = GROUP


def _machine(queue):
    """The v6e with an EUP of queues of `queue` registers and a pipeline of no stages, or one that states neither
    (None)."""
    m = copy.copy(_target.load(_target.resolve("tpuv6e")))
    cp = {k: v for k, v in m.cp.items() if k not in (svs.QUEUE_KEY, svs.LATENCY_KEY)}
    if queue is not None:
        cp.update({svs.QUEUE_KEY: queue, svs.LATENCY_KEY: 0})
    object.__setattr__(m, "cp", cp)
    return m


def _affine(e, dims):
    if isinstance(e, ir.AffineConstantExpr):
        return ir.AffineConstantExpr(e).value
    if isinstance(e, ir.AffineDimExpr):
        return dims[ir.AffineDimExpr(e).position]
    for cls, f in ((ir.AffineAddExpr, int.__add__), (ir.AffineMulExpr, int.__mul__)):
        if isinstance(e, cls):
            return f(_affine(cls(e).lhs, dims), _affine(cls(e).rhs, dims))
    raise NotImplementedError(str(e))


def _run(module):
    """`module`'s one function run on symbols: ({(buffer, element): the expression left there}, the most registers
    the EUP held). A buffer is its argument's or its allocation's number; a pop gives f(what the oldest push took)."""
    func = module.body.operations[0].operation
    entry = func.regions[0].blocks[0]
    env, mem, fifo, most, made = {}, {}, deque(), [0], [len(entry.arguments)]
    for k, a in enumerate(entry.arguments):
        env[a] = (k, 0)

    def val(v):
        c = const_int(v) if v not in env else None
        return env[v] if c is None else c

    def at(op, mem_i):
        """(buffer, first element) an access names."""
        idx = [val(v) for v in list(op.operands)[mem_i + 1:] if isinstance(v.type, ir.IndexType)]
        if "map" in op.attributes:
            idx = [_affine(e, idx) for e in ir.AffineMapAttr(op.attributes["map"]).value.results]
        buf, base = val(op.operands[mem_i])
        return buf, base + idx[0]

    def block(ops):
        for o in ops:
            n, res = o.name, list(o.results)
            if n == "affine.for":
                first, last, step = loop_bounds(o)
                body = o.regions[0].blocks[0]
                for i in range(first, last, step):
                    env[body.arguments[0]] = i
                    block([x.operation for x in body.operations])
            elif n in ("affine.vector_load", "vector.transfer_read"):
                buf, a = at(o, 0)
                env[res[0]] = [mem.get((buf, a + k), ("m", buf, a + k)) for k in range(ir.VectorType(res[0].type).shape[0])]
            elif n in ("affine.vector_store", "vector.transfer_write"):
                buf, a = at(o, 1)
                mem.update({(buf, a + k): x for k, x in enumerate(val(o.operands[0]))})
            elif n == svs.PUSH:
                fifo.append(val(o.operands[0]))
                most[0] = max(most[0], sum(len(x) * 32 // VLEN for x in fifo))
            elif n == svs.POP:
                env[res[0]] = [("f", x) for x in fifo.popleft()]
            elif n == "memref.alloc":
                env[res[0]] = (made[0], 0)
                made[0] += 1
            elif n == "memref.subview":
                buf, base = val(o.operands[0])
                env[res[0]] = (buf, base + val(o.operands[1]))
            elif n == "memref.copy":
                (a, i), (b, j) = val(o.operands[0]), val(o.operands[1])
                for k in range(ir.MemRefType(o.operands[0].type).shape[0]):
                    mem[(b, j + k)] = mem.get((a, i + k), ("m", a, i + k))
            elif n == "arith.shrui":
                env[res[0]] = val(o.operands[0]) >> val(o.operands[1])
            elif n == "affine.apply":
                e, = ir.AffineMapAttr(o.attributes["map"]).value.results
                env[res[0]] = _affine(e, [val(v) for v in o.operands])
            elif n == "arith.bitcast":
                env[res[0]] = val(o.operands[0])
            elif n == "vector.extract_strided_slice":
                env[res[0]] = val(o.operands[0])[:ir.VectorType(res[0].type).shape[0]]      # the cases' offset: 0
            elif n in ("arith.addf", "arith.divf"):
                env[res[0]] = [(n, a, b) for a, b in zip(val(o.operands[0]), val(o.operands[1]))]
            elif n not in ("arith.constant", "affine.yield", "func.return"):
                raise NotImplementedError(n)
    block([x.operation for x in entry.operations])
    assert not fifo, "a push no pop took"
    return mem, most[0]


def _schedule(body, queue=QUEUE):
    """The groups the EUP holds at most in `body` once scheduled; the loop unrolled, the memory program order's, and
    never more in the EUP than it holds."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse("module {\n" + body + "\n}\n")
        want, _ = _run(m)
        svs.schedule(m, _machine(queue))
        assert m.operation.verify()
        assert not any(o.name == "affine.for" for o in walk(m.operation)), "a loop is left"
        got, most = _run(m)
        assert got == want, sorted(k for k in want if got.get(k) != want[k])[:4]
        assert most <= 2 * queue, (most, queue)
        return most / GROUP


IN_PLACE_LOAD = "affine.vector_load %m[%i] : memref<256xf32>, vector<32xf32>"
IN_PLACE_STORE = "affine.vector_store %y, %m[%i] : memref<256xf32>, vector<32xf32>"


def an_in_place_loop_whose_trips_touch_their_own_elements_fills_the_eup():
    assert _schedule(_loop(IN_PLACE_LOAD, IN_PLACE_STORE)) == 2


def a_value_the_push_took_is_read_again_after_the_pop():
    # silu: x feeds the push and is divided by what the pop returns, its own trip's.
    assert _schedule(_loop(IN_PLACE_LOAD, "%z = arith.divf %x, %y : vector<32xf32>\n    "
                           + IN_PLACE_STORE.replace("%y,", "%z,"))) == 2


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


def an_in_place_transfer_loop_whose_trips_touch_their_own_elements_keeps_its_values():
    # 64 a trip shifted by one is 32 elements a trip, the vector's width: no trip meets another's. The scheduler does
    # not read an index through arith.shrui (ir_view._linear), so it keeps the trips' order; only the memory is pinned.
    _schedule(_transfer_loop(1))


def an_in_place_transfer_loop_narrower_than_its_vector_keeps_the_order():
    # Shifted by two a trip moves 16 elements and reads 32: a push ahead would read what a pop writes.
    assert _schedule(_transfer_loop(2)) == 1


def a_write_into_a_later_trips_elements_keeps_the_order():
    assert _schedule(_loop(IN_PLACE_LOAD,
                           "affine.vector_store %y, %m[%i + 16] : memref<256xf32>, vector<32xf32>")) == 1


def a_read_wider_than_the_step_runs_before_the_next_trips_write():
    """Each trip reads 64 elements and steps 32: its read meets the write of the trip after it, not of the one
    before, so the pushes still lead."""
    body = _loop("affine.vector_load %m[%i] : memref<256xf32>, vector<64xf32>", IN_PLACE_STORE)
    body = body.replace("%x = affine.vector_load %m[%i] : memref<256xf32>, vector<64xf32>",
                        "%w = affine.vector_load %m[%i] : memref<256xf32>, vector<64xf32>\n"
                        "    %x = vector.extract_strided_slice %w {offsets = [0], sizes = [32], strides = [1]}"
                        " : vector<64xf32> to vector<32xf32>")
    assert _schedule(body) == 2


def a_push_that_reads_its_own_trips_pop_takes_that_pop():
    """exp of a log (lrn's pow): two pushes a trip, the second of what the first's pop gave."""
    _schedule(_loop(IN_PLACE_LOAD, '''"pytorchsim_tpu.eup.push"(%y) : (vector<32xf32>) -> ()
    %z = "pytorchsim_tpu.eup.pop"() : () -> vector<32xf32>
    ''' + IN_PLACE_STORE.replace("%y,", "%z,")), queue=2 * QUEUE)


def an_eup_of_queues_one_register_shorter_holds_one_group():
    assert _schedule(_loop(IN_PLACE_LOAD, IN_PLACE_STORE), queue=QUEUE - 1) == 1


def a_machine_that_does_not_say_what_the_eup_holds_is_refused():
    """lower_math gives such a machine's EUP nothing (an_exp_stays_on_vcix_v_iv...), so a push is an error."""
    try:
        _schedule(_loop(IN_PLACE_LOAD, IN_PLACE_STORE), queue=None)
    except KeyError as e:
        assert svs.QUEUE_KEY in str(e) or svs.LATENCY_KEY in str(e), e
    else:
        raise AssertionError("scheduled")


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
    _schedule(body)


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
    _schedule(body)


CASES = [an_exp_goes_to_the_eup_on_a_machine_that_states_it,
         an_exp_of_a_difference_the_loop_does_not_make_is_one_fma_and_no_subtraction,
         an_exp_of_a_difference_the_loop_makes_keeps_the_subtraction_and_the_product,
         an_exp_stays_on_vcix_v_iv_on_a_machine_that_does_not_and_says_why,
         an_in_place_loop_whose_trips_touch_their_own_elements_fills_the_eup,
         a_value_the_push_took_is_read_again_after_the_pop,
         an_in_place_transfer_loop_whose_trips_touch_their_own_elements_keeps_its_values,
         an_in_place_transfer_loop_narrower_than_its_vector_keeps_the_order,
         a_write_into_a_later_trips_elements_keeps_the_order,
         a_read_wider_than_the_step_runs_before_the_next_trips_write,
         a_push_that_reads_its_own_trips_pop_takes_that_pop,
         an_eup_of_queues_one_register_shorter_holds_one_group,
         a_machine_that_does_not_say_what_the_eup_holds_is_refused,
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
