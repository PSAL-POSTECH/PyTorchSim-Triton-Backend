"""generic_sched's unrolling (Sched.unroll_all): the loops left of a function that drives a unit, and that the function
still stores the same values, worked out trip by trip before and after (_stores).
    python3 tests/passes/unroll_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, loop_bounds, trip_count, walk  # noqa: E402

ROWS, HALVES, REG = "memref<64x64xf32, 1>", "memref<64x64xbf16, 1>", "vector<32xf32>"
WORK = f"""%h = affine.vector_load %a[%i, 0] : {HALVES}, vector<32xbf16>
      %w = arith.extf %h : vector<32xbf16> to {REG}"""      # a conversion, which drives the Misc unit


def _stores(sched, module):
    """{(buffer, row, column): the value stored there last}, each value as the ops and loaded places it is made of."""
    memory = {}

    def at(op, operands, attribute, values):
        m = ir.AffineMapAttr(op.attributes[attribute]).value
        index = [const_int(v) if const_int(v) is not None else values[v] for v in operands]
        return tuple(sched.affine_eval(e, index[:m.n_dims], index[m.n_dims:]) for e in m.results)

    def run(block, values):
        for op in [o.operation for o in block.operations]:
            held = list(op.operands)
            if op.name == "affine.for":
                first, last, step = loop_bounds(op)
                iv, *carried = op.regions[0].blocks[0].arguments
                now = [values.get(v, v) for v in held]
                for i in range(first, first + step if last is None else last, step):
                    now = run(op.regions[0].blocks[0], {**values, iv: i, **dict(zip(carried, now))})
                values.update(zip(op.results, now))
            elif op.name == "affine.yield":
                return [values.get(v, v) for v in held]
            elif op.name == "affine.apply":
                values[op.results[0]], = at(op, held, "map", values)
            elif op.name == "affine.vector_load":
                place = (held[0], *at(op, held[1:], "map", values))
                values[op.results[0]] = memory.get(place, ("in", *place))
            elif op.name == "affine.vector_store":
                memory[(held[1], *at(op, held[2:], "map", values))] = values.get(held[0], held[0])
            elif len(op.results):
                values[op.results[0]] = (op.name, *(values.get(v, v) for v in held))
        return None

    for f in module.body.operations:
        run(f.operation.regions[0].blocks[0], {})
    return memory


def _left(body, most):
    """[(trips, loads of a trip)] of the loops of `body` left with at most `most` ops unrolled; what is stored stays."""
    m = ir.Module.parse(f"""func.func @f(%a: {HALVES}, %b: {ROWS}, %n: index) {{
    %zero = arith.constant dense<0.0> : {REG}
    {body}
    return
}}""")
    subtarget = target.load("tpuv6e")
    scheduler.load_units(scheduler.machine_units(subtarget.accel))
    sched = scheduler.Sched(subtarget, {"models": []})
    sched.resolve_core()
    sched.resolve_pressure()
    sched.UNROLL_MAX = most
    before = _stores(sched, m)
    sched.unroll_all(m)
    assert m.operation.verify()
    assert before and _stores(sched, m) == before, f"other values stored:\n{m}"
    return [(trip_count(o), sum(x.name == "affine.vector_load" for x in walk(o))) for o in walk(m.operation)
            if o.name == "affine.for"]


def a_loop_too_long_takes_as_many_trips_in_one_as_the_limit_allows():
    """Breaks if such a loop is left as it is: each of its trips then waits for what it makes itself. Four ops a trip: all
    eight trips hold 32, half of them 16."""
    loop = f"""affine.for %i = 3 to 19 step 2 {{
      {WORK}
      affine.vector_store %w, %b[%i, 32] : {ROWS}, {REG}
    }}"""
    for most, want in ((32, []), (31, [(2, 4)]), (15, [(4, 2)]), (7, [(8, 1)])):
        got = _left(loop, most)
        assert got == want, (most, got, want)


def a_sum_a_loop_carries_goes_through_its_trips_in_order():
    """Breaks if a trip taken into another starts from what that one started from, or the loop hands on another trip's."""
    got = _left(f"""%s, %last = affine.for %i = 0 to 12 iter_args(%t = %zero, %l = %zero) -> ({REG}, {REG}) {{
      {WORK}
      %u = arith.addf %t, %w : {REG}
      affine.yield %u, %t : {REG}, {REG}
    }}
    affine.vector_store %s, %b[0, 0] : {ROWS}, {REG}
    affine.vector_store %last, %b[1, 0] : {ROWS}, {REG}""", 40)
    assert got == [(2, 6)], got


def a_loop_that_cannot_be_cut_evenly_stays():
    """Breaks if trips are left over: seven are no multiple of two or more. One with another loop in it stays too, and one whose
    trips are not known."""
    store = f"affine.vector_store %w, %b[%i, 32] : {ROWS}, {REG}"
    assert _left(f"affine.for %i = 0 to 7 {{\n {WORK}\n {store}\n }}", 20) == [(7, 1)]
    assert _left(f"affine.for %i = 0 to %n {{\n {WORK}\n }}\n affine.for %i = 0 to 2 {{\n {WORK}\n {store}\n }}", 20) == [(None, 1)]
    assert _left(f"""affine.for %j = 0 to 4 {{
      affine.for %i = 0 to 7 {{\n {WORK}\n {store}\n }}
    }}""", 20) == [(4, 1), (7, 1)]


CASES = [a_loop_too_long_takes_as_many_trips_in_one_as_the_limit_allows,
         a_sum_a_loop_carries_goes_through_its_trips_in_order,
         a_loop_that_cannot_be_cut_evenly_stays]


def main():
    pytorchsim.register()
    failed = 0
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = False
        for case in CASES:
            try:
                case()
                print(f"PASS  {case.__name__}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:600]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
