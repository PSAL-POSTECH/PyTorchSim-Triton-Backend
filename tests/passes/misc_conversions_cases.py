"""lower_math on conversions between f32 and bf16: each becomes the Misc unit's pack or unpack on 32-bit words, and the
block still stores the same values, worked out element by element before and after (_stores).
    python3 tests/passes/misc_conversions_cases.py        exit 0 iff every case holds"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, elem_bits, walk  # noqa: E402

VLEN = 512
LOADS, STORES = {"affine.vector_load"}, {"affine.vector_store"}
PACK, PACK_INTERLEAVED, UNPACK_LO, UNPACK_HI = (
    "pytorchsim_tpu.misc." + x for x in ("pack", "pack_interleaved", "unpack_lo", "unpack_hi"))
MACHINE = SimpleNamespace(vlen_bits=VLEN, cp={}, name="vlen512", isa=())
ROW, HALVES = "memref<4x256xf32, 1>", "memref<4x256xbf16, 1>"      # a register: 16 f32 or 32 bf16


class _Word(tuple):
    """The two bf16 a word of 32 bits holds, the lower first."""


def _vector(v):
    t = ir.VectorType(v.type)
    return t.shape[0] * (VLEN // 64 if t.scalable else 1)


def _stores(module):
    """{(buffer, row, column): what is stored last}, each value as the ops and loaded elements it is made of."""
    func = module.body.operations[0].operation
    values = {a: [(a, k) for k in range(_vector(a))] for a in func.regions[0].blocks[0].arguments
              if isinstance(a.type, ir.VectorType)}
    memory = {}

    def index(op, operands):
        if op.name.startswith("affine."):
            m = ir.AffineMapAttr(op.attributes["map"]).value
            return [ir.AffineConstantExpr(e).value for e in m.results]
        return [const_int(v) for v in list(operands)[:2]]

    skipped = ("builtin.module", "func.func", "func.return")
    for op in [o for o in walk(module.operation) if o.name not in skipped]:
        got, n = [values.get(v) for v in op.operands], _vector(op.results[0]) if len(op.results) and isinstance(
            op.results[0].type, ir.VectorType) else 0
        if op.name in LOADS:
            row, at = index(op, list(op.operands)[1:])
            out = [memory.get((op.operands[0], row, at + k), ("in", op.operands[0], row, at + k)) for k in range(n)]
        elif op.name in STORES:
            row, at = index(op, list(op.operands)[2:])
            memory.update({(op.operands[1], row, at + k): e for k, e in enumerate(got[0])})
            continue
        elif op.name == "arith.constant" or op.name == "llvm.mlir.poison":
            out = [str(op.attributes["value"]).split(":")[0] if op.name == "arith.constant" else None] * max(1, n)
        elif op.name == "vector.broadcast":
            out = [op.operands[0]] * n
        elif op.name == "vector.shuffle":
            out = [(got[0] + got[1])[k] if k >= 0 else None for k in ir.DenseI64ArrayAttr(op.attributes["mask"])]
        elif op.name == "arith.bitcast":        # the same bits
            out = got[0]
        elif op.name == "vector.bitcast" and n > len(got[0]):
            out = [half for word in got[0] for half in word or (None, None)]
        elif op.name == "vector.bitcast":
            out = [_Word(got[0][2 * k:2 * k + 2]) for k in range(n)]
        elif op.name == PACK:
            vl = const_int(op.operands[2])
            halves = [("arith.truncf", e) for e in got[0][:vl] + got[1][:vl]]
            out = [_Word(halves[2 * k:2 * k + 2]) for k in range(vl)] + [None] * (n - vl)
        elif op.name == PACK_INTERLEAVED:       # beside zeros, an f32 rounded and widened again
            assert {str(e).strip() for e in got[1]} == {"dense<0>"}, op
            out = [("arith.extf", ("arith.truncf", e)) for e in got[0]]
        elif op.name in (UNPACK_LO, UNPACK_HI):
            vl = const_int(op.operands[1])
            halves = [half for word in got[0][:vl] for half in word]
            halves = halves[vl:] if op.name == UNPACK_HI else halves[:vl]
            out = [("arith.extf", half) for half in halves] + [None] * (n - vl)
        else:
            at = lambda v, g, k: g[k] if isinstance(v.type, ir.VectorType) and g else v
            out = [(op.name, *(at(v, g, k) for v, g in zip(op.operands, got))) for k in range(max(1, n))]
        values[op.results[0]] = out
    return memory


def _converted(body):
    """The module of `body` after lower_math, which stores what it did."""
    m = ir.Module.parse(f"""module {{
  func.func @f(%x: {ROW}, %y: {ROW}, %h: {HALVES}, %g: {HALVES}, %m: vector<128xi1>, %s: f32) {{
    %zero = arith.constant dense<0.0> : vector<128xbf16>
{body}
    return
  }}
}}
""")
    before = _stores(m)
    lower_math.run(m, subtarget=MACHINE)
    assert m.operation.verify()
    assert before and _stores(m) == before, f"other values stored:\n{m}"
    return m


def _named(m, *names):
    return [o for o in walk(m.operation) if o.name in names]


def _lengths(m, name):
    """The vl of each op `name`, its last operand."""
    return [const_int(o.operands[len(o.operands) - 1]) for o in _named(m, name)]


def _scheduler():
    subtarget = target.load("tpuv6e")
    scheduler.load_units(scheduler.machine_units(subtarget.accel))
    sched = scheduler.Sched(subtarget, {"models": []})
    sched.vlen = VLEN
    return sched


def _left(m):
    """The conversions left to the core."""
    return _named(m, "arith.truncf", "arith.extf")


def a_conversion_asks_the_configuration_of_the_work_around_it():
    """Breaks if an instruction between the load and the store runs at 16 bits: the core then issues a vsetvli before it
    and one behind."""
    m = _converted(f"""    %a = affine.vector_load %h[0, 0] : {HALVES}, vector<16xbf16>
    %w = arith.extf %a : vector<16xbf16> to vector<16xf32>
    %b = arith.addf %w, %w : vector<16xf32>
    %t = arith.truncf %b : vector<16xf32> to vector<16xbf16>
    affine.vector_store %t, %g[0, 0] : {HALVES}, vector<16xbf16>""")
    sched = _scheduler()
    types = [ir.VectorType(o.results[0].type) for o in walk(m.operation) if len(o.results)
             and isinstance(o.results[0].type, ir.VectorType) and o.name not in LOADS
             and o.name not in scheduler.NO_INSTRUCTION and not sched.names_registers(o)]
    assert [(elem_bits(t.element_type), t.shape[0]) for t in types] == [(32, 16)] * 3, m


def a_pack_takes_its_value_twice():
    """Breaks if a length that is no power of two loses an element, or a pack reads another value's half."""
    for n in (16, 12, 8):
        m = _converted(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<{n}xf32>
    %t = arith.truncf %a : vector<{n}xf32> to vector<{n}xbf16>
    affine.vector_store %t, %g[0, 0] : {HALVES}, vector<{n}xbf16>""")
        pack, = _named(m, PACK)
        assert _lengths(m, PACK) == [n] and pack.operands[0] == pack.operands[1] and not _left(m), m


def an_unpack_takes_the_lower_half_of_a_register():
    """Breaks if a length that is no power of two loses an element."""
    for n in (16, 12, 8):
        m = _converted(f"""    %a = affine.vector_load %h[0, 0] : {HALVES}, vector<{n}xbf16>
    %w = arith.extf %a : vector<{n}xbf16> to vector<{n}xf32>
    affine.vector_store %w, %y[0, 0] : {ROW}, vector<{n}xf32>""")
        assert _lengths(m, UNPACK_LO) == [n] and not _left(m), m


def a_value_rounded_and_read_as_f32_is_one_instruction():
    """Breaks if an f32 converted to bf16 and back takes a pack and an unpack, or its bf16, stored too, no pack."""
    for n in (16, 12, 8):
        for stored in (False, True):
            store = f"affine.vector_store %t, %g[0, 0] : {HALVES}, vector<{n}xbf16>" if stored else ""
            m = _converted(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<{n}xf32>
    %t = arith.truncf %a : vector<{n}xf32> to vector<{n}xbf16>
    %w = arith.extf %t : vector<{n}xbf16> to vector<{n}xf32>
    affine.vector_store %w, %y[0, 0] : {ROW}, vector<{n}xf32>
    {store}""")
            assert len(_named(m, PACK_INTERLEAVED)) == 1 and not _named(m, UNPACK_LO) and not _left(m), m
            assert len(_named(m, PACK)) == stored, m


def a_shuffle_that_moves_no_data_is_no_instruction():
    """Breaks if the scheduler issues a part that begins with a register, or not one that begins inside."""
    sched = _scheduler()
    for mask, other, free in ((range(16), "%a", True), (range(16, 32), "%a", True), (range(8, 24), "%a", False),
                              (range(64), "%b", True), (range(64), "%a", False), ([0] * 32, "%a", False),
                              ([*range(16), *[-1] * 16], "%a", True), (range(32, 48), "%b", True)):
        mask = list(mask)
        m = ir.Module.parse(f"""func.func @f(%a: vector<32xf32>, %b: vector<32xf32>) -> vector<{len(mask)}xf32> {{
  %s = vector.shuffle %a, {other} {mask} : vector<32xf32>, vector<32xf32>
  return %s : vector<{len(mask)}xf32>
}}""")
        assert sched.names_registers(_named(m, "vector.shuffle")[0]) == free, (mask, other)


def what_the_unit_does_not_take_stays_the_core_s():
    """Breaks if a rounding mode is dropped, a scalar or another format converted by the unit, or a value wider than
    a register given to it."""
    body = f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<16xf32>
    %t = arith.truncf %a {{}} : vector<16xf32> to vector<16xbf16>
    affine.vector_store %t, %g[0, 0] : {HALVES}, vector<16xbf16>"""
    assert not _left(_converted(body.format("")))
    assert len(_left(_converted(body.format("toward_zero")))) == 1
    m = _converted(f"""    %t = arith.truncf %s : f32 to bf16
    %all = vector.broadcast %t : bf16 to vector<16xbf16>
    affine.vector_store %all, %g[0, 0] : {HALVES}, vector<16xbf16>
    %a = affine.vector_load %x[0, 0] : {ROW}, vector<16xf32>
    %q = arith.truncf %a : vector<16xf32> to vector<16xf16>
    %w = arith.extf %q : vector<16xf16> to vector<16xf32>
    affine.vector_store %w, %y[0, 0] : {ROW}, vector<16xf32>
    %b = affine.vector_load %x[1, 0] : {ROW}, vector<32xf32>
    %n = arith.truncf %b : vector<32xf32> to vector<32xbf16>
    affine.vector_store %n, %g[1, 0] : {HALVES}, vector<32xbf16>""")
    assert len(_left(m)) == 4 and not _named(m, PACK, UNPACK_LO), m


def a_loop_of_conversions_is_unrolled_as_any_that_drives_a_unit():
    """Breaks if a function whose conversions are all it has for a unit keeps its loops: each trip then waits for the
    results of the one before it."""
    m = ir.Module.parse(f"""func.func @f(%h: {HALVES}, %g: {HALVES}) {{
  affine.for %i = 0 to 4 {{
    %a = affine.vector_load %h[%i, 0] : {HALVES}, vector<16xbf16>
    %w = arith.extf %a : vector<16xbf16> to vector<16xf32>
    %b = arith.addf %w, %w : vector<16xf32>
    %t = arith.truncf %b : vector<16xf32> to vector<16xbf16>
    affine.vector_store %t, %g[%i, 0] : {HALVES}, vector<16xbf16>
  }}
  return
}}""")
    lower_math.run(m, subtarget=MACHINE)
    _scheduler().run(m)
    assert not _named(m, "affine.for") and len(_named(m, UNPACK_LO)) == 4 and not _left(m), m


CASES = [a_conversion_asks_the_configuration_of_the_work_around_it,
         a_pack_takes_its_value_twice,
         an_unpack_takes_the_lower_half_of_a_register,
         a_value_rounded_and_read_as_f32_is_one_instruction,
         a_shuffle_that_moves_no_data_is_no_instruction,
         what_the_unit_does_not_take_stays_the_core_s,
         a_loop_of_conversions_is_unrolled_as_any_that_drives_a_unit]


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
