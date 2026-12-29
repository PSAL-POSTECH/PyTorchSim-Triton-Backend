"""generic_sched.pack_conversions: a conversion between f32 and bf16 becomes the Misc unit's pack or unpack, in the
vector configuration of the f32 work around it, and the block still stores the same values (split_groups_cases._stores).
    python3 tests/passes/pack_conversions_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import (  # noqa: E402
    pack_conversions, scheduler, split_groups)
from pytorchsim_triton_compiler.support.ir_utils import const_int, elem_bits, producer, walk  # noqa: E402
from split_groups_cases import CORE, PACK, UNPACK_HI, UNPACK_LO, VLEN, _copies, _stores  # noqa: E402

ROW, HALVES = "memref<4x256xf32, 1>", "memref<4x256xbf16, 1>"      # a register: 16 f32 or 32 bf16


def _converted(body, core=CORE, declared=(PACK,)):
    """The module of `body` with its groups split and its conversions made, which stores what it did."""
    m = ir.Module.parse(f"""module {{
  func.func @f(%x: {ROW}, %y: {ROW}, %h: {HALVES}, %g: {HALVES}, %m: vector<128xi1>, %s: f32) {{
    %zero = arith.constant dense<0.0> : vector<128xbf16>
{body}
    return
  }}
}}
""")
    before = _stores(m)
    split_groups.run(m, VLEN, core)
    pack_conversions.run(m, VLEN, core, declared)
    assert m.operation.verify()
    assert before and _stores(m) == before, f"other values stored:\n{m}"
    return m


def _named(m, *names):
    return [o for o in walk(m.operation) if o.name in names]


def _lengths(m, name):
    """The vl of each op `name`, its last operand."""
    return [const_int(o.operands[len(o.operands) - 1]) for o in _named(m, name)]


def _left(m):
    """The conversions left to the core."""
    return _named(m, "arith.truncf", "arith.extf")


def a_conversion_asks_the_configuration_of_the_work_around_it():
    """Breaks if an instruction between the load and the store runs at 16 bits: the core then issues a vsetvli before it
    and one behind."""
    m = _converted(f"""    %a = affine.vector_load %h[0, 0] : {HALVES}, vector<64xbf16>
    %w = arith.extf %a : vector<64xbf16> to vector<64xf32>
    %b = arith.addf %w, %w : vector<64xf32>
    %t = arith.truncf %b : vector<64xf32> to vector<64xbf16>
    affine.vector_store %t, %g[0, 0] : {HALVES}, vector<64xbf16>""")
    types = [ir.VectorType(o.results[0].type) for o in walk(m.operation) if len(o.results)
             and isinstance(o.results[0].type, ir.VectorType) and o.name not in split_groups.LOADS
             and o.name not in scheduler.NO_INSTRUCTION and not split_groups.same_registers(o)]
    assert [(elem_bits(t.element_type), t.shape[0]) for t in types] == [(32, 64), (32, 64), (32, 32)], m


def a_pack_takes_two_halves():
    """Breaks if half of what a pack writes is a copy nobody reads: of a narrowing split_groups cut in two, whose parts
    share one, of one it left whole, as its unit serves so much in a cycle, or of one it does not cut in equal parts."""
    for n, lengths in ((128, [64]), (64, [32]), (80, [64]), (48, [32]), (32, [16])):
        m = _converted(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<{n}xf32>
    %t = arith.truncf %a : vector<{n}xf32> to vector<{n}xbf16>
    affine.vector_store %t, %g[0, 0] : {HALVES}, vector<{n}xbf16>""")
        assert _lengths(m, PACK) == lengths and not _copies(m), m
        assert all(o.operands[0] != o.operands[1] for o in _named(m, PACK)), m


def a_widening_names_the_half_its_group_holds():
    """Breaks if the upper half of a value is copied into registers of its own to be unpacked as a lower one."""
    m = _converted(f"""    %a = affine.vector_load %h[0, 0] : {HALVES}, vector<128xbf16>
    %k = arith.select %m, %a, %zero : vector<128xi1>, vector<128xbf16>
    %w = arith.extf %k : vector<128xbf16> to vector<128xf32>
    affine.vector_store %w, %y[0, 0] : {ROW}, vector<128xf32>""")
    lo, hi = _named(m, UNPACK_LO, UNPACK_HI)
    assert (lo.name, hi.name) == (UNPACK_LO, UNPACK_HI), m
    assert {producer(o.operands[0]).operands[0] for o in (lo, hi)} == {_named(m, "arith.select")[0].results[0]}, m


def values_that_make_no_two_halves_are_packed_alone():
    """Breaks if two values are packed end to end where the second would begin inside a register (values of three
    registers of f32, and of one) or has another length. A value on one register has no two halves of its own either."""
    for lengths, packed in (((48, 48), [32, 32]), ((16, 16), [16, 16]), ((64, 32), [32, 16])):
        m = _converted("\n".join(f"""    %a{k} = affine.vector_load %x[{k}, 0] : {ROW}, vector<{n}xf32>
    %t{k} = arith.truncf %a{k} : vector<{n}xf32> to vector<{n}xbf16>
    %b{k} = affine.vector_load %h[{k}, 0] : {HALVES}, vector<{n}xbf16>
    %w{k} = arith.extf %b{k} : vector<{n}xbf16> to vector<{n}xf32>""" for k, n in enumerate(lengths)) + "".join(f"""
    affine.vector_store %t{k}, %g[{k}, 0] : {HALVES}, vector<{n}xbf16>
    affine.vector_store %w{k}, %y[{k}, 0] : {ROW}, vector<{n}xf32>""" for k, n in enumerate(lengths)))
        assert _lengths(m, PACK) == packed and _lengths(m, UNPACK_LO) == list(lengths) and not _left(m), m


LOADED = f"    %a{{k}} = affine.vector_load %x[{{k}}, 0] : {ROW}, vector<64xf32>\n"
NARROWED = LOADED + """    %b{k} = arith.addf %a{k}, %a{k} : vector<64xf32>
    %t{k} = arith.truncf %b{k} : vector<64xf32> to vector<64xbf16>
"""
STORED = f"    affine.vector_store %t{{k}}, %g[{{k}}, 0] : {HALVES}, vector<64xbf16>\n"


def two_narrowings_side_by_side_share_a_pack():
    """Breaks if each takes a pack of its own, or each value is stored in the other's place."""
    m = _converted("".join(NARROWED.format(k=k) for k in (0, 1)) + "".join(STORED.format(k=k) for k in (0, 1)))
    assert _lengths(m, PACK) == [64], m


def a_narrowing_read_before_the_next_is_packed_alone():
    """Breaks if a value is read before the pack it shares makes it: by a store, by arithmetic, or in a loop's body."""
    for reader in (STORED, f"""    affine.for %i = 0 to 1 {{{{
      affine.vector_store %t0, %g[0, 0] : {HALVES}, vector<64xbf16>
    }}}}
""", f"""    %n = arith.negf %t0 : vector<64xbf16>
    affine.vector_store %n, %g[0, 0] : {HALVES}, vector<64xbf16>
"""):
        m = _converted((NARROWED + reader).format(k=0) + (NARROWED + STORED).format(k=1))
        assert _lengths(m, PACK) == [32, 32], m


def a_value_rounded_and_read_again_is_unpacked_from_its_pack():
    """Breaks if a widening that reads a narrowing loses it, or takes registers of its own for the words its pack made
    already."""
    m = _converted("\n".join(f"""    %a{k} = affine.vector_load %x[{k}, 0] : {ROW}, vector<128xf32>
    %b{k} = arith.addf %a{k}, %a{k} : vector<128xf32>
    %t{k} = arith.truncf %b{k} : vector<128xf32> to vector<128xbf16>
    %w{k} = arith.extf %t{k} : vector<128xbf16> to vector<128xf32>
    affine.vector_store %w{k}, %y[{k}, 0] : {ROW}, vector<128xf32>""" for k in (0, 1)))
    assert len(_named(m, PACK)) == len(_named(m, UNPACK_LO)) == len(_named(m, UNPACK_HI)) == 2 and not _left(m), m
    halves = [producer(producer(o.operands[0]).operands[0]) for o in _named(m, UNPACK_LO, UNPACK_HI)]
    assert [(o.name, producer(o.operands[0]).name) for o in halves] == [("vector.bitcast", PACK)] * 4, m


def what_the_unit_does_not_take_stays_the_core_s():
    """Breaks if a rounding mode is dropped, a scalar or another format converted by the unit, a value wider than one
    instruction reaches given to it, or any on a machine that has no such unit or does not say what it serves."""
    body = f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<64xf32>
    %t = arith.truncf %a {{}} : vector<64xf32> to vector<64xbf16>
    affine.vector_store %t, %g[0, 0] : {HALVES}, vector<64xbf16>"""
    assert not _left(_converted(body.format("")))
    assert len(_left(_converted(body.format("toward_zero")))) == 1
    assert len(_left(_converted(body.format(""), declared=()))) == 1
    assert len(_left(_converted(body.format(""), core=dict(CORE, valu_slots=None)))) == 1
    m = _converted(f"""    %t = arith.truncf %s : f32 to bf16
    %all = vector.broadcast %t : bf16 to vector<64xbf16>
    affine.vector_store %all, %g[0, 0] : {HALVES}, vector<64xbf16>
    %a = affine.vector_load %x[0, 0] : {ROW}, vector<64xf32>
    %q = arith.truncf %a : vector<64xf32> to vector<64xf16>
    %w = arith.extf %q : vector<64xf16> to vector<64xf32>
    affine.vector_store %w, %y[0, 0] : {ROW}, vector<64xf32>
    %b = affine.vector_load %x[1, 0] : {ROW}, vector<144xf32>
    %n = arith.truncf %b : vector<144xf32> to vector<144xbf16>
    affine.vector_store %n, %g[1, 0] : {HALVES}, vector<144xbf16>
    %c = affine.vector_load %h[2, 0] : {HALVES}, vector<80xbf16>
    %v = arith.extf %c : vector<80xbf16> to vector<80xf32>
    affine.vector_store %v, %y[2, 0] : {ROW}, vector<80xf32>""")
    assert len(_left(m)) == 5 and not _named(m, PACK, UNPACK_LO), m


def a_loop_of_conversions_is_unrolled_as_any_that_drives_a_unit():
    """Breaks if a function whose conversions are all it has for a unit keeps its loops: each trip then waits for the
    results of the one before it."""
    m = ir.Module.parse(f"""func.func @f(%h: {HALVES}, %g: {HALVES}) {{
  affine.for %i = 0 to 4 {{
    %a = affine.vector_load %h[%i, 0] : {HALVES}, vector<32xbf16>
    %w = arith.extf %a : vector<32xbf16> to vector<32xf32>
    %b = arith.addf %w, %w : vector<32xf32>
    %t = arith.truncf %b : vector<32xf32> to vector<32xbf16>
    affine.vector_store %t, %g[%i, 0] : {HALVES}, vector<32xbf16>
  }}
  return
}}""")
    subtarget = target.load("tpuv6e")
    scheduler.load_units(scheduler.machine_units(subtarget.accel))
    scheduler.Sched(subtarget, {"models": []}).run(m)
    assert not _named(m, "affine.for") and len(_named(m, UNPACK_LO)) == 4 and not _left(m), m


CASES = [a_conversion_asks_the_configuration_of_the_work_around_it,
         a_pack_takes_two_halves,
         a_widening_names_the_half_its_group_holds,
         values_that_make_no_two_halves_are_packed_alone,
         two_narrowings_side_by_side_share_a_pack,
         a_narrowing_read_before_the_next_is_packed_alone,
         a_value_rounded_and_read_again_is_unpacked_from_its_pack,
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
