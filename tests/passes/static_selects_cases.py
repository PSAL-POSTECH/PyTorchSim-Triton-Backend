"""A select whose condition every program and lane decides alike, the first elements of a register or the rest, is the
shuffle it is, written in the load that reads those elements (tpu-static-selects).
    python3 tests/passes/static_selects_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import static_selects  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

_MOD = """
func.func @f(%x: memref<128x8xf32, 1>, %y: memref<128x8xf32, 1>, %o: memref<128x8xf32, 1>, %n: index) {{
  %step = vector.step : vector<8xindex>
  %c = arith.constant dense<3> : vector<8xindex>
  %d = arith.constant dense<6> : vector<8xindex>
  affine.for %l = 0 to 128 {{
    %a = affine.vector_load %x[%l, 0] : memref<128x8xf32, 1>, vector<8xf32>
    %b = affine.vector_load %y[%l, 0] : memref<128x8xf32, 1>, vector<8xf32>
    {between}
    {condition}
    %s = arith.select %q, %a, %b : vector<8xi1>, vector<8xf32>
    affine.vector_store %s, %o[%l, 0] : memref<128x8xf32, 1>, vector<8xf32>
  }}
  return
}}"""


def _ran(condition, between=""):
    """The ops of the loop by name, in order, and the shuffle there is: (the shuffle's first value is a load right ahead
    of it, its mask, whether it is marked as the load's)."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = ir.Module.parse(_MOD.format(condition=condition, between=between))
        static_selects.run(m)
        assert m.operation.verify()
        names, found = [], None
        for o in walk(m.operation):
            if o.parent is not None and o.parent.name == "affine.for" and o.name != "affine.yield":
                if o.name == "vector.shuffle":
                    of = o.operands[0].owner
                    found = (str(of.operands[0].type) and of.operands[0].arg_number, names[-1] == "affine.vector_load",
                             list(ir.DenseI64ArrayAttr(o.attributes["mask"])), static_selects.IN_LOAD in o.attributes)
                names.append(o.name)
        return names, found


def the_first_elements_are_loaded_over_the_others():
    """Breaks if the core is given a mask for them: the load of the first 3 then stands ahead, whole, and a merge here."""
    names, found = _ran("%q = arith.cmpi slt, %step, %c : vector<8xindex>")
    assert "arith.select" not in names and found == (0, True, [0, 1, 2, 11, 12, 13, 14, 15], True), (names, found)


def the_rest_of_the_elements_take_the_other_value_first():
    """Breaks if a condition of the last elements is taken for one of the first: they are the value under the load."""
    names, found = _ran("%q = arith.cmpi sge, %step, %c : vector<8xindex>")
    assert "arith.select" not in names and found == (1, True, [0, 1, 2, 11, 12, 13, 14, 15], True), (names, found)


def elements_in_the_middle_stay_a_select():
    """Breaks if a condition that holds neither for the first elements alone nor for the rest becomes a shorter load."""
    names, found = _ran("%p = arith.cmpi sge, %step, %c : vector<8xindex>\n    %r = arith.cmpi slt, %step, %d : vector<8xindex>\n"
                        "    %q = arith.andi %p, %r : vector<8xi1>")
    assert "arith.select" in names and found is None, (names, found)


def a_bound_of_the_program_stays_a_select():
    """Breaks if a bound that is known only when the program runs is read as a constant."""
    names, found = _ran("%w = vector.broadcast %n : index to vector<8xindex>\n"
                        "    %q = arith.cmpi slt, %step, %w : vector<8xindex>")
    assert "arith.select" in names and found is None, (names, found)


def a_sum_that_wraps_is_what_its_type_holds():
    """Breaks if 32764 + i is taken for more than an i16 holds: from the fifth element on it is below every bound."""
    names, found = _ran("%i = arith.index_cast %step : vector<8xindex> to vector<8xi16>\n"
                        "    %m = arith.constant dense<32764> : vector<8xi16>\n    %z = arith.constant dense<0> : vector<8xi16>\n"
                        "    %w = arith.addi %i, %m : vector<8xi16>\n    %q = arith.cmpi sgt, %w, %z : vector<8xi16>")
    assert "arith.select" not in names and found == (0, True, [0, 1, 2, 3, 12, 13, 14, 15], True), (names, found)


def a_load_does_not_pass_a_store():
    """Breaks if the load moves to its select behind a store of what it reads."""
    names, found = _ran("%q = arith.cmpi slt, %step, %c : vector<8xindex>",
                        between="affine.vector_store %b, %x[%l, 0] : memref<128x8xf32, 1>, vector<8xf32>")
    assert "arith.select" not in names and found[2:] == ([0, 1, 2, 11, 12, 13, 14, 15], False), (names, found)


CASES = [the_first_elements_are_loaded_over_the_others, the_rest_of_the_elements_take_the_other_value_first,
         elements_in_the_middle_stay_a_select, a_bound_of_the_program_stays_a_select,
         a_sum_that_wraps_is_what_its_type_holds, a_load_does_not_pass_a_store]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
