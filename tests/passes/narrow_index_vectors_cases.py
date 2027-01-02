"""A 64-bit compare of two vectors 32 bits hold is one of 32 bits (tpu-narrow-index-vectors): its loop is then not cut
to the elements a register holds of 64 bits.
    python3 tests/passes/narrow_index_vectors_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import narrow_index_vectors  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

_MOD = """
func.func @f(%x: vector<8xi32>, %y: vector<8xi16>, %z: vector<8xi64>, %n: index) -> vector<8xi1> {{
  {ops}
  %m = arith.cmpi {pred}, %a, %b : vector<8x{ty}>
  return %m : vector<8xi1>
}}"""


def _compared(ops, ty="i64", pred="slt"):
    """(the element type compared, the predicate, the names of the ops left) once the pass has run."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = ir.Module.parse(_MOD.format(ops=ops, ty=ty, pred=pred))
        narrow_index_vectors.run(m)
        assert m.operation.verify()
        found = walk(m.operation)
        compare = next(o for o in found if o.name == "arith.cmpi")
        return (str(ir.VectorType(compare.operands[0].type).element_type), int(compare.attributes["predicate"]),
                [o.name for o in found])


def _splat(n, ty="i64"):
    return f"%b = arith.constant dense<{n}> : vector<8x{ty}>"


def widened_values_are_compared_as_they_were():
    """Breaks if a compare of what a sign extension made stays at 64 bits, or loses its order: 16-bit values too."""
    got = _compared("%a = arith.extsi %x : vector<8xi32> to vector<8xi64>\n" + _splat(-64), pred="ult")
    small = _compared("%a = arith.extsi %y : vector<8xi16> to vector<8xi64>\n" + _splat(5))
    return got[:2] == ("i32", 6) and "arith.extsi" not in got[2] and small[:2] == ("i32", 2)


def a_lane_number_is_compared_in_32_bits():
    """Breaks if an index compare of a lane number stays one of 64 bits."""
    got = _compared("%a = arith.index_cast %x : vector<8xi32> to vector<8xindex>\n"
                    '%b = "pytorchsim.lane_id"() <{lanes = 128 : i64}> : () -> vector<8xindex>', ty="index")
    return got[0] == "i32"


def a_step_is_compared_with_a_clamped_scalar_in_32_bits():
    """Breaks if a compare of a step with a scalar of any size stays one of 64 bits, or the scalar is cut unclamped; or
    if an unsigned one is clamped."""
    ops = ("%a = vector.step : vector<8xindex>\n%b = vector.broadcast %n : index to vector<8xindex>")
    got = _compared(ops, ty="index")
    return (got[:2] == ("i32", 2) and {"arith.minsi", "arith.maxsi"} <= set(got[2])
            and _compared(ops, ty="index", pred="ult")[0] == "index")


def what_32_bits_may_not_hold_stays():
    """Breaks if a 64-bit value, a constant past 32 bits or an unsigned extension is cut."""
    ext = "%a = arith.extsi %x : vector<8xi32> to vector<8xi64>\n"
    return all(_compared(ops)[0] == "i64" for ops in (
        ext + _splat(1 << 31), ext + "%b = arith.addi %z, %z : vector<8xi64>",
        "%a = arith.extui %x : vector<8xi32> to vector<8xi64>\n" + _splat(5)))


CASES = [v for v in list(globals().values()) if callable(v) and getattr(v, "__module__", "") == __name__
         and not v.__name__.startswith("_")]

if __name__ == "__main__":
    failed = [c.__name__ for c in CASES if not c()]
    for c in CASES:
        print("FAIL" if c.__name__ in failed else "ok  ", c.__name__)
    sys.exit(bool(failed))
