"""Which loads of a tile take the row a copy put in its every row, and so can take it in registers with no copy written
(lower_in_bank): those that run before the tile is written again, and none that also reads a later write.
    python3 tests/passes/lower_in_bank_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_convert_layout  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.lower_in_bank import SPREAD_WHY  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()

ROW, TILE = "memref<1x16xf32, 1>", "memref<256x1x16xf32, 1>"
COPY = f"""
  "pytorchsim.convert_layout"(%row, %t) <{{added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1, 2>,
      src_perm = array<i64: 0, 1>}}> : ({ROW}, {TILE}) -> ()"""


def _pass(k, src, dst):
    """A loop that stores a tile's rows doubled into another, 16 of a lane's 32 at a trip."""
    return f"""
  affine.for %i{k} = 0 to 2 {{
    %v{k} = affine.vector_load {src}[%i{k}, 0, 0] : {TILE}, vector<16xf32>
    %w{k} = arith.addf %v{k}, %v{k} : vector<16xf32>
    affine.vector_store %w{k}, {dst}[%i{k}, 0, 0] : {TILE}, vector<16xf32>
  }}"""


def _lowered(body):
    """The passes of `body` that still load a tile, by number, and why the copy was written out (None: it was not)."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f"""func.func @f(%row: {ROW}, %t: {TILE}, %o: {TILE}, %n: index, %taken: i1) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index{body}
  return
}}""")
        names = [n for n in range(10) if f"%v{n} =" in body]
        loads = [o for o in walk(m.operation) if o.name == "affine.vector_load"]
        for o, n in zip(loads, names):
            o.attributes["pass"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), n)
        lower_convert_layout.run(m, subtarget=machine.subtarget())
        assert m.operation.verify()
        ops = list(walk(m.operation))
        why = {ir.StringAttr(o.attributes[SPREAD_WHY]).value for o in ops if SPREAD_WHY in o.attributes}
        assert len(why) <= 1, why
        return ([ir.IntegerAttr(o.attributes["pass"]).value for o in ops if o.name == "affine.vector_load"],
                why.pop() if why else None)


def a_pass_in_place_takes_the_row_in_registers():
    """It reads each half before it writes it again, and the pass behind it reads what it wrote."""
    assert _lowered(COPY + _pass(1, "%t", "%t") + _pass(2, "%t", "%o")) == ([2], None)


def a_half_written_again_leaves_the_other_half_to_who_reads_behind_it():
    left, why = _lowered(COPY + _pass(1, "%o", "%t").replace("0 to 2", "0 to 1") + _pass(2, "%t", "%o"))
    assert left == [1, 2] and "written over it since" in str(why), (left, why)


def a_loop_that_updates_the_tile_reads_the_tile():
    """From the second trip on the load takes what the trip before stored."""
    left, why = _lowered(COPY + "\n  scf.for %k = %c0 to %c3 step %c1 {" + _pass(1, "%t", "%t") + "\n  }")
    assert left == [1] and "written again" in str(why), (left, why)


def a_loop_that_may_run_no_trip_leaves_the_row_to_who_reads_behind_it():
    left, why = _lowered(COPY + _pass(1, "%t", "%o") + "\n  scf.for %k = %c0 to %n step %c1 {"
                         + _pass(2, "%o", "%t") + "\n  }" + _pass(3, "%t", "%o"))
    assert left == [1, 2, 3] and "written again" in str(why), (left, why)


def an_arm_not_taken_leaves_the_row_to_who_reads_behind_it():
    left, why = _lowered(COPY + _pass(1, "%t", "%o") + "\n  scf.if %taken {" + _pass(2, "%o", "%t") + "\n  }"
                         + _pass(3, "%t", "%o"))
    assert left == [1, 2, 3] and "written again" in str(why), (left, why)


def a_loop_of_unknown_trips_that_only_reads_takes_the_row_in_registers():
    assert _lowered(COPY + "\n  scf.for %k = %c0 to %n step %c1 {" + _pass(1, "%t", "%o") + "\n  }"
                    + _pass(2, "%o", "%t") + _pass(3, "%t", "%o")) == ([2, 3], None)


def a_copy_in_one_arm_is_not_what_the_other_arm_reads():
    """Both arms write the tile: the other arm's load takes the tile's old rows, and a value of this arm is not its to
    take."""
    left, why = _lowered("\n  scf.if %taken {" + COPY + "\n  } else {" + _pass(1, "%t", "%t") + "\n  }"
                         + _pass(2, "%t", "%o"))
    assert left == [1, 2] and "outside the copy's block" in str(why), (left, why)
    left, why = _lowered("\n  scf.if %taken {" + COPY + "\n  } else {" + _pass(1, "%t", "%o") + "\n  }"
                         + _pass(2, "%o", "%t"))
    assert left == [1, 2] and "outside the copy's block" in str(why), (left, why)


def a_copy_in_a_loop_is_read_in_its_trip():
    """Read behind the copy it is taken in registers; read ahead of it, it is the copy of the trip before."""
    head = "\n  scf.for %k = %c0 to %n step %c1 {"
    assert _lowered(head + COPY + _pass(1, "%t", "%o") + "\n  }") == ([], None)
    left, why = _lowered(head + _pass(1, "%t", "%o") + COPY + _pass(2, "%t", "%o") + "\n  }")
    assert left == [1, 2] and "before the copy" in str(why), (left, why)


CASES = [a_pass_in_place_takes_the_row_in_registers, a_half_written_again_leaves_the_other_half_to_who_reads_behind_it,
         a_loop_that_updates_the_tile_reads_the_tile,
         a_loop_that_may_run_no_trip_leaves_the_row_to_who_reads_behind_it,
         an_arm_not_taken_leaves_the_row_to_who_reads_behind_it,
         a_loop_of_unknown_trips_that_only_reads_takes_the_row_in_registers,
         a_copy_in_one_arm_is_not_what_the_other_arm_reads, a_copy_in_a_loop_is_read_in_its_trip]

if __name__ == "__main__":
    bad = 0
    for c in CASES:
        try:
            c()
            print(f"ok   {c.__name__}")
        except Exception as e:
            bad += 1
            print(f"FAIL {c.__name__}: {type(e).__name__}: {e}")
    sys.exit(1 if bad else 0)
