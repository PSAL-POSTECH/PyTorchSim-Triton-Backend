"""What pytorchsim-lower-gather makes of a tile of 256 rows a lane: one push a register of its elements across the
lanes, and inside a lane the reads of the register groups its index names alone, where the index is known.
    python3 tests/passes/gather_registers_cases.py        exit 0 iff every case holds"""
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
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_gather, lower_step  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import XluPushOp  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()
GROUPS = 4


def _tile(bits):
    return f"memref<128x256xi{bits}, 1>"


def _stored(number):
    """The index tile %k, each lane's element t of it `number` of t (%t), eight a trip."""
    return f"""
  affine.for %l = 0 to 1 {{
    affine.for %r = 0 to 256 step 8 {{
      %s = vector.step : vector<8xindex>
      %b = vector.broadcast %r : index to vector<8xindex>
      %p = arith.addi %b, %s : vector<8xindex>
      %t = arith.index_cast %p : vector<8xindex> to vector<8xi32>{number}
      affine.vector_store %n, %k[%l, %r] : {_tile(32)}, vector<8xi32>
    }}
  }}"""


def _xor(mask):
    return f"""
      %m = arith.constant dense<{mask}> : vector<8xi32>
      %n = arith.xori %t, %m : vector<8xi32>"""


def _lowered(axis, body="", bits=32):
    """The ops of a gather along `axis` by %k, an alloc `body` writes, or the argument where `body` is empty."""
    made = f"%k = memref.alloc() : {_tile(bits)}" if body else ""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f"""
func.func @f(%x: {_tile(32)}, %o: {_tile(32)}, %{"q" if body else "k"}: {_tile(bits)}) {{
  {made}{body}
  "pytorchsim.gather"(%x, %k, %o) <{{axis = {axis} : i64}}> : ({_tile(32)}, {_tile(bits)}, {_tile(32)}) -> ()
  return
}}""")
        for stage in (lower_step, lower_gather):
            stage.run(m, subtarget=machine.subtarget())
        assert m.operation.verify()
        return [ir.StringAttr(o.attributes["intrin"]).value if o.name == "llvm.call_intrinsic" else o.name
                for o in walk(m.operation)]


def _reads(body):
    return _lowered(1, body).count("llvm.riscv.vrgather.vv")


def a_push_takes_a_register_of_the_element():
    """The index goes to the crossing in 32 bits, so a 32-bit one asks no narrower push than the element."""
    assert _lowered(0).count(XluPushOp.OPERATION_NAME) == 256 // 8


def a_push_takes_no_more_than_a_register_of_the_index():
    assert _lowered(0, bits=64).count(XluPushOp.OPERATION_NAME) == 256 // 4


def an_unknown_index_reads_every_group():
    assert _reads("") == GROUPS * GROUPS


def whole_groups_exchanged_are_moved():
    assert _reads(_stored(_xor(128))) == 0


def rows_turned_around_read_one_group_each():
    assert _reads(_stored(_xor(255))) == GROUPS


def rows_exchanged_inside_a_group_read_it_alone():
    assert _reads(_stored(_xor(1))) == GROUPS


def an_index_written_twice_is_not_known():
    assert _reads(_stored(_xor(128)) + _stored(_xor(1))) == GROUPS * GROUPS


def an_index_past_the_row_is_not_known():
    assert _reads(_stored(_xor(256))) == GROUPS * GROUPS


CASES = [a_push_takes_a_register_of_the_element, a_push_takes_no_more_than_a_register_of_the_index,
         an_unknown_index_reads_every_group, whole_groups_exchanged_are_moved, rows_turned_around_read_one_group_each,
         rows_exchanged_inside_a_group_read_it_alone, an_index_written_twice_is_not_known,
         an_index_past_the_row_is_not_known]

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
