"""Store-to-load forwarding in the unit scheduler's clean-up (_forward_stores): which reads of an allocation take the
value stored there, and which keep reading the scratchpad.
    python3 tests/passes/forward_stores_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract.machine import VECTOR_REGISTERS, VLEN_BITS  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions as sms  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

VEC = f"vector<{VLEN_BITS // 32}xf32>"       # one register
_MOD = """
func.func @f(%o: memref<256xf32, 1>) {{
  %c0 = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  %x = arith.constant dense<1.0> : {vec}
  %a = memref.alloc() : memref<256xf32, 1>
  %v = arith.negf %x : {vec}
  vector.transfer_write %v, %a[%c0] {{in_bounds = [true]}} : {vec}, memref<256xf32, 1>
  {between}
  %p = arith.negf %x : {vec}
  %r = vector.transfer_read %a[%c0], %z {{in_bounds = [true]}} : memref<256xf32, 1>, {vec}
  {reader}
  vector.transfer_write %s, %o[%c0] {{in_bounds = [true]}} : {vec}, memref<256xf32, 1>
  return
}}"""


def _left(pops, reader="%s = arith.addf %r, %p : {vec}", between=""):
    """(allocations, reads, writes) the forwarding leaves of a value stored behind one result of a queue and read by an
    op that waits for the one `pops` results later; every arith.negf stands for a pop of the queue."""
    between += "".join(f"\n  %q{i} = arith.negf %x : {VEC}" for i in range(pops - 1))
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(_MOD.format(vec=VEC, between=between, reader=reader.format(vec=VEC)))
        func = next(o for o in walk(m.operation) if o.name == "func.func")
        sms._forward_stores(func.regions[0].blocks[0], lambda op: ["queue"] if op.name == "arith.negf" else [])
        assert m.operation.verify()
        names = [o.name for o in walk(m.operation)]
        return tuple(names.count(n) for n in ("memref.alloc", "vector.transfer_read", "vector.transfer_write"))


def a_value_the_registers_hold_goes_to_its_reader():
    """Breaks if a value goes through the scratchpad though its reader waits for no more results than there are
    registers: the read, the write and the allocation go."""
    assert _left(VECTOR_REGISTERS) == (0, 0, 1), _left(VECTOR_REGISTERS)


def a_value_the_registers_cannot_hold_is_read_again():
    """Breaks if a value is held in a register over more results of a queue than the core has registers, where it
    and those like it are spilled."""
    assert _left(VECTOR_REGISTERS + 1) == (1, 1, 2), _left(VECTOR_REGISTERS + 1)


def what_is_made_of_a_read_counts():
    """Breaks if only the ops that read the scratchpad themselves are asked what they wait for."""
    reader = "%n = arith.mulf %r, %r : {vec}\n  %s = arith.addf %n, %p : {vec}"
    assert _left(VECTOR_REGISTERS, reader) == (0, 0, 1), _left(VECTOR_REGISTERS, reader)
    assert _left(VECTOR_REGISTERS + 1, reader) == (1, 1, 2), _left(VECTOR_REGISTERS + 1, reader)


def what_is_made_of_a_forwarded_value_counts():
    """Breaks if a value is no longer known by what it waits for once a read among its op's operands took the value
    stored: a sum over the tiles of K is then held in a register over all the results between two of them."""
    tile = f"%q = arith.negf %x : {VEC}\n" \
           f"  %t = vector.transfer_read %a[%c0], %z {{in_bounds = [true]}} : memref<256xf32, 1>, {VEC}\n" \
           f"  %u = arith.addf %t, %q : {VEC}\n" \
           f"  vector.transfer_write %u, %a[%c0] {{in_bounds = [true]}} : {VEC}, memref<256xf32, 1>"
    assert _left(VECTOR_REGISTERS, between=tile) == (0, 0, 1), _left(VECTOR_REGISTERS, between=tile)
    assert _left(VECTOR_REGISTERS + 1, between=tile) == (1, 1, 3), _left(VECTOR_REGISTERS + 1, between=tile)


def a_store_that_overwrites_ends_a_value():
    """Breaks if a read takes a value that a later store to a part of its elements replaced."""
    over = "%h = arith.constant dense<1.0> : vector<4xf32>\n" \
           "  vector.transfer_write %h, %a[%c0] {in_bounds = [true]} : vector<4xf32>, memref<256xf32, 1>"
    assert _left(1, between=over) == (1, 1, 3), _left(1, between=over)


CASES = [a_value_the_registers_hold_goes_to_its_reader, a_value_the_registers_cannot_hold_is_read_again,
         what_is_made_of_a_read_counts, what_is_made_of_a_forwarded_value_counts, a_store_that_overwrites_ends_a_value]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:400]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
