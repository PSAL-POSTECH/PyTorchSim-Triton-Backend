"""tpu-pack-masks: a scratchpad buffer of masks held a bit an element, through a view and at an index made of a loop
counter; one that is read as numbers, moved by a transfer or reached at no whole byte of bits keeps its bytes.
    python3 tests/passes/pack_masks_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import pack_masks  # noqa: E402

BYTES = "memref<512x256xi8, 1>"
BITS = "memref<512x32xi8, 1>"
VIEW = "memref<1x1024xi8, strided<[1024, 1]>, 1>"


def _module(read, step=32, more=""):
    """A mask written 32 elements at a time over a row of `m`, `step` apart, then `read` for each %k of 0 to 8."""
    return ir.Module.parse(f"""module {{
  func.func @f(%x: vector<32xf32>, %out: memref<512x256xf32, 1>) {{
    %zero = arith.constant dense<0.0> : vector<32xf32>
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c256 = arith.constant 256 : index
    %pad = arith.constant 0 : i8
    %m = memref.alloc() : {BYTES}
    affine.for %i = 0 to 1 {{
      affine.for %j = 0 to 256 step {step} {{
        %g = arith.cmpf ogt, %x, %zero : vector<32xf32>
        %w = arith.extui %g : vector<32xi1> to vector<32xi8>
        affine.vector_store %w, %m[%i, %j] : {BYTES}, vector<32xi8>
      }}
    }}
    affine.for %k = 0 to 8 {{
{read}
    }}
{more}
    memref.dealloc %m : {BYTES}
    return
  }}
}}
""")


ROW = f"""      %b = affine.vector_load %m[0, %k * 32] : {BYTES}, vector<32xi8>
      %h = arith.trunci %b : vector<32xi8> to vector<32xi1>
      %s = arith.select %h, %x, %zero : vector<32xi1>, vector<32xf32>
      affine.vector_store %s, %out[0, %k * 32] : memref<512x256xf32, 1>, vector<32xf32>"""

THROUGH_A_VIEW = f"""      %v = memref.reinterpret_cast %m to offset: [0], sizes: [1, 1024], strides: [1024, 1] : {BYTES} to {VIEW}
      %r = arith.muli %k, %c32 : index
      %at = arith.addi %r, %c256 : index
      %b = vector.transfer_read %v[%c0, %at], %pad {{in_bounds = [true]}} : {VIEW}, vector<16xi8>
      %h = arith.trunci %b : vector<16xi8> to vector<16xi1>
      %n = arith.extui %h : vector<16xi1> to vector<16xi32>
      vector.print %n : vector<16xi32>"""


def _packed(m):
    """The text of `m` after the pass and before it."""
    assert m.operation.verify()
    before = str(m)
    pack_masks.run(m)
    assert m.operation.verify()
    return str(m), before


def a_mask_buffer_holds_bits():
    got, _ = _packed(_module(ROW))
    assert BYTES not in got and BITS in got, got
    assert "arith.trunci" not in got and "arith.extui" not in got, got
    assert "vector.bitcast" in got and "vector<4xi8> to vector<32xi1>" in got and "vector<32xi1> to vector<4xi8>" in got, got


def a_view_and_its_index_are_packed_with_their_buffer():
    got, _ = _packed(_module(THROUGH_A_VIEW))
    assert BITS in got and "sizes: [1, 128], strides: [128, 1]" in got, got
    assert "vector<2xi8> to vector<16xi1>" in got and "floordiv 8" in got, got


def bytes_read_as_numbers_stay_bytes():
    read = ROW + f"\n      %n = arith.extui %b : vector<32xi8> to vector<32xi32>\n      vector.print %n : vector<32xi32>"
    got, before = _packed(_module(read))
    assert got == before, got


def a_buffer_something_else_reads_stays_bytes():
    more = f"    %e = memref.load %m[%c0, %c32] : {BYTES}\n    vector.print %e : i8"
    got, before = _packed(_module(ROW, more=more))
    assert got == before, got


def an_index_at_no_whole_byte_stays_bytes():
    got, before = _packed(_module(ROW.replace("%k * 32] : memref<512x256xi8", "%k * 4] : memref<512x256xi8")))
    assert got == before, got
    got, before = _packed(_module(ROW, step=4))
    assert got == before, got


CASES = [a_mask_buffer_holds_bits, a_view_and_its_index_are_packed_with_their_buffer,
         bytes_read_as_numbers_stay_bytes, a_buffer_something_else_reads_stays_bytes,
         an_index_at_no_whole_byte_stays_bytes]

if __name__ == "__main__":
    bad = 0
    with ir.Context(), ir.Location.unknown():
        pytorchsim.register()
        for c in CASES:
            try:
                c()
                print(f"ok   {c.__name__}")
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"FAIL {c.__name__}: {type(e).__name__}: {str(e)[:300]}")
    sys.exit(1 if bad else 0)
