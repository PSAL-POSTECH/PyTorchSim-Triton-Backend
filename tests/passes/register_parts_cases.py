"""tpu-legalize-vectors on a loop that converts bf16 to f32: a trip loads a whole register of bf16, its f32 values are two
registers unpacked from it, an f32 sum over it is as many partial sums, and an f32 value rounded to bf16 stays f32.
    python3 tests/passes/register_parts_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_vectors, register_parts  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import (  # noqa: E402
    MiscPackInterleavedOp, MiscPackOp, MiscUnpackHiOp, MiscUnpackLoOp)
from pytorchsim_triton_compiler.support.ir_utils import producer, walk  # noqa: E402

VLEN = 256
MARKS = "{pytorchsim.vector_loop, pytorchsim.reduce_loop}"


def _legalized(step):
    """The module, its legalized loop over a row of `step` bf16 that stores its double and sums it in f32, and the loop's ops."""
    m = ir.Module.parse(f"""module {{ func.func @f(%a: memref<{step}xbf16>, %b: memref<{step}xf32>) -> vector<{step}xf32> {{
  %zero = arith.constant dense<0.0> : vector<{step}xf32>
  %two = arith.constant dense<2.0> : vector<{step}xf32>
  %sum = affine.for %i = 0 to {step} step {step} iter_args(%s = %zero) -> (vector<{step}xf32>) {{
    %x = affine.vector_load %a[%i] : memref<{step}xbf16>, vector<{step}xbf16>
    %w = arith.extf %x : vector<{step}xbf16> to vector<{step}xf32>
    %y = arith.mulf %w, %two : vector<{step}xf32>
    affine.vector_store %y, %b[%i] : memref<{step}xf32>, vector<{step}xf32>
    %t = arith.addf %s, %y : vector<{step}xf32>
    affine.yield %t : vector<{step}xf32>
  }} {MARKS}
  %r = vector.reduction <add>, %sum : vector<{step}xf32> into f32
  affine.vector_store %sum, %b[0] : memref<{step}xf32>, vector<{step}xf32>
  return %zero : vector<{step}xf32>
}} }}""")
    legalize_vectors.run(m, vlen=VLEN)
    loop, = [o for o in walk(m.operation) if o.name == "affine.for"]
    return m, loop, list(walk(loop))


def a_trip_takes_whole_registers():
    """Breaks if a load takes half a register of bf16, or an instruction more than one register."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        _m, _, ops = _legalized(128)
        loads = [ir.VectorType(o.results[0].type).shape[0] for o in ops if o.name == "affine.vector_load"]
        assert loads and set(loads) == {VLEN // 16}, loads
        stores = [ir.VectorType(o.operands[0].type).shape[0] for o in ops if o.name == "affine.vector_store"]
        assert len(stores) == 2 * len(loads) and set(stores) == {VLEN // 32}, stores
        for unpack in (MiscUnpackLoOp, MiscUnpackHiOp):
            assert sum(o.name == unpack.OPERATION_NAME for o in ops) == len(loads), [o.name for o in ops]


def an_f32_sum_is_a_partial_sum_a_part():
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        _m, loop, ops = _legalized(16)
        assert [ir.VectorType(r.type).shape[0] for r in loop.results] == [VLEN // 32] * 2, loop
        assert sum(o.name == "arith.addf" for o in ops) == 2, [o.name for o in ops]


def a_rounded_value_is_not_unpacked(stored=False):
    """Breaks if an f32 value converted to bf16 and back goes through a register of packed bf16; where the bf16 is stored
    too, if the pack takes another value than the rounded one."""
    store = "affine.vector_store %t, %a[%i] : memref<16xbf16>, vector<16xbf16>" if stored else ""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f"""module {{ func.func @f(%a: memref<16xbf16>, %b: memref<16xf32>) {{
  affine.for %i = 0 to 16 step 16 {{
    %x = affine.vector_load %a[%i] : memref<16xbf16>, vector<16xbf16>
    %w = arith.extf %x : vector<16xbf16> to vector<16xf32>
    %y = arith.mulf %w, %w : vector<16xf32>
    %t = arith.truncf %y : vector<16xf32> to vector<16xbf16>
    %z = arith.extf %t : vector<16xbf16> to vector<16xf32>
    affine.vector_store %z, %b[%i] : memref<16xf32>, vector<16xf32>
    {store}
  }} {{pytorchsim.vector_loop}}
  return
}} }}""")
        legalize_vectors.run(m, vlen=VLEN)
        register_parts.erase_unread_packs(m.operation)
        ops = list(walk(m.operation))
        count = lambda op: sum(o.name == op.OPERATION_NAME for o in ops)
        assert count(MiscPackInterleavedOp) == 2 and count(MiscUnpackLoOp) == count(MiscUnpackHiOp) == 1, m
        packs = [o for o in ops if o.name == MiscPackOp.OPERATION_NAME]
        assert len(packs) == stored and all(producer(v).name == MiscPackInterleavedOp.OPERATION_NAME
                                            for p in packs for v in p.operands), m


def a_rounded_value_is_packed_as_it_is_read():
    a_rounded_value_is_not_unpacked(stored=True)


CASES = [a_trip_takes_whole_registers, an_f32_sum_is_a_partial_sum_a_part, a_rounded_value_is_not_unpacked,
         a_rounded_value_is_packed_as_it_is_read]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", repr(e))
    sys.exit(1 if failed else 0)
