"""A reduce loop folds under a mask of the row alone: legalize-vectors folds bare and masks the folded value once, so
the mask's 64-bit row numbers narrow no loop. A mask of the summed axis, and a fill or an init the fold would change,
keep the select in the loop.
python3 tests/passes/masked_sum_cases.py; exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_vectors  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

VLEN, LMUL = 256, 8
WIDTH = 32  # an f32 loop's at LMUL 4, the most the machine's four VALU slots take

SUM = """func.func @f(%m: memref<1024x2048xf32, 1>, %o: memref<1024xf32, 1>) {{
  %z = arith.constant dense<{init}> : vector<2048xf32>
  %fill = arith.constant dense<{fill}> : vector<2048xf32>
  %n = arith.constant dense<1000> : vector<2048xindex>
  %w = arith.constant dense<128> : vector<2048xindex>
  affine.for %l = 0 to 128 {{
    affine.for %r = 0 to 8 {{
      %s = affine.for %c = 0 to 2048 step 2048 iter_args(%a = %z) -> (vector<2048xf32>) {{
        %x = affine.vector_load %m[%r, %c] : memref<1024x2048xf32, 1>, vector<2048xf32>
        %id = "pytorchsim.lane_id"() <{{lanes = 128 : i64}}> : () -> vector<2048xindex>
        %b = vector.broadcast %{at} : index to vector<2048xindex>
        %t = arith.muli %b, %w : vector<2048xindex>
        %i = arith.addi %t, %id : vector<2048xindex>
        %k = arith.cmpi slt, %i, %n : vector<2048xindex>
        {fold}
        affine.yield %g : vector<2048xf32>
      }} {{pytorchsim.reduce_loop, pytorchsim.vector_loop}}
      %f = vector.reduction <{kind}>, %s : vector<2048xf32> into f32
      %e = vector.broadcast %f : f32 to vector<1xf32>
      affine.vector_store %e, %o[%r] : memref<1024xf32, 1>, vector<1xf32>
    }}
  }} {{pytorchsim.vlane_loop = true}}
  return
}}"""


FILLED = """%v = arith.select %k, %x, %fill : vector<2048xi1>, vector<2048xf32>
        %g = arith.{op} %v, %a : vector<2048xf32>"""
KEPT = """%v = arith.addf %x, %a : vector<2048xf32>
        %g = arith.select %k, %v, %a : vector<2048xi1>, vector<2048xf32>"""


def _run(at="r", init="0.0", fill="0.0", fold=FILLED, op="addf", kind="add"):
    """(the selects inside the sum's loop, one a set of its partial sums, the widths of the selects outside it, the
    loop's result width)."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = legalize_vectors.run(ir.Module.parse(SUM.format(
            at=at, init=init, fill=fill, kind=kind, fold=fold.format(op=op))),
            subtarget=machine.subtarget(), vlen=VLEN, lmul=LMUL)
        loop = next(o for o in walk(m.operation) if o.name == "affine.for" and len(o.results))
        inside = [o for o in walk(loop) if o.name == "arith.select"]
        outside = [ir.VectorType(o.results[0].type).shape[0] for o in walk(m.operation)
                   if o.name == "arith.select" and o not in inside]
        return len(inside), outside, ir.VectorType(loop.results[0].type).shape[0]


def a_row_mask_leaves_the_loop():
    assert _run() == (0, [1], WIDTH), _run()


def a_masked_max_leaves_the_loop():
    low = dict(init="0xFF800000", fill="0xFF800000", op="maxnumf", kind="maxnumf")
    assert _run(**low) == (0, [1], WIDTH), _run(**low)


def a_kept_partial_leaves_the_loop():
    assert _run(fold=KEPT) == (0, [1], WIDTH), _run(fold=KEPT)


def a_fill_of_the_other_zero_stays():
    assert _run(fill="-0.0")[:2] == (2, []), _run(fill="-0.0")


def a_mask_of_the_summed_axis_stays():
    assert _run(at="c")[:2] == (2, []), _run(at="c")


def a_fill_that_is_no_zero_stays():
    assert _run(fill="1.0")[:2] == (2, []), _run(fill="1.0")


def an_init_that_is_no_zero_stays():
    assert _run(init="1.0")[:2] == (2, []), _run(init="1.0")


CASES = [a_row_mask_leaves_the_loop, a_masked_max_leaves_the_loop, a_kept_partial_leaves_the_loop,
         a_fill_of_the_other_zero_stays, a_mask_of_the_summed_axis_stays, a_fill_that_is_no_zero_stays,
         an_init_that_is_no_zero_stays]

if __name__ == "__main__":
    bad = 0
    for case in CASES:
        try:
            case()
            print("ok  ", case.__name__)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("FAIL", case.__name__, type(e).__name__, str(e)[:300])
    sys.exit(bool(bad))
