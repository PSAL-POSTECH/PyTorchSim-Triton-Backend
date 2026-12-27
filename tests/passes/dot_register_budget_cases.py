"""mxu.registers_at_pops, what a dot's stream budgets for an epilogue at its pops: the values its
ops keep live together, the ones it takes from outside and the ones its loops carry, each as wide as
a pop's words in its own element; a splat constant holds no register (it goes to an instruction as a
scalar), and an index is 64 bits. mxu.registers_of_rows: what of them a pop's rows alone make.
    python3 tests/passes/dot_register_budget_cases.py        exit 0 iff every case holds"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import mxu  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

# A row max over C, its mask from an index vector made outside: the walk attention runs at QK's pops.
WALK = """func.func @f(%C: memref<8x64xf32, 1>, %M: memref<8xf32, 1>) {
  %ninf = arith.constant dense<0xFF800000> : vector<16xf32>
  %scale = arith.constant dense<0.5> : vector<16xf32>
  %step = vector.step : vector<16xindex>
  %idx = arith.index_cast %step : vector<16xindex> to vector<16xi32>
  affine.for %r = 0 to 8 {
    %lim = arith.constant dense<3> : vector<16xi32>
    %m = affine.for %c = 0 to 64 step 16 iter_args(%acc = %ninf) -> (vector<16xf32>) {
      %x = affine.vector_load %C[%r, %c] : memref<8x64xf32, 1>, vector<16xf32>
      %s = arith.mulf %x, %scale : vector<16xf32>
      %keep = arith.cmpi slt, IDX, %lim : vector<16xi32>
      %v = arith.select %keep, %s, %ninf : vector<16xi1>, vector<16xf32>
      %n = arith.maximumf %acc, %v : vector<16xf32>
      affine.yield %n : vector<16xf32>
    }
    %red = vector.reduction <maximumf>, %m : vector<16xf32> into f32
    %row = vector.broadcast %red : f32 to vector<1xf32>
    affine.vector_store %row, %M[%r] : memref<8xf32, 1>, vector<1xf32>
  }
  return
}"""


def _registers(words, index="%idx", vlen=256):
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(WALK.replace("IDX", index))
        loop = next(o for o in walk(m.operation) if o.name == "affine.for")
        return mxu.registers_at_pops(loop, words, vlen)


def a_splat_constant_holds_no_register():
    """The mask's other side a splat (%lim) instead of the index made outside: the index's register
    goes, and %lim adds none."""
    assert _registers(8, index="%lim") == _registers(8) - 1, (_registers(8, index="%lim"), _registers(8))


def an_index_from_outside_holds_a_register_at_the_pop_width():
    """At 8 words an i32 is one register, at 16 two."""
    with_8, without_8 = _registers(8), _registers(8, index="%lim")
    with_16, without_16 = _registers(16), _registers(16, index="%lim")
    assert (with_8 - without_8, with_16 - without_16) == (1, 2), (with_8, without_8, with_16, without_16)


# The body of attention's causal mask at the pops of keys %k.. of queries %q..: %tile of the column tile, %row of the rows.
MASK = """func.func @f(%got: vector<16xf32>, %max: vector<16xf32>, %k: index, %q: index, %step: vector<16xi32>) -> vector<16xf32> {
  %ninf = arith.constant dense<0xFF800000> : vector<16xf32>
  %q32 = arith.index_cast %q : index to i32
  %tile = vector.broadcast %q32 : i32 to vector<16xi32>
  %k32 = arith.index_cast %k : index to i32
  %from = vector.broadcast %k32 : i32 to vector<16xi32>
  %row = arith.addi %from, %step : vector<16xi32>
  %keep = arith.cmpi sge, %tile, %row : vector<16xi32>
  %v = arith.select %keep, %got, %ninf : vector<16xi1>, vector<16xf32>
  %n = arith.maximumf %max, %v : vector<16xf32>
  return %n : vector<16xf32>
}"""


def what_a_pop_s_rows_alone_make_is_what_every_column_tile_reads():
    """Breaks if the keys' numbers of a causal mask are not counted, which the pops of those rows read in every tile, or what is on the
    way to them, the queries' of the tile or the popped rows are."""
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(MASK)
        block = next(o for o in walk(m.operation) if o.name == "func.func").regions[0].blocks[0]
        got, carried, k, q, _ = block.arguments
        epi = SimpleNamespace(loaded=got, inputs=[], prelude=[], body=[o.operation for o in block.operations][:-1], coords={k: 1, q: 0},
                              n_axis=0, reduce=SimpleNamespace(carried=carried), width=16)
        assert mxu.registers_of_rows(epi, 256) == 2, mxu.registers_of_rows(epi, 256)
        epi.coords = {q: 0}
        assert mxu.registers_of_rows(epi, 256) == 0, mxu.registers_of_rows(epi, 256)


CASES = [a_splat_constant_holds_no_register,
         an_index_from_outside_holds_a_register_at_the_pop_width,
         what_a_pop_s_rows_alone_make_is_what_every_column_tile_reads]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
