"""pytorchsim-fuse-elementwise-ops makes a mask that several walks read in each walk's body, so no tile holds
it and pytorchsim-eliminate-unread-padding cuts every scratchpad buffer to the lane rounds the mask lets through.
    python3 tests/passes/index_maker_cases.py   exit 0 iff all hold"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from mlir.dialects import linalg  # noqa: E402
from pytorchsim_triton_compiler.support.bank_layout import is_a_scratchpad_buffer
from pytorchsim_triton_compiler.support.ir_utils import const_int, walk  # noqa: E402

SHARED = os.path.join(ROOT, "tests", "cases", "mechanism", "mask", "mask_shared_by_two_reduces.py")


# The shared kernel over 384 of a block of 512 columns
WIDE = f"""import dataclasses, sys
sys.path.insert(0, {os.path.dirname(SHARED)!r})
import mask_shared_by_two_reduces as shared
shared.C, shared.CB = 384, 512
SPEC = dataclasses.replace(
    shared.SPEC, constexprs=dict(shared.SPEC.constexprs, C=384, CB=512),
    args=[dataclasses.replace(a, shape=(shared.M * 384,)) for a in shared.SPEC.args])
"""


def _transform(d, kernel=SHARED):
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                    "--workdir", d, "--to", "target-independent"], check=False, capture_output=True)
    def after(name):
        """The dump of the pass `name`, whatever its place in the run."""
        dumps = os.path.join(d, "passes/2-target-independent")
        got = next(f for f in sorted(os.listdir(dumps)) if f.split("-", 1)[1] == name + ".mlir")
        return ir.Module.parse(open(os.path.join(dumps, got)).read())
    return after


def no_tile_holds_the_mask():
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transform(d)("fuse-elementwise-ops")
        makers = [o for o in walk(m.operation) if isinstance(o.opview, linalg.GenericOp)
                  and len(o.operands) == len(o.results)]
        assert not makers, f"{len(makers)} generic(s) still make a tile from indices alone"


def _tiles(kernel):
    """(the shape of each 2-D buffer of the kernel's tiles, the columns each transfer moves)"""
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transform(d, kernel)("bufferize")
        shapes = [list(ir.MemRefType(o.results[0].type).shape) for o in walk(m.operation)
                  if len(o.results) == 1 and is_a_scratchpad_buffer(o.results[0])]
        moved = [const_int(o.operands[len(o.operands) - 1]) for o in walk(m.operation)
                 if o.name == "pytorchsim.transfer"]
        return [s for s in shapes if len(s) == 2 and s[0] > 1], moved


def every_buffer_is_cut_to_the_mask():
    """64 columns, no longer than the lanes, are reduced in the lanes that hold the 128 rows, and a lane holds the 48 let
    through; 512 lie over the lanes, and the 384 let through leave three rounds of the four."""
    tiles, moved = _tiles(SHARED)
    assert tiles and all(s == [128, 48] for s in tiles), f"tiles {tiles}, want each 128x48"
    assert moved == [48, 48], moved
    with tempfile.TemporaryDirectory() as d:
        wide = os.path.join(d, "wide.py")
        with open(wide, "w") as f:
            f.write(WIDE)
        tiles, moved = _tiles(wide)
    assert tiles and all(s == [384, 128] for s in tiles), f"tiles {tiles}, want each 384x128"
    assert moved == [384, 384], moved


def a_mask_read_from_a_row_of_indices_is_made_in_each_reader():
    """The indices of one row, broadcast over the lanes to two masks, each read by one op."""
    from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops
    same, row = "affine_map<(d0, d1) -> (d0, d1)>", "affine_map<(d0, d1) -> (0, d1)>"
    both = 'iterator_types = ["parallel", "parallel"]'
    reader = "\n".join(f"""  %m{k} = linalg.generic {{indexing_maps = [{row}, {same}], {both}}}
      ins(%n : tensor<1x8xi32>) outs(%b : tensor<4x8xi1>) {{
  ^bb0(%i: i32, %o: i1):
    %r = linalg.index 0 : index
    %c = arith.index_cast %r : index to i32
    %q = arith.cmpi sge, %i, %c : i32
    linalg.yield %q : i1
  }} -> tensor<4x8xi1>
  %s{k} = linalg.generic {{indexing_maps = [{same}, {same}, {same}], {both}}}
      ins(%m{k}, %x{k} : tensor<4x8xi1>, tensor<4x8xf32>) outs(%f : tensor<4x8xf32>) {{
  ^bb0(%i: i1, %v: f32, %o: f32):
    %q = arith.select %i, %v, %z : f32
    linalg.yield %q : f32
  }} -> tensor<4x8xf32>""" for k in (0, 1))
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(f"""func.func @f(%x0: tensor<4x8xf32>, %x1: tensor<4x8xf32>)
      -> (tensor<4x8xf32>, tensor<4x8xf32>) {{
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<1x8xi32>
  %b = tensor.empty() : tensor<4x8xi1>
  %f = tensor.empty() : tensor<4x8xf32>
  %n = linalg.generic {{indexing_maps = [{same}], {both}}} outs(%e : tensor<1x8xi32>) {{
  ^bb0(%o: i32):
    %r = linalg.index 0 : index
    %j = linalg.index 1 : index
    %t = arith.addi %r, %j : index
    %c = arith.index_cast %t : index to i32
    linalg.yield %c : i32
  }} -> tensor<1x8xi32>
{reader}
  return %s0, %s1 : tensor<4x8xf32>, tensor<4x8xf32>
}}""")
        fuse_elementwise_ops._fuse_index_producers(next(o for o in walk(m.operation) if o.name == "func.func"))
        assert m.operation.verify()
        left = [o for o in walk(m.operation) if o.name == "linalg.generic"]
        assert len(left) == 2 and all(len(o.operands) == 2 for o in left), m


CASES = [no_tile_holds_the_mask, every_buffer_is_cut_to_the_mask,
         a_mask_read_from_a_row_of_indices_is_made_in_each_reader]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
