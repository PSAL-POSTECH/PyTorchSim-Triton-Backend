"""pytorchsim-materialize-layouts on a reduce over the lanes whose result is given a unit dim before a convert_layout
spreads it: the two tiles are one shape once permuted, and the convert_layout reads the reduce itself.
    python3 tests/passes/same_shape_reshape_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import materialize_layouts  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import op_of, walk  # noqa: E402

pytorchsim.register()


def _tile(shape, registers, lanes, elem="f32"):
    """The type of a tile of `shape` whose registers, then lanes, walk the (dim, size) pairs from the minor one."""
    def bases(walked):
        return [[b if d == k else 0 for k in range(len(shape))]
                for d, n in walked for b in (1 << i for i in range(n.bit_length() - 1))]
    lane = bases(lanes) or [[0] * len(shape)] * 7
    return "tensor<%sx%s, #ttg.linear<{register = %s, lane = %s, warp = [], block = []}>>" % (
        "x".join(map(str, shape)), elem, bases(registers), lane)


def _spread_rows(elem, combine, zero, reader):
    """Heads of 256 partials a lane, reduced over the lanes, read with a unit dim between by `reader`."""
    names = dict(e=elem, op=combine, z=zero, x=_tile([4, 128, 256], [(2, 256), (0, 4)], [(1, 128)], elem),
                 r=_tile([4, 256], [(1, 256), (0, 4)], [], elem),
                 u=_tile([4, 1, 256], [(2, 256), (0, 4)], [], elem),
                 d="tensor<4x1x256x%s, #ttg.linear<{register = [[1, 0, 0], [2, 0, 0], [0, 0, 128]], lane = %s, "
                   "warp = [], block = []}>>" % (elem, [[0, 0, 1 << i] for i in range(7)]))
    return ir.Module.parse(("""module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
func.func @f(%v: {e}, %i: index) -> {e} {{
  %c0 = arith.constant 0 : index
  %z = arith.constant {z} : {e}
  %a = tensor.empty() : {x}
  %x = linalg.fill ins(%v : {e}) outs(%a : {x}) -> {x}
  %b = tensor.empty() : {r}
  %f = linalg.fill ins(%z : {e}) outs(%b : {r}) -> {r}
  %r = linalg.reduce ins(%x : {x}) outs(%f : {r}) dimensions = [1]
    (%in: {e}, %acc: {e}) {{
      %s = {op} %in, %acc : {e}
      linalg.yield %s : {e}
    }}
  %u = tensor.expand_shape %r [[0, 1], [2]] output_shape [4, 1, 256] : {r} into {u}
""" + reader + """  return %g : {e}
}}
}}""").format(**names))


SPREAD = """  %d = "ttg.convert_layout"(%u) : ({u}) -> {d}
  %g = tensor.extract %d[%i, %c0, %i] : {d}
"""
INDEXED = "  %g = tensor.extract %u[%i, %c0, %i] : {u}\n"


def _materialized(*what):
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _spread_rows(*what)
        materialize_layouts.run(m)
        assert m.operation.verify()
        return m, list(walk(m.operation))


def the_convert_layout_reads_the_reduce_itself():
    for elem, combine, zero in (("f32", "arith.addf", "0.0"), ("i32", "arith.addi", "0")):
        _m, ops = _materialized(elem, combine, zero, SPREAD)
        convert, = [o for o in ops if o.name == "pytorchsim.convert_layout"]
        assert op_of(convert.operands[0].owner).name == "linalg.reduce", str(_m)
        assert "tensor.reshape" not in [o.name for o in ops], str(_m)


def an_element_is_read_at_the_same_place():
    """The indices stand at the dims of the tile they read: the two that move at the 4 heads and the 256."""
    m, ops = _materialized("f32", "arith.addf", "0.0", INDEXED)
    get, = [o for o in ops if o.name == "tensor.extract"]
    sizes = [n for n, v in zip(get.operands[0].type.shape, list(get.operands)[1:]) if isinstance(v, ir.BlockArgument)]
    assert sizes == [4, 256], str(m)


CASES = [the_convert_layout_reads_the_reduce_itself, an_element_is_read_at_the_same_place]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {e!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
