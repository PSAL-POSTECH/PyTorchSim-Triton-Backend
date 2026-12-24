"""What a dot's readers read that no dot makes is made before it (hoist-above-dots), so the matrix unit's results
stream into them: a load after a dot, and what is computed from loads alone on fewer elements than it is broadcast to.
    python3 tests/passes/hoist_above_dots_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import hoist_above_dots  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import DOT_OP, walk  # noqa: E402

PLAIN = "operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>"


def _load(to, arg, shape, strides):
    return f"""{to}t = bufferization.alloc_tensor() : tensor<{shape}xf32>
    {to} = "pytorchsim.transfer"({arg}, %c0, {to}t, %c0, %c0) <{{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [{strides}], {PLAIN}}}> : (memref<65536xf32>, index, tensor<{shape}xf32>, index, index) -> tensor<{shape}xf32>
    """


def _store(v):
    return f""""pytorchsim.transfer"(%y, %c0, {v}, %c0, %c0) <{{async = true, direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_strides = [128, 1], {PLAIN}}}> : (memref<65536xf32>, index, tensor<128x128xf32>, index, index) -> ()
    """


def _dot(to, a, b):
    return f"""{to} = "pytorchsim.dot"({a}, {b}, %zero) <{{indexing_maps = [#a, #b, #c]}}> : (tensor<128x128xf32>, tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    """


def _map(to, ins, op, shape="128x128", maps="#i, #i"):
    kinds = ", ".join(['"parallel"'] * len(shape.split("x")))
    tys = ", ".join([f"tensor<{shape}xf32>"] * len(ins.split(",")))
    args = ", ".join(f"%i{k}: f32" for k in range(len(ins.split(","))))
    return f"""{to}e = tensor.empty() : tensor<{shape}xf32>
    {to} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{kinds}]}} ins({ins} : {tys}) outs({to}e : tensor<{shape}xf32>) {{
    ^bb0({args}, %o: f32):
      %got = {op} : f32
      linalg.yield %got : f32
    }} -> tensor<{shape}xf32>
    """


SCALE = _load("%s", "%x", 128, 1)
NARROW = _map("%n", "%s", "math.rsqrt %i0", "128", "#v, #v")
WIDE = """%we = tensor.empty() : tensor<128x128xf32>
    %w = linalg.broadcast ins(%n : tensor<128xf32>) outs(%we : tensor<128x128xf32>) dimensions = [1]
    """
WALK = _map("%m", "%d, %w", "arith.mulf %i0, %i1", maps="#i, #i, #i")

_MOD = """#a = affine_map<(d0, d1, d2) -> (d2, d0)>
#b = affine_map<(d0, d1, d2) -> (d1, d2)>
#c = affine_map<(d0, d1, d2) -> (d1, d0)>
#i = affine_map<(d0, d1) -> (d0, d1)>
#v = affine_map<(d0) -> (d0)>
func.func @f(%x: memref<65536xf32>, %y: memref<65536xf32>) {
    %c0 = arith.constant 0 : index
    %z = arith.constant 0.0 : f32
    %ze = tensor.empty() : tensor<128x128xf32>
    %zero = linalg.fill ins(%z : f32) outs(%ze : tensor<128x128xf32>) -> tensor<128x128xf32>
    """


def _order(body):
    """The dots (D), loads (L), stores (S), computing (G), broadcasts (B) and fences (F) of `body`, in order, after the
    pass; the loads of the two operands come first."""
    names = {DOT_OP: "D", "linalg.generic": "G", "linalg.broadcast": "B", hoist_above_dots._FENCE: "F"}
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = ir.Module.parse(_MOD + _load("%p", "%x", "128x128", "1, 128") + _load("%q", "%x", "128x128", "1, 128")
                            + body + "return\n}")
        hoist_above_dots.run(m)
        assert m.operation.verify()
        return "".join("LS"[not pytorchsim.is_load(o.opview)] if o.name == "pytorchsim.transfer" else names[o.name]
                       for o in walk(m.operation) if o.name in names or o.name == "pytorchsim.transfer")


def a_load_after_a_dot_and_what_it_makes_move_before_it():
    """Breaks if the pops of the dot wait for a load started after it, or if the narrow value is made once a pop: the
    fence keeps the fusion from making it again in the walk."""
    got = _order(_dot("%d", "%p", "%q") + SCALE + NARROW + WIDE + WALK + _store("%m"))
    assert got == "LLLGFDBGS", got


def a_load_another_dot_takes_stays():
    """Breaks if a second dot's operand is held in the scratchpad through the first."""
    body = (_dot("%d", "%p", "%q") + _load("%r", "%x", "128x128", "1, 128") + _dot("%d2", "%r", "%q")
            + _map("%m", "%d, %d2", "arith.addf %i0, %i1", maps="#i, #i, #i") + _store("%m"))
    assert _order(body) == "LLDLDGS", _order(body)


def a_load_after_a_store_stays_after_it():
    """Breaks if a load passes a store, which may write what it reads."""
    body = (_dot("%d", "%p", "%q") + _store("%d") + SCALE + NARROW + WIDE + _map(
        "%m", "%w", "math.absf %i0") + _store("%m"))
    assert _order(body) == "LLDSLGBGS", _order(body)


def a_value_made_from_the_dot_stays():
    """Breaks if what reads the dot's result is moved above it."""
    body = _dot("%d", "%p", "%q") + _map("%m", "%d", "math.absf %i0") + _store("%m")
    assert _order(body) == "LLDGS", _order(body)


CASES = [a_load_after_a_dot_and_what_it_makes_move_before_it, a_load_another_dot_takes_stays,
         a_load_after_a_store_stays_after_it, a_value_made_from_the_dot_stays]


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
