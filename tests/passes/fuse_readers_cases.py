"""pytorchsim-fuse-elementwise-ops's reader-into-producer joins on IR no kernel reaches: the order readers
join in is the order of the tile's uses, whatever addresses the ops landed at, a reduce over several last dims or a
lane's rounds joins as one over the last dim does, a materialized cast is not duplicated, and outputs of equal type are
fused.
    python3 tests/passes/fuse_readers_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import fuse_elementwise_ops
from pytorchsim_triton_compiler.support.ir_utils import LANES_ATTR, op_of, walk  # noqa: E402
from pytorchsim_triton_compiler.support.matmul import CARRIED  # noqa: E402
from tensor_programs import Program, behind, walks  # noqa: E402

ID = "affine_map<(d0, d1) -> (d0, d1)>"
T = "tensor<4x4xf32>"


def _generic(name, x, init, body):
    return (f"  {name} = linalg.generic {{indexing_maps = [{ID}, {ID}], "
            f'iterator_types = ["parallel", "parallel"]}} ins({x} : {T}) outs({init} : {T}) {{\n'
            f"  ^bb0(%a: f32, %o: f32):\n    {body}\n    linalg.yield %s : f32\n  }} -> {T}\n")


TWO_READERS = (f"func.func @f(%x: {T}, %y: {T}, %w: {T}) -> ({T}, {T}) {{\n"
               f"  %e = tensor.empty() : {T}\n"
               + _generic("%p", "%x", "%e", "%s = arith.negf %a : f32")
               + _generic("%r1", "%p", "%y", "%s = arith.addf %a, %a : f32")
               + _generic("%r2", "%p", "%w", "%s = arith.mulf %a, %a : f32")
               + f"  return %r1, %r2 : {T}, {T}\n}}\n")


def _case(fn):
    def wrapped():
        with ir.Context() as ctx, ir.Location.unknown():
            ctx.allow_unregistered_dialects = True
            fn()
    wrapped.__name__ = fn.__name__
    return wrapped


@_case
def elementwise_consumers_are_fused_in_use_order():
    kept, seen = [], set()
    for k in range(32):
        m = ir.Module.parse(TWO_READERS)
        kept.append(m)
        kept.extend(ir.Module.parse(TWO_READERS) for _ in range(k % 5))
        func = [o for o in walk(m.operation) if o.name == "func.func"][0]
        y, w = func.regions[0].blocks[0].arguments[1:3]
        p = [o for o in walk(m.operation) if o.name == "linalg.generic"][0].results[0]
        first = op_of(next(iter(p.uses)).owner)
        want = [y, w] if first.operands[1] == y else [w, y]
        fuse_elementwise_ops._fuse_consumers_into_producers(func, machine.subtarget())
        assert m.operation.verify()
        (g,) = [o for o in walk(m.operation) if o.name == "linalg.generic"]
        outs = list(g.operands)[len(g.operands) - len(g.results):]
        assert outs == want, k
        seen.add(tuple(o == y for o in outs))
    assert len(seen) == 1, seen


ROW = "tensor<4xf32>"
ONE_REDUCE = f"""func.func @f(%x: {ROW}, %z: {ROW}) -> {ROW} {{
  %e = tensor.empty() : {T}
  %p = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0)>, {ID}],
                       iterator_types = ["parallel", "parallel"]}} ins(%x : {ROW}) outs(%e : {T}) {{
  ^bb0(%a: f32, %o: f32):
    %i = linalg.index 1 : index
    %n = arith.index_cast %i : index to i32
    %c = arith.sitofp %n : i32 to f32
    %s = arith.addf %a, %c : f32
    linalg.yield %s : f32
  }} -> {T}
  %r = linalg.reduce {{ arith.addf }} ins(%p : {T}) outs(%z : {ROW}) dimensions = [1]
  return %r : {ROW}
}}
"""


@_case
def reduction_with_unbounded_dim_is_not_fused():
    """A reduction over a dim that only linalg.index uses: its operand is what bounds the loop, so neither rewrite
    fuses it."""
    m = ir.Module.parse(ONE_REDUCE)
    func = [o for o in walk(m.operation) if o.name == "func.func"][0]
    fuse_elementwise_ops.fuse_producers_into_reductions(m, func)
    fuse_elementwise_ops._fuse_consumers_into_producers(func, machine.subtarget())
    assert [o.name for o in walk(func) if o.name.startswith("linalg.r")] == ["linalg.reduce"], "the reduce is gone"


REDUCE_IN_AN_ARM = (f"func.func @f(%x: {T}, %z: {ROW}, %c: i1) -> ({ROW}, {T}) {{\n"
                    f"  %e = tensor.empty() : {T}\n"
                    + _generic("%p", "%x", "%e", "%s = arith.negf %a : f32")
                    + f"""  %r = scf.if %c -> ({ROW}) {{
    %t = linalg.reduce {{ arith.addf }} ins(%p : {T}) outs(%z : {ROW}) dimensions = [1]
    scf.yield %t : {ROW}
  }} else {{
    scf.yield %z : {ROW}
  }}
  return %r, %p : {ROW}, {T}
}}
""")


@_case
def conditional_reduction_is_not_fused_with_shared_producer():
    """Fails (it crashed) if the search for the user's ancestor in the block of the reduction runs past the module."""
    m = ir.Module.parse(REDUCE_IN_AN_ARM)
    func = [o for o in walk(m.operation) if o.name == "func.func"][0]
    fuse_elementwise_ops._fuse_consumers_into_producers(func, machine.subtarget())
    assert [o.name for o in walk(func) if o.name.startswith("linalg.r")] == ["linalg.reduce"], "the reduce is gone"


WIDE = (2, 3, 4)
SUM, LEAST, MOST = (f"%y = arith.{op} %a0, %o : f32" for op in ("addf", "minnumf", "maxnumf"))
FOLDED = ["parallel", "reduction", "reduction"]


@_case
def reduction_over_trailing_dims_is_fused_into_its_producer():
    """Fails if only a reduction over the last dim is fused, alone or beside another consumer, or if a reduction is
    fused into a producer that broadcasts along a reduced dim, whose loop would have no bound."""
    p = Program(x=WIDE)
    p.walk("p", WIDE, "%y = arith.negf %a0 : f32", "x")
    p.fold("l", "p", [1, 2], SUM)
    for returned in (["l"], ["l", "p"]):
        m = behind([fuse_elementwise_ops], p, *returned)
        assert walks(m) == [FOLDED], m
    p = Program(x=WIDE[::2])
    p.walk("p", WIDE, "%y = arith.negf %a0 : f32", ("x", [0, 2]))
    p.fold("l", "p", [1, 2], SUM)
    m = behind([fuse_elementwise_ops], p, "l")
    assert walks(m) == [["parallel"] * 3, "linalg.reduce"], m


@_case
def sibling_reductions_over_equal_dims_are_fused():
    """Fails if each of them has its own loop, or if a reduction over fewer dims is fused with them."""
    p = Program(x=WIDE)
    p.fold("lo", "x", [1, 2], LEAST, 9.0)
    p.fold("hi", "x", [1, 2], MOST, -9.0)
    p.fold("last", "x", [2], MOST, -9.0)
    m = behind([fuse_elementwise_ops], p, "lo", "hi")
    assert walks(m) == [FOLDED], m
    m = behind([fuse_elementwise_ops], p, "lo", "hi", "last")
    assert walks(m) == [FOLDED, "linalg.reduce"], m


ROWS = (2, 4)
NEG, SCALED = "%y = arith.negf %a0 : f32", "%y = arith.mulf %a0, %a1 : f32"
ROUND = "%y = arith.truncf %a0 : f32 to bf16"
WIDEN, NEG_ROUNDED = "%y = arith.extf %a0 : bf16 to f32", "%n = arith.negf %a0 : f32\n    " + ROUND.replace("%a0", "%n")


def _rounded(**more):
    """A program that rounds %m, the tile of an op, to %c and reads that as %w."""
    p = Program(x=ROWS, **more)
    p.walk("m", ROWS, NEG, "x")
    p.walk("c", ROWS, ROUND, "m", elem="bf16")
    p.walk("w", ROWS, WIDEN, "c")
    return p


def _stored(p, *returned):
    """The element types of the tiles each walk of `p` makes behind the pass, but for a value a row."""
    m = behind([fuse_elementwise_ops], p, *returned)
    return [[str(r.type.element_type) for r in o.results if len(r.type.shape) > 1]
            for o in walk(m.operation) if o.name == "linalg.generic"]


class ForLanes:
    """The module said to be made for 128 lanes."""
    @staticmethod
    def run(m, **_):
        m.operation.attributes[LANES_ATTR] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 128)


@_case
def reduction_in_the_lanes_is_fused_into_a_producer_with_another_reader():
    """Fails if a producer whose result a cast reads too is stored for a reduction over its lane rounds."""
    p = Program(x=(256, 8))
    p.walk("p", (256, 8), NEG, "x")
    p.walk("c", (256, 8), ROUND, "p", elem="bf16")
    p.split("v", "p", [[0, 1], [2]], (128, 2, 8))
    p.fold("l", "v", [1], SUM)
    m = behind([ForLanes, fuse_elementwise_ops], p, "c", "l")
    assert walks(m) == [["parallel", "reduction", "parallel"]], str(m)
    assert [len(o.results) for o in walk(m.operation) if o.name == "linalg.generic"] == [2], str(m)


@_case
def readers_over_dims_in_another_order_are_fused():
    """Fails if an op whose loops run over its result's axes in another order is left alone with its reader."""
    p = Program(x=(2, 8))
    p.walk("p", (2, 8), "%i = linalg.index 1 : index\n    %n = arith.index_cast %i : index to i32\n"
           "    %f = arith.sitofp %n : i32 to f32\n    %y = arith.mulf %a0, %f : f32", "x", turned=True)
    p.walk("c", (2, 8), ROUND, "p", elem="bf16", turned=True)
    p.fold("l", "p", [1], SUM)
    m = behind([fuse_elementwise_ops], p, "c", "l")
    assert walks(m) == [["parallel", "reduction"]], m


@_case
def reduction_of_parts_of_the_lanes_is_not_fused():
    """Fails if a reduction over an expansion that splits off other than the lanes is fused into its producer."""
    p = Program(x=(256, 8))
    p.walk("p", (256, 8), NEG, "x")
    p.walk("c", (256, 8), ROUND, "p", elem="bf16")
    p.split("w", "p", [[0, 1], [2]], (64, 4, 8))
    p.fold("n", "w", [1], SUM)
    m = behind([ForLanes, fuse_elementwise_ops], p, "c", "n")
    assert walks(m) == [["parallel"] * 2, "linalg.reduce"], m


@_case
def materialized_cast_is_not_duplicated():
    """Fails if a consumer recomputes the cast from the f32 source, which is then materialized as well."""
    p = _rounded(z=WIDE)
    p.walk("r", WIDE, "%b = arith.extf %a0 : bf16 to f32\n    %y = arith.mulf %b, %a1 : f32", ("c", [0, 2]), "z")
    p.fold("l", "r", [1, 2], SUM)
    assert _stored(p, "c", "l") == [["bf16"], []]
    p = _rounded()
    p.walk("q", ROWS, NEG_ROUNDED, "w", elem="bf16")
    assert _stored(p, "c", "q") == [["bf16", "bf16"]]


@_case
def cast_is_fused_into_its_producer():
    """Fails if a producer with another output of the cast's result type does not fuse the cast: the f32 source is then
    materialized."""
    p = _rounded()
    p.walk("p", ROWS, SCALED, "w", "x")
    p.walk("q", ROWS, ROUND, "p", elem="bf16")
    p.fold("l", "p", [1], SUM)
    assert _stored(p, "c", "q", "l") == [["bf16", "bf16"]]


@_case
def outputs_of_equal_type_are_fused():
    """Fails if a consumer is not fused because its producer has an output of the same type: the intermediate result and
    the shared operand are then loaded again."""
    p = Program(x=ROWS, z=ROWS)
    p.walk("m", ROWS, "%y = arith.maxnumf %a0, %a1 : f32", "x", "z")
    p.walk("l", ROWS, "%y = arith.subf %a0, %a1 : f32", "x", "m")
    m = behind([fuse_elementwise_ops], p, "m", "l")
    assert walks(m) == [["parallel"] * 2], m


@_case
def ops_that_read_one_tile_are_fused():
    """Fails if two ops over one iteration space load the tile both read twice, or if one is fused with an op that reads
    other elements of the tile where it reads its own, or that makes a tile of another shape."""
    cube = (2, 4, 4)
    p = Program(x=cube, u=cube, v=cube)
    p.walk("a", cube, SCALED, "x", "u")
    p.walk("b", cube, SCALED, "v", "x")
    m = behind([fuse_elementwise_ops], p, "a", "b")
    assert walks(m) == [["parallel"] * 3], m
    p.walk("t", cube, SCALED, ("x", [0, 2, 1]), "v")
    p.walk("w", (*cube, 3), NEG, ("x", [0, 1, 2]))
    m = behind([fuse_elementwise_ops], p, "a", "t", "w")
    assert walks(m) == [["parallel"] * 3] * 2 + [["parallel"] * 4], m


READERS_OF_A_PRODUCT = (f"func.func @f(%x: {T}, %y: {T}, %z: {T}) -> ({T}, {T}) {{\n"
                        f"  %e = tensor.empty() : {T}\n"
                        '  %p = "pytorchsim.dot"(%x, %y, %z) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, '
                        "affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d0)>]}> : "
                        f"({T}, {T}, {T}) -> {T}\n"
                        + _generic("%r1", "%p", "%e", "%s = arith.negf %a : f32")
                        + _generic("%r2", "%p", "%e", "%s = arith.mulf %a, %a : f32")
                        + f"  return %r1, %r2 : {T}, {T}\n}}\n")


@_case
def readers_of_a_product_are_not_fused():
    """Fails if two ops that read a dot's product are fused, which the dot may then not take as its epilogue; they are
    where they read another tile."""
    for x, loops in (("%p", 2), ("%x", 1)):
        m = ir.Module.parse(READERS_OF_A_PRODUCT.replace("ins(%p", f"ins({x}"))
        func = [o for o in walk(m.operation) if o.name == "func.func"][0]
        fuse_elementwise_ops._fuse_consumers_into_producers(func, machine.subtarget())
        assert len([o for o in walk(func) if o.name == "linalg.generic"]) == loops, x


@_case
def contiguous_and_row_wise_loops_are_not_fused():
    """Fails if a contiguous loop is fused with a row-wise one, in either order. They are fused where a lane holds a
    single row, or where the consumer is a cast."""
    row = ("r", [0])
    for rounds in (1, 2):
        shape = (rounds * machine.VECTORLANE_SIZE, 4)
        for makes, reads in (((SCALED, "x", row), (NEG, "m")), ((NEG, "x"), (SCALED, "m", row)),
                             ((SCALED, "x", row), (ROUND, "m"))):
            p, elem = Program(x=shape, r=shape[:1]), "bf16" if reads[0] == ROUND else "f32"
            p.walk("m", shape, *makes)
            p.walk("l", shape, *reads, elem=elem)
            m = behind([fuse_elementwise_ops], p, "m", "l")
            assert len(walks(m)) == (rounds if elem == "f32" else 1), m


@_case
def fusion_respects_scratchpad_capacity():
    """Fails if fusion makes two outputs live at once that exceed the scratchpad; unfused, the consumer can reuse the
    buffer of its operand."""
    most = machine.subtarget().spad_budget // 8
    for cols, made_in in ((most, 1), (most + 1, 2)):
        shape = (machine.VECTORLANE_SIZE, cols)
        p = Program(x=shape)
        p.walk("m", shape, NEG, "x")
        p.walk("l", shape, NEG, "m")
        m = behind([fuse_elementwise_ops], p, "m", "l")
        assert len(walks(m)) == made_in, m


def _loop_of_dots(last):
    """A dot accumulated over two steps of 128 rows of B and A's columns, the tensors of which end at `last`."""
    transfer = ('"pytorchsim.transfer"(%{0}, %at, %t{0}, %c0, %c0, %c0, %left) <{{async = true, bounded_dims = [{1}], '
                "direction = #pytorchsim<direction load>, dram_arg = {2} : i64, dram_strides = [{3}], pad = 0 : i64, "
                "operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}}> : (memref<65536xf32>, index, "
                "tensor<128x128xf32>, index, index, index, index) -> tensor<128x128xf32>")
    maps = ", ".join(f"affine_map<(d0, d1, d2) -> ({m})>" for m in ("d2, d0", "d1, d2", "d1, d0"))
    return f"""func.func @f(%a: memref<65536xf32>, %b: memref<65536xf32>, %acc: tensor<128x128xf32>) -> tensor<128x128xf32> {{
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %end = arith.constant {last} : index
  %r = scf.for %at = %c0 to %c256 step %c128 iter_args(%sum = %acc) -> (tensor<128x128xf32>) {{
    %rest = arith.subi %end, %at : index
    %left = arith.minsi %rest, %c128 : index
    %ta = bufferization.alloc_tensor() : tensor<128x128xf32>
    %x = {transfer.format("a", 0, 0, "1, 256")}
    %tb = bufferization.alloc_tensor() : tensor<128x128xf32>
    %y = {transfer.format("b", 1, 1, "256, 1")}
    %d = "pytorchsim.dot"(%x, %y, %sum) <{{indexing_maps = [{maps}]}}> : (tensor<128x128xf32>, tensor<128x128xf32>, \
tensor<128x128xf32>) -> tensor<128x128xf32>
    scf.yield %d : tensor<128x128xf32>
  }}
  return %r : tensor<128x128xf32>
}}""".replace("\\\n", "")


@_case
def loop_around_a_dot_is_peeled_where_it_ends_short():
    """Breaks if the last iteration of a loop, which reads less of its tiles, stays in the loop, where the tiles are of
    no constant size, if a loop that reads whole tiles to its end is peeled, or if the last dot is not CARRIED."""
    for last, dots in ((200, 2), (256, 1)):
        m = ir.Module.parse(_loop_of_dots(last))
        fuse_elementwise_ops._peel_last_iterations([o for o in walk(m.operation) if o.name == "func.func"][0])
        assert m.operation.verify()
        marks = [CARRIED in o.attributes for o in walk(m.operation) if o.name == "pytorchsim.dot"]
        assert marks == [False, True][:dots], (last, str(m))


CASES = [elementwise_consumers_are_fused_in_use_order,
         reduction_with_unbounded_dim_is_not_fused,
         conditional_reduction_is_not_fused_with_shared_producer,
         reduction_over_trailing_dims_is_fused_into_its_producer,
         sibling_reductions_over_equal_dims_are_fused,
         reduction_in_the_lanes_is_fused_into_a_producer_with_another_reader,
         readers_over_dims_in_another_order_are_fused,
         reduction_of_parts_of_the_lanes_is_not_fused,
         materialized_cast_is_not_duplicated,
         cast_is_fused_into_its_producer,
         outputs_of_equal_type_are_fused,
         ops_that_read_one_tile_are_fused,
         readers_of_a_product_are_not_fused,
         contiguous_and_row_wise_loops_are_not_fused,
         fusion_respects_scratchpad_capacity,
         loop_around_a_dot_is_peeled_where_it_ends_short]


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
