"""pytorchsim-bufferize keeps what loops and branches yield: each function here is run on numbers before the pass and
after it, where every value is a buffer that an op writes in place, and holds no more buffers than it needs.
    python3 tests/passes/yielded_tiles_cases.py        exit 0 iff every case holds"""
import itertools
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
import numpy as np  # noqa: E402
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import bufferize  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import indexing_maps, operand_segments, walk  # noqa: E402

N, ROWS = 4, 32
T, HALF, DRAM = f"tensor<{N}xf32>", f"tensor<{N // 2}xf32>", f"memref<{ROWS * N}xf32>"
SQUARE = f"tensor<{N // 2}x{N // 2}xf32>"
ID = "affine_map<(d0) -> (d0)>"


# --- the functions, as text ---------------------------------------------------------------------------------------

def _transfer(kind, tile, row, name=""):
    """Row `row` (an index value) of the input loaded into `tile`, or `tile` stored to that row of the output."""
    arg = {"load": "%x", "store": "%y"}[kind]
    return (f'{name}"pytorchsim.transfer"({arg}, {row}, {tile}, %c0, %c0) <{{async = true, direction = '
            f'#pytorchsim<direction {kind}>, dram_arg = {int(kind == "store")} : i64, dram_strides = [1], '
            f"operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}> : ({DRAM}, index, {T}, index, index) "
            f"-> {T if kind == 'load' else '()'}\n")


def _load(name, row):
    """`name`: row `row`, a number or an index value, of the input."""
    at = f"%at_{name[1:]}"
    made = (f"{at} = arith.constant {row * N} : index\n" if isinstance(row, int)
            else f"{at} = arith.muli {row}, %cN : index\n")
    return made + f"%in_{name[1:]} = tensor.empty() : {T}\n" + _transfer("load", f"%in_{name[1:]}", at, f"{name} = ")


def _store(value, row):
    return f"%to_{row} = arith.constant {row * N} : index\n" + _transfer("store", value, f"%to_{row}")


def _each(name, a, b=None, scale=0.5, into=None, over=None):
    """`name` = `scale` * `a` + `b` (or + 1), each element by itself; + what the tile `into` holds, and in it, or in
    the tile `over`, whatever that holds."""
    k, ins = name[1:], [a] + ([b] if b else [])
    out = into or over or f"%e_{k}"
    return ((f"{out} = tensor.empty() : {T}\n" if not into and not over else "")
            + f"{name} = linalg.generic {{indexing_maps = [{', '.join([ID] * (len(ins) + 1))}], iterator_types = "
            f'["parallel"]}} ins({", ".join(ins)} : {", ".join([T] * len(ins))}) outs({out} : {T}) {{\n'
            f"^bb0(%lhs: f32{', %rhs: f32' if b else ''}, %old: f32):\n%scale = arith.constant {scale} : f32\n"
            f"%part = arith.mulf %lhs, %scale : f32\n"
            f"%new = arith.addf %part, {'%old' if into else '%rhs' if b else '%one'} : f32\n"
            f"linalg.yield %new : f32\n}} -> {T}\n")


def _fill(name, over=None, ty=T):
    """`name`: ones, in the tile `over` or in one of its own."""
    out = over or f"%e_{name[1:]}"
    return ((f"{out} = tensor.empty() : {ty}\n" if not over else "")
            + f'{name} = linalg.generic {{indexing_maps = [{ID}], iterator_types = ["parallel"]}} outs({out} : {ty}) '
            f"{{\n^bb0(%old: f32):\nlinalg.yield %one : f32\n}} -> {ty}\n")


def _both(names, a, tiles, held=("%old", "%was")):
    """`names`: what each of the two `tiles` holds, or `held` in its place, + `a` and + 1, made there by one op."""
    k = names[0][1:]
    return (f'%v_{k}:2 = linalg.generic {{indexing_maps = [{ID}, {ID}, {ID}], iterator_types = ["parallel"]}} '
            f"ins({a} : {T}) outs({', '.join(tiles)} : {T}, {T}) {{\n^bb0(%lhs: f32, %old: f32, %was: f32):\n"
            f"%new = arith.addf {held[0]}, %lhs : f32\n%more = arith.addf {held[1]}, %one : f32\n"
            f"linalg.yield %new, %more : f32, f32\n}} -> ({T}, {T})\n" + _named(names, f"%v_{k}"))


def _in_one(text, *values, undefined="tensor.empty()"):
    """`text` with one undefined tile, %e, that each op or load which makes one of `values` takes for its own."""
    for v in values:
        text, n = re.subn(rf"%(in|e)_{v[1:]} = tensor.empty\(\) : {re.escape(T)}\n", "", text)
        assert n == 1, v
        text = re.sub(rf"%(in|e)_{v[1:]}\b", "%e", text)
    return f"%e = {undefined} : {T}\n" + text


def _cut(name, tile, at):
    """`name`: the half of `tile` that begins at `at`."""
    return f"{name} = tensor.extract_slice {tile}[{at}] [{N // 2}] [1] : {T} to {HALF}\n"


def _cut_first(name, half):
    """`name`: the first element of `half`, taken as a column."""
    column = f"tensor<{N // 2}x1xf32>"
    return (f"%q_{name[1:]} = tensor.expand_shape {half} [[0, 1]] output_shape [{N // 2}, 1] : {HALF} into {column}\n"
            f"{name} = tensor.extract_slice %q_{name[1:]}[0, 0] [1, 1] [1, 1] : {column} to tensor<1xf32>\n")


def _put(name, part, tile, at, size=N // 2):
    return f"{name} = tensor.insert_slice {part} into {tile}[{at}] [{size}] [1] : tensor<{size}xf32> into {T}\n"


def _half(name, trip, ahead=0):
    """`name`: where the first half of a tile begins in the even trips, the second in the odd ones, or, `ahead` = 1, the
    other of the two."""
    k = name[1:]
    return (f"%s_{k} = arith.addi {trip}, %c{ahead} : index\n%r_{k} = arith.remsi %s_{k}, %c2 : index\n"
            f"%k_{k} = arith.constant {N // 2} : index\n{name} = arith.muli %r_{k}, %k_{k} : index\n")


def _column(name, tile):
    """`name` = `tile` + 1, made as one column by an op of one loop."""
    k, column, at = name[1:], f"tensor<{N}x1xf32>", "affine_map<(d0) -> (d0, 0)>"
    return (f"%q_{k} = tensor.expand_shape {tile} [[0, 1]] output_shape [{N}, 1] : {T} into {column}\n"
            f"%e_{k} = tensor.empty() : {column}\n%v_{k} = linalg.generic {{indexing_maps = [{at}, {at}], "
            f'iterator_types = ["parallel"]}} ins(%q_{k} : {column}) outs(%e_{k} : {column}) {{\n'
            f"^bb0(%lhs: f32, %old: f32):\n%new = arith.addf %lhs, %one : f32\nlinalg.yield %new : f32\n}} -> "
            f"{column}\n{name} = tensor.collapse_shape %v_{k} [[0, 1]] : {column} into {T}\n")


def _square(name, tile, order="d0, d1", added="%one", into=None):
    """`name` = `tile` + `added`, made in a shape of two axes whose elements the op takes in `order`, and leaves in
    that or in `into`; %at: its outer loop."""
    k, maps = name[1:], ", ".join(f"affine_map<(d0, d1) -> ({m})>" for m in (order, into or order))
    at = ("%n = linalg.index 0 : index\n%i32 = arith.index_cast %n : index to i32\n"
          "%at = arith.sitofp %i32 : i32 to f32\n") if added == "%at" else ""
    return (f"%q_{k} = tensor.expand_shape {tile} [[0, 1]] output_shape [{N // 2}, {N // 2}] : {T} into {SQUARE}\n"
            f"%e_{k} = tensor.empty() : {SQUARE}\n%v_{k} = linalg.generic {{indexing_maps = [{maps}], "
            f'iterator_types = ["parallel", "parallel"]}} ins(%q_{k} : {SQUARE}) outs(%e_{k} : {SQUARE}) {{\n'
            f"^bb0(%lhs: f32, %old: f32):\n{at}%new = arith.addf %lhs, {added} : f32\n"
            f"linalg.yield %new : f32\n}} -> {SQUARE}"
            f"\n{name} = tensor.collapse_shape %v_{k} [[0, 1]] : {SQUARE} into {T}\n")


def _square_and_sums(name, sums, tile):
    """`name` = `tile` + 1, and `sums` = the sums of its two rows + 1, by one op."""
    k, whole, rows = name[1:], *(f"affine_map<(d0, d1) -> ({m})>" for m in ("d0, d1", "d0"))
    return (f"%q_{k} = tensor.expand_shape {tile} [[0, 1]] output_shape [{N // 2}, {N // 2}] : {T} into {SQUARE}\n"
            f"%e_{k} = tensor.empty() : {SQUARE}\n" + _fill(f"%f_{k}", ty=HALF)
            + f"%v_{k}:2 = linalg.generic {{indexing_maps = [{whole}, {whole}, {rows}], iterator_types = "
            f'["parallel", "reduction"]}} ins(%q_{k} : {SQUARE}) '
            f"outs(%e_{k}, %f_{k} : {SQUARE}, {HALF}) {{\n^bb0(%lhs: f32, %old: f32, %sum: f32):\n"
            f"%new = arith.addf %lhs, %one : f32\n%more = arith.addf %sum, %lhs : f32\n"
            f"linalg.yield %new, %more : f32, f32\n}} -> ({SQUARE}, {HALF})\n{name} = tensor.collapse_shape %v_{k}#0 "
            f"[[0, 1]] : {SQUARE} into {T}\n{sums} = tensor.cast %v_{k}#1 : {HALF} to {HALF}\n")


def _for(results, trips, args, inits, body, yields):
    """A loop of `trips` over the tiles `args`; its trip is %i_<the first result's name>."""
    n, k = len(args), results[0][1:]
    return (f"%n_{k} = arith.constant {trips} : index\n%l_{k}:{n} = scf.for %i_{k} = %c0 to %n_{k} step %c1 iter_args("
            + ", ".join(f"{a} = {i}" for a, i in zip(args, inits)) + f") -> ({', '.join([T] * n)}) {{\n{body}"
            f"scf.yield {', '.join(yields)} : {', '.join([T] * n)}\n}}\n" + _named(results, f"%l_{k}"))


def _while(results, trips, args, inits, body, yields):
    """The same loop as an scf.while that counts the trips itself."""
    n, k = len(args), results[0][1:]
    types, carried = ", ".join([T] * n + ["index"]), [f"%b{j}_{k}" for j in range(n)]
    return (f"%n_{k} = arith.constant {trips} : index\n%l_{k}:{n + 1} = scf.while ("
            + ", ".join(f"{c} = {i}" for c, i in zip(carried + [f"%j_{k}"], list(inits) + ["%c0"]))
            + f") : ({types}) -> ({types}) {{\n%more_{k} = arith.cmpi slt, %j_{k}, %n_{k} : index\n"
            f"scf.condition(%more_{k}) {', '.join(carried + [f'%j_{k}'])} : {types}\n}} do {{\n^bb0("
            + ", ".join([f"{a}: {T}" for a in args] + [f"%i_{k}: index"]) + f"):\n{body}"
            f"%next_{k} = arith.addi %i_{k}, %c1 : index\n"
            f"scf.yield {', '.join(list(yields) + [f'%next_{k}'])} : {types}\n}}\n" + _named(results, f"%l_{k}"))


def _if(results, trip, then, yields, other, others):
    """One arm in the even trips of `trip`, the other in the odd ones."""
    n, k = len(results), results[0][1:]
    types = ", ".join([T] * n)
    return (f"%r_{k} = arith.remsi {trip}, %c2 : index\n%even_{k} = arith.cmpi eq, %r_{k}, %c0 : index\n"
            f"%l_{k}:{n} = scf.if %even_{k} -> ({types}) {{\n{then}scf.yield {', '.join(yields)} : {types}\n"
            f"}} else {{\n{other}scf.yield {', '.join(others)} : {types}\n}}\n" + _named(results, f"%l_{k}"))


def _named(results, op):
    """Each result of `op` by a name of its own; the fold ahead of the pass's steps takes the casts away."""
    return "".join(f"{r} = tensor.cast {op}#{k} : {T} to {T}\n" for k, r in enumerate(results))


def _func(body, out):
    """`body`, and then each tile of `out` stored to a row of the output."""
    consts = "".join(f"%c{k} = arith.constant {k} : index\n" for k in range(3))
    return (f"func.func @f(%x: {DRAM}, %y: {DRAM}) {{\n{consts}%cN = arith.constant {N} : index\n"
            f"%one = arith.constant 1.0 : f32\n{body}" + "".join(_store(v, k) for k, v in enumerate(out))
            + "return\n}\n")


# --- their values --------------------------------------------------------------------------------------------------

def _values(m):
    """What the function leaves in the output: a tensor is a value of its own, a memref the memory it stands for,
    which holds no number until one is written."""
    f = next(o for o in walk(m.operation) if o.name == "func.func")
    block = f.regions[0].blocks[0]
    x, y = np.arange(ROWS * N, dtype=np.float32) % 23 - 11, np.zeros(ROWS * N, np.float32)
    _run(block, [x, y], {ir.StringAttr(o.attributes["sym_name"]).value: np.array(ir.DenseElementsAttr(
        o.attributes["initial_value"])) for o in walk(m.operation) if o.name == "memref.global"})
    return y


BINARY = {"arith.addf": np.add, "arith.mulf": np.multiply, "arith.addi": np.add, "arith.muli": np.multiply,
          "arith.remsi": np.remainder}


def _run(block, args, env):
    """The operands of the terminator of `block` after its ops, `env`: the values around it."""
    env = {**env, **dict(zip(block.arguments, args))}
    for op in [o.operation for o in block.operations]:
        v, name = [env[o] for o in op.operands], op.name
        if name in ("scf.yield", "scf.condition", "linalg.yield", "func.return"):
            return v
        env.update(zip(op.results, _results(op, name, v, env)))


def _results(op, name, v, env):
    bodies = [r.blocks[0] for r in op.regions if len(r.blocks)]
    if name == "memref.get_global":
        return [env[ir.FlatSymbolRefAttr(op.attributes["name"]).value]]
    if name == "arith.constant":
        a = op.attributes["value"]
        if isinstance(op.results[0].type, ir.RankedTensorType):
            return [np.array(ir.DenseElementsAttr(a))]
        return [ir.FloatAttr(a).value if isinstance(op.results[0].type, ir.F32Type) else ir.IntegerAttr(a).value]
    if name in BINARY:
        return [BINARY[name](*v)]
    if name == "arith.cmpi":
        return [v[0] == v[1] if ir.IntegerAttr(op.attributes["predicate"]).value == 0 else v[0] < v[1]]
    if name == "arith.cmpf":
        return [v[0] > v[1]]
    if name in ("tensor.extract", "memref.load"):
        return [v[0][tuple(v[1:])]]
    if name in ("tensor.empty", "ub.poison", "bufferization.alloc_tensor", "memref.alloc"):
        return [v[0].copy() if v else np.full(ir.ShapedType(op.results[0].type).shape, np.nan, np.float32)]
    if name in ("tensor.cast", "memref.cast", "arith.index_cast", "arith.sitofp"):
        return v[:1]
    if name == "linalg.index":
        return [env["place"][ir.IntegerAttr(op.attributes["dim"]).value]]
    if name in ("tensor.expand_shape", "tensor.collapse_shape", "memref.expand_shape", "memref.collapse_shape"):
        return [v[0].reshape(ir.ShapedType(op.results[0].type).shape)]
    if name in ("tensor.extract_slice", "tensor.insert_slice", "memref.subview"):
        first, size = [ir.DenseI64ArrayAttr(op.attributes[k]) for k in ("static_offsets", "static_sizes")]
        part = tuple(slice(k, k + n) for k, n in zip(
            [v[-1] if k == ir.ShapedType.get_dynamic_stride_or_offset() else k for k in first], size))
        if name != "tensor.insert_slice":
            half = v[0][part].reshape(ir.ShapedType(op.results[0].type).shape)
            return [half.copy() if name == "tensor.extract_slice" else half]
        out = v[1].copy()
        out[part] = v[0]
        return [out]
    if name == "scf.if":
        return _run(bodies[0], [], env) if v[0] else _run(bodies[1], [], env) if len(bodies) > 1 else []
    if name == "scf.for":
        tiles = v[3:]
        for i in range(v[0], v[1], v[2]):
            tiles = _run(bodies[0], [i, *tiles], env)
        return tiles
    if name == "scf.while":
        while True:
            more, *v = _run(bodies[0], v, env)
            if not more:
                return v
            v = _run(bodies[1], v, env)
    if name == "memref.dealloc":
        v[0][...] = np.nan
        return []
    if name == "memref.copy":
        v[1][...] = v[0]
        return []
    if name == "pytorchsim.transfer":
        at = slice(v[1], v[1] + N)
        if "load" in str(op.attributes["direction"]):
            out = v[2].copy() if op.results else v[2]
            out[:] = v[0][at]
            return [out] if op.results else []
        v[0][at] = v[2]
        return []
    assert name == "linalg.generic", name
    n_in, maps = operand_segments(op)[0], [[ir.AffineDimExpr(e).position if isinstance(e, ir.AffineDimExpr) else None
                                            for e in m.results] for m in indexing_maps(op)]
    v = v[:n_in] + [out.copy() if op.results else out for out in v[n_in:]]
    size = {d: n for a, m in zip(v, maps) for d, n in zip(m, a.shape) if d is not None}
    for place in itertools.product(*(range(size[d]) for d in sorted(size))):
        spots = [tuple(0 if d is None else place[d] for d in m) for m in maps]
        new = _run(bodies[0], [a[s] for a, s in zip(v, spots)], {**env, "place": place})
        for out, s, n in zip(v[n_in:], spots[n_in:], new):
            out[s] = n
    return v[n_in:] if op.results else []


def _is_copy(o):
    body = o.regions[0].blocks[0].operations if o.name == "linalg.generic" else []
    return len(body) == 1 and isinstance(body[0].operands[0], ir.BlockArgument)


def _check(text, buffers=None, copies=None):
    """The function's values are the same behind the pass, and it holds `buffers` buffers and `copies` copies."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(text)
        before = _values(m)
        bufferize.run(m)
        assert m.operation.verify()
        assert not np.isnan(before).any() and np.array_equal(_values(m), before), f"{before}\n{_values(m)}"
        chosen = [o.name for o in walk(m.operation) if o.name.startswith(("scf.", "arith."))
                  and any(isinstance(r.type, ir.MemRefType) for r in o.results)]
        assert not chosen, f"a buffer known only as the program runs: {chosen}"
        got = [sum(map(kind, walk(m.operation))) for kind in (lambda o: o.name == "memref.alloc", _is_copy)]
        assert all(n in (None, g) for n, g in zip((buffers, copies), got)), f"{got[0]} buffers, {got[1]} copies"
        return got


# --- the cases -----------------------------------------------------------------------------------------------------

LOOPS = (_for, _while)


def _check_over_two(loop, body, yields, buffers=None, copies=None, trips=3):
    """A `loop` over two loaded tiles, %a and %b, both stored behind it."""
    text = _load("%a0", 1) + _load("%b0", 2) + loop(["%t", "%u"], trips, ["%a", "%b"], ["%a0", "%b0"], body, yields)
    _check(_func(text, ["%t", "%u"]), buffers, copies)


def a_tile_read_and_then_loaded_anew_takes_no_other():
    for loop in LOOPS:
        _check_over_two(loop, _each("%a1", "%b", "%a") + _load("%b1", "%i_t"), ["%a1", "%b1"], 2)


def a_tile_loaded_before_the_last_read_of_the_one_before_is_copied():
    for loop in LOOPS:
        _check_over_two(loop, _load("%b1", "%i_t") + _each("%a1", "%b", "%a"), ["%a1", "%b1"], 3)


def one_value_yielded_twice_is_in_two_buffers():
    for loop in LOOPS:
        _check_over_two(loop, _each("%c", "%a", "%b") + _load("%d", "%i_t"), ["%d", "%d"], 2)


def tiles_swapped_each_trip_take_one_more():
    for loop, n in itertools.product(LOOPS, (2, 3)):
        given, args, out = [[f"%{name}{k}" for k in range(n)] for name in ("in", "a", "t")]
        loads = "".join(_load(v, k + 1) for k, v in enumerate(given))
        _check(_func(loads + loop(out, 4, args, given, "", args[1:] + args[:1]), out), n + 1)


def loops_that_start_from_one_undefined_tile_have_one_each():
    """What is loaded into that tile as well, and never read, is in neither of theirs, and none copies what a reshape of
    that tile holds."""
    empty = f"%q = tensor.empty() : {SQUARE}\n%e = tensor.collapse_shape %q [[0, 1]] : {SQUARE} into {T}\n"
    for loop in LOOPS:
        body = _load("%a1", "%i_t") + _each("%b1", "%a1") + _load("%w", 7)
        text = loop(["%t", "%u"], 3, ["%a", "%b"], ["%e", "%e"], body, ["%a1", "%b1"])
        _check(_func(_in_one(text, "%w"), ["%t", "%u"]), 3)
        text = "".join(loop([t], 3, [f"%a_{t[1:]}"], ["%e"], _each(f"%b_{t[1:]}", "%g"), [f"%b_{t[1:]}"])
                       for t in ("%t", "%u"))
        _check(_func(_load("%g", 1) + empty + text, ["%t", "%u"]), 3, 0)


def what_ops_make_in_one_undefined_tile_is_in_one_buffer():
    """Unless a transfer moves it, or what is then written over it: the next op to write there would wait for that. The
    last op here writes over nothing: it reads in another order than its tile's axes, so it has a tile of its own."""
    for made, first, buffers in ((_each("%v", "%a"), "%v", 3), (_each("%v", "%a") + _store("%v", 3), "%v", 4),
                                 (_each("%u", "%a") + _each("%v", "%a", into="%u") + _store("%v", 3), "%u", 4),
                                 (_load("%v", 5), "%v", 4),
                                 (_each("%u", "%a") + _square("%v", "%u", "d1, d0") + _store("%v", 3), "%u", 4)):
        body = (_load("%a", 1) + _load("%s", 2) + made + _each("%s1", "%v", into="%s")
                + _each("%w", "%a", scale=2.0) + _each("%s2", "%w", into="%s1"))
        _check(_func(_in_one(body, first, "%w"), ["%s2", "%a"]), buffers)


def an_inner_loop_goes_on_in_the_outer_ones_tiles():
    for outer, inner in itertools.product(LOOPS, LOOPS):
        deep = _each("%b2", "%a1", "%b1") + _load("%a2", "%i_c")
        body = (inner(["%c", "%d"], 2, ["%a1", "%b1"], ["%a", "%b"], deep, ["%a2", "%b2"])
                + _each("%b3", "%c", "%d") + _each("%a3", "%b3"))
        _check_over_two(outer, body, ["%a3", "%b3"], 2, trips=2)


def a_loop_that_starts_over_in_each_trip_copies_its_start_once():
    """The copy is made in the tile the outer loop carries: there what the inner one yields has to end."""
    for outer, inner in itertools.product(LOOPS, LOOPS):
        body = inner(["%c"], 2, ["%b"], ["%s"], _each("%b1", "%b", "%g"), ["%b1"])
        _check(_func(_load("%s", 1) + _load("%g", 2) + f"%e = tensor.empty() : {T}\n"
                     + outer(["%t"], 3, ["%a"], ["%e"], body, ["%c"]), ["%t"]), 3, 1)


def a_branch_that_yields_one_value_twice_leaves_it_in_two_buffers():
    for loop in LOOPS:
        body = (_if(["%c", "%d"], "%i_t", _each("%v", "%b"), ["%v", "%v"], "", ["%a", "%b"])
                + _for(["%g"], 2, ["%b1"], ["%d"], _each("%b2", "%b1"), ["%b2"]))
        _check_over_two(loop, body, ["%c", "%g"], 2)


def a_tile_a_branch_updates_is_not_an_empty_one_behind_it():
    """The inner loop starts from the tile an arm filled, not from what a tile yielded elsewhere held before."""
    body = (_if(["%c"], "%i_t", _each("%v", "%b"), ["%v"], _each("%w", "%a"), ["%w"])
            + _for(["%g"], 2, ["%b1"], ["%c"], _each("%b2", "%b1"), ["%b2"]) + _each("%k", "%c", "%a"))
    _check_over_two(_for, body, ["%k", "%g"])


def a_tile_whose_last_value_stays_inside_a_branch_is_loaded_anew():
    """The load cannot take that value: it takes the tile itself."""
    for loop in LOOPS:
        deep = (_if(["%g", "%h"], "%i_t", _load("%p", "%i_t") + _each("%q", "%b"), ["%q", "%p"], "", ["%a", "%b"])
                + _each("%w", "%g", "%h"))
        body = _if(["%c"], "%i_t", deep, ["%w"], "", ["%a"]) + _load("%b1", "%i_t")
        _check_over_two(loop, body, ["%c", "%b1"], 3)


def a_tile_a_branch_was_copied_into_is_loaded_anew():
    """The load needs nothing of what the copy left there, or one-shot-bufferize would refuse the copy."""
    for loop in LOOPS:
        body = _if(["%c"], "%i_t", _each("%v", "%a", into="%a"), ["%v"], "", ["%b"]) + _each("%b1", "%c")
        _check_over_two(loop, body + _load("%a1", "%i_t"), ["%a1", "%b1"], 2)


def an_arm_yields_a_tile_as_it_was_before_an_op_ahead_wrote_over_it():
    for loop in LOOPS:
        body = (_each("%v", "%a", into="%b") + _if(["%c"], "%i_t", _each("%w", "%v", into="%v"), ["%w"], "", ["%b"])
                + _each("%a1", "%c") + _load("%b1", "%i_t"))
        _check_over_two(loop, body, ["%a1", "%b1"], 3)


def a_tile_one_arm_alone_loads_is_the_loop_s():
    for loop in LOOPS:
        body = _each("%b1", "%b", "%a") + _if(["%c"], "%i_t", _load("%v", "%i_t"), ["%v"], "", ["%a"])
        _check_over_two(loop, body, ["%c", "%b1"], 2, 0)


def a_tile_one_arm_goes_on_from_and_the_other_hands_on_keeps_its_value():
    """A second branch, on the same trips, yields what the first one left or one new value as both tiles."""
    for loop in LOOPS:
        deep = _each("%q", "%b") + _for(["%p"], 2, ["%m"], ["%v"], _each("%u", "%q", into="%m"), ["%u"])
        body = (_each("%v", "%a") + _if(["%c", "%d"], "%i_t", deep, ["%p", "%q"], "", ["%v", "%b"])
                + _if(["%g", "%h"], "%i_t", "", ["%c", "%d"], _each("%z", "%d", scale=-1.0), ["%z", "%z"]))
        _check_over_two(loop, body, ["%g", "%h"], 2)


def a_tile_a_branch_hands_on_to_the_next_one_is_still_the_loop_s():
    """The first one updates it in place or loads it anew, and the second one yields it as the other tile."""
    for loop in LOOPS:
        body = (_if(["%c"], "%i_t", _load("%v", "%i_t"), ["%v"], _each("%w", "%a", into="%a"), ["%w"])
                + _if(["%d", "%g"], "%i_t", _load("%p", "%i_t") + _each("%q", "%b"), ["%p", "%q"], "", ["%b", "%c"])
                + _each("%b1", "%g", "%d"))
        _check_over_two(loop, body, ["%d", "%b1"], 3, 2)


def many_branches_in_a_loop_are_settled_in_seconds():
    """The work does not double with each of them. One arm writes, in turns the first and the second: an op, or a loop,
    which one-shot-bufferize looks through twice."""
    def branch(k, inner):
        made = (inner([f"%w{k}"], 2, [f"%p{k}"], [f"%v{k}"], _each(f"%q{k}", f"%p{k}"), [f"%q{k}"]) if inner else
                _each(f"%w{k}", f"%v{k}"))
        arms = [(made, [f"%w{k}"]), ("", [f"%v{k}"])]
        return _if([f"%v{k + 1}"], "%i_t", *arms[k % 2], *arms[k % 2 - 1])

    for loop, (inner, few) in itertools.product(LOOPS, ((None, 12), (_for, 7), (_while, 7))):
        spent = []
        for n in (few, 2 * few):
            text = loop(["%t"], 3, ["%v0"], ["%a"], "".join(branch(k, inner) for k in range(n)), [f"%v{n}"])
            begin = time.process_time()
            _check(_func(_load("%a", 1) + text, ["%t"]), 1, 0)
            spent.append(time.process_time() - begin)
        assert spent[1] < 40 * spent[0], f"{spent} s for {few} and {n} branches"


def a_loop_in_an_arm_goes_on_in_the_tile():
    """In one arm or in both."""
    for loop, inner in itertools.product(LOOPS, LOOPS):
        there, back = (inner([f"%{k}"], 2, [f"%p_{k}"], ["%a"], _each(f"%q_{k}", f"%p_{k}", scale=scale), [f"%q_{k}"])
                       for k, scale in (("v", 0.5), ("w", -1.0)))
        for then, yields, other, others in ((there, "%v", "", "%a"), ("", "%a", back, "%w"), (there, "%v", back, "%w")):
            body = _if(["%a1"], "%i_t", then, [yields], other, [others])
            _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], body, ["%a1"]), ["%t"]), 1, 0)


def a_window_of_a_tile_is_updated_where_it_is():
    for loop in LOOPS:
        body = _cut("%p", "%a", 0) + _each("%q", "%p").replace(T, HALF) + _put("%a1", "%q", "%a", 0)
        _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], body, ["%a1"]), ["%t"]), 1)


def a_part_of_a_tile_moved_to_another_place_of_it_goes_through_another():
    for loop, at in itertools.product(LOOPS, (0, 1)):
        body = _cut("%p", "%a", at) + _put("%a1", "%p", "%a", N // 2)
        _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], body, ["%a1"]), ["%t"]), 2)


def a_tile_read_in_another_order_than_written_is_read_from_another():
    """So is one whose op has no loop for an axis of it: one-shot-bufferize lets no such op write where it reads."""
    for loop, body in itertools.product(LOOPS, (_square("%a1", "%a", "d1, d0", into="d0, d1"), _column("%a1", "%a"))):
        _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], body, ["%a1"]), ["%t"]), 2)


def an_op_makes_two_values_in_two_tiles():
    """Also where it takes one tile twice, and where that holds nothing."""
    for loop in LOOPS:
        _check_over_two(loop, _both(["%a1", "%b1"], "%b", ["%a", "%a"]), ["%a1", "%b1"], 3)
        body = f"%e = tensor.empty() : {T}\n" + _both(["%u", "%v"], "%b", ["%e", "%e"], held=["%lhs"] * 2)
        _check_over_two(loop, body + _each("%a1", "%u", "%a") + _each("%b1", "%v", "%b"), ["%a1", "%b1"], 4)


def one_window_of_a_tile_is_added_to_another():
    """The op reads and writes one buffer, and not one place of it, also where the trip tells the places, or where they
    are one place of each window."""
    for loop, (places, at, to) in itertools.product(LOOPS, (("", 0, N // 2), (
            _half("%at", "%i_t") + _half("%to", "%i_t", 1), "%at", "%to"))):
        halves = places + _load("%b", "%i_t") + _cut("%p", "%b", at) + _cut("%q", "%b", to)
        for body in (_each("%r", "%q", into="%p").replace(T, HALF) + _put("%a1", "%r", "%a", 0),
                     _cut_first("%u", "%p") + _cut_first("%v", "%q")
                     + _each("%r", "%v", into="%u").replace(T, "tensor<1xf32>") + _put("%a1", "%r", "%a", 0, 1)):
            _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], halves + body, ["%a1"]), ["%t"]), 3)


def a_loaded_tile_yielded_through_an_op_that_copies_it_is_the_loop_s():
    copy = (f"%e_w = tensor.empty() : {T}\n%w = linalg.generic {{indexing_maps = [{ID}, {ID}], "
            f"iterator_types = [\"parallel\"]}} ins(%v : {T}) outs(%e_w : {T}) {{\n"
            f"^bb0(%lhs: f32, %old: f32):\nlinalg.yield %lhs : f32\n}} -> {T}\n")
    _check_over_two(_for, _load("%v", "%i_t") + _each("%a1", "%a", "%v") + copy, ["%a1", "%w"], 2)


def a_copy_of_a_tile_nothing_reads_after_it_is_that_tile():
    """The tile an op makes; a loaded one is copied."""
    copy = f"%w = bufferization.alloc_tensor() copy(%v) : {T}\n"
    for made, copies in ((_load("%a", 1) + _each("%v", "%a"), 0), (_load("%v", 1), 1)):
        _check(_func(made + copy + _each("%u", "%w"), ["%u"]), 2, copies)


def a_copy_holds_what_was_written_over_a_fill_in_another_shape():
    """The reshape the tile is written through stands ahead of the fill, which reshapes the same buffer."""
    body = _load("%a", 1) + _square("%b", "%a") + _store("%b", 3) + _fill("%f", over="%b") + _square("%c", "%f")
    _check(_func(body + _for(["%t"], 2, ["%d"], ["%c"], _each("%e", "%d"), ["%e"]), ["%c", "%t"]), 2)


def a_constant_is_not_written_over():
    _check(_func(f"%k = arith.constant dense<2.0> : {T}\n" + _each("%v", "%k"), ["%v"]), 1)


def a_tile_updated_in_another_shape_or_order_is_written_where_it_is_read():
    """One-shot-bufferize lets an op write over the very value it reads alone, and in the order of its axes: the op's
    loops are turned, and an op that asks which trip it is in gets the same answer."""
    for loop, order, added in itertools.product(LOOPS, ("d0, d1", "d1, d0"), ("%one", "%at")):
        body = _square("%b", "%a", order, added)
        _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], body, ["%b"]), ["%t"]), 1, 0)


def an_op_ahead_of_a_branch_that_reads_in_another_order_has_a_tile_of_its_own():
    """No tile yielded is made by that op where both arms make theirs anew: it need not write where it reads."""
    for loop in LOOPS:
        body = (_square("%v", "%a", "d1, d0")
                + _if(["%c"], "%i_t", _each("%w", "%v"), ["%w"], _load("%p", "%i_t"), ["%p"]))
        _check(_func(_load("%a0", 1) + loop(["%t"], 3, ["%a"], ["%a0"], body, ["%c"]), ["%t"]), 2, 0)


def an_op_that_adds_into_a_tile_in_another_order_writes_over_it():
    """It reads the tile where it writes it alone: one-shot-bufferize lets it, in any order."""
    maps = "affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1, d0)>"
    _check(_func(_load("%a", 1) + _load("%d", 2) + _cut("%h", "%d", "%c0")
                 + f"%q = tensor.expand_shape %a [[0, 1]] output_shape [{N // 2}, {N // 2}] : {T} into {SQUARE}\n"
                 f'%v = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel", "parallel"]}} '
                 f"ins(%h : {HALF}) outs(%q : {SQUARE}) {{\n^bb0(%lhs: f32, %old: f32):\n"
                 f"%new = arith.addf %old, %lhs : f32\nlinalg.yield %new : f32\n}} -> {SQUARE}\n"
                 f"%b = tensor.collapse_shape %v [[0, 1]] : {SQUARE} into {T}\n", ["%b"]), 2, 0)


def a_value_needed_behind_an_op_that_writes_over_a_tile_is_not_made_there():
    """Nor is what a branch yields left there."""
    for loop in LOOPS:
        body = _each("%b1", "%a") + _each("%d", "%b1", over="%b") + _each("%a1", "%d", "%b1")
        _check_over_two(loop, body, ["%a1", "%b1"], 3)
        body = (_if(["%c"], "%i_t", _each("%v", "%a", into="%b"), ["%v"], "", ["%b"])
                + _each("%b1", "%a", over="%b") + _each("%k", "%c", "%b1") + _each("%a1", "%k", "%a"))
        _check_over_two(loop, body, ["%a1", "%b1"], 3)


def a_loop_that_starts_from_nothing_is_not_made_in_a_tile_written_over():
    """Its start would be what the tile held before that."""
    for loop, inner in itertools.product(LOOPS, LOOPS):
        body = (_each("%v", "%b", into="%a") + _store("%v", 3) + f"%e_c = tensor.empty() : {T}\n"
                + inner(["%c"], 2, ["%g"], ["%e_c"], _each("%w", "%b"), ["%w"]))
        _check_over_two(loop, body, ["%c", "%b"], 3)


def a_branch_whose_arm_is_a_loop_that_starts_from_a_poison_has_one_tile():
    """Each arm runs once, by the sign of the row loaded."""
    for loop, row in itertools.product(LOOPS, (1, 4)):
        other = loop(["%d"], 2, ["%g"], ["%e"], _each("%w", "%a"), ["%w"])
        body = (f"%zero = arith.constant 0.0 : f32\n%first = tensor.extract %a[%c0] : {T}\n"
                f"%more = arith.cmpf ogt, %first, %zero : f32\n%c = scf.if %more -> ({T}) {{\n"
                + _each("%v", "%a", "%a") + f"scf.yield %v : {T}\n}} else {{\n{other}scf.yield %d : {T}\n}}\n"
                + _each("%t", "%c", "%a"))
        _check(_func(_load("%a", row) + f"%e = ub.poison : {T}\n" + body, ["%t"]), 2, 0)


def loops_that_start_from_one_poison_have_a_tile_each():
    """Behind one another, where the second goes on from what the first one made, and one in the other."""
    empty = _load("%a0", 1) + _load("%b", 2) + f"%e = ub.poison : {T}\n"
    for loop, other in itertools.product(LOOPS, LOOPS):
        text = (loop(["%t"], 2, ["%a"], ["%e"], _each("%a1", "%b"), ["%a1"])
                + other(["%u", "%v"], 3, ["%p", "%q"], ["%t", "%e"], _each("%q1", "%p") + _each("%p1", "%p", "%q1"),
                        ["%p1", "%q1"]))
        _check(_func(empty + text, ["%a0", "%u", "%v"]), 4, 0)
        for made, buffers in (("%c", 3), ("%k", 4)):
            body = (other(["%c"], 2, ["%g"], ["%e"], _each("%w", "%a", "%b"), ["%w"]) + _each("%k", "%c", "%b")
                    + _each("%a1", "%a", "%c"))
            text = loop(["%t", "%u"], 3, ["%a", "%d"], ["%a0", "%e"], body, ["%a1", made])
            _check(_func(empty + text, ["%t", "%u"]), buffers, 0)
        deep = _if(["%w"], "%i_k", _each("%v", "%p"), ["%v"], "", ["%p"])
        body = other(["%k"], 2, ["%g"], ["%e"], deep, ["%w"]) + _each("%a1", "%a", "%k")
        text = loop(["%t", "%u", "%v"], 3, ["%a", "%q", "%p"], ["%a0", "%e", "%b"], body, ["%a1", "%p", "%k"])
        _check(_func(empty + text, ["%t", "%u", "%v"]), 4, 3)


def a_tile_an_arm_only_reads_is_the_branch_s():
    """It holds what the other arm hands on, and what this one loads."""
    copy = f"%a1 = bufferization.alloc_tensor() copy(%c) : {T}\n"
    for loop in LOOPS:
        body = _if(["%c", "%d"], "%i_t", _load("%v", "%i_t"), ["%v", "%b"],
                   _load("%w", 5) + _square("%u", "%b"), ["%u", "%w"])
        _check_over_two(loop, body + copy, ["%a1", "%d"], 5, 3)


def an_op_in_a_loop_writes_over_the_tile_the_loop_started_from():
    """What the loop leaves is not in that tile when the op begins, and to write over it is not to read it."""
    for loop in LOOPS:
        _check_over_two(loop, _each("%a1", "%b0", over="%a0"), ["%a1", "%a"], 4)


def an_op_that_also_sums_the_rows_makes_its_tile_in_another():
    """One-shot-bufferize lets no op that has a reduction loop write where it reads."""
    for loop in LOOPS:
        body = _square_and_sums("%a1", "%s", "%a") + _put("%b1", "%s", "%b", 0)
        _check_over_two(loop, body, ["%a1", "%b1"], 4)


def a_branch_whose_arms_leave_a_value_in_one_tile_goes():
    """Also where one of them makes it there in another shape, or makes anew what is made ahead of the branch."""
    for loop in LOOPS:
        for tile, again in (("%b", "%v"), ("%b0", "%b0")):
            body = (_square("%v", tile) + _if(["%c"], "%i_t", "", ["%v"], _square("%w", again), ["%w"])
                    + _each("%a1", "%c", "%a"))
            _check_over_two(loop, body, ["%a1", "%b"], 3)


def a_tile_only_the_condition_of_a_while_reads_has_its_buffer():
    """The condition forwards one tile of the two it takes, and at another place."""
    body = (f"%zero = arith.constant 0.0 : f32\n%l = scf.while (%a = %a0, %s = %s0) : ({T}, {T}) -> {T} {{\n"
            f"%first = tensor.extract %a[%c0] : {T}\n%more = arith.cmpf ogt, %first, %zero : f32\n"
            f"scf.condition(%more) %s : {T}\n}} do {{\n^bb0(%b: {T}):\n" + _each("%a1", "%b", scale=-1.0)
            + _each("%b1", "%b") + f"scf.yield %a1, %b1 : {T}, {T}\n}}\n")
    _check(_func(_load("%a0", 4) + _load("%s0", 1) + body, ["%l"]), 2)


def a_tile_the_condition_of_a_while_makes_has_its_buffer():
    body = (f"%l:2 = scf.while (%j = %c0) : (index) -> (index, {T}) {{\n" + _load("%v", "%j")
            + f"%more = arith.cmpi slt, %j, %c2 : index\nscf.condition(%more) %j, %v : index, {T}\n}} do {{\n"
            f"^bb0(%i: index, %w: {T}):\n" + _each("%u", "%w") + _store("%u", 3)
            + "%next = arith.addi %i, %c1 : index\nscf.yield %next : index\n}\n")
    _check(_func(body, ["%l#1"]), 2)


def loops_made_at_random_keep_their_values():
    """In no more buffers and copies, all of them together, than are written here. Program 147 folds to a choice between
    two tiles, for which there is no rewrite."""
    held = [0, 0]
    for seed in [k for k in range(300) if k != 147]:
        text = _random(seed)
        try:
            held = [a + b for a, b in zip(held, _check(text))]
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"seed {seed}: {type(e).__name__}: {str(e)[:200]}\n{text}") from e
    assert held[0] <= 1458 and held[1] <= 726, f"{held[0]} buffers, {held[1]} copies"


def _random(seed):
    """Loops and branches, nested, over three tiles that are loaded, updated whole or in part, stored, copied, swapped
    and given to one another, some as they were before; some of the ops take one undefined tile, or a poison, and so do
    the loops that read nothing of what a tile held before."""
    r, count, starts = random.Random(seed), itertools.count(), {}
    tiles, older = [f"%s{k}" for k in range(3)], r.choice([0.0, 0.15, 0.4])

    def start(v):
        """The tile `v` is once a loop that never runs, or only hands tiles on, is gone."""
        return starts.get(v, v)

    def unread(inits, args, body, yields):
        """What a loop starts from: a poison for most of the `args` that its `body` and its `yields` do not name."""
        return [t if a in yields or re.search(rf"{a}\b", body) or r.random() < 0.2 else "%nothing"
                for t, a in zip(inits, args)]

    def block(now, seen, trips, depth):
        """Ops on the three tiles `now`; `seen`: what else an op may take."""
        text, seen = "", seen + now

        def pick():
            return r.choice(seen if r.random() < older else now)

        for _ in range(r.randint(1, 3)):
            kind = r.choice(["load", "each", "each", "into", "over", "fill", "square", "sums", "both", "part", "copy",
                             "store", "move"] + (["loop", "loop", "if", "if", "fresh"] if depth else []))
            k = next(count)
            v, a, made = f"%v{k}", pick(), [f"%v{k}"]
            if kind == "load":
                text += _load(v, r.choice(trips + [r.randrange(ROWS)]))
            elif kind in ("each", "into", "over"):
                text += _each(v, a, r.choice([pick(), pick(), None]), r.choice([0.5, 1.0, -1.0]),
                              **{kind: pick()} if kind != "each" else {})
            elif kind == "fill":
                text += _fill(v)
            elif kind == "square":
                text += _square(v, a, r.choice(["d0, d1", "d1, d0"]), r.choice(["%one", "%at"]),
                                r.choice([None, None, "d0, d1"]))
            elif kind == "sums":
                made.append(f"%u{k}")
                text += _square_and_sums(v, f"%h{k}", a) + _put(f"%u{k}", f"%h{k}", r.choice([v, pick()]), 0)
            elif kind == "both":
                made.append(f"%u{k}")
                text += _both(made, a, [pick(), pick()])
            elif kind == "part":
                at, to = r.choice([0, 0, N // 2, 1]), r.choice([0, N // 2])
                if trips and r.random() < 0.4:
                    at = f"%at{k}"
                    text += _half(at, r.choice(trips))
                part = r.choice([f"%p{k}", f"%q{k}"])
                text += (_cut(f"%p{k}", a, at) + _each(f"%q{k}", f"%p{k}").replace(T, HALF)
                         + _put(v, part, pick(), r.choice([at, to])))
            elif kind == "copy":
                text += f"{v} = bufferization.alloc_tensor() copy({a}) : {T}\n"
            elif kind == "store":
                made = []
                text += (f"%row{k} = arith.constant {r.randrange(4, ROWS) * N} : index\n"
                         + _transfer("store", a, f"%row{k}"))
            elif kind == "move":
                made = []
                now[:] = r.choice([now[1:] + now[:1], [now[1], now[0], now[2]], [now[0], now[0], now[2]],
                                   [a, now[1], now[2]]])
            elif kind == "fresh":
                text += (f"%e_v{k} = tensor.empty() : {T}\n" + r.choice(LOOPS)(
                    [v], r.randint(1, 3), [f"%a{k}"], [f"%e_v{k}"], _each(f"%w{k}", a, pick()), [f"%w{k}"]))
            elif kind == "loop":
                args, made = [f"%a{k}_{j}" for j in range(3)], [f"%v{k}_{j}" for j in range(3)]
                inits, inside, n = [r.choice([t, t, pick()]) for t in now], list(args), r.randint(0, 3)
                deep = block(inside, seen, trips + [f"%i_v{k}_0"], depth - 1)
                inits = unread(inits, args, deep, inside) if n else inits
                text += r.choice(LOOPS)(made, n, args, inits, deep, inside)
                for j, res in enumerate(made):
                    if not n or start(inside[j]) in args:
                        starts[res] = start(inits[args.index(start(inside[j])) if n else j])
                    elif inits[j] == "%nothing" and inside[j] in now + seen:
                        starts[res] = start(inside[j])
            elif trips:
                arms, given = [list(now), list(now)], [start(t) for t in now + seen]
                bodies = [block(arm, seen, trips, depth - 1) for arm in arms]
                # A choice between two tiles made ahead of the branch is no branch any more: one arm makes a new one.
                for j in [j for j in range(3) if start(arms[0][j]) in given and start(arms[1][j]) in given]:
                    n = r.randrange(2)
                    bodies[n] += _each(f"%w{k}_{j}", arms[n][j])
                    arms[n][j] = f"%w{k}_{j}"
                made = [f"%v{k}_{j}" for j in range(3)]
                text += _if(made, r.choice(trips), bodies[0], arms[0], bodies[1], arms[1])
            else:
                made = []
            seen = seen + now
            for j, new in zip(range(3) if len(made) == 3 else r.sample(range(3), len(made)), made):
                now[j] = new
        return text

    text = "".join(_load(t, k + 1) for k, t in enumerate(tiles))
    results = ["%t0", "%t1", "%t2"]
    inside = ["%b0", "%b1", "%b2"]
    body, args = block(inside, tiles, ["%i_t0"], 2), ["%b0", "%b1", "%b2"]
    text += f"%nothing = ub.poison : {T}\n" + r.choice(LOOPS)(results, 3, args, unread(tiles, args, body, inside), body,
                                                              inside)
    share = r.choice([0.0, 0.5, 1.0])
    one = [f"%{v}" for v in re.findall(rf"%(?:in|e)_(\w+) = tensor.empty\(\) : {re.escape(T)}\n", text)
           if r.random() < share]
    return _func(_in_one(text, *one, undefined=r.choice(["tensor.empty()", "ub.poison"])), results)


CASES = [a_tile_read_and_then_loaded_anew_takes_no_other,
         a_tile_loaded_before_the_last_read_of_the_one_before_is_copied, one_value_yielded_twice_is_in_two_buffers,
         tiles_swapped_each_trip_take_one_more, loops_that_start_from_one_undefined_tile_have_one_each,
         what_ops_make_in_one_undefined_tile_is_in_one_buffer, an_inner_loop_goes_on_in_the_outer_ones_tiles,
         a_loop_that_starts_over_in_each_trip_copies_its_start_once,
         a_branch_that_yields_one_value_twice_leaves_it_in_two_buffers,
         a_tile_a_branch_updates_is_not_an_empty_one_behind_it,
         a_tile_whose_last_value_stays_inside_a_branch_is_loaded_anew, a_tile_a_branch_was_copied_into_is_loaded_anew,
         an_arm_yields_a_tile_as_it_was_before_an_op_ahead_wrote_over_it, a_tile_one_arm_alone_loads_is_the_loop_s,
         a_tile_one_arm_goes_on_from_and_the_other_hands_on_keeps_its_value,
         a_tile_a_branch_hands_on_to_the_next_one_is_still_the_loop_s,
         many_branches_in_a_loop_are_settled_in_seconds, a_loop_in_an_arm_goes_on_in_the_tile,
         a_window_of_a_tile_is_updated_where_it_is,
         a_part_of_a_tile_moved_to_another_place_of_it_goes_through_another,
         a_tile_read_in_another_order_than_written_is_read_from_another, an_op_makes_two_values_in_two_tiles,
         one_window_of_a_tile_is_added_to_another, a_loaded_tile_yielded_through_an_op_that_copies_it_is_the_loop_s,
         a_copy_of_a_tile_nothing_reads_after_it_is_that_tile,
         a_copy_holds_what_was_written_over_a_fill_in_another_shape, a_constant_is_not_written_over,
         a_tile_updated_in_another_shape_or_order_is_written_where_it_is_read,
         an_op_ahead_of_a_branch_that_reads_in_another_order_has_a_tile_of_its_own,
         an_op_that_adds_into_a_tile_in_another_order_writes_over_it,
         a_value_needed_behind_an_op_that_writes_over_a_tile_is_not_made_there,
         a_loop_that_starts_from_nothing_is_not_made_in_a_tile_written_over,
         a_branch_whose_arm_is_a_loop_that_starts_from_a_poison_has_one_tile,
         loops_that_start_from_one_poison_have_a_tile_each,
         a_tile_an_arm_only_reads_is_the_branch_s, an_op_in_a_loop_writes_over_the_tile_the_loop_started_from,
         an_op_that_also_sums_the_rows_makes_its_tile_in_another, a_branch_whose_arms_leave_a_value_in_one_tile_goes,
         a_tile_only_the_condition_of_a_while_reads_has_its_buffer,
         a_tile_the_condition_of_a_while_makes_has_its_buffer, loops_made_at_random_keep_their_values]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:1500]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
