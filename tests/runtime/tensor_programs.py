"""Small functions on tensors for the cases of a pass that rewrites elementwise ops, reduces, reshapes and dots: written
an op at a time (Program), and what one returns, computed from its IR in numpy, which a pass must keep (behind)."""
import numpy as np

from mlir import ir
from pytorchsim_triton_compiler.contract import machine
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: F401  (registers pytorchsim.dot)
from pytorchsim_triton_compiler.support.ir_utils import indexing_maps, int_array, iterator_types, walk


class Program:
    """A function's text while it is written: each method adds the tile it names first."""

    def __init__(self, **args):
        self.types, self.args, self.body = {}, [], ""
        for name, shape in args.items():
            self.arg(name, shape)

    def ty(self, *names):
        """The types of the tiles `names`."""
        return ", ".join(f"tensor<{''.join(f'{n}x' for n in self.types[v][0])}{self.types[v][1]}>" for v in names)

    def arg(self, name, shape, elem="f32"):
        self.types[name] = tuple(shape), elem
        self.args.append(name)

    def _empty(self, name, shape, elem):
        self.types[name] = tuple(shape), elem
        self.body += f"  %e_{name} = tensor.empty() : {self.ty(name)}\n"

    def fill(self, name, shape, value=0.0, elem="f32"):
        self._empty(name, shape, elem)
        self.body += (f"  %c_{name} = arith.constant {value} : {elem}\n  %{name} = linalg.fill"
                      f" ins(%c_{name} : {elem}) outs(%e_{name} : {self.ty(name)}) -> {self.ty(name)}\n")

    def walk(self, name, shape, body, *reads, elem="f32", into=None, turned=False):
        """An elementwise op over `shape`: `body` makes %y of %a0, %a1, ..., an element of each of `reads`, a tile or it
        and the axis of `shape` each of its own is ("0": it has one element), and of %o, an element of `into`. `turned`:
        its loops run over the axes from the last to the first."""
        axes = [f"d{k}" for k in range(len(shape))][::-1 if turned else 1]
        reads = [r if isinstance(r, tuple) else (r, range(len(shape))) for r in reads]
        reads = [(v, [a if a == "0" else axes[a] for a in at]) for v, at in reads]
        self._empty(name, shape, elem)
        tiles, dims = [v for v, _at in reads], ", ".join(sorted(axes))
        maps = ", ".join(f"affine_map<({dims}) -> ({', '.join(at)})>" for at in [*(at for _v, at in reads), axes])
        args = "".join(f"%a{k}: {self.types[v][1]}, " for k, v in enumerate(tiles))
        kinds = ", ".join(['"parallel"'] * len(shape))
        self.body += (f"  %{name} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{kinds}]}}\n"
                      f"      ins({', '.join('%' + v for v in tiles)} : {self.ty(*tiles)})"
                      f" outs(%{into or f'e_{name}'} : {self.ty(name)}) {{\n"
                      f"  ^bb0({args}%o: {elem}):\n    {body}\n    linalg.yield %y : {elem}\n  }} -> {self.ty(name)}\n")

    def repeat(self, name, v, shape, dims):
        """`v` along the other axes of `shape`, the same at every step along those of `dims`."""
        self._empty(name, shape, self.types[v][1])
        self.body += (f"  %{name} = linalg.broadcast ins(%{v} : {self.ty(v)}) outs(%e_{name} : {self.ty(name)})"
                      f" dimensions = {list(dims)}\n")

    def join(self, name, v, groups):
        """`v` with the axes of each of `groups` as one."""
        shape, elem = self.types[v]
        self.types[name] = tuple(int(np.prod([shape[k] for k in g])) for g in groups), elem
        self.body += f"  %{name} = tensor.collapse_shape %{v} {groups} : {self.ty(v)} into {self.ty(name)}\n"

    def split(self, name, v, groups, shape):
        """`v` expanded to `shape`: its axis k as those of `groups[k]`."""
        self.types[name] = tuple(shape), self.types[v][1]
        self.body += (f"  %{name} = tensor.expand_shape %{v} {groups} output_shape {list(shape)}"
                      f" : {self.ty(v)} into {self.ty(name)}\n")

    def fold(self, name, v, dims, body, start=0.0):
        """`v` folded over its axes `dims`: `body` makes %y of the element %a0 and the result so far %o, at first
        `start`, a number or a tile."""
        shape, elem = self.types[v]
        if not isinstance(start, str):
            self.fill(f"z_{name}", [n for k, n in enumerate(shape) if k not in dims], start, elem)
            start = f"z_{name}"
        self.types[name] = self.types[start]
        self.body += (f"  %{name} = linalg.reduce ins(%{v} : {self.ty(v)}) outs(%{start} : {self.ty(name)})"
                      f" dimensions = {list(dims)}\n"
                      f"    (%a0: {elem}, %o: {elem}) {{\n      {body}\n      linalg.yield %y : {elem}\n    }}\n")

    def dot(self, name, a, b, start):
        """`start`, [N, M], plus the product of `b`, [N, K], and `a`, [K, M], or of a batch of each."""
        self.types[name] = self.types[start]
        batch = ["d3"] * (len(self.types[name][0]) - 2)
        maps = ", ".join(f"affine_map<({', '.join(['d0', 'd1', 'd2', *batch])}) -> ({', '.join([*batch, *at])})>"
                         for at in (["d2", "d1"], ["d0", "d2"], ["d0", "d1"]))
        self.body += (f'  %{name} = "pytorchsim.dot"(%{a}, %{b}, %{start}) <{{indexing_maps = [{maps}]}}>'
                      f" : ({self.ty(a, b, start)}) -> {self.ty(name)}\n")

    def loop(self, name, trips, first, step):
        """What `trips` steps make of the tile `first`: `step` writes the ops of one, which find what the step before
        made in the tile it is given, and returns the tile they make."""
        state = f"{name}_before"
        self.types[name] = self.types[state] = self.types[first]
        for bound, value in (("from", 0), ("to", trips), ("by", 1)):
            self.body += f"  %{bound}_{name} = arith.constant {value} : index\n"
        self.body += (f"  %{name} = scf.for %i_{name} = %from_{name} to %to_{name} step %by_{name}"
                      f" iter_args(%{state} = %{first}) -> ({self.ty(name)}) {{\n")
        made = step(state)
        self.body += f"  scf.yield %{made} : {self.ty(made)}\n  }}\n"

    def module(self, *returned):
        args = ", ".join(f"%{v}: {self.ty(v)}" for v in self.args)
        return ir.Module.parse(f"func.func @f({args}) -> ({self.ty(*returned)}) {{\n{self.body}"
                               f"  return {', '.join('%' + v for v in returned)} : {self.ty(*returned)}\n}}\n")


def walks(m):
    """The iterator types of each generic of `m`, and the name of each reduce, in order."""
    return [[str(t).split("<")[-1][:-1] for t in iterator_types(o)] if o.name == "linalg.generic" else o.name
            for o in walk(m.operation) if o.name in ("linalg.generic", "linalg.reduce")]


def behind(passes, program, *returned):
    """The module of `program` returning `returned` behind `passes`: valid, and it returns what it did before them."""
    m = program.module(*returned)
    want = results(m)
    for each in passes:
        each.run(m, subtarget=machine.subtarget())
    assert m.operation.verify()
    assert all(np.array_equal(a, b) for a, b in zip(want, results(m), strict=True)), f"other values: {m}"
    return m


TYPES = {"f32": np.float32, "bf16": np.float32, "i32": np.int32, "i8": np.int8, "index": np.int64}


def _round_to_bf16(x):
    """`x` as the nearest bf16, ties to even, held in f32."""
    u = x.view(np.uint32)
    return ((u + 0x7FFF + (u >> 16 & 1)) & 0xFFFF0000).view(np.float32)


OPS = {"arith.addf": np.add, "arith.subf": np.subtract, "arith.mulf": np.multiply, "arith.negf": np.negative,
       "arith.maxnumf": np.maximum, "arith.minnumf": np.minimum, "arith.addi": np.add, "arith.muli": np.multiply,
       "arith.truncf": _round_to_bf16, "arith.extf": np.array, "arith.sitofp": np.array, "arith.index_cast": np.array}


def _cast(x, v):
    """`x` in the element type of the value `v`."""
    return np.asarray(x).astype(TYPES[str(getattr(v.type, "element_type", v.type))])


def results(module):
    """What the one function of `module` returns of small whole numbers, whose sums and products are exact in f32."""
    (func,) = [o.operation for o in module.body.operations]
    block, draw = func.regions[0].blocks[0], np.random.default_rng(0)
    return _run_block(block, {a: _cast(draw.integers(-4, 5, ir.ShapedType(a.type).shape), a) for a in block.arguments})


def _run_block(block, env):
    """What `block` hands on, `env` the values of its arguments and of what is made outside it."""
    env = dict(env)
    for op in [o.operation for o in block.operations]:
        vals = [env[v] for v in op.operands]
        if op.name in ("func.return", "scf.yield"):
            return vals
        env.update(zip(op.results, _run_op(op, vals, env)))
    raise ValueError("no terminator")


def _run_op(op, vals, env):
    shape = getattr(op.results[0].type, "shape", None)
    if op.name == "arith.constant":
        return [_constant(op)]
    if op.name == "tensor.empty":
        return [_cast(np.full(shape, 77), op.results[0])]       # what no op may read
    if op.name == "linalg.fill":
        return [np.full_like(vals[1], vals[0])]
    if op.name == "linalg.broadcast":
        return [np.broadcast_to(np.expand_dims(vals[0], tuple(int_array(op.attributes["dimensions"]))), shape)]
    if op.name in ("tensor.collapse_shape", "tensor.expand_shape"):
        return [vals[0].reshape(shape)]
    if op.name == "pytorchsim.dot":
        a, b, out = ("".join("ijkb"[e.position] for e in m.results) for m in indexing_maps(op))
        return [vals[2] + np.einsum(f"{a},{b}->{out}", *(v.astype(vals[2].dtype) for v in vals[:2]))]
    if op.name in ("linalg.generic", "linalg.reduce"):
        return _run_walk(op, vals, env)
    if op.name == "scf.for":
        body, bounds, carried = op.regions[0].blocks[0], [int(v) for v in vals[:3]], vals[3:]
        for i in range(*bounds):
            carried = _run_block(body, env | dict(zip(body.arguments, [i, *carried])))
        return carried
    raise NotImplementedError(op.name)


def _constant(op):
    value = op.attributes["value"]
    return _cast((ir.FloatAttr if str(value.type) in ("f32", "bf16") else ir.IntegerAttr)(value).value, op.results[0])


def _run_walk(op, vals, env):
    """A structured op's outputs: its body at all points of the kept dims at once, one by one along the reduced ones."""
    if op.name == "linalg.generic":
        maps, reduced = indexing_maps(op), [d for d, t in enumerate(iterator_types(op)) if "reduction" in str(t)]
    else:
        rank, reduced = vals[0].ndim, list(int_array(op.attributes["dimensions"]))
        maps = [ir.AffineMap.get_identity(rank),
                ir.AffineMap.get(rank, 0, [ir.AffineDimExpr.get(d) for d in range(rank) if d not in reduced])]
    size = {e.position: n for v, m in zip(vals, maps) for e, n in zip(m.results, v.shape) if _is_dim(e)}
    kept, n_in = [d for d in sorted(size) if d not in reduced], len(vals) - len(op.results)
    grid, vals = np.indices([size[d] for d in kept]), vals[:n_in] + [np.array(v) for v in vals[n_in:]]
    for point in np.ndindex(*[size[d] for d in reduced]):
        index = dict(zip(kept, grid)) | {d: np.full(grid.shape[1:], p) for d, p in zip(reduced, point)}
        at = [tuple(index[e.position] if _is_dim(e) else 0 for e in m.results) for m in maps]
        made = _run_body(op.regions[0].blocks[0], [v[i] for v, i in zip(vals, at)], env, index)
        for v, i, x in zip(vals[n_in:], at[n_in:], made):
            v[i] = x
    return vals[n_in:]


def _is_dim(e):
    return isinstance(e, ir.AffineDimExpr)


def _run_body(block, args, env, index):
    env = env | dict(zip(block.arguments, args))
    for op in [o.operation for o in block.operations]:
        if op.name == "linalg.yield":
            return [env[v] for v in op.operands]
        got = index[ir.IntegerAttr(op.attributes["dim"]).value] if op.name == "linalg.index" else \
            _constant(op) if op.name == "arith.constant" else OPS[op.name](*[env[v] for v in op.operands])
        env[op.results[0]] = _cast(got, op.results[0])
    raise ValueError("no yield")
