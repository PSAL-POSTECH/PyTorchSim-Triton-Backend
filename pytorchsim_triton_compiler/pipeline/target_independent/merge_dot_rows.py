"""pytorchsim-merge-dot-rows: a dot whose rows are several axes takes them as one, its tiles' axes merged and its
result expanded; an elementwise op over that result then has the dot's own axes, and is fused into the dot."""

import math

from ...support.ir_utils import DOT_OP, attrs_of, funcs, indexing_maps, name_of, op_of, rank_of, walk
from ...support.passes import pass_name

NAME = pass_name(__name__)


def run(module, **_opts):
    from mlir.ir import Location
    from .fuse_elementwise_ops import _sink_reshapes, fuse_consumers_into_dots
    from .split_dot_rows import erase_unused
    with Location.unknown():
        for f in funcs(module):
            for dot in [o for o in walk(f.operation) if name_of(o) == DOT_OP]:
                _merge(dot)
            _sink_reshapes(f.operation, (DOT_OP,))
            fuse_consumers_into_dots(f.operation)
            erase_unused(f.operation)
    return module


def reassociation(groups):
    from mlir.ir import ArrayAttr, IntegerAttr, IntegerType
    i64 = IntegerType.get_signless(64)
    return ArrayAttr.get([ArrayAttr.get([IntegerAttr.get(i64, d) for d in g]) for g in groups])


def _merge(dot):
    """`dot` with the axes its rows walk made one axis of each tile."""
    from mlir.dialects import tensor
    from mlir.ir import AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, InsertionPoint, Operation, RankedTensorType
    maps = indexing_maps(dot)
    a, b, c = [[e.position if isinstance(e, AffineDimExpr) else None for e in m.results] for m in maps]
    rows = [d for d in a if d in c and d not in b]
    units = [i for i, d in enumerate(b) if d is None]
    b = [d for d in b if d is not None]
    if (len(rows) < 2 or None in a + c or units != list(range(len(b), len(b) + len(units)))
            or [d for d in c if d in rows] != rows):
        return
    if any(m.index(rows[-1]) - m.index(rows[0]) != len(rows) - 1 for m in (a, c)):
        return
    left = [d for d in range(maps[0].n_dims) if d not in rows[1:]]

    def groups(m):
        return [[i for i, e in enumerate(m) if e in rows] if d == rows[0] else [m.index(d)]
                for d in m if d not in rows[1:]]

    with InsertionPoint(dot):
        x, acc = _merged(dot.operands[0], groups(a)), _merged(dot.operands[2], groups(c))
        w = _merged(dot.operands[1], [[i] for i in range(len(b) - 1)] + [[len(b) - 1] + units])
        attr = ArrayAttr.get([AffineMapAttr.get(AffineMap.get(len(left), 0, [
            AffineDimExpr.get(left.index(d)) for d in m if d in left])) for m in (a, b, c)])
        new = Operation.create(DOT_OP, results=[acc.type], operands=[x, w, acc] + list(dot.operands)[3:],
                               attributes={**dict(attrs_of(dot)), "indexing_maps": attr})
        old = dot.results[0]
        shape = list(RankedTensorType(old.type).shape)
        old.replace_all_uses_with(
            tensor.ExpandShapeOp(old.type, new.results[0], reassociation(groups(c)), [], shape).result)
    dot.erase()


def _merged(v, groups):
    """`v` with each group of its axes made one; of an empty tensor, a fill and an expansion by the same groups,
    the one of merged axes that made it."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import RankedTensorType
    from ...support.ir_utils import reassoc_groups
    ty = RankedTensorType(v.type)
    o = op_of(getattr(v, "owner", None))
    dims = [math.prod(ty.shape[d] for d in g) for g in groups]
    if name_of(o) == "tensor.empty":
        return tensor.EmptyOp(dims, ty.element_type).result
    if name_of(o) == "linalg.fill":
        return op_of(linalg.fill(o.operands[0], outs=[_merged(o.operands[1], groups)]).owner).results[0]
    if name_of(o) == "tensor.expand_shape" and reassoc_groups(o) == groups:
        return o.operands[0]
    if name_of(o) == "tensor.collapse_shape":
        inner = reassoc_groups(o)
        return tensor.CollapseShapeOp(RankedTensorType.get(dims, ty.element_type), o.operands[0],
                                      reassociation([[d for i in g for d in inner[i]] for g in groups])).result
    return tensor.CollapseShapeOp(RankedTensorType.get(dims, ty.element_type), v, reassociation(groups)).result
