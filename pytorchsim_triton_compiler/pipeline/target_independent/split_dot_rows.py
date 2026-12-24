"""pytorchsim-split-dot-rows: a dot whose rows are several axes of its tiles merged into one (a conv's height and
width) takes them as those axes, so drop-unread-padding cuts each; merge-dot-rows makes them one again."""

from ...support.ir_utils import DOT_OP, attrs_of, funcs, indexing_maps, name_of, op_of, reassoc_groups, walk
from ...support.passes import pass_name

NAME = pass_name(__name__)


def run(module, **_opts):
    from mlir.ir import Location
    with Location.unknown():
        for f in funcs(module):
            for dots in [_chain(o) for o in walk(f.operation)
                         if name_of(o) == DOT_OP and _maker(o.operands[2]) != DOT_OP]:
                _split(dots)
            erase_unused(f.operation)
    return module


def erase_unused(func):
    """The tensor ops nothing reads, erased, and those that leaves unread."""
    for o in reversed(walk(func)):
        if (name_of(o).startswith(("tensor.", "linalg.", DOT_OP)) and o.results
                and not any(list(r.uses) for r in o.results)):
            o.erase()


def _maker(v):
    return name_of(op_of(getattr(v, "owner", None)))


def _chain(dot):
    """`dot` and each dot that alone takes the one before it as its accumulator."""
    out = [dot]
    while True:
        users = [u for u in out[-1].results[0].uses]
        nxt = op_of(users[0].owner) if len(users) == 1 else None
        if name_of(nxt) != DOT_OP or users[0].operand_number != 2:
            return out
        out.append(nxt)


def _row_axes(dot):
    """(axis of the inputs, axis of the accumulator) the dot's rows are, None where its maps say no one axis."""
    from mlir.ir import AffineDimExpr
    a, b, c = [[e.position if isinstance(e, AffineDimExpr) else None for e in m.results] for m in indexing_maps(dot)]
    rows = [d for d in a if d in c and d not in b]
    return (a.index(rows[0]), c.index(rows[0])) if len(rows) == 1 and None not in a + b + c else None


def _split(dots):
    """The dots of one chain over the row axes the last one's only reader expands its rows to."""
    from mlir.dialects import tensor
    from mlir.ir import (
        AffineConstantExpr, AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, InsertionPoint, Operation,
        RankedTensorType)
    from .merge_dot_rows import reassociation
    axes = [_row_axes(d) for d in dots]
    users = [op_of(u.owner) for u in dots[-1].results[0].uses]
    if None in axes or len(users) != 1 or name_of(users[0]) != "tensor.expand_shape":
        return
    at = axes[-1][1]
    out = list(RankedTensorType(users[0].results[0].type).shape)
    parts = [out[d] for d in reassoc_groups(users[0])[at]]
    if len(parts) < 2 or sum(len(g) > 1 for g in reassoc_groups(users[0])) != 1:
        return
    made = []
    with InsertionPoint(dots[0]):
        acc = _opened(dots[0].operands[2], axes[0][1], parts, made)
    for d, (ia, ic) in zip(dots, axes):
        with InsertionPoint(d):
            x = _opened(d.operands[0], ia, parts, made)
            if x is None or acc is None:
                for o in reversed(made):
                    if not any(list(r.uses) for r in o.results):
                        o.erase()
                return
            maps = indexing_maps(d)
            n, row = maps[0].n_dims, maps[0].results[ia].position
            more = len(parts) - 1
            exprs = [[AffineDimExpr.get(k) for e in m.results
                      for k in ([row] + list(range(n, n + more)) if e.position == row else [e.position])] for m in maps]
            exprs[1] += [AffineConstantExpr.get(0)] * more
            ty = RankedTensorType(d.operands[1].type)
            wide, last = list(ty.shape) + [1] * more, len(ty.shape) - 1
            units = tensor.ExpandShapeOp(RankedTensorType.get(wide, ty.element_type), d.operands[1], reassociation(
                [[k] for k in range(last)] + [list(range(last, last + more + 1))]), [], wide)
            made.append(op_of(units))
            new = Operation.create(DOT_OP, results=[acc.type], operands=[x, units.result, acc] + list(d.operands)[3:],
                                   attributes={**dict(attrs_of(d)),
                                               "indexing_maps": ArrayAttr.get([
                                                   AffineMapAttr.get(AffineMap.get(n + more, 0, e)) for e in exprs])})
            made.append(new)
            acc = new.results[0]
    users[0].results[0].replace_all_uses_with(acc)
    users[0].erase()
    for d in reversed(dots):
        d.erase()


def _opened(v, axis, parts, made):
    """`v` with its `axis` split row-major into `parts`, made from what makes `v`: views, windows, fills and empty
    tensors; None when something else does. The ops made are added to `made`."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import DenseI64ArrayAttr, RankedTensorType
    from .merge_dot_rows import reassociation
    o = op_of(getattr(v, "owner", None))
    ty = RankedTensorType(v.type)
    shape = list(ty.shape)
    wide = shape[:axis] + parts + shape[axis + 1:]
    got = RankedTensorType.get(wide, ty.element_type)
    more = len(parts) - 1

    def keep(op):
        made.append(op_of(op))
        return op_of(op).results[0]
    if name_of(o) == "tensor.empty":
        return keep(tensor.EmptyOp(wide, ty.element_type).operation)
    if name_of(o) == "linalg.fill":
        into = _opened(o.operands[1], axis, parts, made)
        return None if into is None else keep(op_of(linalg.fill(o.operands[0], outs=[into]).owner))
    if name_of(o) in ("tensor.collapse_shape", "tensor.expand_shape"):
        groups = reassoc_groups(o)
        wide_side = o.operands[0] if name_of(o) == "tensor.collapse_shape" else o.results[0]
        if name_of(o) == "tensor.collapse_shape":
            g = groups[axis]
            src = list(RankedTensorType(o.operands[0].type).shape)
            if [src[d] for d in g] == parts:
                x, re = o.operands[0], groups[:axis] + [[d] for d in g] + groups[axis + 1:]
            elif len(g) == 1:
                x = _opened(o.operands[0], g[0], parts, made)
                re = [[d + more * (d > g[0]) for d in r] for r in groups]
                re = re[:axis] + [[g[0] + k] for k in range(more + 1)] + re[axis + 1:]
            else:
                return None
            if x is None:
                return None
            return x if all(len(r) == 1 for r in re) else keep(tensor.CollapseShapeOp(got, x, reassociation(re)))
        k = next(i for i, r in enumerate(groups) if axis in r)
        if len(groups[k]) != 1:
            return None
        x = _opened(o.operands[0], k, parts, made)
        re = [[d + more * (d > axis) for d in r] for r in groups]
        re = re[:k] + [[axis + j] for j in range(more + 1)] + re[k + 1:]
        return None if x is None else keep(tensor.ExpandShapeOp(got, x, reassociation(re), [], wide))
    if name_of(o) == "tensor.insert_slice":
        from .eliminate_unread_padding import window_axes
        axes = window_axes(o)
        if axes is None or axis not in axes[0]:
            return None
        x = _opened(o.operands[0], axes[0].index(axis), parts, made)
        into = _opened(o.operands[1], axis, parts, made)
        if x is None or into is None:
            return None
        ints = [list(DenseI64ArrayAttr(o.attributes[a])) for a in ("static_offsets", "static_sizes", "static_strides")]
        ints = [r[:axis] + new + r[axis + 1:] for r, new in zip(ints, ([0] * len(parts), parts, [1] * len(parts)))]
        return keep(tensor.InsertSliceOp(x, into, [], [], [], *(DenseI64ArrayAttr.get(r) for r in ints)))
    return None
