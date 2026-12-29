"""pytorchsim-sink-joined-axes: a tile an elementwise op makes, read only through a reshape that joins neighbouring
axes, is read over its own: fuse-elementwise-ops then runs the readers in the loop that makes the tile, which is not
stored for them."""

import itertools

from ...support.ir_utils import (
    DOT_OP, elem_bits, elementwise_generic, funcs, indexing_maps, name_of, op_of, producer, rank_of, reassoc_groups,
    walk)
from ...support.vector_loops import REDUCE_KIND
from .fuse_elementwise_ops import _count_trailing_reduced_dims, _inline_body, _is_cast, _is_elementwise_producer
from .merge_dot_rows import reassociation

_JOIN = "tensor.collapse_shape"


def run(module, **_opts):
    """Every such reshape, and again the one that comes behind each elementwise reader."""
    from mlir.ir import Location
    with Location.unknown():
        for func in funcs(module):
            joins = [o for o in walk(func.operation) if o.name == _JOIN]
            while joins:
                joins.extend(_rewrite_readers(joins.pop()))
    return module


def _rewrite_readers(join):
    """The readers of `join`'s result over the axes of its tile, if all of them can walk those, each after those whose
    tiles it reads: the reshapes then behind the elementwise ones. Of two reduces neither joins the loop that makes the
    tile, so there is one at most."""
    tile, groups = join.operands[0], reassoc_groups(join)
    if not _is_elementwise_producer(producer(tile)) or groups[:1] != [[0]] or not _has_whole_register_groups(tile):
        return []
    readers = list(dict.fromkeys(op_of(u.owner) for u in join.results[0].uses))
    reduces, made = [r for r in readers if name_of(r) == "linalg.reduce"], [x for r in readers for x in r.results]
    if len(reduces) > 1 or None in [_get_own_dims(r, join, groups) if r in reduces else
                                    _get_own_inputs(r, join, groups, made) for r in readers]:
        return []
    behind = []
    while readers:
        reader = next(r for r in readers if not any(x in r.operands for o in readers for x in o.results))
        readers.remove(reader)
        if reader in reduces:
            _rewrite_reduce(reader, tile, _get_own_dims(reader, join, groups))
        else:
            behind.append(_rewrite_walk(reader, join, _get_own_inputs(reader, join, groups)))
    join.erase()
    return behind


def _has_whole_register_groups(tile):
    """Whether a row along `tile`'s last axis is whole register groups of the widest kind: a walk of it then takes
    instructions as long as a walk of an axis it is joined to."""
    from mlir.ir import RankedTensorType
    from ...contract import machine
    t = RankedTensorType(tile.type)
    return t.shape[-1] * elem_bits(t.element_type) % (machine.VLEN_BITS * machine.ISA_MAX_LMUL) == 0


def _get_own_dims(red, join, groups):
    """The axes of `join`'s tile the reduce `red` folds, when it folds that tile alone by one op, over its last axes
    with every joined one among them; else None."""
    first = len(groups) - _count_trailing_reduced_dims(red)
    body = [o.operation.name for o in red.regions[0].blocks[0].operations]
    if red.operands[0] != join.results[0] or first == len(groups) or any(len(g) > 1 for g in groups[:first]) \
            or len(body) != 2 or body[0] not in REDUCE_KIND:
        return None
    return [k for g in groups[first:] for k in g]


def _get_own_inputs(reader, join, groups, made=()):
    """[(input, the axes of `join`'s tile each of its own stands for)] of `reader`, an elementwise op that makes one
    tile of `join`'s shape: a tile joined as that one is, or one of `made`, which will be, is read over those too,
    another is expanded to them if it is stored anyway, but not along the lanes; else None."""
    from mlir.ir import AffineDimExpr
    if not _is_elementwise_producer(reader) or len(reader.results) != 1 or rank_of(reader.results[0]) != len(groups) \
            or any(o.name == "linalg.index" for o in walk(reader)):
        return None
    got = []
    for v, m in zip(list(reader.operands)[:-1], indexing_maps(reader)):
        if not all(isinstance(e, AffineDimExpr) for e in m.results):
            return None
        axes, own = [groups[e.position] for e in m.results], v if v in made else _find_own_tile(v, join)
        if axes == groups and own is not None:
            got.append((own, [[k] for g in groups for k in g]))
        elif all(len(g) == 1 for g in axes) or len(axes[0]) == 1 and v != join.results[0] and _is_stored(v):
            got.append((v, axes))
        else:
            return None
    return got


def _find_own_tile(v, join):
    """The tile of the shape of `join`'s that `v` is with its axes joined, or None."""
    from mlir.ir import RankedTensorType
    made = producer(v)
    if name_of(made) != _JOIN \
            or RankedTensorType(made.operands[0].type).shape != RankedTensorType(join.operands[0].type).shape:
        return None
    return made.operands[0]


def _is_stored(v):
    """Whether `v` is stored however it is read: no cast, broadcast or constant, which the loop that reads it makes, nor
    what an elementwise op or a dot makes for one reader, which is read where it is made."""
    made = producer(v)
    if name_of(made) in ("arith.constant", "linalg.fill", "linalg.broadcast") or _is_cast(made):
        return False
    return name_of(made) not in ("linalg.generic", DOT_OP) or len(list(v.uses)) > 1


def _rewrite_reduce(red, tile, dims):
    from mlir.ir import DenseI64ArrayAttr
    red.operands[0] = tile
    red.attributes["dimensions"] = DenseI64ArrayAttr.get(dims)


def _rewrite_walk(reader, join, inputs):
    """`reader` over the axes of `join`'s tile, from `inputs`; its result joined as that tile was: that reshape."""
    from mlir.ir import AffineDimExpr, AffineMap, AffineMapAttr, InsertionPoint, Operation, RankedTensorType
    shape, out = RankedTensorType(join.operands[0].type).shape, reader.results[0]
    old = reader.regions[0].blocks[0]
    at = [[k for g in axes for k in g] for _v, axes in inputs] + [range(len(shape))]
    with InsertionPoint(reader):
        made = elementwise_generic(
            [_build_expanded(v, axes, shape) for v, axes in inputs], RankedTensorType(out.type).element_type,
            lambda *args: _inline_body(old, dict(zip(old.arguments, args)))[0], reader.location, shape=shape,
            maps=[AffineMapAttr.get(AffineMap.get(len(shape), 0, [AffineDimExpr.get(k) for k in m])) for m in at])
        back = Operation.create(_JOIN, results=[out.type], operands=[made], attributes=dict(join.attributes.items()),
                                loc=reader.location)
    out.replace_all_uses_with(back.results[0])
    reader.erase()
    return back


def _build_expanded(v, axes, shape):
    """`v` with each of its axes expanded into those that `axes` gives for it, of a tile of `shape`."""
    from mlir.dialects import tensor
    from mlir.ir import RankedTensorType
    if all(len(g) == 1 for g in axes):
        return v
    dims, at = [shape[k] for g in axes for k in g], itertools.count()
    return tensor.ExpandShapeOp(RankedTensorType.get(dims, RankedTensorType(v.type).element_type), v,
                                reassociation([[next(at) for _k in g] for g in axes]), [], dims).result
