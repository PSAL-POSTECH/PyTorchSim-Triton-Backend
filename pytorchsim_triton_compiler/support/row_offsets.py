"""row_offsets: a tile of DRAM offsets read as one offset a row of elements that lie at constant strides: where
only some of the tile's axes carry a computed value, the DMA takes one index a position of those alone."""

from collections import namedtuple

from .ir_utils import const_int, indexing_maps, loop_bounds, name_of, op_of, producer

Rows = namedtuple("Rows", "index axes strides base")
"""The offsets of a tile: the value `index`, whose axes are the tile's `axes`, plus each other axis's position times
its entry of `strides` (0 on `axes`), plus the scalars `base`."""


def split_rows(offsets):
    """The Rows of the tile `offsets`, or None where its elements need an offset each."""
    from mlir.ir import ShapedType
    shape = list(ShapedType(offsets.type).shape)
    terms = _terms(offsets, list(range(len(shape))), shape)
    values = [t for t in terms if t[0] == "value"]
    if len(values) != 1:
        return None
    _, index, axes = values[0]
    strides = [0] * len(shape)
    for _, axis, stride in (t for t in terms if t[0] == "step"):
        strides[axis] += stride
    along = [d for d, n in enumerate(shape) if n > 1 and d not in axes]
    if not along or not all(strides[d] for d in along) or any(strides[d] for d in axes):
        return None
    return Rows(index, axes, strides, [t[1] for t in terms if t[0] == "scalar"])


def _terms(v, axes, shape):
    """The terms `v` is the sum of, `axes` the tile's axis of each of its own: ("scalar", value, None),
    ("step", axis, stride) or ("value", a tile, its axes)."""
    op, whole = producer(v), [("value", v, axes)]
    if name_of(op) == "linalg.fill":
        return [("scalar", op.operands[0], None)]
    if name_of(op) != "linalg.generic" or len(op.results) != 1:
        return whole
    block = op.regions[0].blocks[0]
    body = [o.operation for o in block.operations]
    *ins, out = indexing_maps(op)
    places = [_axes_of(m, axes) for m in ins]
    if _axes_of(out, axes) != axes or None in places or len(axes) != out.n_dims:
        return whole
    args = list(block.arguments)

    def of(value):
        k = next((k for k, a in enumerate(args[:len(ins)]) if a == value), None)
        return None if k is None else _terms(op.operands[k], places[k], shape)

    names = [o.name for o in body]
    if names == ["linalg.yield"]:
        got = of(body[0].operands[0])
        return whole if got is None else got
    if names == ["linalg.index", "arith.index_cast", "linalg.yield"]:
        from mlir.ir import IntegerAttr
        return [("step", axes[IntegerAttr(body[0].attributes["dim"]).value], 1)]
    if names == ["arith.addi", "linalg.yield"]:
        a, b = (of(x) for x in body[0].operands)
        return whole if a is None or b is None else a + b
    if names == ["arith.extsi", "linalg.yield"]:
        got = of(body[0].operands[0])
        return got if got is not None and _fits(got, body[0].operands[0].type, shape) else whole
    if names == ["arith.select", "linalg.yield"]:
        k = next((k for k, a in enumerate(args[:len(ins)]) if a == body[0].operands[0]), None)
        got = of(body[0].operands[1]) if k is not None and _holds(op.operands[k], places[k], shape) else None
        return whole if got is None else got
    return whole


def _holds(mask, axes, shape):
    """Whether the tile `mask` is a comparison true at every position, whatever the loops' trips are."""
    op = producer(mask)
    if name_of(op) != "linalg.generic" or len(op.results) != 1:
        return False
    body = [o.operation for o in op.regions[0].blocks[0].operations]
    *ins, out = indexing_maps(op)
    places = [_axes_of(m, axes) for m in ins]
    if _axes_of(out, axes) != axes or None in places or len(axes) != out.n_dims:
        return False
    args = list(op.regions[0].blocks[0].arguments)[:len(ins)]
    at = [next((k for k, a in enumerate(args) if a == v), None) for v in body[0].operands]
    if None in at:
        return False
    if len(body) == 1:
        return _holds(op.operands[at[0]], places[at[0]], shape)
    if [o.name for o in body] != ["arith.cmpi", "linalg.yield"]:
        return False
    from mlir.ir import IntegerAttr
    a, b = (_range(_terms(op.operands[k], places[k], shape), shape) for k in at)
    if a is None or b is None:
        return False
    compared = IntegerAttr(body[0].attributes["predicate"]).value
    return {2: a[1] < b[0], 3: a[1] <= b[0], 4: a[0] > b[1], 5: a[0] >= b[1]}.get(compared, False)


def _axes_of(m, axes):
    """The tile's axis behind each result of the map `m` over `axes`, or None where one is no dim."""
    from mlir.ir import AffineDimExpr
    if not all(isinstance(e, AffineDimExpr) for e in m.results):
        return None
    return [axes[AffineDimExpr(e).position] for e in m.results]


def _fits(terms, ty, shape):
    """Whether the sum of `terms` never leaves the integer type `ty`, so that widening it is widening each term."""
    got, bits = _range(terms, shape), ty.width - 1
    return got is not None and -(1 << bits) <= got[0] and got[1] < 1 << bits


def _range(terms, shape):
    """(least, greatest) of the sum of `terms`, or None where one is known only at run time."""
    low = high = 0
    for kind, what, stride in terms:
        span = (None if kind == "value" else (0, (shape[what] - 1) * stride) if kind == "step" else _span(what))
        if span is None:
            return None
        low, high = low + min(span), high + max(span)
    return low, high


def _span(v):
    """(least, greatest) of the scalar `v`: a constant, or the counter of a loop of constant bounds; else None."""
    n = const_int(v)
    if n is not None:
        return n, n
    if producer(v) is not None:
        return None
    loop = op_of(v.owner.owner)
    bounds = loop_bounds(loop)
    if bounds is None or None in bounds or v != v.owner.arguments[0]:
        return None
    return bounds[0], max(bounds[0], bounds[1] - 1)
