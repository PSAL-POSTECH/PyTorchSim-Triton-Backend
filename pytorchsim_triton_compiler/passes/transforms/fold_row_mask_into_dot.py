"""pytorchsim-fold-row-mask-into-dot: a dot's B that is a tile selected by k < bound along its K axis, zeros elsewhere,
takes the tile itself and the bound as its k_bound, on a target whose matrix unit pushes weights so
(Target.K_BOUND_WEIGHTS, the v6e's masked vmatprep): the select is made on the way into the unit, not as a tile."""

from ..utils.ir_utils import funcs, indexing_maps, name_of, op_of, operand_segments, walk

DOT = "pytorchsim.dot"
SLT, SGT = 2, 4


def run(module, **_):
    """Each dot whose B is such a select made a dot of the tile with its k_bound; the select, and the broadcast of
    the mask, erased when nothing else reads them."""
    from ...targets import target
    if not getattr(target(), "K_BOUND_WEIGHTS", False):
        return module
    for f in funcs(module):
        for op in [o for o in walk(f.operation) if o.name == DOT and len(o.results) == 1 and len(o.operands) == 3]:
            _fold(op)
    return module


def _fold(dot):
    """`dot` remade on the selected tile and its k_bound, when its B is _rows_selected; else left as it is."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, Operation
    from ..utils.indexing_maps import MATMUL_K, matmul_axis
    try:
        k_axis = matmul_axis(dot, 1, MATMUL_K)
    except ValueError:
        return
    select = op_of(dot.operands[1].owner) if hasattr(dot.operands[1], "owner") else None
    got = _rows_selected(select, k_axis)
    if got is None or _k_on_lanes(dot.operands[1].type, k_axis):
        return
    tile, bound, offset, broadcast = got
    d = op_of(dot)
    with InsertionPoint(d), d.location:
        if offset is not None:
            bound = arith.SubIOp(bound, offset).result
        new = Operation.create(DOT, results=[r.type for r in d.results],
                               operands=[d.operands[0], tile, d.operands[2], bound],
                               attributes={a.name: a.attr for a in d.attributes})
    d.results[0].replace_all_uses_with(new.results[0])
    d.erase()
    for o in (select, broadcast):
        if all(not list(r.uses) for r in o.results):
            o.erase()


def _rows_selected(op, k_axis):
    """(tile, bound, offset or None, broadcast) when `op` is a linalg.generic selecting a rank-2 tile by a mask
    broadcast from a 1-D k + offset < bound along `k_axis` against a zero fill; else None."""
    from mlir.ir import AffineMap
    if not _generic(op, 3, ["arith.select"]):
        return None
    body = _body(op)[0]
    args = list(op.regions[0].blocks[0].arguments)
    if [args.index(v) if v in args else None for v in body.operands] != [0, 1, 2]:
        return None
    rank = len(op.results[0].type.shape)
    if rank != 2 or any(m != AffineMap.get_identity(rank) for m in indexing_maps(op)):
        return None
    mask, tile, zero = op.operands[0], op.operands[1], op.operands[2]
    if not _zero_fill(zero):
        return None
    broadcast = _producer(mask)
    rows = _broadcast_rows(broadcast, k_axis)
    if rows is None:
        return None
    got = _below_bound(_producer(rows))
    return None if got is None else (tile, got[0], got[1], broadcast)


def _broadcast_rows(op, k_axis):
    """The 1-D mask `op` (a generic of one input that yields it) broadcasts along every axis but `k_axis`; else None."""
    from mlir.ir import AffineDimExpr
    if not _generic(op, 1, []):
        return None
    maps = indexing_maps(op)
    if len(maps[0].results) != 1 or not isinstance(maps[0].results[0], AffineDimExpr):
        return None
    if AffineDimExpr(maps[0].results[0]).position != k_axis:
        return None
    return op.operands[0]


def _below_bound(op):
    """(bound, offset or None) of a generic comparing a row index (_row_index) below a fill (slt, or sgt the other
    way round); else None."""
    if not _generic(op, 2, ["arith.cmpi"]):
        return None
    cmp = _body(op)[0]
    args = list(op.regions[0].blocks[0].arguments)
    order = [args.index(v) if v in args else None for v in cmp.operands]
    pred = _int(cmp.attributes["predicate"])
    if sorted(order, key=lambda x: -1 if x is None else x) != [0, 1]:
        return None
    lo, hi = (order[0], order[1]) if pred == SLT else (order[1], order[0]) if pred == SGT else (None, None)
    if lo is None:
        return None
    offset = _row_index(_producer(op.operands[lo]))
    bound = _fill_value(op.operands[hi])
    if offset is False or bound is None:
        return None
    return bound, offset


def _row_index(op):
    """None for a 1-D index tile (linalg.index of dim 0, cast), the scalar it adds for that tile plus a fill, False
    for anything else."""
    if _generic(op, 0, ["linalg.index", "arith.index_cast"]):
        ops = _body(op)
        return None if _int(ops[0].attributes["dim"]) == 0 else False
    if not _generic(op, 2, ["arith.addi"]):
        return False
    args = list(op.regions[0].blocks[0].arguments)
    order = [args.index(v) if v in args else None for v in _body(op)[0].operands]
    if sorted(order, key=lambda x: -1 if x is None else x) != [0, 1]:
        return False
    for idx, c in ((0, 1), (1, 0)):
        if _row_index(_producer(op.operands[idx])) is None:
            value = _fill_value(op.operands[c])
            return False if value is None else value
    return False


def _generic(op, n_in, body):
    """Whether `op` is a linalg.generic of `n_in` inputs, one output, whose body is the ops `body` and a yield."""
    if op is None or name_of(op) != "linalg.generic" or len(op.results) != 1:
        return False
    if operand_segments(op)[0] != n_in:
        return False
    return [o.operation.name for o in op.regions[0].blocks[0].operations] == list(body) + ["linalg.yield"]


def _body(op):
    return [o.operation for o in op.regions[0].blocks[0].operations][:-1]


def _int(attr):
    from mlir.ir import IntegerAttr
    return IntegerAttr(attr).value


def _producer(v):
    return op_of(v.owner) if hasattr(v, "owner") else None


def _fill_value(v):
    """The scalar a linalg.fill fills `v` with, or None."""
    op = _producer(v)
    return op.operands[0] if op is not None and name_of(op) == "linalg.fill" else None


def _zero_fill(v):
    """Whether `v` is a linalg.fill of a constant whose bits are all zero."""
    from mlir.ir import FloatAttr, IntegerAttr
    value = _fill_value(v)
    c = _producer(value) if value is not None else None
    if c is None or name_of(c) != "arith.constant":
        return False
    attr = c.attributes["value"]
    for cls in (FloatAttr, IntegerAttr):
        try:
            x = cls(attr).value
        except (TypeError, ValueError):
            continue
        return x == 0 and str(x)[0] != "-"
    return False


def _k_on_lanes(ty, k_axis):
    """Whether the tile type `ty` lays any lane bit on `k_axis` (its K then rides the lanes, which the push masks by
    another rule)."""
    from mlir.ir import RankedTensorType
    from ..utils.linear_layout import get_bases
    enc = RankedTensorType(ty).encoding
    bases = get_bases(enc) if enc is not None else None
    if bases is None:
        return True
    return any(b[k_axis] for b in bases[1])
