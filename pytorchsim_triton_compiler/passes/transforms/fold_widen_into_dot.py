"""pytorchsim-fold-widen-into-dot: a dot's B that is an 8-bit float tile widened to A's element (an extf, or a
transpose of one) takes the 8-bit tile itself, on a target whose matrix unit pushes 8-bit float weights under wider
inputs (Target.FP8_WEIGHTS, the v6e's vmatpush3.f8e4m3b11.bf16): the widening is the unit's, not the vector unit's."""

from ..utils.ir_utils import funcs, indexing_maps, int_array, op_of, walk

DOT = "pytorchsim.dot"


def run(module, **_):
    """Each dot's widened 8-bit B replaced by the tile it widens, the extf (and its transpose) left to whoever else
    reads them, and erased when none does."""
    from ...targets import target
    if not getattr(target(), "FP8_WEIGHTS", False):
        return module
    for f in funcs(module):
        for op in [o for o in walk(f.operation) if o.name == DOT and len(o.results) == 1]:
            _fold(op)
    return module


def _fold(dot):
    """`dot`'s B, when an extf of an 8-bit float tile to A's element type or a linalg.transpose of one, as the 8-bit
    tile (transposed the same way)."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import InsertionPoint, RankedTensorType
    a, b = dot.operands[0], dot.operands[1]
    want = RankedTensorType(a.type).element_type
    owner = op_of(b.owner) if hasattr(b, "owner") else None
    perm = None
    if owner is not None and owner.name == "linalg.transpose":
        perm = owner.attributes["permutation"]
        inner = owner.operands[0]
        widen = op_of(inner.owner) if hasattr(inner, "owner") else None
    else:
        widen = owner
    narrow = _widened(widen, want)
    if narrow is None:
        return
    if perm is not None:
        init_t = RankedTensorType(owner.operands[1].type)
        with InsertionPoint(op_of(dot)), op_of(dot).location:
            elt = RankedTensorType(narrow.type).element_type
            empty = tensor.EmptyOp(list(init_t.shape), elt, encoding=init_t.encoding).result
            moved = linalg.transpose(narrow, outs=[empty], permutation=int_array(perm))
            narrow = moved.results[0] if hasattr(moved, "results") else moved
    dot.operands[1] = narrow
    for o in ([owner] if perm is not None else []) + [widen]:
        if all(not list(r.uses) for r in o.results):
            o.erase()


def _widened(op, want):
    """The 8-bit float tile `op` widens to `want`, when `op` is a linalg.generic of one input whose body is that extf
    alone; else None."""
    from mlir.ir import AffineMap, Float8E4M3FNType, Float8E5M2Type, RankedTensorType
    if op is None or op.name != "linalg.generic" or len(op.operands) != 2 or len(op.results) != 1:
        return None
    body = [o.operation.name for o in op.regions[0].blocks[0].operations]
    if body != ["arith.extf", "linalg.yield"]:
        return None
    rank = RankedTensorType(op.results[0].type).rank
    if any(m != AffineMap.get_identity(rank) for m in (indexing_maps(op) or [])):
        return None
    src = op.operands[0]
    try:
        elt = RankedTensorType(src.type).element_type
    except (TypeError, ValueError):
        return None
    if not any(_is(elt, t) for t in (Float8E4M3FNType, Float8E5M2Type)):
        return None
    if RankedTensorType(op.results[0].type).element_type != want:
        return None
    return src


def _is(elt, cls):
    try:
        cls(elt)
        return True
    except (TypeError, ValueError):
        return False
