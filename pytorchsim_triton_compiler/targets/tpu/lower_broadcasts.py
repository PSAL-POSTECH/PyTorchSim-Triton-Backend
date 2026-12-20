"""lower_broadcasts: a broadcast of one element to more than one register made by register, doubled by
concatenation: llc gathers one register and copies it, where a gather over the whole group takes a micro-op for
every element of every register."""

from ...passes.utils.ir_utils import walk
from ...passes.transforms.legalize_vectors import _build_shuffle
from ...passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

MARKERS = ("vector.broadcast",)


def run(module, *, subtarget, **_):
    """Each broadcast of that kind rewritten where it stands."""
    for op in [o for o in walk(module.operation) if o.name == "vector.broadcast"]:
        _broadcast_by_register(op, subtarget.vlen_bits)
    return module


def _broadcast_by_register(op, vlen):
    """`op`, a vector.broadcast of a vector of one element to a 1-D vector of more than one
    register, rewritten as the broadcast to one register, doubled by concatenation (vector.shuffle
    of a vector with itself) to the width: llc gathers one register and copies it, where a gather
    over the whole group takes a micro-op for every element of every register."""
    from mlir.ir import InsertionPoint, Operation, VectorType
    from ...passes.utils.ir_utils import elem_bits
    src, res = op.operands[0], op.results[0]
    if not isinstance(src.type, VectorType) or VectorType(src.type).shape != [1]:
        return
    rt = VectorType(res.type)
    if len(rt.shape) != 1:
        return
    per = vlen // elem_bits(rt.element_type)
    n = rt.shape[0]
    if n <= per or n % per or (n // per) & (n // per - 1):
        return
    with InsertionPoint(op), op.location:
        got = Operation.create("vector.broadcast", results=[VectorType.get([per], rt.element_type)],
                               operands=[src]).results[0]
        w = per
        while w < n:
            got = _build_shuffle(got, rt.element_type, list(range(2 * w)), None)
            w *= 2
    res.replace_all_uses_with(got)
    op.erase()
