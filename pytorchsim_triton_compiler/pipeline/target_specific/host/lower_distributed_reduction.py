"""pytorchsim-lower-distributed-reduction: pytorchsim.distributed_reduction as loops over the tiles (src folded over its
rows in order by `by`, a vector of its innermost axis at a time, combined with dst unless REDUCTION_ALONE, the answer
written to dst once)."""
import math

from mlir.dialects import arith, memref
from mlir.ir import InsertionPoint, MemRefType, Operation, VectorType

from ....support.passes import pass_name
from ....support.bank_layout import REDUCTION_ALONE, reduction_by
from ....support.ir_utils import strides_and_offset, walk
from . import tiles as tl

NAME = pass_name(__name__)
DISTRIBUTED = "pytorchsim.distributed_reduction"
MARKERS = (DISTRIBUTED,)

# The folds that drop NaN: a column of nothing else folds to what they start from, as across the lanes.
_STARTS = {"arith.maxnumf": -math.inf, "arith.minnumf": math.inf}


def _unit(mem):
    """Whether a step along the innermost axis of `mem` moves by one element."""
    so = strides_and_offset(mem.type)
    return so is not None and so[0][-1] == 1


def _constant(ty, value):
    """The float `value`, or a vector of it, as `ty`."""
    from mlir.ir import DenseElementsAttr, FloatAttr
    if not isinstance(ty, VectorType):
        return arith.ConstantOp(ty, value).result
    one = FloatAttr.get(VectorType(ty).element_type, value)
    return arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, one)).result


def _distributed_reduction(op, width):
    """dst (a row) = by(by(...by(row 0, row 1)..., row L-1), dst): the rows folded in order, as the lane reduce of the
    cross-lane unit folds the lanes, each row's innermost kept axis a vector `width` elements at a time."""
    src, dst = op.operands
    by = reduction_by(op)
    ss, ds = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    rows, srest, drest = ss[0], ss[1:], ds[1:]
    n = srest[-1] if srest else 1
    vec = bool(srest) and bool(drest) and srest[-1] == drest[-1] and n > 1 and _unit(src) and _unit(dst)
    outer_s, outer_d = (srest[:-1], drest[:-1]) if vec else (srest, drest)
    total = 1
    for s in outer_s:
        total *= s
    spans = [(at, min(width, n - at)) for at in range(0, n, width)] if vec else [(0, 0)]
    with InsertionPoint(op), op.location:
        def block(c, base, w):
            sidx, didx = tl.delinear(c, outer_s), tl.delinear(c, outer_d)
            sidx = sidx + ([base] if vec else [])
            didx = didx + ([base] if vec else [])
            ty = VectorType.get([w], MemRefType(src.type).element_type) if vec else None

            def load(mem, at):
                if vec:
                    return Operation.create("vector.load", results=[ty], operands=[mem] + at).results[0]
                return memref.LoadOp(mem, at).result
            first = load(src, [tl.cst(0)] + sidx)

            def fold(rivs, carried):
                at = [arith.AddIOp(rivs[0], tl.cst(1)).result] + sidx
                return [tl.by(by, carried[0], load(src, at))]
            (folded,) = tl.loops([rows - 1], fold, [first]) if rows > 1 else [first]
            at = ([tl.cst(0)] + didx) if ds else []
            if REDUCTION_ALONE not in op.attributes:
                new = tl.by(by, folded, load(dst, at))
            elif by in _STARTS:
                new = tl.by(by, folded, _constant(folded.type, _STARTS[by]))
            else:
                new = folded
            if vec:
                Operation.create("vector.store", results=[], operands=[new, dst] + at)
            else:
                memref.StoreOp(new, dst, at)

        def column(ivs, _):
            for at, w in spans:
                block(ivs[0], tl.cst(at), w)
            return []
        tl.loops([total], column)
    op.erase()


def run(module, vectorlane=None, **_):
    """Every pytorchsim.distributed_reduction as its loops."""
    for op in [o for o in walk(module.operation) if o.name == DISTRIBUTED]:
        _distributed_reduction(op, vectorlane)
