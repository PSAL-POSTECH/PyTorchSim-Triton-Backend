"""pytorchsim-lower-reduction: pytorchsim.distributed_reduction as loops over the tiles' banks (each column of src folded
over its rows by `by`, combined with dst, the answer in every lane's copy of dst), and pytorchsim.reduction, the fold of a
vector's elements inside a lane, as a loop over them."""
from mlir.dialects import arith, memref, scf, vector
from mlir.ir import DenseI64ArrayAttr, InsertionPoint, MemRefType, Operation, ShapedType, StringAttr, VectorType

from ...passes import pass_name
from ...passes.utils.ir_utils import clone_ops, walk
from . import spad, tiles as tl

NAME = pass_name(__name__)
DISTRIBUTED, LANE = "pytorchsim.distributed_reduction", "pytorchsim.reduction"

def _element(vec, at):
    """Element `at` (an index value) of `vec`."""
    dynamic = ShapedType.get_dynamic_stride_or_offset()
    return Operation.create("vector.extract", results=[VectorType(vec.type).element_type], operands=[vec, at],
                            attributes={"static_position": DenseI64ArrayAttr.get([dynamic])}).results[0]


def _lane_reduction(op):
    """results = the combiner folded over every element of `vectors`, starting from `accs`: the combiner's arguments are
    the vectors' elements, then the accumulators."""
    n = len(op.results)
    vecs, accs = list(op.operands)[:n], list(op.operands)[n:]
    body = op.regions[0].blocks[0]
    body_ops = [o.operation for o in body.operations]
    yielded = body_ops[-1]
    count = VectorType(vecs[0].type).shape[0]
    with InsertionPoint(op), op.location:
        loop = scf.ForOp(spad.cst(0), spad.cst(count), spad.cst(1),
                         [_element(a, spad.cst(0)) for a in accs])
        with InsertionPoint(loop.body):
            elems = [_element(v, loop.induction_variable) for v in vecs]
            mapping = dict(zip(body.arguments, elems + list(loop.inner_iter_args)))
            clone_ops(body_ops[:-1], mapping, InsertionPoint(loop.body))
            scf.YieldOp([mapping.get(v, v) for v in yielded.operands])
    for r, new in zip(op.results, loop.results):
        r.replace_all_uses_with(new)
    op.erase()


def _reduction(module, lanes, op):
    """dst (a row every lane holds) = by(dst, the fold of src's rows by `by`), column by column, the fold in row
    order; the answer is written to every lane's copy of dst."""
    from mlir.ir import StringAttr
    src, dst = op.operands
    by = StringAttr(op.attributes["by"]).value
    ss, ds = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    rows, srest, drest = ss[0], ss[1:], ds[1:]
    total = 1
    for s in srest:
        total *= s
    with InsertionPoint(op), op.location:
        def column(ivs, _):
            c = ivs[0]
            sidx, didx = tl.delinear(c, srest), tl.delinear(c, drest)
            f, at, _e = tl.locate(module, lanes, src, [spad.cst(0)] + sidx)
            first = memref.LoadOp(f, [at]).result

            def fold(rivs, carried):
                f2, at2, _ = tl.locate(module, lanes, src, [arith.AddIOp(rivs[0], spad.cst(1)).result] + sidx)
                return [tl.by(by, carried[0], memref.LoadOp(f2, [at2]).result)]
            (folded,) = tl.loops([rows - 1], fold, [first]) if rows > 1 else [first]
            f3, at3, _ = tl.locate(module, lanes, dst, [spad.cst(0)] + didx)
            new = tl.by(by, memref.LoadOp(f3, [at3]).result, folded)

            def put(lv, _):
                f4, at4, _ = tl.locate(module, lanes, dst, [spad.cst(0)] + didx, lane=lv[0])
                memref.StoreOp(new, f4, [at4])
                return []
            tl.loops([lanes], put)
            return []
        tl.loops([total], column)
    op.erase()


MARKERS = (DISTRIBUTED, LANE)


def run(module, vectorlane=None, **_):
    """Every reduction as its loops."""
    for op in [o for o in walk(module.operation) if o.name == DISTRIBUTED]:
        _reduction(module, vectorlane, op)
    for op in [o for o in walk(module.operation) if o.name == LANE]:
        _lane_reduction(op)
