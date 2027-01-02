"""pytorchsim-split-row-gathers: a transfer whose index tile holds one entry a row, over several axes of its tile
(GATHERED_AXES), as one transfer per position of all of them but the first: the DMA reads one index a position of one
axis (gather_dim)."""

from ...dialect.pytorchsim import GATHERED_AXES, TransferOp, operand_number, tile_shape
from ...support.ir_utils import strides_and_offset, walk

MARKERS = (TransferOp.OPERATION_NAME,)


def run(module, **_opts):
    from mlir.ir import ArrayAttr, IntegerAttr
    for op in [o for o in walk(module.operation) if GATHERED_AXES in o.attributes]:
        _split(op, [IntegerAttr(a).value for a in ArrayAttr(op.attributes[GATHERED_AXES])])
    return module


def _split(op, axes):
    from mlir.dialects import affine, arith
    from mlir.ir import AffineMap, AffineExpr, AffineMapAttr, IndexType, InsertionPoint, IntegerAttr, IntegerType, Operation
    from ...dialect.pytorchsim import renumber_per_axis
    tx, shape = op.opview, list(tile_shape(op.opview.sram.type))
    row, *outer = axes
    ip, ivs = InsertionPoint(op), []
    with op.location:
        for d in outer:
            loop = affine.AffineForOp(0, shape[d], 1, ip=ip)
            ivs.append(loop.induction_variable)
            with InsertionPoint(loop.body):
                affine.AffineYieldOp([])
            ip = InsertionPoint.at_block_terminator(loop.body)
        kept = [d for d in range(len(shape)) if d not in outer]
        strides, _ = strides_and_offset(tx.sram.type)
        with ip:
            expr = AffineExpr.get_dim(0)
            for k, d in enumerate(outer):
                expr = expr + AffineExpr.get_dim(k + 1) * strides[d]
            at = Operation.create("affine.apply", results=[IndexType.get()], operands=[tx.sram_offset, *ivs], attributes={
                "map": AffineMapAttr.get(AffineMap.get(len(ivs) + 1, 0, [expr]))}).results[0]
            moved = {"sram": _view(tx.sram, kept, {}), "sram_offset": at, "gather_indices": _view(
                tx.gather_indices, [0], dict(enumerate(ivs, 1)))}
            part = op.clone()
            del part.attributes[GATHERED_AXES]
            for name, v in moved.items():
                part.operands[operand_number(part, name)] = v
            renumber_per_axis(part, [[d] for d in kept], shape)
            part.attributes["gather_dim"] = IntegerAttr.get(IntegerType.get_signless(64), kept.index(row))
    op.erase()


def _view(buffer, kept, at):
    """The view of `buffer` along its axes `kept`, at the positions `at` {axis: index} on the others, 0 where not
    given."""
    from mlir.ir import DenseI32ArrayAttr, DenseI64ArrayAttr, MemRefType, Operation, ShapedType, StridedLayoutAttr
    ty = MemRefType(buffer.type)
    strides, offset = strides_and_offset(ty)
    dynamic = ShapedType.get_dynamic_stride_or_offset()
    out = MemRefType.get([ty.shape[d] for d in kept], ty.element_type,
                         layout=StridedLayoutAttr.get(dynamic if at else offset, [strides[d] for d in kept]),
                         memory_space=ty.memory_space)
    return Operation.create("memref.subview", results=[out], operands=[buffer, *(at[d] for d in sorted(at))], attributes={
        "static_offsets": DenseI64ArrayAttr.get([dynamic if d in at else 0 for d in range(ty.rank)]),
        "static_sizes": DenseI64ArrayAttr.get([ty.shape[d] if d in kept else 1 for d in range(ty.rank)]),
        "static_strides": DenseI64ArrayAttr.get([1] * ty.rank),
        "operandSegmentSizes": DenseI32ArrayAttr.get([1, len(at), 0, 0])}).results[0]
