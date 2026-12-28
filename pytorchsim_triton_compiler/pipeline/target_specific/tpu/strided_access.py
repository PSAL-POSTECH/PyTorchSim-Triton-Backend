"""strided_access: what tpu-lower-strided-load and tpu-lower-strided-store share, the togsim.access record of a strided
access and the pointer and the trailing operands of the llvm.intr.experimental.vp.strided intrinsic that makes it."""
from mlir.dialects import arith, llvm, memref
from mlir.ir import (
    DenseElementsAttr, IndexType, IntegerAttr, IntegerType, Operation, ShapedType, VectorType)

from ....dialect.pytorchsim import Direction, direction_attr
from ....support.bank_layout import SPAD_SPACE, in_scratchpad
from ....support.ir_utils import elem_bytes, strides_and_offset


def lower(op, load):
    """At `op`'s place, the togsim.access record of its buffer, then the address code: the intrinsic's pointer, at the
    first element's byte address in SPAD_SPACE when the memref is in the scratchpad, and its trailing operands (the
    byte stride, an all-true mask, the element count, `count` or the vector's length when that is less)."""
    idx, i1, i32, i64 = (IndexType.get(), IntegerType.get_signless(1),
                         IntegerType.get_signless(32), IntegerType.get_signless(64))
    vec = op.results[0] if load else op.operands[0]
    mem = op.operands[0 if load else 1]
    indices = list(op.operands)[1 if load else 2:]
    n = VectorType(vec.type).shape[0]
    esize = elem_bytes(VectorType(vec.type).element_type)
    so, dynamic = strides_and_offset(mem), ShapedType.get_dynamic_stride_or_offset()
    if so is None or dynamic in so[0]:
        raise NotImplementedError(f"a strided access through a memref with no static layout: {op}")
    Operation.create("togsim.access", results=[], operands=[mem], attributes={
        "direction": direction_attr(Direction.load if load else Direction.store)}, loc=op.location)

    def cst(ty, v):
        return arith.ConstantOp(ty, IntegerAttr.get(ty, v)).result
    off = memref.ExtractStridedMetadataOp(mem).results[1] if so[1] == dynamic else cst(idx, so[1])
    for i, st in zip(indices, so[0]):
        off = arith.AddIOp(off, arith.MulIOp(i, cst(idx, st)).result).result
    addr = arith.AddIOp(memref.ExtractAlignedPointerAsIndexOp(mem).result,
                        arith.MulIOp(off, cst(idx, esize)).result).result
    space = SPAD_SPACE if in_scratchpad(mem.type) else 0
    ptr = llvm.IntToPtrOp(llvm.PointerType.get(space), arith.IndexCastOp(i64, addr).result).result
    mask = arith.ConstantOp(VectorType.get([n], i1), DenseElementsAttr.get_splat(
        VectorType.get([n], i1), IntegerAttr.get(i1, 1))).result
    return ptr, [cst(i64, IntegerAttr(op.attributes["stride"]).value * esize), mask,
                 cst(i32, min(IntegerAttr(op.attributes["count"]).value, n))]
