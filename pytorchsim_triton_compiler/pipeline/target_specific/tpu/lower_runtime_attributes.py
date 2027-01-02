"""tpu-lower-runtime-attributes: each runtime attribute record a call of the wrapper's write
(pipeline/common/runtime_attribute_lowering.py), a gather's index tile read at a coordinate from its lane's bank
(the lane and the offset the DMA's walk of the tile gives) through the address the banks lay out in memory."""
from ....support.bank_layout import bank_block_strides, bank_strides, is_uniform
from ....support.passes import pass_name
from ....support.ir_utils import elem_bytes, strides_and_offset
from ...common.runtime_attribute_lowering import lower

NAME = pass_name(__name__)


def run(module, *, timing=False, subtarget=None, **_):
    """Lower every record of `module`; the timed binary (`timing`) has none, as if never marked."""
    lower(module, NAME, read_entry, timing=timing, subtarget=subtarget)


def read_entry(module, source, at, subtarget, gather):
    """The entry of scratchpad buffer `source` at tile coordinate `at`, from the lane's bank and the offset in it that
    the DMA's walk of the tile gives (bank_block_strides), read by read_bank."""
    from mlir.dialects import arith, memref
    from mlir.ir import IndexType, IntegerAttr, MemRefType, ShapedType
    idx = IndexType.get()

    def cst(n):
        return arith.ConstantOp(idx, IntegerAttr.get(idx, n)).result

    shape = list(MemRefType(source.type).shape)
    lanes = subtarget.vector_lanes
    strides = list(bank_strides(source))
    lane = None
    if not is_uniform(source) and shape:
        outer, strides = bank_block_strides(shape, strides, 0, lanes)
        if outer > 1:
            lane = arith.RemUIOp(at[0], cst(lanes)).result
            at = [arith.DivUIOp(at[0], cst(lanes)).result] + at[1:]
        else:
            lane = at[0]
            at = [cst(0)] + at[1:]
    start = strides_and_offset(source.type)[1]
    offset = (memref.ExtractStridedMetadataOp(source).results[1]
              if start == ShapedType.get_dynamic_stride_or_offset() else cst(start))
    for c, s in zip(at, strides):
        offset = arith.AddIOp(offset, c if s == 1 else arith.MulIOp(c, cst(s)).result).result
    return read_bank(module, source, lane, offset, subtarget)


def read_bank(module, source, lane, offset, subtarget):
    """The element of scratchpad buffer `source` at element `offset` of lane `lane`'s bank, loaded through the
    address the banks lay out in memory: lane 0's bank, then `subtarget.spad_size` bytes on, each next lane's."""
    from mlir.dialects import arith, memref
    from mlir.ir import IndexType, IntegerAttr, IntegerType, MemRefType, Operation, Type
    idx, i64 = IndexType.get(), IntegerType.get_signless(64)
    elem = MemRefType(source.type).element_type

    def mul(v, n):
        return arith.MulIOp(v, arith.ConstantOp(idx, IntegerAttr.get(idx, n)).result).result

    at = mul(offset, elem_bytes(elem))
    if lane is not None:
        at = arith.AddIOp(at, mul(lane, subtarget.spad_size)).result
    addr = arith.AddIOp(memref.ExtractAlignedPointerAsIndexOp(source).result, at).result
    ptr = Operation.create("llvm.inttoptr", results=[Type.parse("!llvm.ptr")],
                           operands=[arith.IndexCastOp(i64, addr).result]).results[0]
    return Operation.create("llvm.load", results=[elem], operands=[ptr]).results[0]
