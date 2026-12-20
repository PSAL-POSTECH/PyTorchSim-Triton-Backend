"""tpu-lower-runtime-attributes: each runtime attribute record a call of the wrapper's write
(pipeline/common/runtime_attribute_lowering.py), a gather's index tile read from its lane's bank through the address
the banks lay out in memory."""
from ....support.passes import pass_name
from ....support.ir_utils import elem_bytes
from ...common.runtime_attribute_lowering import lower

NAME = pass_name(__name__)


def run(module, *, timing=False, subtarget=None, vectorlane=None, **_):
    """Lower every record of `module`; the timed binary (`timing`) has none, as if never marked."""
    lower(module, NAME, read_bank, timing=timing, subtarget=subtarget, vectorlane=vectorlane)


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
