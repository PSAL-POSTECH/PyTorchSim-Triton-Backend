"""convert-pytorchsim-to-llvm, host: the machine-neutral steps (passes/conversion/pytorchsim_to_llvm.py) with the
lane value's broadcast as its element 0 broadcast, vector.step as a constant, and no register-group or
scratchpad-reservation step: x86-64 and arm64 take the vectors as LLVM types; strided accesses are scalar ones."""
from mlir.dialects import arith, llvm, memref, vector
from mlir.ir import (
    Attribute, DenseI64ArrayAttr, IndexType, InsertionPoint, IntegerAttr, IntegerType, Operation,
    VectorType)
from mlir.passmanager import PassManager

from ...passes import pass_name
from ...passes.conversion.pytorchsim_to_llvm import STANDARD_STEPS
from ...passes.utils.ir_utils import elem_bytes, strides_and_offset, walk
from ...passes.utils.liveness import lower_program_ids

NAME = pass_name(__name__)

STEPS = list(STANDARD_STEPS)
STEPS.insert(STEPS.index("convert-math-to-llvm") + 1, "convert-math-to-libm")
STEPS.insert(STEPS.index("convert-math-to-libm") + 1, "convert-vector-to-llvm")
STEPS.insert(len(STEPS) - 1, "convert-ub-to-llvm")
"""The standard steps, and the poison the vector lowerings leave as the ub dialect made LLVM before the casts go."""
PIPELINE = "builtin.module(" + ",".join(STEPS) + ")"


def lane_broadcasts(module):
    """Each vector.broadcast of a vector of one element is the broadcast of that element."""
    for op in [o for o in walk(module.operation) if o.name == "vector.broadcast"]:
        src = op.operands[0]
        try:
            st = VectorType(src.type)
        except (TypeError, ValueError):
            continue
        if not all(d == 1 for d in st.shape):
            continue
        with InsertionPoint(op), op.location:
            one = Operation.create("vector.extract", results=[st.element_type], operands=[src], attributes={
                "static_position": DenseI64ArrayAttr.get([0] * len(st.shape))}).results[0]
            wide = vector.BroadcastOp(op.results[0].type, one).result
        op.results[0].replace_all_uses_with(wide)
        op.erase()


def lower_strided_accesses(module):
    """Every pytorchsim.strided_load/store as `count` scalar accesses `stride` elements apart from the first element's
    address: llc of the host crashes on llvm's vp.strided intrinsics, whatever their mask; the lanes past `count` of a
    load are zero."""
    from mlir.ir import ShapedType
    idx, i64 = IndexType.get(), IntegerType.get_signless(64)
    ptr = llvm.PointerType.get(0)
    for op in [o for o in walk(module.operation) if o.name in ("pytorchsim.strided_load", "pytorchsim.strided_store")]:
        load = op.name == "pytorchsim.strided_load"
        vec = op.results[0] if load else op.operands[0]
        mem = op.operands[0 if load else 1]
        indices = list(op.operands)[1 if load else 2:]
        vt = VectorType(vec.type)
        n, esize = vt.shape[0], elem_bytes(vt.element_type)
        so = strides_and_offset(mem)
        if so is None or ShapedType.get_dynamic_stride_or_offset() in list(so[0]) + [so[1]]:
            raise NotImplementedError(f"a strided access through a memref with no static layout: {op}")
        count = min(IntegerAttr(op.attributes["count"]).value, n)
        stride = IntegerAttr(op.attributes["stride"]).value
        with InsertionPoint(op), op.location:
            def cst(ty, v):
                return arith.ConstantOp(ty, IntegerAttr.get(ty, v)).result
            off = cst(idx, so[1])
            for i, st in zip(indices, so[0]):
                off = arith.AddIOp(off, arith.MulIOp(i, cst(idx, st)).result).result
            addr = arith.AddIOp(memref.ExtractAlignedPointerAsIndexOp(mem).result,
                                arith.MulIOp(off, cst(idx, esize)).result).result
            base = arith.IndexCastOp(i64, addr).result
            acc = None
            if load:
                zero = Attribute.parse(f"dense<0> : {vt}") if isinstance(vt.element_type, IntegerType) else \
                    Attribute.parse(f"dense<0.0> : {vt}")
                acc = arith.ConstantOp(vt, zero).result
            for k in range(count):
                at = llvm.IntToPtrOp(ptr, arith.AddIOp(base, cst(i64, k * stride * esize)).result).result
                if load:
                    one = Operation.create("llvm.load", results=[vt.element_type], operands=[at],
                                           attributes={"alignment": IntegerAttr.get(i64, 1)}).results[0]
                    acc = Operation.create("vector.insert", results=[vt], operands=[one, acc], attributes={
                        "static_position": DenseI64ArrayAttr.get([k])}).results[0]
                else:
                    one = Operation.create("vector.extract", results=[vt.element_type], operands=[vec], attributes={
                        "static_position": DenseI64ArrayAttr.get([k])}).results[0]
                    Operation.create("llvm.store", operands=[one, at], attributes={"alignment": IntegerAttr.get(i64, 1)})
            if load:
                op.results[0].replace_all_uses_with(acc)
        op.operation.erase()


def steps(module):
    """Each vector.step as the dense constant of 0..n-1."""
    for op in [o for o in walk(module.operation) if o.name == "vector.step"]:
        vt = VectorType(op.results[0].type)
        with InsertionPoint(op), op.location:
            got = arith.ConstantOp(vt, Attribute.parse(f"dense<{list(range(vt.shape[0]))}> : {vt}")).result
        op.results[0].replace_all_uses_with(got)
        op.erase()


def run(module, *, dump=None, lap=None, **_):
    """Lower `module` to the LLVM dialect in place; nothing is reserved, so no reservations are returned."""
    ctx = module.context
    lower_program_ids(module)
    lane_broadcasts(module)
    lower_strided_accesses(module)
    steps(module)
    if lap is not None:
        lap(f"{NAME}: its own steps")
    if dump is None:
        PassManager.parse(PIPELINE, ctx).run(module.operation)
    else:
        for step in STEPS:
            PassManager.parse(f"builtin.module({step})", ctx).run(module.operation)
            dump(step.split("{")[0].split("(")[-1].rstrip(")"), module)
    return []
