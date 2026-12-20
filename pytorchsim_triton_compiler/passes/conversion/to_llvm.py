"""convert-to-llvm, the one conversion to the LLVM dialect both codegens run: the registered MLIR passes in STEPS, after
the retyped bank views as casts, the strided accesses as vp.strided intrinsics and, for the timed binary, the asserts
erased; a pytorchsim op left past them is refused. What is the machine's own (the scratchpad's reservation) is the
codegen's."""
from .. import forbidden_ops, pass_name

NAME = pass_name(__name__)

STEPS = [
    "convert-linalg-to-loops",
    "convert-vector-to-scf{full-unroll=true}",
    "lower-affine",
    "expand-strided-metadata",
    "finalize-memref-to-llvm",
    "func.func(lower-vector-multi-reduction)",
    "convert-vector-to-llvm",
    "convert-arith-to-llvm",
    "convert-math-to-llvm",
    "convert-math-to-libm",
    "convert-vector-to-llvm",
    "convert-scf-to-cf",
    "convert-cf-to-llvm",
    "convert-func-to-llvm",
    "convert-arith-to-llvm",
    "convert-index-to-llvm",
    "convert-ub-to-llvm",
    "reconcile-unrealized-casts",
]

PIPELINE = "builtin.module(" + ",".join(STEPS) + ")"


def lower_strided_accesses(module):
    """Every pytorchsim.strided_load/store -> llvm.intr.experimental.vp.strided.load/store at the
    first element's byte address, `stride` elements apart, reading no more than `count`; the
    pointer is in SPAD_SPACE when the memref is, so a scratchpad access is a space-1 one."""
    from mlir.dialects import arith, llvm, memref
    from mlir.ir import (
        DenseElementsAttr, IndexType, InsertionPoint, IntegerAttr, IntegerType, Operation, ShapedType,
        VectorType)
    from ..utils.bank_layout import SPAD_SPACE, in_scratchpad
    from ..utils.ir_utils import elem_bytes, strides_and_offset, walk
    idx, i1, i32, i64 = (IndexType.get(), IntegerType.get_signless(1),
                         IntegerType.get_signless(32), IntegerType.get_signless(64))
    for op in [o for o in walk(module.operation)
               if o.name in ("pytorchsim.strided_load", "pytorchsim.strided_store")]:
        load = op.name == "pytorchsim.strided_load"
        vec = op.results[0] if load else op.operands[0]
        mem = op.operands[0 if load else 1]
        indices = list(op.operands)[1 if load else 2:]
        n = VectorType(vec.type).shape[0]
        esize = elem_bytes(VectorType(vec.type).element_type)
        so = strides_and_offset(mem)
        if so is None or ShapedType.get_dynamic_stride_or_offset() in list(so[0]) + [so[1]]:
            raise NotImplementedError(f"a strided access through a memref with no static layout: {op}")
        with InsertionPoint(op):
            def cst(ty, v):
                return arith.ConstantOp(ty, IntegerAttr.get(ty, v)).result
            off = cst(idx, so[1])
            for i, st in zip(indices, so[0]):
                off = arith.AddIOp(off, arith.MulIOp(i, cst(idx, st)).result).result
            addr = arith.AddIOp(memref.ExtractAlignedPointerAsIndexOp(mem).result,
                                arith.MulIOp(off, cst(idx, esize)).result).result
            space = SPAD_SPACE if in_scratchpad(mem.type) else 0
            ptr = llvm.IntToPtrOp(llvm.PointerType.get(space),
                                  arith.IndexCastOp(i64, addr).result).result
            mask = arith.ConstantOp(VectorType.get([n], i1), DenseElementsAttr.get_splat(
                VectorType.get([n], i1), IntegerAttr.get(i1, 1))).result
            tail = [cst(i64, IntegerAttr(op.attributes["stride"]).value * esize), mask,
                    cst(i32, min(IntegerAttr(op.attributes["count"]).value, n))]
            if load:
                got = Operation.create("llvm.intr.experimental.vp.strided.load",
                                       results=[vec.type], operands=[ptr] + tail).results[0]
                op.results[0].replace_all_uses_with(got)
            else:
                Operation.create("llvm.intr.experimental.vp.strided.store", results=[],
                                 operands=[vec, ptr] + tail)
        op.operation.erase()


def _remove_asserts(module):
    """Every cf.assert out of the timed binary: gem5 runs it over data no one reads, where an index or a value
    check of the real data would fail and end the run before its last dump."""
    from ..utils.ir_utils import walk
    for op in [o for o in walk(module.operation) if o.name == "cf.assert"]:
        op.operation.erase()


def run(module, *, timing=False, dump=None, lap=None, **_):
    """Lower `module` to the LLVM dialect in place, refused when a pytorchsim op is left (the target lowers every
    one); `dump(name, module)`, when given, runs after each step. No scratchpad is reserved here: no reservations
    are returned."""
    from mlir.passmanager import PassManager
    from ..utils.bank_layout import lower_retyped_views
    ctx = module.context
    if timing:
        _remove_asserts(module)
    lower_retyped_views(module)
    lower_strided_accesses(module)
    left = forbidden_ops(("pytorchsim.*",), module)
    if left:
        raise RuntimeError(f"{NAME}: the target left {', '.join(f'{n} x{c}' for n, c, _ in left)}, which the "
                           f"codegen does not lower. First one: {left[0][2]}")
    if lap is not None:
        lap(f"{NAME}: its own steps")
    if dump is None:
        PassManager.parse(PIPELINE, ctx).run(module.operation)
    else:
        for step in STEPS:
            PassManager.parse(f"builtin.module({step})", ctx).run(module.operation)
            dump(step.split("{")[0].split("(")[-1].rstrip(")"), module)
    return []
