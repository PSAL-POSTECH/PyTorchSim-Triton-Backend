"""pytorchsim-round-dot-operands: a dot of two f32 operands that sums in f32 has both rounded to bf16 (to nearest even)
before it, as the v6e runs an f32 matmul at its default precision: the matrix unit has no f32 operand format
(Coprocessor examples/tpu/mxu.hpp), so its words are two bf16, and the sum stays f32. The cast is the one a
kernel writing `a.to(tl.bfloat16)` has, so the bf16 dot's lowering does the rest. Whatever input_precision
the kernel's tl.dot states is not kept: pytorchsim.dot does not carry it, and Triton spells an unset precision
and allow_tf32=False (Inductor's mm) as "ieee" alike (see the backend's allowed_dot_input_precisions). A dot
whose operands differ in type is left as it is, for lower_matmul to refuse."""

from ...dialect import pytorchsim
from ..utils.ir_utils import elementwise_generic, funcs, name_of, op_of, walk


def run(module, **_opts):
    """Each dot of f32 A and B whose sum is f32, its operands rounded to bf16 in front of it."""
    import mlir.ir as ir
    from mlir.dialects import arith
    for f in funcs(module):
        for op in [op_of(o) for o in walk(f.operation) if name_of(o) == pytorchsim.DotOp.OPERATION_NAME]:
            if not all(_f32_tile(op.operands[i]) for i in (0, 1, 2)):
                continue
            bf16 = ir.BF16Type.get()
            for i in (0, 1):
                with ir.InsertionPoint(op):
                    op.operands[i] = elementwise_generic([op.operands[i]], bf16,
                                                         lambda x: arith.TruncFOp(bf16, x).result, op.location)
    return module


def _f32_tile(v):
    import mlir.ir as ir
    return (isinstance(v.type, ir.RankedTensorType)
            and isinstance(ir.RankedTensorType(v.type).element_type, ir.F32Type))
