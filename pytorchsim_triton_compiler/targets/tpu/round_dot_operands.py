"""round_dot_operands: a dot of two f32 operands that sums in f32 has both rounded to bf16 (to nearest even)
before it, as the v6e runs an f32 matmul at its default precision: the matrix unit has no f32 operand format
(Coprocessor examples/tpu/mxu.hpp), so its words are two bf16, and the sum stays f32. The cast is the one a
kernel writing `a.to(tl.bfloat16)` has, so the bf16 dot's lowering does the rest. Whatever input_precision
the kernel's tl.dot states is not kept: pytorchsim.dot does not carry it, and Triton spells an unset precision
and allow_tf32=False (Inductor's mm) as "ieee" alike (see the backend's allowed_dot_input_precisions). On a
machine stating FP8_B11_KEY, which has no E4M3FN convert, a dot of two E4M3FN operands has A widened to bf16 through
f32 (lower_fp8_convert), exactly, and B left for the unit to widen as it is pushed: the dot fold_widen_into_dot
makes. Any other dot whose operands differ in type is left as it is, for lower_matmul to refuse."""

from ...dialect import pytorchsim
from ...driver import machine
from ...passes.utils.ir_utils import elementwise_generic, funcs, name_of, op_of, walk
from .lower_fp8_convert import FP8_B11_KEY


def run(module, **_opts):
    """Each dot summed in f32: of f32 A and B, both rounded to bf16 in front of it; of E4M3FN A and B on a machine
    stating FP8_B11_KEY, A widened to bf16."""
    import mlir.ir as ir
    from mlir.dialects import arith
    b11 = int(machine.subtarget().cp.get(FP8_B11_KEY, 0))
    for f in funcs(module):
        for op in [op_of(o) for o in walk(f.operation) if name_of(o) == pytorchsim.DotOp.OPERATION_NAME]:
            bf16, f32 = ir.BF16Type.get(), ir.F32Type.get()
            if b11 and _tile_of(op.operands[2], ir.F32Type) and all(
                    _tile_of(op.operands[i], ir.Float8E4M3FNType) for i in (0, 1)):
                with ir.InsertionPoint(op):
                    op.operands[0] = elementwise_generic(
                        [op.operands[0]], bf16,
                        lambda x: arith.TruncFOp(bf16, arith.ExtFOp(f32, x).result).result, op.location)
                continue
            if not all(_tile_of(op.operands[i], ir.F32Type) for i in (0, 1, 2)):
                continue
            for i in (0, 1):
                with ir.InsertionPoint(op):
                    op.operands[i] = elementwise_generic([op.operands[i]], bf16,
                                                         lambda x: arith.TruncFOp(bf16, x).result, op.location)
    return module


def _tile_of(v, elt):
    """Is `v` a ranked tensor of element type `elt`, an mlir.ir type class?"""
    import mlir.ir as ir
    return (isinstance(v.type, ir.RankedTensorType)
            and isinstance(ir.RankedTensorType(v.type).element_type, elt))
