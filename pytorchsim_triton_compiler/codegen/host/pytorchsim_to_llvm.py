"""convert-pytorchsim-to-llvm, host: the machine-neutral steps (passes/conversion/pytorchsim_to_llvm.py) with the
lane value's broadcast as its element 0 broadcast, vector.step as a constant, and no register-group or
scratchpad-reservation step: x86-64 and arm64 take the vectors as LLVM types."""
from mlir.dialects import arith, vector
from mlir.ir import Attribute, DenseI64ArrayAttr, InsertionPoint, Operation, VectorType
from mlir.passmanager import PassManager

from ...passes import forbidden_ops, pass_name
from ...passes.conversion.pytorchsim_to_llvm import STANDARD_STEPS
from ...passes.utils.ir_utils import walk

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


def steps(module):
    """Each vector.step as the dense constant of 0..n-1."""
    for op in [o for o in walk(module.operation) if o.name == "vector.step"]:
        vt = VectorType(op.results[0].type)
        with InsertionPoint(op), op.location:
            got = arith.ConstantOp(vt, Attribute.parse(f"dense<{list(range(vt.shape[0]))}> : {vt}")).result
        op.results[0].replace_all_uses_with(got)
        op.erase()


def run(module, *, dump=None, lap=None, **_):
    """Lower `module` to the LLVM dialect in place, refused when a pytorchsim op is left (the target lowers every one);
    nothing is reserved, so no reservations are returned."""
    left = forbidden_ops(("pytorchsim.*",), module)
    if left:
        raise RuntimeError(f"{NAME}: the host target left {', '.join(f'{n} x{c}' for n, c, _ in left)}, which the "
                           f"codegen does not lower. First one: {left[0][2]}")
    ctx = module.context
    lane_broadcasts(module)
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
