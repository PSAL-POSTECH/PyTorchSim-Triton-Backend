"""lower_math: every pytorchsim.math op onto the model's units (to_vcix writes them as VCIX). An f32 function
goes to the EUP, pushed (eup.push, its EUP_FUNCTION) and popped (eup.pop), exp as the v6e computes it, the 2^x
of x * log2(e); an f64 one, or any without an EUP, to its sfu.<function>. An f32 rank-1 vector minimum or maximum
no wider than a register group goes to the Misc unit's minimum / maximum, one instruction that carries a NaN as
the v6e's vmin.f32 / vmax.f32 do, where RISC-V's vfmin / vfmax drop it and LLVM adds a compare and merge to each.
What no unit takes is the standard op again, for the base ISA, and a standard math op left that the base ISA has
no instruction for is refused."""

from ....support.ir_utils import defined_outside, ops_held, walk
from ....support.math_ops import EXTREMES, FUNCTIONS, STANDARD, MathUnlowered, reissue, unlowered_math

from .pytorchsim_tpu import (
    EupPopOp, EupPushOp, MiscMaximumOp, MiscMinimumOp, SfuAtanOp, SfuCosOp, SfuErfOp, SfuExpOp, SfuLogOp, SfuSinOp,
    SfuTanhOp)
from ....support.vcix import bitcast, from_unit, to_unit, unit_vector
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

# Each math function the SFU computes, and its unit op (to_vcix writes the instruction).
_SFU = {"exp": SfuExpOp, "erf": SfuErfOp, "tanh": SfuTanhOp, "sin": SfuSinOp, "cos": SfuCosOp, "log": SfuLogOp,
        "atan": SfuAtanOp}
SFU_FUNCTIONS = {FUNCTIONS["math." + fn]: unit.OPERATION_NAME for fn, unit in _SFU.items()}

# The function each math op's eup.push names on its EUP_FUNCTION (to_vcix.EUP_ENCODINGS encodes it): exp pushes
# x * log2(e) to 2^x. An eup.push without the attribute computes 2^x, as the op's summary says.
EUP_FUNCTION = "pytorchsim_tpu.eup_function"
EUP_FUNCTIONS = {FUNCTIONS["math." + fn]: "exp2" if fn == "exp" else fn for fn in _SFU}

# The Misc unit's op each extreme becomes.
MISC_EXTREMES = {EXTREMES["arith.minimumf"]: MiscMinimumOp, EXTREMES["arith.maximumf"]: MiscMaximumOp}

FORBIDS = tuple(STANDARD)

FP_FMA_KEY = "tpu_vpu_fp_fma"


def run(module, *, subtarget, **_):
    """Every pytorchsim.math op onto its unit where it stands. An f32 function
    goes to the EUP when the machine states what the EUP holds (schedule_unit_instructions.eup_registers), else to its
    vcix.v.iv, and the function says why on EUP_PIPELINE. A standard math op left that the base ISA has no
    instruction for is refused."""
    from mlir.ir import StringAttr
    from ....contract.machine import ISA_MAX_LMUL
    from .schedule_unit_instructions import EUP_PIPELINE, LATENCY_KEY, QUEUE_KEY, eup_registers
    vlen = subtarget.vlen_bits
    has_eup = eup_registers(subtarget) is not None
    fuses = int(subtarget.cp.get(FP_FMA_KEY, 1)) != 0  # unsaid, the vector unit has the instruction
    for op in [o for o in walk(module.operation) if o.name in STANDARD]:
        if op.name in MISC_EXTREMES:
            _rewrite_extreme(op, vlen * ISA_MAX_LMUL)
            continue
        if op.name not in SFU_FUNCTIONS:
            _rewrite_standard(op)
            continue
        if is_f32_vector(op.results[0].type) and has_eup:
            _rewrite_eup(op, vlen, fuses)
            continue
        if is_f32_vector(op.results[0].type):
            func = op.parent
            while func is not None and func.name != "func.func":
                func = func.parent
            if func is not None:
                func.attributes[EUP_PIPELINE] = StringAttr.get(
                    f"the subtarget states no {QUEUE_KEY} and {LATENCY_KEY}: {STANDARD[op.name]} stays on the "
                    f"SFU's vcix.v.iv")
        _rewrite_transcendental(op, vlen, SFU_FUNCTIONS[op.name])
    math = unlowered_math(ops_held(module))
    if math:
        raise MathUnlowered(
            f"{', '.join(math)} reached the end of lower-math on {subtarget.name} (isa "
            f"{', '.join(subtarget.isa)}): the base ISA has no instruction for it, the target's passes do not "
            f"lower it, and no expansion of it exists here")
    return module


def _rewrite_extreme(op, bits):
    """`op`, a pytorchsim.math minimum or maximum, as its
    Misc op on the f32 words of both operands, if it is an f32 vector of at most `bits`, else as the arith op."""
    from mlir.dialects import arith
    from mlir.ir import F32Type, IntegerAttr, IntegerType, InsertionPoint, VectorType
    try:
        vt = VectorType(op.results[0].type)
    except (TypeError, ValueError):
        return _rewrite_standard(op)
    if len(vt.shape) != 1 or not isinstance(vt.element_type, F32Type) or vt.shape[0] * 32 > bits:
        return _rewrite_standard(op)
    n = vt.shape[0]
    i32, i64 = IntegerType.get_signless(32), IntegerType.get_signless(64)
    words, unit = VectorType.get([n], i32), VectorType.get([unit_vector(n)], i32)
    with InsertionPoint(op):
        vl = arith.ConstantOp(i64, IntegerAttr.get(i64, n)).result
        lhs, rhs = (to_unit(bitcast(v, words), n) for v in op.operands)
        got = bitcast(from_unit(MISC_EXTREMES[op.name](unit, lhs, rhs, vl).result, n), vt)
    op.results[0].replace_all_uses_with(got)
    op.erase()


def _rewrite_standard(op):
    """`op`, a pytorchsim.math op no unit takes, as the standard op of the same operands: left for the base ISA."""
    reissue(op, STANDARD[op.name])


def _rewrite_transcendental(op, vlen, unit_op):
    from mlir.ir import InsertionPoint, VectorType
    from ....contract.machine import ISA_MAX_LMUL
    try:
        vt = VectorType(op.results[0].type)
    except (TypeError, ValueError):
        raise NotImplementedError(f"{op.name} on a scalar: VCIX takes a vector register, and "
                                  f"legalize reissues every scalar transcendental as one: {op}")
    sew = _get_sew(vt.element_type)
    if len(vt.shape) != 1 or not sew:
        raise NotImplementedError(f"{op.name} on {vt}: the unit takes a rank-1 vector of "
                                  f"f32 or f64: {op}")
    if vt.shape[0] * sew > vlen * ISA_MAX_LMUL:
        raise NotImplementedError(f"{vt} is wider than one register group at LMUL "
                                  f"{ISA_MAX_LMUL}; legalize caps it: {op}")
    with InsertionPoint(op):
        new = _build_viv_padded(op.operands[0], vt, unit_op)
    op.results[0].replace_all_uses_with(new)
    op.erase()


def _get_sew(elt_ty):
    from mlir.ir import F32Type, F64Type, IndexType, IntegerType
    if isinstance(elt_ty, F32Type):
        return 32
    if isinstance(elt_ty, (F64Type, IndexType)):
        return 64
    if isinstance(elt_ty, IntegerType):
        return IntegerType(elt_ty).width
    return 0


def _build_viv_padded(operand, vt, unit_op):
    from mlir.ir import DenseI64ArrayAttr, Operation, VectorType

    def viv(v, ty):
        return Operation.create(unit_op, results=[ty], operands=[v]).results[0]

    def shuffle(v, ty, mask):
        return Operation.create("vector.shuffle", results=[ty], operands=[v, v],
                                attributes={"mask": DenseI64ArrayAttr.get(mask)}).results[0]

    w = vt.shape[0]
    if not w & (w - 1):
        return viv(operand, vt)
    wide_ty = VectorType.get([1 << (w - 1).bit_length()], vt.element_type)
    wide = shuffle(operand, wide_ty, [i if i < w else 0 for i in range(wide_ty.shape[0])])
    return shuffle(viv(wide, wide_ty), vt, list(range(w)))


# The EUP: eup.push and eup.pop, the pop taking the oldest push's result; nothing in between reads the EUP. A
# push computes its EUP_FUNCTION; exp's is 2^x (the v6e's vpow2), so exp(x) is the push of x * log2(e).
LOG2_E = 1.4426950408889634
PUSH, POP = EupPushOp.OPERATION_NAME, EupPopOp.OPERATION_NAME


def is_f32_vector(ty):
    from mlir.ir import F32Type, VectorType
    try:
        return isinstance(VectorType(ty).element_type, F32Type)
    except (TypeError, ValueError):
        return False


def _times_log2e(v, scale, vt, fuses):
    """`v` * log2(e) at the current point. On a machine that `fuses`, of `a - b` in a loop that does not make b (attention's
    row max over a row's trips) it is one fma, a * log2(e) - b * log2(e): the subtraction goes, and b's
    product is made once, before the loop; a b made every trip would cost a product each, so stays."""
    from mlir.ir import Operation
    from ....support.ir_utils import producer
    p = producer(v)
    body = p.block if p is not None else None
    if not fuses or p is None or p.name != "arith.subf" or len(list(v.uses)) != 1 or \
            body.owner.name not in ("affine.for", "scf.for") or not defined_outside(p.operands[1], body):
        return Operation.create("arith.mulf", results=[vt], operands=[v, scale]).results[0]
    from mlir.ir import InsertionPoint
    a, b = p.operands[0], p.operands[1]
    with InsertionPoint(body.owner):
        out_scale = Operation.create("arith.constant", results=[vt], attributes={
            "value": scale.owner.attributes["value"]}).results[0]
        bc = Operation.create("arith.mulf", results=[vt], operands=[b, out_scale]).results[0]
        nbc = Operation.create("arith.negf", results=[vt], operands=[bc]).results[0]
    return Operation.create("math.fma", results=[vt], operands=[a, scale, nbc]).results[0]


def push_and_pop(x, function):
    """The EUP's `function` (to_vcix.EUP_ENCODINGS) of `x`, a rank-1 vector of f32 no wider than a register group, at the
    current point: its push and its pop, at the next power of two of its length."""
    from mlir.ir import StringAttr, VectorType
    vt = VectorType(x.type)
    w = vt.shape[0]
    wide_ty = vt if not w & (w - 1) else VectorType.get([1 << (w - 1).bit_length()], vt.element_type)
    if wide_ty != vt:
        x = _shuffle(x, wide_ty, [i if i < w else 0 for i in range(wide_ty.shape[0])])
    EupPushOp(x).operation.attributes[EUP_FUNCTION] = StringAttr.get(function)
    got = EupPopOp(wide_ty).result
    return got if wide_ty == vt else _shuffle(got, vt, list(range(w)))


def _rewrite_eup(op, vlen, fuses):
    """`op`, an f32 function of SFU_FUNCTIONS, as the push of its operand (exp's times log2(e)) and its pop."""
    from mlir.ir import DenseElementsAttr, F32Type, FloatAttr, InsertionPoint, Operation, VectorType
    from ....contract.machine import ISA_MAX_LMUL
    vt = VectorType(op.results[0].type)
    if len(vt.shape) != 1:
        raise NotImplementedError(f"{op.name} on {vt}: the EUP takes a rank-1 vector of f32: {op}")
    if vt.shape[0] * 32 > vlen * ISA_MAX_LMUL:
        raise NotImplementedError(f"{vt} is wider than one register group at LMUL {ISA_MAX_LMUL}; "
                                  f"legalize caps it: {op}")
    exp = op.name == FUNCTIONS["math.exp"]
    with InsertionPoint(op):
        x = op.operands[0]
        if exp:
            scale = Operation.create("arith.constant", results=[vt], attributes={
                "value": DenseElementsAttr.get_splat(vt, FloatAttr.get(F32Type.get(), LOG2_E))}).results[0]
            x = _times_log2e(x, scale, vt, fuses)
        got = push_and_pop(x, EUP_FUNCTIONS[op.name])
    arg = op.operands[0]
    op.results[0].replace_all_uses_with(got)
    op.erase()
    from ....support.ir_utils import producer
    made = producer(arg)
    if exp and made is not None and made.name == "arith.subf" and not len(list(made.results[0].uses)):
        made.erase()


def _shuffle(v, ty, mask):
    from mlir.ir import DenseI64ArrayAttr, Operation
    return Operation.create("vector.shuffle", results=[ty], operands=[v, v],
                            attributes={"mask": DenseI64ArrayAttr.get(mask)}).results[0]


def max_lmul(loop):
    """The widest LMUL a vector loop whose own body holds an f32 function the EUP computes may take: the widest
    whose MIN_DEPTH + 1 groups the EUP holds while schedule_unit_instructions pipelines it (eup_registers), or None when
    every LMUL fits, the machine does not say what the EUP holds, or the loop holds no such function."""
    from ....contract import machine
    from .schedule_unit_instructions import eup_registers
    return eup_lmul(eup_registers(machine.subtarget())) if is_eup_loop(loop, _divides()) else None


def carried_lmul(loop):
    """The widest LMUL of what a vector loop whose trips the scheduler can overlap (trips_overlap) carries, a sum: what
    the vector ALU takes in a cycle (split_groups.arithmetic_group), as it stands in registers through all the trips,
    and wider trips overlap no more. None for another loop."""
    from ....contract import machine
    from .generic_sched.scheduler import issue_model
    from .generic_sched.split_groups import arithmetic_group
    return arithmetic_group(issue_model(machine.subtarget())) if len(loop.results) and trips_overlap(loop) else None


def is_eup_loop(loop, divides=()):
    """Is `loop` a vector loop whose own body holds an f32 function this lowering sends to the EUP, or one of the ops
    `divides` (lower_divide's, where the machine has them on the EUP)?"""
    from mlir.dialects import affine
    from ....support.vector_loops import VECTOR_LOOP
    if not isinstance(loop.opview, affine.AffineForOp) or VECTOR_LOOP not in loop.attributes:
        return False
    return any(_goes_to_the_eup(o, divides) for o in loop.regions[0].blocks[0].operations)


def _goes_to_the_eup(op, divides):
    return (op.name in SFU_FUNCTIONS or op.name in divides) and is_f32_vector(op.results[0].type)


def _divides():
    """The divides and square roots that go to the EUP of the machine in use (lower_divide)."""
    from ....contract import machine
    from . import lower_divide
    return lower_divide.MARKERS if lower_divide.on_the_eup(machine.subtarget()) else ()


def trips_overlap(loop):
    """Whether `loop` is one through the EUP (is_eup_loop) whose trips the scheduler can overlap: the machine's EUP is
    declared to it (scheduler.machine_units), and no function in the loop takes what comes of another's result or of the
    trip before. The unit takes the pushes in program order, trip by trip: where a trip pushes again once it has its
    first result, the next trip's first push stands behind that wait."""
    from ....contract import machine
    from .generic_sched.scheduler import machine_units
    divides = _divides()
    if not is_eup_loop(loop, divides) or "eup" not in machine_units(machine.subtarget().accel):
        return False
    body = loop.regions[0].blocks[0]
    behind = set(list(body.arguments)[1:])      # what comes of a function's result or of the trip before
    for o in body.operations:
        reads = any(v in behind for x in (o, *walk(o)) for v in x.operands)
        if reads and _goes_to_the_eup(o, divides):
            return False
        if reads or _goes_to_the_eup(o, divides):
            behind.update(o.results)
    return True


def eup_lmul(holds):
    """The widest LMUL whose MIN_DEPTH + 1 groups an EUP holding `holds` registers takes, or None when every LMUL
    fits or `holds` is unsaid (None)."""
    from ....contract.machine import ISA_MAX_LMUL
    from .schedule_unit_instructions import MIN_DEPTH
    fits = [1 << k for k in range(ISA_MAX_LMUL.bit_length()) if (MIN_DEPTH + 1) * (1 << k) <= (holds or 0)]
    return fits[-1] if fits and fits[-1] != ISA_MAX_LMUL else None
