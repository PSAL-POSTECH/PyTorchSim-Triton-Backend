"""lower_math: every pytorchsim.math op onto the model's units (to_vcix writes them as VCIX). An f32 or bf16 function
goes to the EUP, pushed (eup.push, its EUP_FUNCTION) and popped (eup.pop), exp as the v6e computes it, the 2^x
of x * log2(e); an f64 one, or any without an EUP, to its sfu.<function>. An f32 rank-1 vector minimum or maximum
no wider than a register goes to the Misc unit's minimum / maximum, one instruction that carries a NaN as
the v6e's vmin.f32 / vmax.f32 do, where RISC-V's vfmin / vfmax drop it and LLVM adds a compare and merge to each.
A conversion between vectors of f32 and bf16 goes to the Misc unit's pack or unpack, on 32-bit words: the vector
configuration stays that of the f32 ops around it, where vfncvtbf16 and vfwcvtbf16 ask one of 16 bits. An f32 value
converted to bf16 and back is rounded in place, by one interleaved pack with zeros.
What no unit takes is the standard op again, for the base ISA, and a standard math op left that the base ISA has
no instruction for is refused."""

from ....support.ir_utils import defined_outside, elem_bits, name_of, ops_held, producer, walk
from ....support.math_ops import EXTREMES, FUNCTIONS, STANDARD, MathUnlowered, reissue, unlowered_math

from .register_parts import erase_unread_packs, round_in_place
from .pytorchsim_tpu import (
    EupPopOp, EupPushOp, MiscMaximumOp, MiscMinimumOp, MiscPackOp, MiscUnpackLoOp, SfuAtanOp, SfuCosOp, SfuErfOp,
    SfuExpOp, SfuLogOp, SfuSinOp, SfuTanhOp)
from ....support.vcix import bitcast, from_unit, i64, to_unit, unit_vector
from ....support.vector_loops import build_shuffle, get_vector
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

TRUNCATE, EXTEND = "arith.truncf", "arith.extf"

FORBIDS = tuple(STANDARD)

FP_FMA_KEY = "tpu_vpu_fp_fma"


def run(module, *, subtarget, **_):
    """Every pytorchsim.math op onto its unit where it stands. An f32 or bf16 function
    goes to the EUP when the machine states what the EUP holds (schedule_unit_instructions.eup_registers), else to its
    vcix.v.iv, and the function says why on EUP_PIPELINE. A standard math op left that the base ISA has no
    instruction for is refused."""
    from mlir.ir import StringAttr
    from .schedule_unit_instructions import EUP_PIPELINE, LATENCY_KEY, QUEUE_KEY, eup_registers
    vlen = subtarget.vlen_bits
    has_eup = eup_registers(subtarget) is not None
    fuses = int(subtarget.cp.get(FP_FMA_KEY, 1)) != 0  # unsaid, the vector unit has the instruction
    for op in walk(module.operation, *STANDARD):
        if op.name in MISC_EXTREMES:
            _rewrite_extreme(op, vlen)
            continue
        if op.name not in SFU_FUNCTIONS:
            _rewrite_standard(op)
            continue
        if is_eup_vector(op.results[0].type) and has_eup:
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
    erase_unread_packs(module.operation)
    conversions = [o for o in walk(module.operation) if _is_misc_conversion(o, vlen)]
    for op in sorted(conversions, key=lambda o: o.name == TRUNCATE):        # an extend reads the truncate before it
        if op.name == TRUNCATE:
            _rewrite_truncate(op)
        else:
            _rewrite_extend(op, vlen)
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


def _is_misc_conversion(op, bits):
    """Whether `op` converts between rank-1 vectors of f32 and bf16, its f32 vector padded to a power of two within
    `bits`, in the default rounding mode."""
    from mlir.ir import BF16Type, F32Type
    if op.name not in (TRUNCATE, EXTEND) or "roundingmode" in op.attributes:
        return False
    source, result = get_vector(op.operands[0]), get_vector(op.results[0])
    wide, narrow = (source, result) if op.name == TRUNCATE else (result, source)
    return (None not in (source, result) and isinstance(wide[1], F32Type) and isinstance(narrow[1], BF16Type)
            and unit_vector(wide[0]) * 32 <= bits)


def _rewrite_truncate(op):
    """The f32 -> bf16 `op` as the lower half of a pack of its value with itself, if anything reads it."""
    from mlir.dialects import vector
    from mlir.ir import BF16Type, InsertionPoint, VectorType
    if not list(op.results[0].uses):
        return op.erase()
    n = get_vector(op.results[0])[0]
    width = unit_vector(n)
    with InsertionPoint(op), op.location:
        words = _resize(bitcast(op.operands[0], _words(n)), 0, width)
        packed = MiscPackOp(_words(width), words, words, vl=_vl(n)).result
        halves = vector.BitCastOp(VectorType.get([2 * width], BF16Type.get()), packed).result
        op.results[0].replace_all_uses_with(_resize(halves, 0, n))
    op.erase()


def _rewrite_extend(op, bits):
    """The bf16 -> f32 `op` as an unpack of the lower half of a register, or, of a value converted from f32, as that
    value rounded in place."""
    from mlir.dialects import vector
    from mlir.ir import InsertionPoint
    n = get_vector(op.results[0])[0]
    width = unit_vector(n)
    narrowed = producer(op.operands[0])
    with InsertionPoint(op), op.location:
        if name_of(narrowed) == TRUNCATE and _is_misc_conversion(narrowed, bits):
            wide = round_in_place(_resize(bitcast(narrowed.operands[0], _words(n)), 0, width))
        else:
            words = vector.BitCastOp(_words(width), _resize(op.operands[0], 0, 2 * width)).result
            wide = MiscUnpackLoOp(_words(width), words, _vl(n)).result
        op.results[0].replace_all_uses_with(bitcast(_resize(wide, 0, n), op.results[0].type))
    op.erase()


def _resize(v, offset, size):
    """The `size` elements of `v` from `offset`, undefined past its end."""
    from mlir.ir import Location
    length, element = get_vector(v)
    if length == size:
        return v
    return build_shuffle(v, element, [i if i < length else -1 for i in range(offset, offset + size)], Location.current)


def _words(n):
    from mlir.ir import IntegerType, VectorType
    return VectorType.get([n], IntegerType.get_signless(32))


def _vl(n):
    from mlir.dialects import arith
    from mlir.ir import IntegerType
    return arith.ConstantOp(IntegerType.get_signless(64), i64(n)).result


def _rewrite_standard(op):
    """`op`, a pytorchsim.math op no unit takes, as the standard op of the same operands: left for the base ISA."""
    reissue(op, STANDARD[op.name])


def _rewrite_transcendental(op, vlen, unit_op):
    from mlir.ir import InsertionPoint, VectorType
    try:
        vt = VectorType(op.results[0].type)
    except (TypeError, ValueError):
        raise NotImplementedError(f"{op.name} on a scalar: VCIX takes a vector register, and "
                                  f"legalize reissues every scalar transcendental as one: {op}")
    sew = _get_sew(vt.element_type)
    if len(vt.shape) != 1 or not sew:
        raise NotImplementedError(f"{op.name} on {vt}: the unit takes a rank-1 vector of "
                                  f"f32 or f64: {op}")
    if vt.shape[0] * sew > vlen:
        raise NotImplementedError(f"{vt} is wider than a register; legalize caps it: {op}")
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


def is_eup_vector(ty):
    """Is `ty` a vector of the types the EUP computes in, f32 and bf16?"""
    from mlir.ir import BF16Type, VectorType
    try:
        return isinstance(VectorType(ty).element_type, BF16Type) or is_f32_vector(ty)
    except (TypeError, ValueError):
        return False


def get_splat(v):
    """The value every element of `v`, a constant, holds, or None."""
    from mlir.ir import DenseElementsAttr, FloatAttr
    p = producer(v)
    if p is None or p.name != "arith.constant":
        return None
    dense = DenseElementsAttr(p.attributes["value"])
    return FloatAttr(dense.get_splat_value()).value if dense.is_splat else None


def _times_log2e(v, scale, vt, fuses):
    """`v` * log2(e) at the current point. On a machine that `fuses`, of `a - b` in a loop that does not make b (attention's
    row max over a row's trips) it is one fma, a * log2(e) - b * log2(e): the subtraction goes, and b's
    product is made once, before the loop; a b made every trip would cost a product each, so stays. Zvfbfa has
    no bf16 fma of one width. Of a * c, c a constant (-1 in `-a`), it is a * (c * log2(e)), and a where that is 1, as in
    the exp a 2^a is expanded to."""
    from mlir.ir import DenseElementsAttr, FloatAttr, Operation
    from ....support.ir_utils import producer
    p = producer(v)
    body = p.block if p is not None else None
    factor = -1.0 if name_of(p) == "arith.negf" else get_splat(p.operands[1]) if name_of(p) == "arith.mulf" else None
    if factor is not None:
        value = FloatAttr.get(vt.element_type, factor * LOG2_E)
        if value == FloatAttr.get(vt.element_type, 1.0):
            return p.operands[0]
        scale = Operation.create("arith.constant", results=[vt], attributes={
            "value": DenseElementsAttr.get_splat(vt, value)}).results[0]
        return Operation.create("arith.mulf", results=[vt], operands=[p.operands[0], scale]).results[0]
    if not fuses or not is_f32_vector(vt) or p is None or p.name != "arith.subf" or len(list(v.uses)) != 1 or \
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
    """The EUP's `function` (to_vcix.EUP_ENCODINGS) of `x`, a rank-1 vector of f32 or bf16 no wider than a register,
    at the current point: its push and its pop, at the next power of two of its length."""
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
    """`op`, an f32 or bf16 function of SFU_FUNCTIONS, as the push of its operand (exp's times log2(e)) and its pop."""
    from mlir.ir import DenseElementsAttr, FloatAttr, InsertionPoint, Operation, VectorType
    vt = VectorType(op.results[0].type)
    if len(vt.shape) != 1:
        raise NotImplementedError(f"{op.name} on {vt}: the EUP takes a rank-1 vector of f32 or bf16: {op}")
    if vt.shape[0] * elem_bits(vt.element_type) > vlen:
        raise NotImplementedError(f"{vt} is wider than a register; legalize caps it: {op}")
    exp = op.name == FUNCTIONS["math.exp"]
    with InsertionPoint(op):
        x = op.operands[0]
        if exp:
            scale = Operation.create("arith.constant", results=[vt], attributes={
                "value": DenseElementsAttr.get_splat(vt, FloatAttr.get(vt.element_type, LOG2_E))}).results[0]
            x = _times_log2e(x, scale, vt, fuses)
        got = push_and_pop(x, EUP_FUNCTIONS[op.name])
    arg = op.operands[0]
    op.results[0].replace_all_uses_with(got)
    op.erase()
    from ....support.ir_utils import producer
    made = producer(arg)
    if exp and name_of(made) in ("arith.subf", "arith.negf", "arith.mulf") and not len(list(made.results[0].uses)):
        made.erase()


def _shuffle(v, ty, mask):
    from mlir.ir import DenseI64ArrayAttr, Operation
    return Operation.create("vector.shuffle", results=[ty], operands=[v, v],
                            attributes={"mask": DenseI64ArrayAttr.get(mask)}).results[0]


def is_eup_loop(loop, divides=()):
    """Is `loop` a vector loop whose own body holds a function this lowering sends to the EUP, or one of the ops
    `divides` (lower_divide's, where the machine has them on the EUP)?"""
    from mlir.dialects import affine
    from ....support.vector_loops import VECTOR_LOOP
    if not isinstance(loop.opview, affine.AffineForOp) or VECTOR_LOOP not in loop.attributes:
        return False
    return any(_goes_to_the_eup(o, divides) for o in loop.regions[0].blocks[0].operations)


def _goes_to_the_eup(op, divides):
    return (op.name in SFU_FUNCTIONS or op.name in divides) and is_eup_vector(op.results[0].type)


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
