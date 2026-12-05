"""The TPU's vector unit as VectorFacts: the math the base ISA does in one instruction (RVV_MATH), the
register groups (GROUPS), the reduction instructions of a lane's row (lane_reduction_instruction) and the
subtarget's register file."""
from ..compiler import VectorFacts

RVV_MATH = ("math.absf", "math.sqrt", "math.rsqrt", "math.ceil", "math.floor",
            "math.trunc", "math.roundeven", "math.round", "math.copysign",
            "math.fma")

GROUPS = (1, 2, 4, 8)

_FLOAT_REDUCE = {"add": "vfredusum", "maxnumf": "vfredmax", "minnumf": "vfredmin"}

_INT_REDUCE = {"add": "vredsum", "maxsi": "vredmax", "minsi": "vredmin", "maxui": "vredmaxu",
               "minui": "vredminu", "and": "vredand", "or": "vredor", "xor": "vredxor"}


def lane_reduction_instruction(kind, elem):
    """The RVV reduction that folds `kind` over `elem`, or None when the V extension has none."""
    from mlir.ir import F32Type, F64Type, IntegerType
    if isinstance(elem, (F32Type, F64Type)):
        return _FLOAT_REDUCE.get(kind)
    if isinstance(elem, IntegerType) and elem.width in (8, 16, 32, 64):
        return _INT_REDUCE.get(kind)
    return None


def _lane_reduces(kind, elem):
    return lane_reduction_instruction(kind, elem) is not None


def vector_facts(subtarget):
    """The vector unit on `subtarget`: RVV_MATH natively, its vector registers, GROUPS, the reductions RVV has."""
    return VectorFacts(native_math=frozenset(RVV_MATH), registers=subtarget.vector_registers, groups=GROUPS,
                       lane_reduces=_lane_reduces)
