"""vector_loops: the vector loops pytorchsim-vectorize makes, as the passes after it and the targets
read them -- the mark on a vector loop (VECTOR_LOOP),
the vector.CombiningKind each combiner a reduce folds by is (REDUCE_KIND), and the halving tree a
pytorchsim.reduction is folded by on both targets (build_reduce_tree)."""

from .math_ops import EXTREMES

VECTOR_LOOP = "pytorchsim.vector_loop"

REDUCE_KIND = {
    "arith.addf": "ADD",   "arith.addi": "ADD",
    "arith.mulf": "MUL",   "arith.muli": "MUL",
    "arith.maxnumf": "MAXNUMF", EXTREMES["arith.maximumf"]: "MAXIMUMF",
    "arith.minnumf": "MINNUMF", EXTREMES["arith.minimumf"]: "MINIMUMF",
    "arith.maxsi": "MAXSI", "arith.minsi": "MINSI",
    "arith.maxui": "MAXUI", "arith.minui": "MINUI",
    "arith.andi": "AND",   "arith.ori": "OR",  "arith.xori": "XOR",
}


def get_identity(combiner, elem):
    """The identity of `combiner`, an op of REDUCE_KIND, as an attribute of the type `elem`."""
    from mlir.ir import FloatAttr, IntegerAttr, IntegerType
    kind = REDUCE_KIND[combiner]
    if not isinstance(elem, IntegerType):
        return FloatAttr.get(elem, {"ADD": -0.0, "MUL": 1.0}.get(kind, float("-inf" if "MAX" in kind else "inf")))
    top = (1 << (elem.width - 1)) - 1
    return IntegerAttr.get(elem, {"MUL": 1, "MAXSI": -top - 1, "MINSI": top, "MINUI": -1, "AND": -1}.get(kind, 0))


def order_independent_combiner(result, accumulator):
    """The op that makes `result`, a reduction body's, of `accumulator` and one other value, if its answer is the same
    in any order (no float sum or product) and nothing else takes either; else None."""
    from .ir_utils import name_of, op_of, producer
    combiner = producer(result)
    if (name_of(combiner) not in REDUCE_KIND or name_of(combiner) in ("arith.addf", "arith.mulf")
            or [op_of(u.owner) for u in accumulator.uses] != [combiner]
            or len(list(result.uses)) != 1 or list(combiner.operands).count(accumulator) != 1):
        return None
    return combiner


def is_identity_fill(op, combiner):
    """Whether `op` is a linalg.fill with the identity of `combiner`."""
    from .ir_utils import name_of, producer
    value = producer(op.operands[0]) if name_of(op) == "linalg.fill" else None
    return (name_of(value) == "arith.constant"
            and value.attributes["value"] == get_identity(combiner.name, op.operands[0].type))


def get_vector(v):
    from mlir.ir import VectorType
    try:
        vt = VectorType(v.type)
    except (TypeError, ValueError):
        return None
    return (vt.shape[0], vt.element_type) if len(vt.shape) == 1 else None


def build_slice(src, off, n, elem, loc):
    from mlir.ir import ArrayAttr, IntegerAttr, IntegerType, Operation, VectorType
    i64 = IntegerType.get_signless(64)
    return Operation.create(
        "vector.extract_strided_slice", results=[VectorType.get([n], elem)], operands=[src],
        attributes={"offsets": ArrayAttr.get([IntegerAttr.get(i64, off)]),
                    "sizes": ArrayAttr.get([IntegerAttr.get(i64, n)]),
                    "strides": ArrayAttr.get([IntegerAttr.get(i64, 1)])},
        loc=loc).results[0]


def build_shuffle(v, elem, mask, loc):
    return build_two_shuffle(v, v, elem, mask, loc)


def build_two_shuffle(a, b, elem, mask, loc):
    from mlir.ir import DenseI64ArrayAttr, Operation, VectorType
    return Operation.create("vector.shuffle", results=[VectorType.get([len(mask)], elem)],
                            operands=[a, b], attributes={"mask": DenseI64ArrayAttr.get(mask)},
                            loc=loc).results[0]


def body_combine(red, loc):
    """`red`'s combiner body as a function of (first operands, second operands, width) building it on vectors of `width`."""
    from .ir_utils import build_vector_body
    blk = red.regions[0].blocks[0]
    return lambda his, los, w: build_vector_body(
        blk.operations, w, dict(zip(blk.arguments, his + los)), loc=loc)


def build_reduce_tree(vs, width, elems, combine, loc):
    """`vs` (vectors of `width`) folded by `combine` to vectors of width 1: a width that is not a power of two first
    folds its excess into the low power of two, then each step combines the upper half with the lower."""
    from mlir.ir import BoolAttr, DenseElementsAttr, IntegerType, VectorType
    from mlir.dialects import arith
    if width & (width - 1):
        low = 1 << (width.bit_length() - 1)
        rest = width - low
        his = [build_shuffle(v, e, [low + i if i < rest else 0 for i in range(low)], loc)
               for v, e in zip(vs, elems)]
        los = [build_slice(v, 0, low, e, loc) for v, e in zip(vs, elems)]
        keep_ty = VectorType.get([low], IntegerType.get_signless(1))
        keep = arith.ConstantOp(keep_ty, DenseElementsAttr.get(
            [BoolAttr.get(i < rest) for i in range(low)], type=keep_ty)).result
        vs = [arith.SelectOp(keep, g, lo).result
              for g, lo in zip(combine(his, los, low), los)]
        width = low
    while width > 1:
        half = width // 2
        his, los = [], []
        for v, elem in zip(vs, elems):
            his.append(build_slice(v, half, half, elem, loc))
            los.append(build_slice(v, 0, half, elem, loc))
        vs = combine(his, los, half)
        width = half
    return vs
