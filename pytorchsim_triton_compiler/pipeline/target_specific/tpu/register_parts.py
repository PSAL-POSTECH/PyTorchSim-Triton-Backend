"""The values of a vector loop or of a fused dot's body in register parts, one vector register and one instruction each:
of as many elements, 32-bit ones take two parts where 16-bit ones take one, a cast between bf16 and f32 is the
Misc unit's unpack or pack, a cast to bf16 and back one that rounds in place, and a lane's 16-bit elements selected all
alike are so as 32-bit words."""
import mlir.ir as ir

from ....dialect.pytorchsim import LaneIdOp
from ....support.ir_utils import attrs_of, elem_bits, name_of, producer, walk
from ....support.math_ops import is_elementwise
from ....support.vector_loops import get_vector
from .pytorchsim_tpu import MiscPackInterleavedOp, MiscPackOp, MiscUnpackHiOp, MiscUnpackLoOp

INDEX_CASTS = ("arith.index_cast", "arith.index_castui")


def get_element(v):
    """The element type the parts of `v`, a scalar or a vector, have: an index is an i32."""
    got = get_vector(v)
    elem = got[1] if got else v.type
    return ir.IntegerType.get_signless(32) if isinstance(elem, ir.IndexType) else elem


def is_bf16_cast(op):
    """Whether `op` converts between bf16 and f32."""
    if name_of(op) not in ("arith.extf", "arith.truncf"):
        return False
    a, b = get_element(op.operands[0]), get_element(op.results[0])
    return any(isinstance(x, ir.BF16Type) and isinstance(y, ir.F32Type) for x, y in ((a, b), (b, a)))


def _repeats_an_element(v):
    """Whether all elements of the vector `v` are alike in a lane by what makes them: lane numbers, scalars, splats."""
    o = producer(v)
    if name_of(o) == "arith.constant":
        return ir.DenseElementsAttr(o.attributes["value"]).is_splat
    if name_of(o) == "vector.broadcast":
        return get_vector(o.operands[0]) is None
    return name_of(o) == LaneIdOp.OPERATION_NAME or name_of(o) is not None and (
        is_elementwise(o.name) or o.name in INDEX_CASTS) and all(_repeats_an_element(x) for x in o.operands)


def _selects_words(op):
    """Whether `op` selects 16-bit elements, a lane's all alike."""
    return name_of(op) == "arith.select" and get_vector(op.operands[0]) is not None and \
        elem_bits(get_element(op.results[0])) == 16 and _repeats_an_element(op.operands[0])


def count_parts(ops, values, elements, vlen):
    """{value: the registers of `vlen` bits its `elements` elements take} of `values`: as many for all that `ops` join,
    but for the two sides of a cast between bf16 and f32 and the mask of _selects_words, as the widest of them takes."""
    group = {v: [v] for v in values}
    for o in ops:
        joined = [v for v in [*list(o.operands)[_selects_words(o):], *o.results] if v in group]
        for v in joined[1:] if not is_bf16_cast(o) else ():
            if group[v] is not group[joined[0]]:
                group[joined[0]] += group[v]
                for x in group[v]:
                    group[x] = group[joined[0]]
    return {v: max(1, -(-elements * max(elem_bits(get_element(x)) for x in g) // vlen)) for v, g in group.items()}


def build_in_parts(op, operands, parts, elements, vlen):
    """The results of the elementwise `op`, each as its `parts` vectors of `elements` elements in all, of `operands` as
    theirs, at the insertion point. An op all of whose operands repeat one vector is built once."""
    from mlir.dialects import arith, vector
    if is_bf16_cast(op) and len(operands[0]) != parts:
        word = ir.VectorType.get([vlen // 32], ir.IntegerType.get_signless(32))
        words = [vector.BitCastOp(word, x).result for x in operands[0]]
        if op.name == "arith.extf":
            words = [half for w in words for half in _widen(w)]
        else:
            words = [MiscPackOp(word, *words[k:k + 2]).result for k in range(0, len(words), 2)]
        ty = ir.VectorType.get([elements // parts], get_element(op.results[0]))
        return [[vector.BitCastOp(ty, w).result for w in words]]
    if _selects_words(op) and len(operands[0]) != parts:
        word, ty = (ir.VectorType.get([vlen // bits], t) for bits, t in (
            (32, ir.IntegerType.get_signless(32)), (16, get_element(op.results[0]))))
        arms = [vector.BitCastOp(word, x).result for (x,) in operands[1:]]
        return [[vector.BitCastOp(ty, arith.SelectOp(operands[0][0], *arms).result).result]]
    if op.name in INDEX_CASTS:
        return [operands[0]]
    types = [ir.VectorType.get([elements // parts], get_element(r)) for r in op.results]
    made = [ir.Operation.create(op.name, results=types, operands=[x[k] for x in operands], attributes=attrs_of(op))
            for k in range(1 if all(y == x[0] for x in operands for y in x) else parts)]
    return [[m.results[n] for m in made] * (parts // len(made)) for n in range(len(op.results))]


def _widen(words):
    """The f32 of the bf16 `words` holds, as the words of two registers: where a pack made them, what it packed rounded
    in place, which it then packs."""
    from mlir.dialects import arith
    ty = words.type
    made = producer(words)
    while name_of(made) == "vector.bitcast":
        made = producer(made.operands[0])
    if name_of(made) == MiscPackOp.OPERATION_NAME:
        with ir.InsertionPoint(made):
            for k, x in enumerate(list(made.operands)[:2]):
                if name_of(producer(x)) != MiscPackInterleavedOp.OPERATION_NAME:
                    made.operands[k] = round_in_place(x)
        return list(made.operands)[:2]
    vl = arith.ConstantOp(ir.IntegerType.get_signless(64), ty.shape[0]).result
    return [unpack(ty, words, vl).result for unpack in (MiscUnpackLoOp, MiscUnpackHiOp)]


def round_in_place(words):
    """The f32 `words` holds rounded to bf16 and widened again, as words, at the insertion point."""
    from mlir.dialects import arith
    ty = words.type
    zeros = arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(ty.element_type, 0))).result
    return MiscPackInterleavedOp(ty, words, zeros).result


def erase_unread_packs(root):
    """The packs under `root` all of whose readers took what they packed rounded in place (_widen), erased."""
    for o in reversed(walk(root)):
        if o.name in ("vector.bitcast", MiscPackOp.OPERATION_NAME) and not list(o.results[0].uses):
            o.erase()


def build_steps(elements, parts):
    """0, 1, ... of `elements` elements as `parts` vectors of i32, at the insertion point."""
    from mlir.dialects import arith, vector
    size, i32 = elements // parts, ir.IntegerType.get_signless(32)
    ty = ir.VectorType.get([size], i32)
    first = arith.IndexCastOp(ty, vector.StepOp(ir.VectorType.get([size], ir.IndexType.get())).result).result
    return [first] + [arith.AddIOp(first, arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(
        ty, ir.IntegerAttr.get(i32, k * size))).result).result for k in range(1, parts)]
