"""The values of a vector loop or of a fused dot's body in register parts, one vector register and one instruction each:
of as many elements, 32-bit ones take two parts where 16-bit ones take one, and a cast between bf16 and f32 is the
Misc unit's unpack or pack."""
import mlir.ir as ir

from ....support.ir_utils import attrs_of, elem_bits, name_of, op_of
from ....support.vector_loops import get_vector
from .pytorchsim_tpu import MiscPackOp, MiscUnpackHiOp, MiscUnpackLoOp

INDEX_CASTS = ("arith.index_cast", "arith.index_castui")


def get_element(v):
    """The element type the parts of `v`, a scalar or a vector, have: an index is an i32, or the narrower integer that
    all its readers cast it to."""
    got = get_vector(v)
    elem = got[1] if got else v.type
    if not isinstance(elem, ir.IndexType):
        return elem
    readers = [op_of(u.owner) for u in v.uses]
    casts = {get_element(o.results[0]) if o.name in INDEX_CASTS else None for o in readers}
    narrow = casts.pop() if len(casts) == 1 else None
    return narrow if narrow is not None and elem_bits(narrow) < 32 else ir.IntegerType.get_signless(32)


def is_bf16_cast(op):
    """Whether `op` converts between bf16 and f32."""
    if name_of(op) not in ("arith.extf", "arith.truncf"):
        return False
    a, b = get_element(op.operands[0]), get_element(op.results[0])
    return any(isinstance(x, ir.BF16Type) and isinstance(y, ir.F32Type) for x, y in ((a, b), (b, a)))


def count_parts(ops, values, elements, vlen):
    """{value: the registers of `vlen` bits its `elements` elements take} of `values`: as many for all that `ops` join,
    but for the two sides of a cast between bf16 and f32, as the widest of them takes."""
    group = {v: [v] for v in values}
    for o in ops:
        joined = [v for v in [*o.operands, *o.results] if v in group]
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
            vl = arith.ConstantOp(ir.IntegerType.get_signless(64), vlen // 32).result
            words = [unpack(word, w, vl).result for w in words for unpack in (MiscUnpackLoOp, MiscUnpackHiOp)]
        else:
            words = [MiscPackOp(word, *words[k:k + 2]).result for k in range(0, len(words), 2)]
        ty = ir.VectorType.get([elements // parts], get_element(op.results[0]))
        return [[vector.BitCastOp(ty, w).result for w in words]]
    if op.name in INDEX_CASTS:
        return [operands[0]]
    types = [ir.VectorType.get([elements // parts], get_element(r)) for r in op.results]
    made = [ir.Operation.create(op.name, results=types, operands=[x[k] for x in operands], attributes=attrs_of(op))
            for k in range(1 if all(y == x[0] for x in operands for y in x) else parts)]
    return [[m.results[n] for m in made] * (parts // len(made)) for n in range(len(op.results))]


def build_steps(elements, parts, elem):
    """0, 1, ... of `elements` elements as `parts` vectors of the integer `elem`, at the insertion point."""
    from mlir.dialects import arith, vector
    size = elements // parts
    ty = ir.VectorType.get([size], elem)
    first = arith.IndexCastOp(ty, vector.StepOp(ir.VectorType.get([size], ir.IndexType.get())).result).result
    return [first] + [arith.AddIOp(first, arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(
        ty, ir.IntegerAttr.get(elem, k * size))).result).result for k in range(1, parts)]
