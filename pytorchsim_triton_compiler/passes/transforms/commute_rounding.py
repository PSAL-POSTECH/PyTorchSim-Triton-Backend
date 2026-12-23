"""pytorchsim-commute-rounding: a max or min that combines rounded values rounds once after it.

A rounding N (arith.truncf to a narrower float) is monotone non-decreasing, NaN exactly when its input
is NaN, and the identity on a value the narrow type holds; W (arith.extf back) is exact. So for any
values y_i and an init a the narrow type holds,

    max(a, W(N(y_1)), ..., W(N(y_n))) = W(N(max(a, y_1, ..., y_n)))

for the NaN-ignoring max and min (maxnumf, minnumf), in any order of combining. Signed zeros: N keeps a
zero's sign, and -0 < +0 in the order the vector unit's vfmax/vfmin and in-lane vfredmax/vfredmin use
(RISC-V V: IEEE 754-2019 maximumNumber), so the equality holds bit for bit there. It is applied only
where those do the combining: maxnumf/minnumf (maximumf/minimumf go to another unit), over no lane
axis of a tile spread over the lanes (a fold across lanes goes to the cross-lane unit, whose order of
zeros this does not know). N must round to nearest even (no other rounding mode stated) into bf16 or
f16, which hold both infinities. A select of W(N(y)) and a
constant k the narrow type holds is W(N(select(y, k))).

So a linalg op whose output is `acc = comb(acc, v)` with comb one of those, v = W(N(y)) (maybe through
such a select), the output's init held by the narrow type and acc read by nothing else, combines y
instead and rounds its result once: in each elementwise reader's body when every reader is one, else
in an elementwise op after it. N(y) stays for its other readers (a stored bf16 tile), and keeps the
instruction it had: dropping W can leave a store its only reader, which would otherwise lower it as
the store's bf16 pack (lower_vector_functions._rewrite_bf16_store) -- the pack keeps a NaN's payload
where the vector convert need not -- so the N left is marked KEEP_CONVERT, which the pack paths
leave alone. Not where a reader rounds the result itself (_rounds_on_read): the rounding would move
to that reader's instruction (a truncf of its own, no N to mark)."""

import math
import struct

from ..utils.ir_utils import funcs, name_of, op_of, producer, walk
from .. import pass_name

NAME = pass_name(__name__)

_COMBINERS = ("arith.maxnumf", "arith.minnumf")
_NARROW = ("bf16", "f16")
_OPS = ("linalg.generic", "linalg.reduce")

# On an arith.truncf N whose W this pass dropped: N lowers to the vector convert it would with W beside
# it, not to a store's bf16 pack, whatever readers it is left with.
KEEP_CONVERT = "pytorchsim.keep_convert"


def run(module, **_opts):
    from mlir.ir import Location
    with Location.unknown():
        for f in funcs(module):
            for o in [x for x in walk(f.operation) if x.name in _OPS]:
                for k in range(len(o.results)):
                    _commute(o, k)
    return module


def _n_ins(o):
    if o.name == "linalg.reduce":
        return len(o.operands) // 2
    from mlir.ir import DenseI32ArrayAttr
    return DenseI32ArrayAttr(o.attributes["operandSegmentSizes"])[0]


def _commute(o, k):
    body = o.regions[0].blocks[0]
    n_in = _n_ins(o)
    acc = body.arguments[n_in + k]
    ys = [x.operation for x in body.operations][-1]
    comb = producer(ys.operands[k])
    if comb is None or comb.name not in _COMBINERS or len(list(acc.uses)) != 1:
        return False
    if len(list(comb.results[0].uses)) != 1 or _folds_across_lanes(o):
        return False
    if acc not in list(comb.operands):
        return False
    j = 1 if comb.operands[0] == acc else 0
    found = _rounded(comb.operands[j])
    if found is None:
        return False
    at, slot, y, narrow = found
    if not _held_init(o.operands[n_in + k], narrow) or _rounds_on_read(o.results[k]):
        return False
    wide = acc.type
    n = producer(producer(at.operands[slot] if at is not None else comb.operands[j]).operands[0])
    # the combine, or the select feeding it, reads y; W(N(y)) is left to its other readers
    (comb if at is None else at).operands[j if at is None else slot] = y
    _round_result(o.results[k], narrow, wide)
    from mlir.ir import UnitAttr
    n.attributes[KEEP_CONVERT] = UnitAttr.get()     # erased with N when nothing reads N any more
    _erase_unused(body)
    return True


def _rounded(v):
    """(select or None, operand slot in it, y, narrow type) when `v` is W(N(y)) or a select of it
    and a constant the narrow type holds."""
    got = _wn(v)
    if got is not None:
        return None, None, got[0], got[1]
    sel = producer(v)
    if sel is None or sel.name != "arith.select" or len(list(sel.results[0].uses)) != 1:
        return None
    for slot, other in ((1, 2), (2, 1)):
        got = _wn(sel.operands[slot])
        if got is not None and _held_const(sel.operands[other], got[1]):
            return sel, slot, got[0], got[1]
    return None


def _wn(v):
    """(y, narrow type) when `v` is arith.extf(arith.truncf(y)) with y of `v`'s type."""
    w = producer(v)
    if w is None or w.name != "arith.extf":
        return None
    n = producer(w.operands[0])
    if n is None or n.name != "arith.truncf" or n.operands[0].type != v.type:
        return None
    if "roundingmode" in n.attributes or str(n.results[0].type) not in _NARROW:
        return None
    return n.operands[0], n.results[0].type


def _held(x, narrow):
    """Does the float type `narrow` hold the f32/f64 value `x` exactly."""
    t = str(narrow)
    if t not in _NARROW:
        return False
    if math.isnan(x) or math.isinf(x):
        return True
    if abs(x) > 3.4028234663852886e38:
        return False
    if t == "bf16":
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        return struct.unpack("<f", struct.pack("<I", bits))[0] == x and bits & 0xFFFF == 0
    if t == "f16":
        try:
            return struct.unpack("<e", struct.pack("<e", x))[0] == x
        except OverflowError:
            return False
    if t == "f32":
        return struct.unpack("<f", struct.pack("<f", x))[0] == x
    return False


def _folds_across_lanes(o):
    """Does `o` reduce along axis 0 of an input tile spread over the lanes (not one bank)."""
    from mlir.ir import AffineDimExpr, ArrayAttr, AffineMapAttr, Attribute, RankedTensorType
    from ..utils.bank_layout import is_one_bank
    from ..utils.ir_utils import int_array
    n_in = _n_ins(o)
    if o.name == "linalg.reduce":
        dims = set(int_array(o.attributes["dimensions"]))
        return any(0 in dims and not is_one_bank(list(RankedTensorType(v.type).shape))
                   for v in list(o.operands)[:n_in])
    red = Attribute.parse("#linalg.iterator_type<reduction>")
    reduced = {d for d, t in enumerate(ArrayAttr(o.attributes["iterator_types"])) if t == red}
    maps = [AffineMapAttr(m).value for m in ArrayAttr(o.attributes["indexing_maps"])]
    for v, m in zip(list(o.operands)[:n_in], maps):
        try:
            shape = list(RankedTensorType(v.type).shape)
        except (TypeError, ValueError):
            continue
        if not m.results or is_one_bank(shape):
            continue
        e = m.results[0]
        if isinstance(e, AffineDimExpr) and e.position in reduced:
            return True
    return False


def _const(v):
    from mlir.ir import FloatAttr
    o = producer(v)
    if o is None or o.name != "arith.constant":
        return None
    try:
        return FloatAttr(o.attributes["value"]).value
    except ValueError:
        return None


def _held_const(v, narrow):
    x = _const(v)
    return x is not None and _held(x, narrow)


def _held_init(v, narrow):
    """Is every element of the init tile `v` a value `narrow` holds: a fill of one."""
    f = producer(v)
    return f is not None and f.name == "linalg.fill" and _held_const(f.operands[0], narrow)


def _round_result(r, narrow, wide):
    """Every reader of `r` reads W(N(r)): in its body when it is an elementwise linalg.generic that
    takes `r` as an input, else through an elementwise generic made after `r`'s op."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint
    users = [(op_of(u.owner), u.operand_number) for u in r.uses]
    if users and all(_elementwise_input(o, n) for o, n in users):
        for o, n in users:
            blk = o.regions[0].blocks[0]
            a = blk.arguments[n]
            with InsertionPoint.at_block_begin(blk):
                t = arith.TruncFOp(narrow, a)
                e = arith.ExtFOp(wide, t.result)
            a.replace_all_uses_with(e.result)
            t.operation.operands[0] = a
        return
    _round_after(r, narrow, wide)


def _rounds_on_read(r):
    """Does a reader of `r` round it itself (an arith.truncf of a value its body makes from `r`, through
    any ops, as one canonicalize may drop as an identity): there
    truncf(extf(truncf(r))) folds to its own truncf, so the rounding would move from N's instruction
    to the reader's (a store's bf16 pack), which is not proven to round bit for bit alike (NaN payloads)."""
    for u in r.uses:
        o, n = op_of(u.owner), u.operand_number
        if o.name != "linalg.generic" or n >= _n_ins(o):
            continue
        seen, todo = set(), [o.regions[0].blocks[0].arguments[n]]
        while todo:
            for x in list(todo.pop().uses):
                w = op_of(x.owner)
                if w.name == "arith.truncf":
                    return True
                if w.name != "linalg.yield" and id(w) not in seen:
                    seen.add(id(w))
                    todo.extend(w.results)
    return False


def _elementwise_input(o, n):
    from mlir.ir import ArrayAttr, Attribute
    if o.name != "linalg.generic" or n >= _n_ins(o):
        return False
    par = Attribute.parse("#linalg.iterator_type<parallel>")
    return all(t == par for t in ArrayAttr(o.attributes["iterator_types"]))


def _round_after(r, narrow, wide):
    from mlir.dialects import arith, linalg, tensor
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, Attribute, DenseI32ArrayAttr, InsertionPoint, Operation,
        RankedTensorType)
    ty = RankedTensorType(r.type)
    rank = ty.rank
    after = op_of(r.owner)
    with InsertionPoint(after):
        empty = tensor.EmptyOp(list(ty.shape), ty.element_type, encoding=ty.encoding)
        par = Attribute.parse("#linalg.iterator_type<parallel>")
        gen = Operation.create(
            "linalg.generic", results=[r.type], operands=[r, empty.result],
            attributes={"indexing_maps": ArrayAttr.get([AffineMapAttr.get(AffineMap.get_identity(rank))] * 2),
                        "iterator_types": ArrayAttr.get([par] * rank),
                        "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])},
            regions=1)
        blk = gen.regions[0].blocks.append(wide, wide)
        with InsertionPoint(blk):
            t = arith.TruncFOp(narrow, blk.arguments[0])
            e = arith.ExtFOp(wide, t.result)
            linalg.YieldOp([e.result])
    empty.operation.move_after(after)
    gen.move_after(empty.operation)
    for u in [(op_of(u.owner), u.operand_number) for u in r.uses]:
        if u[0] != gen:
            u[0].operands[u[1]] = gen.results[0]


def _erase_unused(block):
    changed = True
    while changed:
        changed = False
        for x in reversed([y.operation for y in block.operations]):
            if x.name in ("arith.extf", "arith.truncf", "arith.select") and all(
                    not list(res.uses) for res in x.results):
                x.erase()
                changed = True
