"""tpu-lower-reduction: a reduction (vector.reduction, pytorchsim.reduction) folded to a vector<1> answer, combined with
its accumulators, read in place of its vector<1> broadcast. A vector.reduction the V extension has an instruction for
is one vfred*/vred* over the register group holding the row, as the LLVM dialect's calls of the RISC-V intrinsic, the
answer read at element 0; any other, a halving tree down to width 1."""
from ...passes.utils.ir_utils import build_vector_body, enum_of, funcs, op_of, walk
from ...passes.utils.vector_loops import REDUCE_KIND
from .legalize_vectors import (
    _IDENTITY, _Fatal, _build_element0, _build_shuffle, _build_slice, _get_vector, _identity, _is_float)

MARKERS = ("vector.reduction", "pytorchsim.reduction")

FORBIDS = MARKERS

_FLOAT_REDUCE = {"add": "vfredusum", "maxnumf": "vfredmax", "minnumf": "vfredmin"}

_INT_REDUCE = {"add": "vredsum", "maxsi": "vredmax", "minsi": "vredmin", "maxui": "vredmaxu",
              "minui": "vredminu", "and": "vredand", "or": "vredor", "xor": "vredxor"}

_FRM_DYNAMIC = 7


def lane_reduction_instruction(kind, elem):
    """The RVV reduction that folds `kind` over `elem`, or None when the V extension has none."""
    from mlir.ir import F32Type, F64Type, IntegerType
    if isinstance(elem, (F32Type, F64Type)):
        return _FLOAT_REDUCE.get(kind)
    if isinstance(elem, IntegerType) and elem.width in (8, 16, 32, 64):
        return _INT_REDUCE.get(kind)
    return None


def lane_reduction_kind(red):
    """The CombiningKind name of `red`, a vector.reduction, when the V extension has a reduction instruction
    that folds it over its element type; else None."""
    if red.name != "vector.reduction":
        return None
    kind = enum_of(red.attributes["kind"], "#vector.kind<%s>", sorted(_IDENTITY))
    return kind if lane_reduction_instruction(kind, _get_vector(red.operands[0])[1]) else None


def _scalable(n_regs, elem):
    from mlir.ir import VectorType
    return VectorType.get([n_regs * 64 // elem.width], elem, scalable=[True])


def _build_lane_reduction(red, kind, src, n, elem, vlen):
    """`src` (n x elem) folded by `kind`'s instruction over the smallest register group holding it, padded to the next
    power of two; the answer read back from element 0 as a vector<1>."""
    from ...passes.utils.register_groups import GROUPS, LaneReductionRefused
    from mlir.dialects import arith, llvm
    from mlir.ir import DenseI64ArrayAttr, IntegerAttr, IntegerType, Operation, VectorType
    insn = lane_reduction_instruction(kind, elem)
    whole = 1 << (n - 1).bit_length()
    m = next((m for m in GROUPS if whole * elem.width <= m * vlen), None)
    if m is None:
        raise LaneReductionRefused(f"a lane reduction over {n} x {elem} is wider than one "
                                   f"LMUL-{GROUPS[-1]} group at VLEN {vlen}: {red}")
    i64, one_t = IntegerType.get_signless(64), VectorType.get([1], elem)
    flat = src
    if whole != n:
        flat = Operation.create("vector.shuffle", results=[VectorType.get([whole], elem)],
                                operands=[src, src],
                                attributes={"mask": DenseI64ArrayAttr.get(
                                    list(range(n)) + [-1] * (whole - n))}).results[0]
    group, one = _scalable(m, elem), _scalable(1, elem)
    start = arith.ConstantOp(one_t, _identity(kind, one_t)).result
    src = Operation.create("llvm.intr.vector.insert", results=[group],
                           operands=[llvm.PoisonOp(group).result, flat],
                           attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]
    acc = Operation.create("llvm.intr.vector.insert", results=[one],
                           operands=[llvm.PoisonOp(one).result, start],
                           attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]
    tail = [arith.ConstantOp(i64, n).result]
    if insn == "vfredusum":
        tail = [arith.ConstantOp(i64, _FRM_DYNAMIC).result] + tail
    got = llvm.call_intrinsic(one, f"llvm.riscv.{insn}",
                              [llvm.PoisonOp(one).result, src, acc] + tail, [], [])
    return Operation.create("llvm.intr.vector.extract", results=[one_t],
                            operands=[got], attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]


def _build_one(val, elem, loc):
    """`val` as a vector<1>: itself when it already is one, a scalar broadcast, a wider vector's
    element 0."""
    from mlir.ir import Operation, VectorType
    one = VectorType.get([1], elem)
    if val.type == one:
        return val
    if _get_vector(val) is None:
        return Operation.create("vector.broadcast", results=[one], operands=[val],
                                loc=loc).results[0]
    return _build_element0(val, elem, loc)


def _get_reduction_broadcast(result, red):
    users = [op_of(u.owner) for u in result.uses]
    if (len(users) != 1 or users[0].name != "vector.broadcast"
            or _get_vector(users[0].results[0])[0] != 1):
        raise _Fatal(f"a reduction not broadcast straight back to vector<1>: {red}")
    return users[0]


def _get_combine(red, elems, loc):
    from mlir.ir import Operation, VectorType
    if red.name == "pytorchsim.reduction":
        blk = red.regions[0].blocks[0]
        return lambda his, los, w: build_vector_body(
            blk.operations, w, dict(zip(blk.arguments, his + los)), loc=loc)
    kind = enum_of(red.attributes["kind"], "#vector.kind<%s>",
                   sorted({k.lower() for k in REDUCE_KIND.values()}))
    if kind is None:
        raise _Fatal(f"a reduction kind REDUCE_KIND does not list: {red}")
    kind = kind.upper()
    ops = [o for o, k in REDUCE_KIND.items() if k == kind]
    comb = ops[0] if len(ops) == 1 else next(
        o for o in ops if o.endswith("f") == _is_float(red.operands[0]))
    return lambda his, los, w: [Operation.create(
        comb, results=[VectorType.get([w], elems[0])], operands=[his[0], los[0]],
        loc=loc).results[0]]


def _build_reduce_tree(vs, width, elems, combine, loc):
    from mlir.ir import BoolAttr, DenseElementsAttr, IntegerType, VectorType
    from mlir.dialects import arith
    if width & (width - 1):
        low = 1 << (width.bit_length() - 1)
        rest = width - low
        his = [_build_shuffle(v, e, [low + i if i < rest else 0 for i in range(low)], loc)
               for v, e in zip(vs, elems)]
        los = [_build_slice(v, 0, low, e, loc) for v, e in zip(vs, elems)]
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
            his.append(_build_slice(v, half, half, elem, loc))
            los.append(_build_slice(v, 0, half, elem, loc))
        vs = combine(his, los, half)
        width = half
    return vs


def _rewrite_reductions(func, loc, vlen):
    """Each reduction folded to a vector<1> answer -- one lane reduction, or a halving tree down
    to width 1 -- combined with its accumulator there, read in place of its vector<1> broadcast."""
    from mlir.ir import InsertionPoint
    for red in [o for o in walk(func.operation) if o.name in MARKERS]:
        n = len(red.results)
        srcs, accs = list(red.operands)[:n], list(red.operands)[n:]
        width, elems = _get_vector(srcs[0])[0], [_get_vector(v)[1] for v in srcs]
        bcasts = [_get_reduction_broadcast(r, red) for r in red.results]
        combine = _get_combine(red, elems, loc)
        kind = lane_reduction_kind(red)
        with InsertionPoint(bcasts[0]):
            if width < 2:
                answers = list(srcs)
            elif kind is not None:
                answers = [_build_lane_reduction(red, kind, srcs[0], width, elems[0], vlen)]
            else:
                answers = _build_reduce_tree(srcs, width, elems, combine, loc)
            if accs:
                answers = combine(answers, [_build_one(a, e, loc) for a, e in zip(accs, elems)], 1)
        for bcast, answer in zip(bcasts, answers):
            bcast.results[0].replace_all_uses_with(answer)
            bcast.erase()
        red.erase()


def run(module, *, subtarget, **_):
    """Every reduction as its fold."""
    from mlir.ir import Location
    loc = Location.unknown()
    with loc:
        for func in funcs(module):
            _rewrite_reductions(func, loc, subtarget.vlen_bits)
    return module
