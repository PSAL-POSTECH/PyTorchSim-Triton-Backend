"""tpu-lower-reduction: a reduction (vector.reduction, pytorchsim.reduction) folded to a vector<1> answer, combined with
its accumulators, read in place of its vector<1> broadcast. A vector.reduction the V extension has an instruction for
is one vfred*/vred* over the register group holding the row, as the LLVM dialect's calls of the RISC-V intrinsic, the
answer read at element 0; any other, a halving tree down to width 1. On a machine whose vector unit folds no register
(REDUCE_KEY 0) one of 32-bit elements is the row's registers combined into one, then that one with itself slid by half
its elements, by a quarter, down to one (_build_slide_tree), every op at one register's length."""
import math

from ....dialect.pytorchsim import view_root
from ....support.bank_layout import DISTRIBUTED_REDUCTION_OP
from ....support.ir_utils import elem_bits, enum_of, funcs, op_of, walk
from ....support.vector_loops import (
    REDUCE_KIND, body_combine, build_reduce_tree, build_shuffle, build_slice, build_two_shuffle, get_vector)
from .legalize_vectors import _IDENTITY, _Fatal, _build_element0, _identity, _is_float

MARKERS = ("vector.reduction", "pytorchsim.reduction")

FORBIDS = MARKERS

_STORES = ("affine.vector_store", "vector.transfer_write", "memref.store")

_FLOAT_REDUCE = {"add": "vfredusum", "maxnumf": "vfredmax", "minnumf": "vfredmin"}

_INT_REDUCE = {"add": "vredsum", "maxsi": "vredmax", "minsi": "vredmin", "maxui": "vredmaxu",
              "minui": "vredminu", "and": "vredand", "or": "vredor", "xor": "vredxor"}

_FRM_DYNAMIC = 7

REDUCE_KEY = "tpu_vpu_reduce"

REDUCE_OUTPUT_BYTES = "ptb.reduce_output_bytes"
"""On an scf.for: the bytes XLA counts for one trip's reduce outputs, for pytorchsim-pipeline-loops."""

# The elements a register is folded over by slides: the words its sublanes are.
_SLID_BITS = 32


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
    return kind if lane_reduction_instruction(kind, get_vector(red.operands[0])[1]) else None


def _scalable(n_regs, elem):
    from mlir.ir import VectorType
    return VectorType.get([n_regs * 64 // elem.width], elem, scalable=[True])


def _build_lane_reduction(red, kind, src, n, elem, vlen):
    """`src` (n x elem) folded by `kind`'s instruction over the smallest register group holding it, padded to the next
    power of two; the answer read back from element 0 as a vector<1>."""
    from ....support.register_groups import GROUPS, LaneReductionRefused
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


def _slides(red, elems, subtarget):
    """Whether `red`, over `elems`, is folded by slides: the machine's vector unit folds no register (REDUCE_KEY 0;
    unsaid, it does), the elements are words, a register group holds them, and what fills up a last register is known or
    not needed."""
    from ....support.register_groups import GROUPS
    width = get_vector(red.operands[0])[0]
    per = subtarget.vlen_bits // _SLID_BITS
    return (int(subtarget.cp.get(REDUCE_KEY, 1)) == 0 and all(elem_bits(e) == _SLID_BITS for e in elems)
            and width <= GROUPS[-1] * per and (width % per == 0 or lane_reduction_kind(red) is not None))


def _build_slide_tree(red, srcs, width, elems, combine, loc, vlen):
    """`srcs` (vectors of `width` words) folded by `combine` to vectors<1>: the last register filled up with the kind's
    identity, the registers combined in pairs down to one, and that one combined with itself slid down by half its
    elements, a quarter, ..., one."""
    from mlir.dialects import arith
    from mlir.ir import VectorType
    per = vlen // _SLID_BITS
    regs = -(-width // per)
    if regs * per != width:
        ident = _identity(lane_reduction_kind(red), srcs[0].type)
        srcs = [build_two_shuffle(srcs[0], arith.ConstantOp(srcs[0].type, ident).result, elems[0],
                                  list(range(width)) + [width] * (regs * per - width), loc)]
    parts = [[build_slice(v, k * per, per, e, loc) for v, e in zip(srcs, elems)] if regs > 1 else srcs
             for k in range(regs)]
    while len(parts) > 1:
        pairs = [combine(b, a, per) for a, b in zip(parts[::2], parts[1::2])]
        parts = pairs + parts[len(pairs) * 2:]
    got, by = parts[0], per // 2
    while by:
        slid = [build_shuffle(v, e, list(range(by, per)) + [-1] * by, loc) for v, e in zip(got, elems)]
        got, by = combine(slid, got, per), by // 2
    return [build_slice(v, 0, 1, e, loc) for v, e in zip(got, elems)]


def _build_one(val, elem, loc):
    """`val` as a vector<1>: itself when it already is one, a scalar broadcast, a wider vector's
    element 0."""
    from mlir.ir import Operation, VectorType
    one = VectorType.get([1], elem)
    if val.type == one:
        return val
    if get_vector(val) is None:
        return Operation.create("vector.broadcast", results=[one], operands=[val],
                                loc=loc).results[0]
    return _build_element0(val, elem, loc)


def _get_reduction_broadcast(result, red):
    users = [op_of(u.owner) for u in result.uses]
    if (len(users) != 1 or users[0].name != "vector.broadcast"
            or get_vector(users[0].results[0])[0] != 1):
        raise _Fatal(f"a reduction not broadcast straight back to vector<1>: {red}")
    return users[0]


def _get_combine(red, elems, loc):
    from mlir.ir import Operation, VectorType
    if red.name == "pytorchsim.reduction":
        return body_combine(red, loc)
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


def _rewrite_reductions(func, loc, subtarget):
    """Each reduction folded to a vector<1> answer -- one lane reduction, a register's slides, or a halving tree
    down to width 1 -- combined with its accumulator there, read in place of its vector<1> broadcast."""
    from mlir.ir import InsertionPoint
    for red in [o for o in walk(func.operation) if o.name in MARKERS]:
        n = len(red.results)
        srcs, accs = list(red.operands)[:n], list(red.operands)[n:]
        width, elems = get_vector(srcs[0])[0], [get_vector(v)[1] for v in srcs]
        bcasts = [_get_reduction_broadcast(r, red) for r in red.results]
        combine = _get_combine(red, elems, loc)
        kind = lane_reduction_kind(red)
        with InsertionPoint(bcasts[0]):
            if width < 2:
                answers = list(srcs)
            elif _slides(red, elems, subtarget):
                answers = _build_slide_tree(red, srcs, width, elems, combine, loc, subtarget.vlen_bits)
            elif kind is not None:
                answers = [_build_lane_reduction(red, kind, srcs[0], width, elems[0], subtarget.vlen_bits)]
            else:
                answers = build_reduce_tree(srcs, width, elems, combine, loc)
            if accs:
                answers = combine(answers, [_build_one(a, e, loc) for a, e in zip(accs, elems)], 1)
        for bcast, answer in zip(bcasts, answers):
            bcast.results[0].replace_all_uses_with(answer)
            bcast.erase()
        red.erase()


def _get_stored(value):
    """The buffer `value` is stored to, through ops of one result and the loops that carry it; None when to none."""
    todo = [value]
    while todo:
        for use in todo.pop(0).uses:
            o = op_of(use.owner)
            if o.name in _STORES:
                return view_root(o.operands[1])
            if o.name.endswith(".yield"):
                todo.append(op_of(o.parent).results[use.operand_number])
            elif len(o.results) == 1 and not len(o.regions):
                todo.append(o.results[0])
    return None


def _note_reduce_outputs(module, subtarget):
    """REDUCE_OUTPUT_BYTES on each scf.for (ReduceOutput::SpillVmemInGranules): a trip's reduce outputs, each as one f32
    window of XLA's chunks (sublanes x lanes, the reduced dim one chunk): a partial a lane for each row, whether folded
    in the loop or, across the lanes, after it."""
    from mlir.ir import IntegerAttr, IntegerType, MemRefType
    lanes, sublanes = subtarget.vector_lanes, subtarget.vlen_bits // _SLID_BITS
    ops = walk(module.operation)
    folds = [o for o in ops if o.name == DISTRIBUTED_REDUCTION_OP]
    for loop in [o for o in ops if o.name == "scf.for"]:
        held = walk(loop)
        filled = {view_root(o.operands[1]) for o in held if o.name in _STORES}
        outputs = {view_root(o.operands[1]) for o in folds if o in held or view_root(o.operands[0]) in filled}
        outputs |= {_get_stored(r) for o in held if o.name in MARKERS for r in o.results}
        total = sum(-(-math.prod(MemRefType(v.type).shape) // sublanes) * lanes * sublanes * _SLID_BITS // 8
                    for v in outputs if v is not None)
        if total:
            loop.attributes[REDUCE_OUTPUT_BYTES] = IntegerAttr.get(IntegerType.get_signless(64), total)


def run(module, *, subtarget, **_):
    """Every reduction as its fold, the bytes of their outputs noted on the loops first."""
    from mlir.ir import Location
    loc = Location.unknown()
    _note_reduce_outputs(module, subtarget)
    with loc:
        for func in funcs(module):
            _rewrite_reductions(func, loc, subtarget)
    return module
