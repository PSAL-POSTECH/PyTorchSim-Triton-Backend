"""f32 <-> bf16 by the Misc unit's pack and unpacks (Coprocessor examples/tpu/misc.hpp), instructions on words of 32
bits: the core keeps the vector configuration of the f32 work around them, where vfncvtbf16 and vfwcvtbf16 ask one of 16
bits. A pack writes the bf16 of two register groups of f32 into one: of two narrowings, or of the two halves of one
(scheduler.Sched.run: behind split_groups, no block is ordered yet). A scalar, a conversion that states a rounding mode
and a value one instruction does not reach stay the core's."""
import mlir.ir as ir

from .....support.ir_utils import producer, walk
from .....support.vcix import bitcast, i64, unit_vector
from ..pytorchsim_tpu import MiscPackOp, MiscUnpackHiOp, MiscUnpackLoOp
from .split_groups import PART, arithmetic_group, get_vector

NARROW, WIDEN = "arith.truncf", "arith.extf"


def run(module, vlen, issue, declared):
    """Every conversion of `module` the unit takes made by it, where the machine's units have a pack (`declared`:
    scheduler.PURE). {"pack", "unpack": how many were built}."""
    count = {"pack": 0, "unpack": 0}
    if not arithmetic_group(issue):
        return count
    most = arithmetic_group(issue) * vlen // 32
    reach = {NARROW: 2 * most, WIDEN: most}
    for block in [b for o in walk(module.operation) for r in o.regions for b in r.blocks]:
        ops = [o.operation for o in block.operations]
        taken = [op for op in ops if is_converted(op, declared)
                 and unit_vector(get_vector(op.operands[0])[0]) <= reach[op.name]]
        packs = _get_packs(ops, [op for op in taken if op.name == NARROW], most, vlen)
        unpacks = [op for op in taken if op.name == WIDEN]
        for narrowings in packs:
            _build_pack(narrowings, vlen)
        for widening in unpacks:
            _build_unpack(widening)
        count["pack"] += len(packs)
        count["unpack"] += len(unpacks)
    return count


def is_converted(op, declared):
    """Whether `op` is a conversion the unit makes, between vectors of f32 and bf16, on a machine that has it."""
    if op.name not in (NARROW, WIDEN) or "roundingmode" in op.attributes or MiscPackOp.OPERATION_NAME not in declared:
        return False
    x, y = get_vector(op.operands[0]), get_vector(op.results[0])
    wide, narrow = (x, y) if op.name == NARROW else (y, x)
    return None not in (x, y) and isinstance(wide[1], ir.F32Type) and isinstance(narrow[1], ir.BF16Type)


def _get_packs(ops, narrowings, most, vlen):
    """The `narrowings` of a block (`ops`) each pack makes: two that follow each other, where they can share one."""
    at, packs = {op: i for i, op in enumerate(ops)}, []
    for op in narrowings:
        if packs and len(packs[-1]) == 1 and _can_share(packs[-1][0], op, at, most, vlen):
            packs[-1].append(op)
        else:
            packs.append([op])
    return packs


def _can_share(first, second, at, most, vlen):
    """Whether one pack makes both narrowings: each fills registers of its own, at most `most` elements, and nothing
    reads the first before the second stands."""
    n, other = (get_vector(op.results[0])[0] for op in (first, second))
    readers = [at.get(u.owner.operation, -1) for u in first.results[0].uses]        # -1: in a region of another op
    return n == other == unit_vector(n) <= most and n * 16 % vlen == 0 and all(r > at[second] for r in readers)


def _build_pack(narrowings, vlen):
    """The `narrowings`, one or two, by one pack where the last of them stands. One alone gives it the two halves of its
    value, or, where the upper one begins inside a register, the value twice."""
    from mlir.dialects import vector
    n = get_vector(narrowings[0].results[0])[0]
    u = unit_vector(n)
    with ir.InsertionPoint(narrowings[-1]), narrowings[-1].location:
        words = [_part(bitcast(op.operands[0], _words(n)), 0, n, u) for op in narrowings]
        if len(words) == 1 and u * 32 >= 2 * vlen:
            words, u = [_part(words[0], at, u // 2, u // 2) for at in (0, u // 2)], u // 2
        packed = MiscPackOp(_words(u), words[0], words[-1], vl=_vl(min(n, u))).result
        halves = vector.BitCastOp(ir.VectorType.get([2 * u], ir.BF16Type.get()), packed).result
        for k, op in enumerate(narrowings):
            op.results[0].replace_all_uses_with(_part(halves, k * n, n, n))
    for op in narrowings:
        op.erase()


def _build_unpack(op):
    """The widening `op` by the unpack of the half its bf16 are of a register group: the one they were taken from, or
    one they begin."""
    from mlir.dialects import vector
    x, n = op.operands[0], get_vector(op.results[0])[0]
    u = unit_vector(n)
    with ir.InsertionPoint(op), op.location:
        group, unpack = _find_group(x, n) or (_part(x, 0, n, 2 * u), MiscUnpackLoOp)
        wide = unpack(_words(u), vector.BitCastOp(_words(u), group).result, _vl(n)).result
        op.results[0].replace_all_uses_with(bitcast(_part(wide, 0, n, n), op.results[0].type))
    op.erase()


def _find_group(x, n):
    """The value of 2 * `n` elements whose registers `x` names half of and the op that unpacks that half, else None."""
    op = producer(x)
    if op is None or op.name != "vector.shuffle" or PART not in op.attributes or n != unit_vector(n):
        return None
    group, first = op.operands[0], ir.DenseI64ArrayAttr(op.attributes["mask"])[0]
    half = {0: MiscUnpackLoOp, n: MiscUnpackHiOp}.get(first)
    return (group, half) if half and get_vector(group)[0] == 2 * n else None


def _part(v, at, n, size):
    """The `n` elements of `v` from `at` on, where a register begins, as the first of `size`, the others undefined: no
    instruction (split_groups.PART)."""
    whole, element = get_vector(v)
    if whole == size:
        return v
    mask = ir.DenseI64ArrayAttr.get([*range(at, at + n), *[-1] * (size - n)])
    return ir.Operation.create("vector.shuffle", results=[ir.VectorType.get([size], element)], operands=[v, v],
                               attributes={"mask": mask, PART: ir.UnitAttr.get()}).results[0]


def _words(n):
    return ir.VectorType.get([n], ir.IntegerType.get_signless(32))


def _vl(n):
    from mlir.dialects import arith
    return arith.ConstantOp(ir.IntegerType.get_signless(64), i64(n)).result
