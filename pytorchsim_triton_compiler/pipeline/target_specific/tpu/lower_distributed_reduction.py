"""lower_distributed_reduction: every `pytorchsim.distributed_reduction` onto the cross-lane units
(tpu::Xlu): each lane pushes its run of the source with xlu_push_reduce, and the pops hand every lane
each column's lane reduce. The pushes of a reduce take the machine's first two XLUs in turn, as the v6e's folds do."""

from .pytorchsim_tpu import XluPopOp, XluPushReduceOp
from ....support.bank_layout import DISTRIBUTED_REDUCTION_OP, bank_view, get_rows_per_lane, reduction_by, view_lanes
from ....support.ir_utils import const_index, transfer_read, transfer_write, walk_ops, zero_of
from ....support.vcix import bitcast, i64 as a64
from .generic_sched.scheduler import issue_model
from .generic_sched.split_groups import store_group
from .generic_sched.units.xlu import FOLD_UNITS
from .units import lane_number
from .xlu import (
    OUTPUT_KEY, UNITS_KEY, XLU_FOLDS, XLU_FOLDS_DROPPING_NAN, batches, output_entries, refuse, xlu_fold_type)

import mlir.ir as ir  # noqa: E402
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

FORBIDS = (DISTRIBUTED_REDUCTION_OP,)

MARKERS = FORBIDS


def run(module, *, subtarget, **_):
    """Every lane reduce lowered where it stands."""
    from ....contract.machine import ISA_MAX_LMUL
    reductions = _lane_reduces_in(module)
    cap = output_entries(subtarget) if reductions else None
    units = max(1, min(int(subtarget.cp.get(UNITS_KEY, 1)), FOLD_UNITS))
    taken = (store_group(issue_model(subtarget)) or ISA_MAX_LMUL) * subtarget.vlen_bits // 32
    for k, reduction in enumerate(reductions):
        _xlu_lane_reduce(reduction, subtarget.vector_lanes, subtarget.vlen_bits, cap, k, units, taken)
    return module


def _lane_reduces_in(module):
    return [o.operation for region in module.operation.regions for b in region.blocks
            for o in walk_ops(b) if o.operation.name == DISTRIBUTED_REDUCTION_OP]


def _xlu_lane_reduce(move, lanes, vlen, cap, first, units, taken):
    """A lane reduce on `units` XLUs: each lane pushes its whole run of the source with xlu_push_reduce, a
    register group a push, the pushes to one unit after the other from number `first` on, for a unit's folds and pops go
    one at a time; the pops give every lane each column's lane reduce, and the destination, in one
    bank, takes its combine with what it held. A lane the source does not ride pushes the combiner's
    identity, so it adds nothing. A push takes one register group of f32, or of i64 when the lane's
    number masks it. A tile is a unit's pushes of a batch, its last push closing it, its result a slot an element:
    batches of at most `cap` (the output queue's slots, OUTPUT_KEY) elements, each popped before the next is
    pushed. A pop takes `taken` elements at most: the unit gives a register at a time, and a pop holds all of
    its group, and what is behind it, until the last is out."""
    from mlir.dialects import arith
    by = reduction_by(move)
    src, dst = move.operands[0], move.operands[1]
    elt = ir.MemRefType(src.type).element_type
    used = view_lanes(src)
    if by not in XLU_FOLDS or elt != xlu_fold_type():
        return refuse(DISTRIBUTED_REDUCTION_OP, move,
                      f"the unit lane-reduces {xlu_fold_type()} by {sorted(XLU_FOLDS)}, not {elt} by {by}")
    if used > lanes:
        return refuse(DISTRIBUTED_REDUCTION_OP, move,
                      f"the source rides {used} lanes, more than the {lanes} the machine has: "
                      "materialize_layouts reduces the laps in each lane first")
    rows_per_lane = get_rows_per_lane(src, lanes)
    if rows_per_lane is None or get_rows_per_lane(dst, lanes) != rows_per_lane:
        return refuse(DISTRIBUTED_REDUCTION_OP, move, "a lane's run of the source is not the destination's")
    i64, i32 = ir.IntegerType.get_signless(64), ir.IntegerType.get_signless(32)
    ident = {"max": float("-inf"), "sum": 0.0, "min": float("inf")}[XLU_FOLDS[by]]
    register = vlen // 32
    each = -(-rows_per_lane // (units * register)) * register       # whole registers, the same to every unit
    step = min(rows_per_lane, 8 * vlen // (32 if used == lanes else 64), cap, each)
    if step < 1:
        return refuse(DISTRIBUTED_REDUCTION_OP, move, f"{OUTPUT_KEY} is {cap}: no element fits a result")
    chunks = [(at, min(step, rows_per_lane - at)) for at in range(0, rows_per_lane, step)]

    def const(t, v):
        return arith.ConstantOp(t, v).result

    with ir.InsertionPoint(move):
        src_bank, dst_bank = bank_view(src, lanes), bank_view(dst, lanes)
        for batch in batches([w for _, w in chunks], cap):
            of = {i: (first + i) % units for i in batch}
            for i in batch:
                (at, w), unit = chunks[i], of[i]
                closes = all(of[j] != unit for j in batch if j > i)
                ty, words = ir.VectorType.get([w], elt), ir.VectorType.get([w], i32)
                rvl = const(i64, a64(w))
                v = transfer_read(ty, src_bank, [const_index(0), const_index(at)], zero_of(elt), True)
                if used < lanes:
                    wide = ir.VectorType.get([w], i64)
                    mine = arith.CmpIOp(arith.CmpIPredicate.slt, lane_number(rvl, w),
                                        const(wide, ir.DenseElementsAttr.get_splat(wide, a64(used)))).result
                    v = arith.SelectOp(mine, v, const(ty, ir.DenseElementsAttr.get_splat(
                        ty, ir.FloatAttr.get(elt, ident)))).result
                if by in XLU_FOLDS_DROPPING_NAN:
                    nan = arith.CmpFOp(arith.CmpFPredicate.UNO, v, v).result
                    v = arith.SelectOp(nan, const(ty, ir.DenseElementsAttr.get_splat(
                        ty, ir.FloatAttr.get(elt, ident))), v).result
                XluPushReduceOp(bitcast(v, words), rvl, XLU_FOLDS[by], unit=unit or None, last=closes or None)
            for _, k, i in sorted((n // units, k, i) for n, i in enumerate(batch) for k in range(0, chunks[i][1], taken)):
                at, w, unit = chunks[i][0] + k, min(taken, chunks[i][1] - k), of[i]
                ty, words = ir.VectorType.get([w], elt), ir.VectorType.get([w], i32)
                got = XluPopOp(words, const(i64, a64(w)), "reduce", unit=unit or None).result
                there = transfer_read(ty, dst_bank, [const_index(0), const_index(at)], zero_of(elt), True)
                combined = ir.Operation.create(by, results=[ty], operands=[bitcast(got, ty), there]).results[0]
                transfer_write(combined, dst_bank, [const_index(0), const_index(at)], True)
    move.erase()
    return True
