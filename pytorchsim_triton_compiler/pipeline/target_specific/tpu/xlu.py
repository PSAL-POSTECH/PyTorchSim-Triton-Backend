"""xlu: the cross-lane unit (tpu::Xlu) -- the moves it makes (XLU_MODES), the rounds each runs to carry
a correspondence, and the push/pop rows it moves at the widths it takes (XLU_WIDTHS); no SLOT, so not a
pass."""

import math
from dataclasses import dataclass

from ....contract import machine
from ....support.bank_layout import is_uniform_shape
from ....support.layout_convert import columns_of, fold_onto_lanes
from ....support.math_ops import EXTREMES
from ....support.ir_utils import build_trip_loop, const_index, elem_bits, transfer_read, transfer_write
from ....support.vcix import bitcast, from_unit, i64 as a64, unit_vector

import mlir.ir as ir  # noqa: E402
from ....dialect import pytorchsim
from . import pytorchsim_tpu  # noqa: E402
from .pytorchsim_tpu import XluPopOp  # noqa: E402
from .units import lane_number  # noqa: E402

# xlu.push_reduce: a tile of xlu_fold_type() folded across the lanes, by the fold each combiner makes, as the
# kind states it once in C++ (dialect/src/lib/PyTorchSimTpuFolds.cpp), which the TritonGPU anchor reads too; a
# float minimum or maximum is named as layer 2 makes it, the pytorchsim.math op.
# A combiner that drops a NaN the unit keeps has each lane push the fold's identity where it holds one.
_FOLDS = pytorchsim.cross_lane_folds(pytorchsim_tpu.DIALECT)
XLU_FOLDS = {EXTREMES.get(name, name): f.fold for name, f in _FOLDS.items()}
XLU_FOLDS_DROPPING_NAN = frozenset(EXTREMES.get(name, name) for name, f in _FOLDS.items() if f.drops_nan)


def xlu_fold_type():
    """The element type the unit folds, in the current context."""
    return pytorchsim.cross_lane_fold_type(pytorchsim_tpu.DIALECT)


QUEUE_KEY = "tpu_xlu_input_entries"

# The slots of the unit's output queue. A tile's result (examples/tpu/xlu.hpp slots()) is a slot an element pushed
# for a move or a fold, a slot a lane for an exchange; one larger than the queue faults, so the lowerings have at
# most this many elements of a move or a fold pushed and not popped.
OUTPUT_KEY = "tpu_xlu_output_entries"

# The XLUs the machine has, which a push and a pop name.
UNITS_KEY = "tpu_xlu_units"


def output_entries(subtarget):
    """The subtarget's OUTPUT_KEY; a machine that does not state it is refused."""
    from ....contract.target import TargetError
    if OUTPUT_KEY not in subtarget.cp:
        raise TargetError(f"{subtarget.name}: the coprocessor block does not state {OUTPUT_KEY}, the slots of "
                          f"the cross-lane unit's output queue that bound a tile's result")
    return int(subtarget.cp[OUTPUT_KEY])


def exchanges_ahead(subtarget):
    """The exchanges an XLU may have pushed and not popped: those its output queue holds, a slot a lane each, which is
    what the unit scheduler counts a push against (generic_sched.units.xlu)."""
    return max(1, output_entries(subtarget) // subtarget.vector_lanes)


def batches(sizes, cap):
    """`sizes` (elements, in order) cut into runs of consecutive indices, each run's elements at most `cap`,
    a run as long as it can be; None when one alone is over `cap`."""
    if any(n > cap for n in sizes):
        return None
    out, held = [], cap + 1
    for i, n in enumerate(sizes):
        if held + n > cap:
            out.append([])
            held = 0
        out[-1].append(i)
        held += n
    return out


def refuse(name, op, why):
    raise NotImplementedError(
        f"{name} cannot be lowered on the cross-lane unit ({why}); "
        f"materialize_layouts must not mint one this cannot take: {op}")


# The moves the unit makes, each the xlu.push / xlu.pop mode of that name, in the order a tie in rounds is
# broken (choose_mode).
XLU_TRANSPOSE, XLU_GATHER, XLU_SHUFFLE, XLU_PERMUTE = "transpose", "gather", "shuffle", "permute"
XLU_MODES = (XLU_TRANSPOSE, XLU_GATHER, XLU_SHUFFLE, XLU_PERMUTE)


@dataclass(frozen=True)
class RunsOfRows:
    """The rows a crossing pushes or pops, `run` of them `step` apart and then the next run, `apart` from the last one's
    start: those of a dimension computed in parts, which lie together a part after another."""
    step: int
    run: int
    apart: int


def _steps_of(rows):
    """The step of `rows`, or the RunsOfRows they are; None where they are neither."""
    steps = [b - a for a, b in zip(rows, rows[1:])] or [1]
    run = next((k for k, step in enumerate(steps, 1) if step != steps[0]), len(rows))
    if run == len(rows):
        return steps[0]
    of = RunsOfRows(steps[0], run, rows[run] - rows[0])
    return of if not len(rows) % run and list(rows) == [
        rows[0] + k // run * of.apart + k % run * of.step for k in range(len(rows))] else None


def crossing_passes(pairs, lanes):
    """One crossing each, as `(source row, its step, destination row, its step, rows in, rows out)`, a step a RunsOfRows
    where one does not take its rows (_steps_of): the source rows whose lanes go to the same destination rows, one for
    each lane from the first; those of a part of a lane round last. None where an element is in no such."""
    import numpy as np
    s_lane, s_row, d_lane, d_row = columns_of(pairs)
    if not s_lane.size:
        return None
    lane_of = np.full(s_row.max() + 1, -1)
    lane_of[s_row] = d_lane
    if (lane_of[s_row] != d_lane).any():
        return None
    row_of = np.full((max(lanes, s_lane.max() + 1), lane_of.size), -1)
    row_of[s_lane, s_row] = d_row
    held = np.flatnonzero(lane_of >= 0)
    if (row_of[:lanes] >= 0).sum() != s_lane.size or (row_of[0, held] < 0).any():
        return None
    held = held[np.lexsort((lane_of[held], row_of[0, held]))]
    at, first = row_of[:lanes, held], row_of[0, held]
    starts = np.flatnonzero(np.diff(first, prepend=-1))
    rows = np.diff(starts, append=held.size)
    begin = np.repeat(starts, rows)
    wide = (at[:, starts] >= 0).sum(axis=0)
    if (lane_of[held] != np.arange(held.size) - begin).any() or (at != at[:, begin]).any() \
            or ((at[:, starts] >= 0) != (np.arange(lanes)[:, None] < wide)).any():
        return None
    out = []
    for k in np.lexsort((held[starts], -rows, -wide)).tolist():
        take, to = held[starts[k]:starts[k] + rows[k]].tolist(), at[:wide[k], starts[k]].tolist()
        step, d_step = _steps_of(take), _steps_of(to)
        if step is None or d_step is None:
            return None
        out.append((take[0], step, to[0], d_step, int(rows[k]), int(wide[k])))
    return out


def rounds_of_pairs(pairs, lanes):
    """The same rounds, asked of pairs the caller already built: one per destination row and source
    row. When one run of lanes carries that row, `(at, mul, add, depth, lo, hi, div, step)`;
    otherwise `(MAPPED, at, depth, the source lane of lane 0, ..., of lane lanes - 1)`, -1 where a
    lane takes nothing: the pattern the unit is set to names any source lane in each lane."""
    if pairs is None:
        return None
    from ....support.layout_convert import PairTable
    if isinstance(pairs, PairTable):
        got = _rounds_of_table(pairs, lanes)
        if got is not None:
            return got
    groups = {}
    for (s_lane, s_deep), (d_lane, d_deep) in pairs:
        groups.setdefault((d_deep, s_deep), {})[d_lane] = s_lane
    out = []
    for (depth, at), seen in sorted(groups.items()):
        runs = _get_lane_runs(seen)
        if len(runs) == 1:
            lo, hi, step, mul, add, div = runs[0]
            out.append((at, mul, add, depth, lo, hi, div, step))
        else:
            out.append((MAPPED, at, depth) + tuple(seen.get(lane, -1) for lane in range(lanes)))
    return out


def count_rounds(pairs):
    """How many rounds rounds_of_pairs has of `pairs`: the pairs of rows an element goes between."""
    import numpy as np
    _, s_row, _, d_row = columns_of(pairs)
    rows = np.sort(d_row * (s_row.max(initial=0) + 1) + s_row)
    return int(rows.size > 0) + np.count_nonzero(rows[1:] != rows[:-1])


def _rounds_of_table(pairs, lanes):
    """rounds_of_pairs over a PairTable's arrays: a (destination row, source row) group is one run
    when its lanes, in order, step evenly on both sides, which is what _get_lane_runs finds then;
    None (the caller walks the pairs) when a destination lane repeats in a group."""
    import numpy as np
    s_lane, s_deep, d_lane, d_deep = pairs.cols
    if not s_lane.size:
        return []
    order = np.lexsort((d_lane, s_deep, d_deep))
    sl, sd, dl, dd = s_lane[order], s_deep[order], d_lane[order], d_deep[order]
    new = np.ones(sl.size, dtype=bool)
    new[1:] = (dd[1:] != dd[:-1]) | (sd[1:] != sd[:-1])
    if np.any(~new[1:] & (dl[1:] == dl[:-1])):
        return None
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, sl.size))
    gid = np.cumsum(new) - 1
    # each group's first step, on both sides; a group of one steps 1 and 1, as _get_lane_runs says
    second = np.minimum(starts + 1, sl.size - 1)
    a = np.where(counts > 1, dl[second] - dl[starts], 1)
    b = np.where(counts > 1, sl[second] - sl[starts], 1)
    d_step = np.diff(dl, prepend=dl[0])
    s_step = np.diff(sl, prepend=sl[0])
    off = ~new & (d_step - a[gid] != 0) | ~new & (s_step - b[gid] != 0)
    broken = np.zeros(starts.size, dtype=bool)
    np.logical_or.at(broken, gid[off], True)
    d0, s0 = dl[starts], sl[starts]
    whole = b % a == 0
    mul = np.where(whole, b // np.where(whole, a, 1), b)
    add = np.where(whole, s0 - mul * d0, s0 * a - b * d0)
    div = np.where(whole, 1, a)
    hi = d0 + a * (counts - 1) + 1
    cols = [c.tolist() for c in (sd[starts], mul, add, dd[starts], d0, hi, div, a, broken, starts, counts)]
    out = []
    for at, m, ad, depth, lo, h, dv, step, br, st, n in zip(*cols):
        if not br:
            out.append((at, m, ad, depth, lo, h, dv, step))
            continue
        row = np.full(lanes, -1, dtype=np.int64)
        lane, src = dl[st:st + n], sl[st:st + n]
        keep = (lane >= 0) & (lane < lanes)
        row[lane[keep]] = src[keep]
        out.append((MAPPED, at, depth) + tuple(row.tolist()))
    return out


def shuffle_runs(rounds, lanes):
    """Permute rounds that each hand every lane, l, of a range a row of lane l * mul + add, as runs ((source row, add),
    (their steps, mul, the range, None for all `lanes`), destination row, how many) of destination rows one after
    another; None where a round is not such or `mul` is not theirs all, 0 (a broadcast) or 1 (a rotation)."""
    if not rounds or any(r[0] == MAPPED or r[1] != rounds[0][1] or r[1] not in (0, 1) or r[6:] != (1, 1)
                         for r in rounds):
        return None
    mul = rounds[0][1]
    out = []
    for at, _, lane, row, *written in sorted((r[:6] for r in rounds), key=lambda r: (r[4:], r[3])):
        written = None if written == [0, lanes] else tuple(written)
        if out:
            (r0, l0), steps, d0, n = out[-1]
            if n == 1:
                steps = (at - r0, lane - l0, *steps[2:])
            if written == steps[3] and row == d0 + n and steps[0] >= 0 and (at, lane) == (
                    r0 + n * steps[0], l0 + n * steps[1]):
                out[-1] = ((r0, l0), steps, d0, n + 1)
                continue
        out.append(((at, lane), (1, 0, mul, written), row, 1))
    return out


def shuffle_words(rows, elt, vlen):
    """The words `rows` rows of `elt` cross a shuffle as, a pattern entry each: a row a word, or, past a register of
    such words, the words the rows fill together."""
    bits, word = elem_bits(elt), XLU_WIDTHS[-1]
    return rows * bits // word if bits < word and rows > vlen // word else rows


def shuffle_tiles(n, by, elt, vlen, widths=()):
    """(first row, rows) of each tile of a shuffle's run of `n` rows with the steps `by` (shuffle_runs): a register of
    `elt` where the rows run on in one source lane, as the v6e's vrot.lane.b32 moves them, else a register of words;
    no more than the least of `widths` that such a tile holds."""
    word = max(XLU_WIDTHS[-1], register_bits(elt))
    per_reg = vlen // word
    fill = word // elem_bits(elt) if by[0] == 1 and not by[1] else 1
    most = min([per_reg * fill, *(w for w in widths if w <= per_reg * fill)])
    out, k = [], 0
    while k < n:
        rows = min(most, n - k)
        rows -= rows % fill if rows > per_reg else 0
        out.append((k, rows))
        k += rows
    return out


# the mode of the push that states the source lane of each slot of the shuffle pushed after it (xlu.hpp LOAD)
XLU_PATTERN = "pattern"

# the first entry of a round whose lanes no one run carries: no row is at -1
MAPPED = -1


def round_rows(r):
    """(source row, destination row) of a permute round of either form."""
    return (r[1], r[2]) if r[0] == MAPPED else (r[0], r[3])


def in_words(rounds, each):
    """A permute's `rounds` as rounds of the 32-bit words `each` elements make, a word's elements next to each other in a
    lane: None where some word's do not cross together, from one word of a lane to one of a lane."""
    of = {}
    for r in rounds:
        at, to = round_rows(r)
        lanes = (r[3:],) if r[0] == MAPPED else (r[1:3], r[4:])
        of.setdefault((to // each, at // each, r[0] == MAPPED, lanes), []).append((at % each, to % each))
    if any(sorted(got) != [(k, k) for k in range(each)] for got in of.values()):
        return None
    return [(MAPPED, at, to) + lanes[0] if mapped else (at,) + lanes[0] + (to,) + lanes[1]
            for to, at, mapped, lanes in of]


def lane_runs(src_of):
    """The runs of lanes `(lo, hi, step, mul, add, div)` a MAPPED round's lanes fall into, each lane
    `l` reading lane `(l * mul + add) / div`."""
    return _get_lane_runs({lane: s for lane, s in enumerate(src_of) if s >= 0})


def _get_lane_runs(seen):
    runs = []
    for d in sorted(seen):
        if runs:
            d0, a, n, b = runs[-1]
            if n == 1:
                runs[-1] = [d0, d - d0, 2, seen[d] - seen[d0]]
                continue
            if d == d0 + a * n and seen[d] == seen[d0] + b * n:
                runs[-1][2] += 1
                continue
        runs.append([d, 1, 1, 1])
    out = []
    for d0, a, n, b in runs:
        if b % a == 0:
            mul, add, div = b // a, seen[d0] - b // a * d0, 1
        else:
            mul, add, div = b, seen[d0] * a - b * d0, a
        out.append((d0, d0 + a * (n - 1) + 1, a, mul, add, div))
    return out

def gather_rounds(pairs, src_shape, dst_shape, lanes, src_uniform):
    """Every pass of a gathering move, `(source depth, destination depth, step)`, one per source row it reads, each read
    in every lane, in whatever order the destination has them; a destination of more lane rounds takes its first only,
    which the lowering copies in-lane into the rest (lower_convert_layout._copy_first_lane_round)."""
    if pairs is None or not dst_shape or not src_shape or src_uniform:
        return None
    per = src_shape[0]
    if per > lanes:
        if per % lanes:
            return None
        pairs, per = fold_onto_lanes(pairs, src_shape, [], lanes), lanes
    import numpy as np
    s_lane, s_row, d_lane, d_row = columns_of(pairs)
    if not s_lane.size:
        return None
    first = np.full(s_row.max() + 1, -1)
    first[s_row[s_lane == 0]] = d_row[s_lane == 0]
    read = np.flatnonzero(first >= 0)
    rows = read.size
    if (math.prod(dst_shape) != rows * per * dst_shape[0]
            or s_lane.size != rows * per * np.count_nonzero(np.bincount(d_lane))):
        return None
    second = np.flatnonzero(s_lane == 1)[:1]
    step = int((d_row[second] - first[s_row[second]])[0]) if second.size else 1
    if step not in (1, rows) or (first[s_row] < 0).any() or (d_row != first[s_row] + step * s_lane).any():
        return None
    if _lane_rounds(dst_shape, lanes) is None:
        return None
    return [(i, at, step) for i, at in zip(read.tolist(), first[read].tolist())]

def _lane_rounds(shape, lanes):
    if shape[0] <= lanes:
        return 1
    return None if shape[0] % lanes else shape[0] // lanes

def permute_groups(rounds):
    """The rounds that share ONE pattern: `(mul, add, lo, hi, div, step, runs)`, or for MAPPED rounds
    `(MAPPED, the source lane of each lane, runs)`, a run being `(source row, its step, destination
    row, its step, how many)`."""
    by, order = {}, []
    for r in rounds:
        if r[0] == MAPPED:
            key, at, depth = (MAPPED, tuple(r[3:])), r[1], r[2]
        else:
            at, mul, add, depth, lo, hi, div, step = r
            key = (mul, add, lo, hi, div, step)
        if key not in by:
            by[key], _ = [], order.append(key)
        by[key].append((at, depth))
    out = []
    for key in order:
        runs = []
        for at, p in by[key]:
            if runs:
                s0, ss, d0, ds, n = runs[-1]
                if n == 1:
                    ss, ds = at - s0, p - d0
                if ss and at == s0 + ss * n and p == d0 + ds * n:
                    runs[-1] = (s0, ss, d0, ds, n + 1)
                    continue
            runs.append((at, 1, p, 1, 1))
        out.append(key + (runs,))
    return out


def permute_runs(rounds, row, per_reg):
    """Each run a permute's rounds emit: (its pattern (mul, add, lo, hi, div, every), or (MAPPED, the
    source lane of each lane), the run (s0, ss, d0, ds, n), its rows a push, a register's `per_reg` at
    most, whether it writes only some of the `row` lanes)."""
    out = []
    for group in permute_groups(rounds):
        if group[0] == MAPPED:
            pattern, runs = group[:2], group[2]
            part = not all(s >= 0 for s in group[1][:row])
        else:
            pattern, runs = group[:6], group[6]
            _, _, lo, hi, _, every = pattern
            part = bool(lo) or hi != row or every != 1
        for s0, ss, d0, ds, n in runs:
            w = min(rows_per_vector(ss, n, per_reg), rows_per_vector(ds, n, per_reg))
            out.append((pattern, (s0, ss, d0, ds, n), w, part))
    return out


# The element widths a push and a pop take (examples/tpu/xlu.hpp check_fields): an element crosses the
# unit at the narrowest of them that holds it, one crossing; one wider than all crosses as words of the
# widest. xlu_set_pattern's lane numbers are always words of the widest.
XLU_WIDTHS = (8, 16, 32)


def crossing_width(bits):
    """The bits one crossing of an element of `bits` carries."""
    return next((w for w in XLU_WIDTHS if bits <= w), XLU_WIDTHS[-1])


def crossings_of(bits):
    """(the crossings an element of `bits` takes, each crossing_width(bits) wide, why not when it
    cannot)."""
    if bits <= XLU_WIDTHS[-1]:
        return 1, None
    if bits != 2 * XLU_WIDTHS[-1]:
        return 0, f"its element is {bits} bits and the unit carries {XLU_WIDTHS[-1]} at a time"
    return 2, None


def crossing_vector(n, bits):
    """The vector of `n` rows one crossing of an element of `bits` pops."""
    return ir.VectorType.get([n], ir.IntegerType.get_signless(crossing_width(bits)))


def build_pop(n, bits, vlen, mode, unit=0):
    """`n` rows of the XLU `unit`, one crossing of an element of `bits`: a pop a vector register, as the v6e's vpop,
    joined into the register group the ALU takes, so that other instructions issue between them."""
    from mlir.dialects import arith, llvm
    each, i64 = vlen // crossing_width(bits), ir.IntegerType.get_signless(64)

    def pop(ty, rvl):
        return XluPopOp(ty, rvl, mode, unit=unit or None).result
    rvl = arith.ConstantOp(i64, a64(min(each, n))).result
    if n <= each:
        return pop(crossing_vector(n, bits), rvl)
    group = crossing_vector(unit_vector(n), bits)
    joined = llvm.PoisonOp(group).result
    for at in range(0, n, each):
        rows = min(each, n - at)
        if rows < each:
            rvl = arith.ConstantOp(i64, a64(rows)).result
        got = pop(crossing_vector(unit_vector(rows), bits), rvl)
        joined = ir.Operation.create("llvm.intr.vector.insert", results=[group], operands=[joined, got],
                                     attributes={"pos": a64(at)}).results[0]
    return from_unit(joined, n)


def plan_of(mode, pairs, s_shape, d_shape, lanes, src_uniform, folded=None, rounds=None):
    """The rounds the move `mode` runs for this correspondence on `lanes` lanes, as integer tuples, or None
    where it does not carry it; `src_uniform` is whether the source's buffer is one lane's. `folded`,
    when given, is fold_onto_lanes(pairs, s_shape, d_shape, lanes), which every mode but gather reads,
    and `rounds` rounds_of_pairs of that, which a permute and a shuffle read."""
    if pairs is None:
        return None
    if folded is None and mode != XLU_GATHER:
        folded = fold_onto_lanes(pairs, s_shape, d_shape, lanes)
    if mode == XLU_TRANSPOSE:
        return crossing_passes(folded, lanes)
    if mode in (XLU_PERMUTE, XLU_SHUFFLE) and rounds is None:
        rounds = rounds_of_pairs(folded, lanes)
    if mode == XLU_PERMUTE:
        return rounds
    if mode == XLU_SHUFFLE:
        return shuffle_runs(rounds, lanes if is_uniform_shape(d_shape) else min(d_shape[0], lanes))
    if mode == XLU_GATHER:
        return gather_rounds(pairs, s_shape, d_shape, lanes, src_uniform)
    return None


def choose_mode(pairs, s_shape, d_shape, lanes, src_uniform, modes=XLU_MODES):
    """`(the move among `modes` that carries these (from, to) pairs, its plan)`, or None where none does: the one that
    returns a lane the fewest slots, a round's one of every lane and a broadcast's the rows it reads alone, a tie by the
    fewest rounds. A shuffle of one lane's rows is a broadcast; of each lane's own, a permute both XLUs make.
    A permute and a shuffle return a slot a round at the least: more rounds than another's slots, and none is listed."""
    if pairs is None or not lanes:
        return None
    folded = (fold_onto_lanes(pairs, s_shape, d_shape, lanes)
              if set(modes) != {XLU_GATHER} else None)  # read by the others: fold once
    def slots(m, plan):
        rows = sum(n for *_, n in plan) if m == XLU_SHUFFLE else len(plan)
        return rows if m == XLU_SHUFFLE and not plan[0][1][2] else rows * lanes
    by_rounds = [m for m in modes if m in (XLU_PERMUTE, XLU_SHUFFLE)]
    ranked, rounds = [], None
    for m in [m for m in modes if m not in by_rounds] + by_rounds:
        if m in by_rounds and rounds is None:
            if ranked and count_rounds(folded) > min(ranked)[0]:
                break
            rounds = rounds_of_pairs(folded, lanes)
        plan = plan_of(m, pairs, s_shape, d_shape, lanes, src_uniform, folded, rounds)
        if plan is not None:
            ranked.append((slots(m, plan), len(plan), XLU_MODES.index(m), m, plan))
    return min(ranked)[3:] if ranked else None


def element_from_words(word, h, bits, elem_ty, parked=None):
    """The element `elem_ty` (its integer form) from crossing `h` of it, `word`: narrowed where the
    crossing is wider than the element, the high word joined to `parked`, the low one, past 32 bits."""
    from mlir.dialects import arith
    width = crossing_width(bits)
    if bits < width:
        return arith.TruncIOp(elem_ty, word).result
    if bits == width:
        return word
    wide = arith.ExtUIOp(elem_ty, word).result
    if h == 0:
        return wide
    shift = arith.ConstantOp(
        elem_ty, ir.DenseElementsAttr.get_splat(
            elem_ty, ir.IntegerAttr.get(
                ir.VectorType(elem_ty).element_type, width))).result
    return arith.OrIOp(parked, arith.ShLIOp(wide, shift).result).result


def crossing_words(v, bits):
    """The crossings of `v` (an integer vector of `bits`-bit elements), each crossing_width(bits) wide:
    `v` itself where that is its width, widened where the unit takes no width as narrow, else its words."""
    from mlir.dialects import arith
    width = crossing_width(bits)
    if bits == width:
        return [v]
    vt = ir.VectorType(v.type)
    word = ir.VectorType.get(list(vt.shape), ir.IntegerType.get_signless(width))
    if bits < width:
        return [arith.ExtUIOp(word, v).result]
    shift = arith.ConstantOp(
        vt, ir.DenseElementsAttr.get_splat(
            vt, ir.IntegerAttr.get(vt.element_type, width))).result
    return [arith.TruncIOp(word, v).result,
            arith.TruncIOp(word, arith.ShRUIOp(v, shift).result).result]


def row_at(base, i, step):
    from mlir.dialects import arith
    if i is None:
        return const_index(base) if isinstance(base, int) else base
    off = i if step == 1 else arith.MulIOp(i, const_index(step)).result
    if isinstance(base, int):
        return off if not base else arith.AddIOp(off, const_index(base)).result
    return arith.AddIOp(base, off).result


def build_row_loop(n, body):
    if n == 1:
        body(None)
        return
    iv, inside = build_trip_loop(ir.InsertionPoint.current, n)
    with inside:
        body(iv)


def crossing_bits(elt):
    """The bits one crossing of an element of type `elt` carries."""
    return crossing_width(elem_bits(elt))


def permute_rate(subtarget, elt):
    """(the cycles a permute takes through the move stages, the `elt`s of every lane it moves a cycle) as the machine
    states them: tpu_xlu_move_latency_cycles, else tpu_xlu_fold_latency_cycles, as the unit reads them, and
    tpu_xlu_bytes_per_cycle over an element of every lane, the element the crossing a push carries (one a cycle
    unsaid). None where it states no latency."""
    if "tpu_xlu_fold_latency_cycles" not in subtarget.cp:
        return None
    latency = int(subtarget.cp.get("tpu_xlu_move_latency_cycles", subtarget.cp["tpu_xlu_fold_latency_cycles"]))
    per_bytes = int(subtarget.cp.get("tpu_xlu_bytes_per_cycle", 0))
    return latency, max(1, per_bytes // (subtarget.vector_lanes * crossing_bits(elt) // 8)) if per_bytes else 1


def register_bits(elt):
    """The bits a row of `elt` takes in a register on its way to or from the unit: the element read
    from the bank, or the crossing it is widened to, whichever is wider."""
    return max(elem_bits(elt), crossing_bits(elt))


def rows_per_vector(step, n, per_reg):
    return min(per_reg, n) if step == 1 else 1


def loop_period(tiles, units, depth, tiles_per_iteration=None):
    """The tiles an iteration of build_tiles' loop has, None where it makes no loop."""
    import numpy as np
    left = len(tiles) - min(len(tiles), units * depth)
    ends = [[row if isinstance(row, tuple) else (row,) for row in t[:2]] for t in tiles]
    kinds = [(t[2:], *map(len, both)) for t, both in zip(tiles, ends)]
    flat = [[n for end in both for n in end] for both in ends]
    width = max(map(len, flat), default=0)
    rows = np.array([numbers + [0] * (width - len(numbers)) for numbers in flat])
    return next((p for p in ((units,) if tiles_per_iteration is None else tiles_per_iteration)
                 if left // p > 1 and _has_constant_stride(rows, kinds, p)), None)


def build_tiles(tiles, units, depth, push, pop, tiles_per_iteration=None):
    """`tiles`, (source row, destination row, its kind if any) each, a row an int or a tuple of loop counters, on the
    `units` XLUs in turn, `depth` pushed ahead of the pops on each: push(row, unit, kind) a tile, pop([(row, unit, kind),
    ...]) one of every XLU; in a loop where the tiles advance evenly from one of `tiles_per_iteration` to the next."""
    n, lead = len(tiles), min(len(tiles), units * depth)
    period = loop_period(tiles, units, depth, tiles_per_iteration) or n
    trips = (n - lead) // period

    def turn(at, iv=None):
        def row(i, side):
            return tiles[i][side] if iv is None else _row_at_iteration(tiles[i][side], tiles[i + period][side], iv)
        pop([(row(i, 1), i % units, *tiles[i][2:]) for i in at])
        for i in at:
            if i + lead < n:
                push(row(i + lead, 0), i % units, *tiles[i + lead][2:])
    for i in range(lead):
        push(tiles[i][0], i % units, *tiles[i][2:])
    if trips:
        build_row_loop(trips, lambda iv: [turn(range(i, i + units), iv) for i in range(0, period, units)])
    for i in range(trips * period, n, units):
        turn(range(i, min(i + units, n)))


def _has_constant_stride(rows, kinds, period):
    """Whether the tiles at one place in every `period` are of one kind and evenly spaced, for each place: `kinds` each
    tile's kind and how many numbers its rows have, `rows` those numbers, padded."""
    import numpy as np
    steps = rows[period:] - rows[:-period]
    return kinds[period:] == kinds[:-period] and np.array_equal(steps[period:], steps[:-period])


def _row_at_iteration(first, second, iv):
    """The row, or the loop counters, at trip `iv` of a loop whose first two trips have `first` and `second`."""
    if isinstance(first, int):
        return row_at(first, iv, second - first)

    def counter(a, step):
        at = ir.AffineMap.get(1, 0, [ir.AffineExpr.get_dim(0) * step + a])
        return ir.Operation.create("affine.apply", results=[ir.IndexType.get()], operands=[iv],
                                   attributes={"map": ir.AffineMapAttr.get(at)}).results[0]
    return tuple(counter(a, b - a) if b != a else a for a, b in zip(first, second))


def build_lanes(lane, step, mul, n):
    """In each lane, l, `n` lane numbers from l * `mul` + `lane`, an int or an index value, `step` apart, as the words a
    pattern push takes."""
    from mlir.dialects import arith, vector
    i32 = ir.IntegerType.get_signless(32)
    ty = ir.VectorType.get([n], i32)

    def splat(k):
        return arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(i32, k))).result
    first = splat(lane) if isinstance(lane, int) else vector.BroadcastOp(ty, arith.IndexCastOp(i32, lane).result).result
    if mul:
        own = _own_lane(n)
        first = arith.AddIOp(first, own if mul == 1 else arith.MulIOp(own, splat(mul)).result).result
    if not step:
        return first
    k = arith.IndexCastOp(ty, vector.StepOp(ir.VectorType.get([n], ir.IndexType.get())).result).result
    return arith.AddIOp(first, k if step == 1 else arith.MulIOp(k, splat(step)).result).result


def _own_lane(n):
    """In each lane, `n` times its number, as 32-bit words."""
    from mlir.dialects import arith, vector
    i64, held = ir.IntegerType.get_signless(64), min(n, machine.VLEN_BITS * machine.ISA_MAX_LMUL // 64)
    own = lane_number(arith.ConstantOp(i64, a64(held)).result, held)
    own = arith.TruncIOp(ir.VectorType.get([held], ir.IntegerType.get_signless(32)), own).result
    return own if held == n else vector.ShuffleOp(own, own, [0] * n).result


def build_lane_mask(written, n):
    """In each lane, whether it is in the range `written`, `n` times; None for a range of None."""
    from mlir.dialects import arith
    if written is None:
        return None
    own = _own_lane(n)

    def compare(predicate, k):
        return arith.CmpIOp(predicate, own, arith.ConstantOp(own.type, ir.DenseElementsAttr.get_splat(
            own.type, ir.IntegerAttr.get(ir.IntegerType.get_signless(32), k))).result).result
    lo, hi = written
    below = compare(arith.CmpIPredicate.slt, hi)
    return arith.AndIOp(below, compare(arith.CmpIPredicate.sge, lo)).result if lo else below


def read_rows(bank, at, step, ty, pad):
    """A vector `ty` of `bank`'s rows from row `at`, `step` apart."""
    if step == 1:
        return transfer_read(ty, bank, [const_index(0), row_at(at, None, 1)], pad, True)
    if step == 0:
        from mlir.dialects import vector
        one = ir.VectorType.get([1], ty.element_type)
        return vector.BroadcastOp(ty, transfer_read(one, bank, [const_index(0), row_at(at, None, 1)], pad, True)).result
    return pytorchsim.StridedLoadOp(ty, bank, [const_index(0), row_at(at, None, 1)], step, ty.shape[0]).result


def write_rows(v, bank, at, step, mask=None):
    """The vector `v` into `bank`'s rows from row `at`, `step` apart; where `mask`, of rows 1 apart, says if given."""
    if step == 1:
        return transfer_write(v, bank, [const_index(0), row_at(at, None, 1)], True, mask)
    return pytorchsim.StridedStoreOp(v, bank, [const_index(0), row_at(at, None, 1)], step,
                                     ir.VectorType(v.type).shape[0])


def build_push_rows(bank, at, step, rows, in_ty, word_ty, rvl, h, bits, emit, pad):
    """`rows` rows of `bank` from row `at`, `step` apart or RunsOfRows, pushed `in_ty` at a time as `word_ty`, of `bits`
    an element: word `h`, each by `emit(word, rvl, whether it is the last)`."""
    nr, runs = in_ty.shape[0], step if isinstance(step, RunsOfRows) else RunsOfRows(step, rows, 0)

    def each(n, at, apart, body, last):
        if n > 1:
            build_row_loop(n - 1, lambda i: body(row_at(at, i, apart), False))
        body(_past(at, (n - 1) * apart), last)

    def push(row, last):
        v = read_rows(bank, row, runs.step, in_ty, pad)
        emit(crossing_words(as_type(v, word_ty), bits)[h], rvl, last)
    each(rows // runs.run, at, runs.apart,
         lambda row, last: each(runs.run // nr, row, nr * runs.step, push, last), True)


def select_lanes(mask, v, others):
    """(`v`, or in the lanes `mask` leaves the scalar `others`; the mask its write still needs)."""
    from mlir.dialects import arith, vector
    if mask is None or others is None:
        return v, mask
    ty = ir.VectorType(v.type)
    rows = ty.shape[0] * elem_bits(ty.element_type) // elem_bits(others.type)
    rest = vector.BroadcastOp(ir.VectorType.get([rows], others.type), others).result
    return arith.SelectOp(mask, v, as_type(rest, ty)).result, None


def build_pop_rows(bank, tiles, step, rows, out_ty, word_ty, h, bits, crossings, emit, pad, others=None):
    """`rows` rows of each of `tiles`, (its first row, its XLU, the mask that says where they are written or None), popped
    into `bank` `step` apart or RunsOfRows, `out_ty` at a time, carried as `word_ty`, of `bits` an element: word
    `h`, joined to the words before it, by `emit(elements, unit)`. The XLUs' pops stand before the writes, so each keeps
    a register of its own and they go at once. The lanes a mask leaves are written `others`, or not at all when that is
    None."""
    nr = out_ty.shape[0]
    runs = step if isinstance(step, RunsOfRows) else RunsOfRows(step, rows, 0)
    step, run = runs.step, runs.run

    def pop(i, k):
        for (at, _, mask), got in [(t, emit(word_ty.shape[0], t[1])) for t in tiles]:
            row = row_at(at if k is None else row_at(at, k, runs.apart), i, nr * step)
            v = element_from_words(got, h, bits, word_ty, None if crossings == 1 or not h else as_type(
                read_rows(bank, row, step, out_ty, pad), word_ty))
            v, mask = select_lanes(mask, as_type(v, out_ty) if word_ty.shape == out_ty.shape else v, others)
            write_rows(as_type(v, out_ty), bank, row, step, mask)
    build_row_loop(rows // run, lambda k: build_row_loop(run // nr, lambda i: pop(i, k)))


def _past(at, k):
    """Row `at + k`, `at` an int or an index value."""
    from mlir.dialects import arith
    if isinstance(at, int):
        return at + k
    return at if not k else arith.AddIOp(at, const_index(k)).result


def as_type(v, ty):
    """The bits of the vector `v` as a `ty`, whose elements may be of another width."""
    from mlir.dialects import vector
    if v.type == ty:
        return v
    return bitcast(v, ty) if ir.VectorType(v.type).shape == ir.VectorType(ty).shape else vector.BitCastOp(ty, v).result
