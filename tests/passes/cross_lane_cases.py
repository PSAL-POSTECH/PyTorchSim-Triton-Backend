"""A lane axis longer than the machine folds onto its lanes lane round by lane round, a last partial
lane round as deep as a whole one -- in the bank's reserve and in the XLU's rounds alike.
    python3 tests/passes/cross_lane_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.support.bank_layout import lane_rounds, need_per_lane
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.xlu import (
    MAPPED, XLU_GATHER, XLU_PERMUTE, XLU_SHUFFLE, choose_mode, gather_rounds, permute_groups)
from pytorchsim_triton_compiler.support.layout_convert import fold_onto_lanes  # noqa: E402

LANES = 32


def _window_pairs(n, offset, into):
    """The (from, to) pairs of a `n`-wide tile copied into (or cut out of) a longer one at
    `offset`, as lower_convert_layout builds them before the fold: (lane axis, in-bank)."""
    pairs = [((i, 0), (offset + i, 0)) for i in range(n)]
    return pairs if into else [(t, f) for f, t in pairs]


def a_partial_lane_round_is_as_deep_as_a_whole_one():
    assert lane_rounds(48, LANES) == 2 and lane_rounds(64, LANES) == 2 and lane_rounds(32, LANES) == 1
    assert need_per_lane(48, 48, LANES) == 2
    assert need_per_lane(48 * 4, 48, LANES) == 8, "48 x 4 over 32 lanes: two lane-fulls, 4 deep"
    assert need_per_lane(64 * 4, 64, LANES) == 8
    assert need_per_lane(32 * 4, 32, LANES) == 4
    assert need_per_lane(12 * 16, 12, 8) == 32


def the_fold_puts_the_second_lane_round_one_row_deeper():
    got = fold_onto_lanes(_window_pairs(32, 16, True), [32], [48], LANES)
    assert got[0] == ((0, 0), (16, 0)) and got[15] == ((15, 0), (31, 0))
    assert got[16] == ((16, 0), (0, 1)) and got[31] == ((31, 0), (15, 1))


def the_fold_keeps_the_rows_of_a_deeper_tile_together():
    pairs = [((i, r), (16 + i, r)) for i in range(32) for r in range(4)]
    got = dict(fold_onto_lanes(pairs, [32, 4], [48, 4], LANES))
    assert got[(0, 3)] == (16, 3) and got[(16, 0)] == (0, 4) and got[(31, 3)] == (15, 7)


def a_shift_into_the_padded_tile_is_a_permute_of_two_rounds():
    mode, plan = choose_mode(_window_pairs(32, 16, True), [32], [48], LANES, False, 32, modes=(XLU_PERMUTE,))
    assert mode == XLU_PERMUTE
    rows = sorted((at, depth, lo, hi) for at, _m, _a, depth, lo, hi, _d, _s in plan)
    assert rows == [(0, 0, 16, 32), (0, 1, 0, 16)], rows


def a_shift_out_of_the_padded_tile_reads_both_rows():
    pairs = _window_pairs(32, 15, False)
    mode, plan = choose_mode(pairs, [48], [32], LANES, False, 48, modes=(XLU_PERMUTE,))
    assert mode == XLU_PERMUTE
    rows = sorted((at, depth, lo, hi) for at, _m, _a, depth, lo, hi, _d, _s in plan)
    assert rows == [(0, 0, 0, 17), (1, 0, 17, 32)], rows
    mode, plan = choose_mode(pairs, [48], [32], LANES, False, 48)
    assert mode == XLU_SHUFFLE and [(at, by[2:], n) for at, by, _, n in plan] == [
        ((0, 15), (1, (0, 17)), 1), ((1, -17), (1, (17, 32)), 1)], (mode, plan)


def a_lane_xor_is_one_mapped_round_a_row():
    """Lane l reading lane l ^ 1 on every row: no one run of lanes carries it (+1, -1, +1, ...), so
    each row is ONE round naming each lane's source, not 64 runs of two lanes, each pushing the row.
    Breaks if the plan splits a row's lanes into runs again."""
    pairs = [((lane ^ 1, r), (lane, r)) for lane in range(LANES) for r in range(2)]
    mode, plan = choose_mode(pairs, [LANES, 2], [LANES, 2], LANES, False, LANES, modes=(XLU_PERMUTE,))
    assert mode == XLU_PERMUTE
    assert [(r[0], r[1], r[2]) for r in plan] == [(MAPPED, 0, 0), (MAPPED, 1, 1)], [r[:3] for r in plan]
    assert all(list(r[3:]) == [lane ^ 1 for lane in range(LANES)] for r in plan)
    (key, src_of, runs), = permute_groups(plan)
    assert key == MAPPED and runs == [(0, 1, 0, 1, 2)], runs


def a_tile_within_the_lanes_is_not_folded():
    got = fold_onto_lanes(_window_pairs(8, 4, True), [8], [12], 256)
    assert got == _window_pairs(8, 4, True)


def a_gather_into_a_destination_of_two_lane_rounds_passes_over_the_first_only():
    """Breaks if a lapping DISTRIBUTED destination is refused or gathered lane round by lane round: a [128] vector
    onto [256, 128] is one pass, and the lowering copies lane round 0 into lane round 1 in-lane."""
    pairs = [((j, 0), (i, j)) for i in range(2 * LANES) for j in range(LANES)]
    got = gather_rounds(pairs, [LANES], [2 * LANES, LANES], LANES, False)
    assert got == [(0, 0, 1)], got


def a_gather_takes_its_source_rows_in_the_order_the_destination_has_them():
    """Breaks if a [256, 2] tile whose two columns every lane takes as rows, 256 long, is refused by the gather and
    moved an element a push: its rows are (round, column), the destination's runs (column, round)."""
    pairs = [((k, c), (lane, c * 2 * LANES + k)) for k in range(2 * LANES) for c in range(2) for lane in range(LANES)]
    assert gather_rounds(pairs, [2 * LANES, 2], [1, 2, 2 * LANES], LANES, False) == [
        (0, 0, 1), (1, 2 * LANES, 1), (2, LANES, 1), (3, 3 * LANES, 1)]
    assert choose_mode(pairs, [2 * LANES, 2], [1, 2, 2 * LANES], LANES, False, 2 * LANES)[0] == XLU_GATHER


def a_gather_of_some_source_rows_passes_over_those_only():
    """Breaks if a [128, 8] tile whose first 7 columns every lane takes, 128 long each, is refused by the gather for
    the column no lane reads and moved an element a push."""
    pairs = [((k, c), (lane, c * LANES + k)) for k in range(LANES) for c in range(7) for lane in range(LANES)]
    assert gather_rounds(pairs, [LANES, 8], [1, 7, LANES], LANES, False) == [(c, c * LANES, 1) for c in range(7)]


CASES = [a_partial_lane_round_is_as_deep_as_a_whole_one,
         the_fold_puts_the_second_lane_round_one_row_deeper,
         the_fold_keeps_the_rows_of_a_deeper_tile_together,
         a_shift_into_the_padded_tile_is_a_permute_of_two_rounds,
         a_lane_xor_is_one_mapped_round_a_row,
         a_shift_out_of_the_padded_tile_reads_both_rows,
         a_tile_within_the_lanes_is_not_folded,
         a_gather_into_a_destination_of_two_lane_rounds_passes_over_the_first_only,
         a_gather_takes_its_source_rows_in_the_order_the_destination_has_them,
         a_gather_of_some_source_rows_passes_over_those_only]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
