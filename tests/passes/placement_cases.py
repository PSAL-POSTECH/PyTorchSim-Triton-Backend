"""The resident tensors' placement rule (contract/placement): classify against element-by-element enumeration on
randomised tiles, bases and placements, its copy runs against each element's two addresses, and the sizes.
    python3 tests/passes/placement_cases.py [trials]        exit 0 iff every case holds"""
import itertools
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import placement as pl  # noqa: E402

TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000


def _elements(tile):
    """(tile coordinates, storage element) of every element of `tile` at every base."""
    for ks in itertools.product(*[range(n) for n, _ in tile.base]):
        b = tile.offset + sum(k * s for k, (_, s) in zip(ks, tile.base))
        for at in itertools.product(*[range(n) for n in tile.shape]):
            yield b, at, b + sum(i * s for i, s in zip(at, tile.stride))


def _random_placement(rng):
    extents = [rng.choice([1, 2, 3, 4, 5, 6, 8, 12, 16]) for _ in range(rng.choice([1, 2, 2, 3]))]
    strides, s = [], 1
    for e in extents:
        strides.append(s)
        s *= e
    axes = list(zip(extents, strides))
    rng.shuffle(axes)
    return tuple(axes), s


def _random_tile(rng, placement, numel):
    """A tile likely to line up with `placement`: strides and steps drawn from its axes, at times off by some."""
    steps = [s for _, s in placement] + [e * s for e, s in placement]
    def step():
        return max(0, rng.choice(steps) * rng.choice([1, 1, 1, 2, 4]) + rng.choice([0] * 8 + [1, -1]))
    while True:
        rank = rng.choice([1, 2, 2, 3])
        shape = [rng.choice([1, 2, 3, 4, 6, 8, 16]) for _ in range(rank)]
        stride = [step() for _ in range(rank)]
        if rng.random() < 0.6:
            shape[0], stride[0] = rng.choice([2, 4, 8, placement[0][0]]), placement[0][1]
        base = tuple((rng.choice([1, 2, 3, 4]), step()) for _ in range(rng.choice([0, 1, 2])))
        offset = rng.choice([0, 0, 0, step()])
        reach = offset + sum((n - 1) * s for n, s in list(zip(shape, stride)) + list(base))
        if reach < numel and math.prod(shape) * math.prod(n for n, _ in base) <= 4096:
            return pl.Tile(tuple(shape), tuple(stride), offset, base)


def classify_agrees_with_enumeration():
    """Breaks if an answer differs from where each element is: no false same-lane, no false cross-lane."""
    rng = random.Random(0)
    seen = {pl.SAME: 0, pl.CROSS: 0, pl.REFUSE: 0}
    refused = {True: 0, False: 0}
    for _ in range(TRIALS):
        placement, numel = _random_placement(rng)
        lanes = rng.choice([2, 4, 8])
        tile = _random_tile(rng, placement, numel)
        same = all(pl.lane_of(placement, s, lanes) == at[0] % lanes for _, at, s in _elements(tile))
        got = pl.classify(tile, placement, lanes)
        seen[got.kind] += 1
        if got.kind == pl.REFUSE:
            refused[same] += 1
            continue
        assert (got.kind == pl.SAME) == same, (tile, placement, lanes, got, same)
        if got.kind == pl.SAME:
            _check_runs(tile, placement, lanes, got.runs)
    print(f"      {TRIALS} trials: {seen}; refused where the enumeration says same-lane {refused[True]}, "
          f"not {refused[False]}")
    assert min(seen.values()) > TRIALS // 100, seen


def _check_runs(tile, placement, lanes, runs):
    """The copy the runs state, from the base's depth, meets each element of the tile once at its own depth."""
    want = {}
    for b, at, s in _elements(tile):
        lap = (at[0] // lanes,) + tuple(at[1:])
        depth = pl.lane_offset(placement, s, lanes) - pl.lane_offset(placement, b, lanes)
        assert want.setdefault(lap, depth) == depth, (tile, placement, lanes, "lanes differ in depth")
    got = {}
    for ks in itertools.product(*[range(r.count) for r in runs]):
        lap, depth = [0] * len(tile.shape), 0
        for k, r in zip(ks, runs):
            lap[r.axis] += k * r.weight
            depth += k * r.bank
        got[tuple(lap)] = depth
    assert got == want, (tile, placement, lanes, runs)


def every_element_has_its_own_place_inside_the_lane_bytes():
    rng = random.Random(1)
    for _ in range(300):
        placement, numel = _random_placement(rng)
        lanes = rng.choice([2, 4, 8])
        at = {(pl.lane_of(placement, i, lanes), pl.lane_offset(placement, i, lanes)) for i in range(numel)}
        assert len(at) == numel, placement
        assert max(d for _, d in at) < pl.lane_elements(placement, lanes), placement


def the_lane_bytes_follow_the_placement_not_the_flat_span():
    """Breaks if a resident is sized off its numel over the lanes: 8x1000 f32 banked on its 8 rows holds a
    whole row in each lane, 4000 bytes, where the flat span says 252."""
    assert pl.lane_bytes(((8, 1000), (1000, 1)), 4, 128) == 4000
    assert pl.lane_bytes(((300, 100), (100, 1)), 4, 128) == 3 * 100 * 4 + 16


def the_attention_shapes_classify_as_they_bank():
    """Rows on lanes read by a row tile, a row tile of part of the columns, and its transpose."""
    rows = ((512, 256), (256, 1))
    assert pl.classify(pl.Tile((128, 256), (256, 1), 0, ((4, 128 * 256),)), rows, 128).kind == pl.SAME
    assert pl.classify(pl.Tile((128, 64), (256, 1), 0, ((4, 128 * 256), (4, 64))), rows, 128).kind == pl.SAME
    assert pl.classify(pl.Tile((256, 128), (1, 256), 0, ((4, 128 * 256),)), rows, 128).kind == pl.CROSS
    assert pl.classify(pl.Tile((128, 256), (256, 1), 64 * 256, ((3, 128 * 256),)), rows, 128).kind == pl.CROSS


def a_placement_that_is_not_dense_is_refused():
    for bad in ([[512, 256], [128, 1]], [[512, 1], [256, 1]], [[256, 256], [256, 1]], [], [[512]], "rows"):
        try:
            pl.check(bad, 512 * 256)
        except pl.PlacementError:
            continue
        raise AssertionError(f"taken: {bad}")


CASES = [classify_agrees_with_enumeration, every_element_has_its_own_place_inside_the_lane_bytes,
         the_lane_bytes_follow_the_placement_not_the_flat_span, the_attention_shapes_classify_as_they_bank,
         a_placement_that_is_not_dense_is_refused]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, repr(e)[:600])
    sys.exit(1 if failed else 0)
