"""Where a tensor the graph keeps in the scratchpad (KernelSpec.residents) sits in the lanes' banks, and whether
a kernel's tile of it sits in the same lanes: element-to-lane arithmetic over the flat storage, never axis
names. Pure Python, so a planner and the compiler ask one rule. A placement is [[extent, stride], ...] over the
storage, lane axis first, the in-bank axes after it outer to inner; all counts here are elements."""
import itertools
import math
from typing import NamedTuple, Optional

SAME, CROSS, REFUSE = "same-lane", "cross-lane", "refuse"
"""classify's answers: a lane-local copy carries the tile; some element has to change lanes; neither is shown."""

BANK_ROW = 32
"""Bytes a resident's address is a multiple of, the vector register every .spad buffer starts on too."""


class PlacementError(ValueError):
    """A placement that does not put each element of its storage in one place."""


class Tile(NamedTuple):
    """What one transfer moves: a tile of `shape` (axis 0 over the lanes) whose element [i, j, ..] is storage
    element base + i*stride[0] + j*stride[1] + .., base any `offset` + sum(k*step) with 0 <= k < count over
    `base` [(count, step)], each program's and loop trip's start."""
    shape: tuple
    stride: tuple
    offset: int = 0
    base: tuple = ()


class Run(NamedTuple):
    """One loop of the copy in a lane's bank: `count` steps of `weight` along tile axis `axis` (laps of the
    lanes on axis 0), `bank` elements apart in the resident."""
    axis: int
    count: int
    weight: int
    bank: int


class Verdict(NamedTuple):
    """`kind` (SAME, CROSS, REFUSE) and `why`; for SAME the in-bank `runs`, outer to inner."""
    kind: str
    why: str
    runs: Optional[tuple] = None


def check(placement, numel):
    """`placement` as a tuple of (extent, stride) pairs; refused unless it lays `numel` elements out densely,
    each in one place."""
    try:
        got = tuple((int(e), int(s)) for e, s in placement)
    except (TypeError, ValueError):
        raise PlacementError(f"a placement is [[extent, stride], ...], lane axis first, not {placement!r}") from None
    want = 1
    for e, s in sorted(got, key=lambda a: (a[1], a[0])):
        if e < 1 or (e > 1 and s != want):
            raise PlacementError(f"placement {[list(a) for a in got]} is not dense: an axis of {e} at stride {s} "
                                 f"where the axes inside it hold {want} elements")
        want *= e
    got = tuple((e, s if e > 1 else 1) for e, s in got)
    if not got or want != numel:
        raise PlacementError(f"placement {[list(a) for a in got]} lays out {want if got else 0} elements of a "
                             f"storage of {numel}")
    return got


def coords(placement, index):
    """Storage element `index`'s coordinate on each axis of `placement`."""
    return tuple(index // s % e for e, s in placement)


def lane_of(placement, index, lanes):
    """The lane that holds storage element `index`."""
    return coords(placement, index)[0] % lanes


def lane_offset(placement, index, lanes):
    """Where in its lane's share of the resident storage element `index` sits."""
    at = coords(placement, index)
    out = at[0] // lanes
    for (extent, _), c in zip(placement[1:], at[1:]):
        out = out * extent + c
    return out


def lane_elements(placement, lanes):
    """The elements a lane holds, every lane as many: whole laps of the lanes, the last one padded."""
    return -(-placement[0][0] // lanes) * math.prod(e for e, _ in placement[1:])


def lane_bytes(placement, elem_bytes, lanes):
    """A lane's bytes of the resident, a whole number of BANK_ROWs."""
    return -(-lane_elements(placement, lanes) * elem_bytes // BANK_ROW) * BANK_ROW


def classify(tile, placement, lanes):
    """Whether every element of `tile`, at every base it takes, sits in the lane that holds it under
    `placement`: SAME with the copy's runs, CROSS with an element that does not, or REFUSE with what keeps
    this from saying."""
    numel = math.prod(e for e, _ in placement)
    placement = check(placement, numel)
    shape, stride = tuple(tile.shape) or (1,), tuple(tile.stride) or (0,)
    if lanes > 1 and shape[0] == 1:
        return Verdict(REFUSE, "the tile has one row on its lane axis: a uniform tile is the same in every lane")
    if tile.offset < 0 or min(stride) < 0 or any(s < 0 for _, s in tile.base):
        return Verdict(REFUSE, f"a negative step or start: {tile}")
    reach = tile.offset + sum((n - 1) * s for n, s in tuple(zip(shape, stride)) + tuple(tile.base))
    if reach >= numel:
        return Verdict(REFUSE, f"the tile reaches storage element {reach} of {numel}")
    moved = _crossing(shape, stride, tile, placement, lanes)
    if moved is not None:
        i, at = moved
        return Verdict(CROSS, f"storage element {at} is in lane {i % lanes} of the tile and lane "
                              f"{lane_of(placement, at, lanes)} of the resident")
    digits = []
    for axis, (n, s) in itertools.chain(enumerate(zip(shape, stride)), ((None, b) for b in tile.base)):
        got = _split(n, s, placement, exact=axis is not None)
        if got is None:
            return Verdict(REFUSE, f"{n} steps of {s} do not run along the placement {_shown(placement)}")
        digits += [(axis, count, weight, coords(placement, step)) for count, weight, step in got]
    top = list(coords(placement, tile.offset))
    for _, count, _, step in digits:
        top = [t + (count - 1) * c for t, c in zip(top, step)]
    if any(t >= e for t, (e, _) in zip(top, placement)):
        return Verdict(REFUSE, f"the tile's steps carry between the axes of the placement {_shown(placement)}")
    return _runs(digits, coords(placement, tile.offset), placement, lanes)


def _shown(placement):
    return [list(a) for a in placement]


def _crossing(shape, stride, tile, placement, lanes):
    """(tile row, storage element) of an element whose two lanes differ, looked for one step away from the
    first element along each axis and base and at each one's end; None when none of those crosses."""
    rows = {0, min(1, shape[0] - 1), min(lanes, shape[0]) - 1, shape[0] - 1}
    inner = [0] + [k * s for n, s in tuple(zip(shape[1:], stride[1:])) + tuple(tile.base) if n > 1 for k in (1, n - 1)]
    for i in sorted(rows):
        for d in inner:
            at = tile.offset + i * stride[0] + d
            if lane_of(placement, at, lanes) != i % lanes:
                return i, at
    return None


def _split(n, step, placement, exact):
    """`n` steps of `step` as [(count, weight in steps, storage step)], each inside one wrap of the axes it
    moves along; None where a wrap falls inside a step. `exact`: no count may be rounded up past `n`."""
    out, weight = [], 1
    while n > 1 and step:
        moves = [(c, e, s) for c, (e, s) in zip(coords(placement, step), placement) if c]
        room = min((-(-e // c) for c, e, _ in moves), default=0)
        if n <= room:
            break
        c, e, s = moves[0] if len(moves) == 1 else (1, 0, 0)
        if not e or e % c or (exact and n % (e // c)):
            return None
        out.append((e // c, weight, step))
        n, weight, step = -(-n // (e // c)), weight * (e // c), e * s
    if n > 1:
        out.append((n, weight, step))
    return out


def _runs(digits, start, placement, lanes):
    """classify's answer for `digits` [(tile axis or None, count, weight, coordinates of a step)] that carry
    between no axes: lanes then differ by the lane coordinates alone."""
    if start[0] % lanes:
        return Verdict(CROSS, f"the tile starts in lane {start[0] % lanes} of the resident")
    depth = lambda c: _bank(c, placement, lanes)  # noqa: E731
    runs = []
    for axis, count, weight, step in digits:
        row = weight if axis == 0 else 0
        if (step[0] - row) % lanes:
            return Verdict(CROSS, f"a step moves {step[0]} lanes of the resident and {row} of the tile")
        if row % lanes == 0:
            if axis is not None:
                runs.append(Run(axis, count, weight // lanes if axis == 0 else weight, depth(step)))
            continue
        if step[0] != row or any(step[1:]) or weight != 1:
            return Verdict(REFUSE, f"the lanes hold the tile at different depths of their banks: a row steps "
                                   f"{step} along the placement {_shown(placement)}")
        if count > lanes:
            runs.append(Run(0, -(-count // lanes), 1, depth((lanes,) + (0,) * (len(step) - 1))))
    return Verdict(SAME, "every element is in its lane", tuple(runs))


def _bank(step, placement, lanes):
    """The bank elements a step of `step` coordinates moves, whole laps on the lane axis."""
    out = step[0] // lanes
    for (extent, _), c in zip(placement[1:], step[1:]):
        out = out * extent + c
    return out


def pack(sizes, top):
    """{key: lane offset} of residents of `sizes` {key: bytes a lane} packed down from a bank's `top`."""
    out = {}
    for key, n in sizes.items():
        top = (top - n) // BANK_ROW * BANK_ROW
        out[key] = top
    return out
