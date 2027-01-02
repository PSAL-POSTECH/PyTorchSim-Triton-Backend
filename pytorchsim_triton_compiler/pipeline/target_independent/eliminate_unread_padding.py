"""pytorchsim-eliminate-unread-padding: every scratchpad tile is trimmed, by its type, to the size its readers need,
worked backwards from the stores, on tensors, so bufferize allocates the trimmed buffers; a mask that only trims past
the new size folds to true. Then the reduces that waited on it (fuse-elementwise-ops runs before) are fused, and the
bounds of a scratchpad argument's read whose padding no op reads go: it is then a view of the argument's slot."""

import logging
import math

from ...support.bank_layout import is_uniform_shape
from ...support.ir_utils import (
    CONDITION_VALUES, FOR_ARGS, FOR_INITS, const_int, funcs, indexing_maps, int_array, lanes_of_module,
    linear, op_of, operand_segments, parallel_iterator, producer, reassoc_groups,
    value_range, walk)
from ...support.liveness import cases_of, highest, interval, known_of, program_ids, trips_of, values_of
from ...support.layout_convert import kind_of, logical_shape, perm_of, window_of
from ...support.math_ops import EXTREMES
from .fuse_elementwise_ops import (
    CASTS, fuse_producers_into_reductions, reduces_lane_dim, remove_unused_inputs, remove_unused_outputs)
from ...support.passes import pass_name
from ...support.scratchpad_arguments import argument_slots, is_scratchpad_access, slot_of

NAME = pass_name(__name__)
LOG = logging.getLogger(__name__)

_LINALG = ("linalg.generic", "linalg.reduce", "linalg.fill")
_DOT = "pytorchsim.dot"

# a view axis that is part of a tile's lane axis split into [lanes, lane rounds]: (LANE, axis) or (LANE_ROUND, axis);
# a view axis a collapse merged from several tile axes, in order: (MERGED, (axis, ...)); the outermost of the view axes
# any other tile axis is split into, a step of it `inner` elements: (OUTER, axis, inner), each other one, `size` long:
# (INNER, axis, size)
LANE, LANE_ROUND, MERGED, OUTER, INNER = "lane", "lap", "merged", "outer", "inner"
_VIEWS = ("tensor.expand_shape", "tensor.collapse_shape")
_TRANSFER = "pytorchsim.transfer"
_REGIONS = ("scf.for", "scf.while", "scf.if", "scf.yield", "scf.condition")
_INTO_DEST = ("tensor.insert_slice", "tensor.insert")
_SLT, _ULT = _FOLD_LT = (2, 6)            # arith.cmpi predicates slt, ult

# combiner -> the padding value that leaves it unchanged
_IDENTITY = {
    "arith.addf": lambda v: v == 0.0, "arith.addi": lambda v: v == 0,
    "arith.mulf": lambda v: v == 1.0, "arith.muli": lambda v: v == 1,
    "arith.maxnumf": lambda v: v == -math.inf, EXTREMES["arith.maximumf"]: lambda v: v == -math.inf,
    "arith.minnumf": lambda v: v == math.inf, EXTREMES["arith.minimumf"]: lambda v: v == math.inf,
}

# on an elementwise copy whose mask folded and that stays: why its readers do not read its input
COPY_KEPT = "pytorchsim.copy_kept_because"

# a last axis is trimmed only to a multiple of this, unless its class holds rows of other tiles (_exact_rows) or it is
# the lane rounds of an axis
_VECTOR_GRAIN = 8


def run(module, grid=(), **_opts):
    from mlir.ir import Location
    lanes = lanes_of_module(module)
    for func in funcs(module):
        _fill_each_tile(func)
        _Live(func, grid, lanes).fit()
        with Location.unknown():
            # A mask folded leaves an output that repeats the one it selected from.
            for g in walk(func.operation, "linalg.generic"):
                remove_unused_outputs(g)
            fuse_producers_into_reductions(module, func.operation, trimmed=True)
            if any(o.name == _TRANSFER and is_scratchpad_access(o) for o in walk(func.operation)):
                _Live(func, grid, lanes, exact=True).drop_unread_bounds(argument_slots(module))
    return module


def _fill_each_tile(func):
    """A linalg.fill several ops write on into, each in place, once for each: they are different tiles, as bufferize
    allocates them, and each is cut to its own readers."""
    from mlir.ir import InsertionPoint
    for o in [o for o in walk(func.operation, "linalg.fill") if len(o.results)]:
        into = [(op_of(u.owner), u.operand_number) for u in o.results[0].uses]
        for user, k in [(user, k) for user, k in into if _carries(user, k)][1:]:
            user.operands[k] = o.clone(InsertionPoint.after(o)).results[0]


class _Live:
    """A tile is a use of a fresh tensor (tensor.empty, bufferization.alloc_tensor) -- bufferize gives each
    such use a buffer -- and every value written in place into it, through views and loops: its key. `exact`: what
    is read is counted to the element, not to the vectors and lanes a trimmed op still walks."""

    def __init__(self, func, grid, lanes, exact=False):
        self.func = func
        self.exact = exact
        self.lanes = lanes
        loops = [o.regions[0].blocks[0].arguments[0] for o in walk(func.operation) if o.name == "scf.for"]
        self.known = known_of({v: (trips[0], trips[-1]) for v in loops if (trips := trips_of(v))},
                              program_ids(func, grid))
        self.ops = [o for o in walk(func.operation)
                    if _walked(o) or o.name == _TRANSFER or (
                        o.name not in _VIEWS + _REGIONS and any(_is_tensor(v) for v in o.operands))]
        self.refs = {}
        self.shape = {}          # key -> shape
        self.fresh = {}          # fresh tensor -> (op, operand) of each use; key (tensor, n) the n-th
        for o in walk(func.operation):
            if _is_fresh(o):
                v = o.results[0]
                self.fresh[v] = [(op_of(u.owner), u.operand_number) for u in v.uses]
                for n in range(len(self.fresh[v])):
                    self.shape[(v, n)] = list(_shape(v))
        self.tied = _Union()     # (key, axis) -> the axes region-carried values make one
        self.group = _Union()    # key -> the keys region-carried values make one buffer
        self.pinned = {}         # key -> why it keeps its sizes
        self._tie_regions()
        self._tie_gathers()
        self.need = {}           # tied (key, axis) -> size its readers need
        self.ends = {}           # integer -> the most it can be
        self.readers = {}        # key group -> ops that read it
        for o in self.ops:
            for k, v in enumerate(o.operands):
                ref = self.ref_at(o, k)
                if ref is not None and self._reads(o, k):
                    self.readers.setdefault(self.group.find(ref[0]), []).append(o)

    # ---- tiles and views -----------------------------------------------------------------------

    def ref_at(self, o, k):
        """(key, axis map) of the tile `o` takes at operand `k`: `axes[i]` is the key's axis that
        axis i is, None for a unit axis a reshape added, (MERGED, axes) for several a collapse
        merged. None when the operand is not a tile this follows."""
        v = o.operands[k]
        if _is_fresh(producer(v)):
            n = next((n for n, (p, j) in enumerate(self.fresh.get(v, ())) if j == k and p is not None and p == o), None)
            return None if n is None else ((v, n), list(range(len(self.shape[(v, n)]))))
        return self.root(v)

    def root(self, v):
        """ref_at of a value that is no fresh tensor itself."""
        if v not in self.refs:
            self.refs[v] = None
            self.refs[v] = self._root(v) if _is_tensor(v) else None
        return self.refs[v]

    def _root(self, v):
        o = producer(v)
        if o is None:
            host = op_of(v.owner.owner)
            if host.name == "scf.for" and v.arg_number >= FOR_ARGS:
                return self.ref_at(host, FOR_INITS + v.arg_number - FOR_ARGS)
            if host.name == "scf.while" and v.owner == host.regions[0].blocks[0]:
                return self.ref_at(host, v.arg_number)
            if host.name == "scf.while":
                cond = _terminator(host.regions[0].blocks[0])
                return self.ref_at(cond, CONDITION_VALUES + v.arg_number)
            return None
        i = v.result_number
        if o.name in _VIEWS:
            return self._view(o)
        if o.name == "scf.for":
            return self.ref_at(o, FOR_INITS + i)
        if o.name == "scf.while":
            return self.ref_at(_terminator(o.regions[0].blocks[0]), CONDITION_VALUES + i)
        if o.name == "scf.if":
            return self.ref_at(_terminator(o.regions[0].blocks[0]), i)
        k = _tied_operand(o, i)
        return None if k is None else self.ref_at(o, k)

    def _view(self, o):
        up = self.ref_at(o, 0)
        if up is None:
            return None
        src, groups = _shape(o.operands[0]), reassoc_groups(o)
        out = list(_shape(o.results[0]))
        axes = [None] * len(out)
        expand = o.name == "tensor.expand_shape"
        for s, g in enumerate(groups):
            big = [i for i in g if (out[i] if expand else src[i]) != 1]
            if len(big) > 1 and expand and isinstance(up[1][s], int):
                a = up[1][s]
                if a != 0 or is_uniform_shape(self.shape[up[0]]):
                    axes[big[0]] = (OUTER, a, src[s] // out[big[0]])
                    for i in big[1:]:
                        axes[i] = (INNER, a, out[i])
                elif len(big) == 2 and out[big[0]] == self.lanes:
                    axes[big[0]], axes[big[1]] = (LANE, 0), (LANE_ROUND, 0)
                else:
                    return None
                continue
            parts = [] if expand else [up[1][i] for i in big]
            if len(parts) > 1 and all(isinstance(a, tuple) and a[0] != MERGED for a in parts) and \
                    len({a[1] for a in parts}) == 1 and \
                    math.prod(src[i] for i in big) == self.shape[up[0]][parts[0][1]]:
                axes[s] = parts[0][1]
                continue
            if len(big) > 1 and not expand and all(isinstance(up[1][i], int) for i in big):
                axes[s] = (MERGED, tuple(up[1][i] for i in big))
                continue
            if len(big) > 1:
                return None
            if expand:
                for i in g:
                    axes[i] = up[1][s] if i in big else None
                if not big and src[s] != 1:
                    return None
            elif big:
                axes[s] = up[1][big[0]]
        return up[0], axes

    def _tie_regions(self):
        """A loop's carried value and what a trip yields for it, and a branch's result and what each arm
        yields, are one buffer: their axes one size. A side this does not follow pins the other."""
        for o in walk(self.func.operation):
            pairs = []
            if o.name == "scf.for":
                body = o.regions[0].blocks[0]
                pairs = [(a, _terminator(body), k) for k, a in enumerate(list(body.arguments)[FOR_ARGS:])]
            elif o.name == "scf.while":
                before = o.regions[0].blocks[0]
                pairs = [(a, _terminator(o.regions[1].blocks[0]), k) for k, a in enumerate(before.arguments)]
            elif o.name == "scf.if":
                pairs = [(r, _terminator(arm.blocks[0]), r.result_number) for r in o.results
                         for arm in list(o.regions)[1:] if len(arm.blocks)]
            for v, yld, k in pairs:
                if _is_tensor(v):
                    self._tie(self.root(v), self.ref_at(yld, k))

    def _tie_gathers(self):
        """A pointer-tile gather or scatter reads its index tile element for element with its tile: their axes
        one size, trimmed together. Tiles this does not follow, or of other shapes, are both kept."""
        for o in self.ops:
            if o.name != _TRANSFER or "gather_dim" in o.attributes or _index_slot(o) is None:
                continue
            x, y = self.ref_at(o, _sram_slot(o)), self.ref_at(o, _index_slot(o))
            if x is None or y is None or _shape(o.operands[_sram_slot(o)]) != _shape(o.operands[_index_slot(o)]):
                for ref in (x, y):
                    if ref is not None:
                        self.pinned.setdefault(ref[0], "it is a gather's tile and its index tile of another shape")
                continue
            for a, b in zip(x[1], y[1]):
                if isinstance(a, int) and isinstance(b, int):
                    self.tied.join((x[0], a), (y[0], b))
                elif a is not None or b is not None:
                    for ref in (x, y):
                        self.pinned.setdefault(ref[0], "it is a gather's tile and its index tile through a view")
                    break

    def _tie(self, x, y):
        if x is None or y is None:
            for ref in (x, y):
                if ref is not None:
                    self.pinned.setdefault(ref[0], "it is carried with a tile this does not follow")
            return
        self.group.join(x[0], y[0])
        aligned = len(x[1]) == len(y[1])
        for a, b in zip(x[1], y[1]) if aligned else ():
            if (a is None or self._unit(x[0], a)) and (b is None or self._unit(y[0], b)):
                continue
            if isinstance(a, int) and isinstance(b, int):
                pairs = [(a, b)]
            elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] and a[0] != MERGED and a[2:] == b[2:]:
                pairs = [(a[1], b[1])]
            elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] and len(a[1]) == len(b[1]):
                pairs = list(zip(a[1], b[1]))
            else:
                aligned = False
                break
            for p, q in pairs:
                if self.shape[x[0]][p] != self.shape[y[0]][q]:
                    aligned = False
                self.tied.join((x[0], p), (y[0], q))
        if not aligned:
            for key in (x[0], y[0]):
                self.pinned.setdefault(key, "it is carried with a tile through views that do not align")

    def _unit(self, b, a):
        return isinstance(a, int) and self.shape[b][a] == 1

    def _need(self, b):
        return [self.need.get(self.tied.find((b, a)), 0) for a in range(len(self.shape[b]))]

    def _reads(self, o, k):
        if _is_broadcast_copy(o) or _copy_maps(o) is not None or window_axes(o) is not None:
            return k == 0 or k == 1 and bool(_split_dims(o))
        if _gathers_windows(o):
            return k < _n_ins(o)
        if o.name in _LINALG:
            return k < _n_ins(o) or (o.name != "linalg.fill" and _reads_init(o, k))
        if o.name == _TRANSFER:
            return (not _is_load(o)) and k == _sram_slot(o)
        return True

    def _has_readers(self, b):
        return bool(self.readers.get(self.group.find(b)))

    # ---- the analysis ------------------------------------------------------------------------

    def fit(self):
        for _ in range(64):
            if not self._sweep():
                break
        self._trim(self._sizes())

    def drop_unread_bounds(self, layouts):
        """The bounds of each read of a scratchpad argument that start at 0 and end where its readers do, or past,
        whichever of its values the end takes; not one that keeps the tile in a dimension of the tensor, where its other
        axes start or end, its rows in the slot, or in a row that it starts off lane 0 of, or ends past the last lane
        round of, where it is no view, wherever the launch and the loops start it (kept where that is not known), nor
        one that ends an axis before the next step of another where both step over the lanes, as the 5 of 40 elements
        read as 8 by 5 does, or in a tile taken out of a run of the slot (ScratchpadLayout.run_of)."""
        launch, unread = self.known, {}
        for o in [o for o in self.ops if o.name == _TRANSFER and is_scratchpad_access(o) and _is_load(o)]:
            ref = self.ref_at(o, _sram_slot(o))
            if ref is None or not _whole_tile(o, launch):
                continue
            last, steps = _last_steps(o, launch), int_array(o.attributes["dram_strides"])
            axes = sorted((step, end // step + 1) for step, end in zip(steps, last) if step > 0 and end)
            out_of_a_run = any(layouts[slot_of(o.operands[0])].run_of(axes, max(first, 0))
                               for first in values_of(o.operands[1], launch) or {0})
            for a, (lo, hi) in _bounds(o).items():
                at, ends = ref[1][a], values_of(hi, launch)
                step, n = steps[a], _shape(o.operands[_sram_slot(o)])[a]
                layout, starts = layouts[slot_of(o.operands[0])], values_of(o.operands[1], launch)
                if starts is None:
                    continue
                in_a_dimension = all(layout.is_in_a_dimension(step, n, k)
                                     for k in _starts_of(o, a, unread.get(o, ()), last, launch))
                if a == 0 and step == 1 and layout.rows != 1 and n > layout.lane_rounds * self.lanes or \
                        not in_a_dimension or any(
                        not layout.has_row_of(first + step * (n - 1))
                        or a == 0 and _ends_past_a_row(layout, layout.element(first), n)
                        for first in (max(f, 0) for f in starts)):
                    continue
                inside = [other for other, _ in axes if step < other < step * n]
                if inside and (out_of_a_run or _steps_over_lanes(layout, step) and any(
                        _steps_over_lanes(layout, other) for other in inside)):
                    continue
                given = lambda e: launch if const_int(hi) is not None else known_of({hi: (e, e)}, launch)
                if isinstance(at, int) and interval(lo, launch) == (0, 0) and ends and all(
                        self._needed(ref[0], at, given(e)) <= max(e, 0) for e in ends):
                    unread.setdefault(o, []).append(a)
                    last[a] = step * (n - 1)
        for o, axes in unread.items():
            _without_bounds(o, axes)

    def _needed(self, b, axis, known):
        """How much of tile `b`'s axis `axis` its readers need, given what is `known`."""
        self.known, self.need, self.ends = known, {}, {}
        for _ in range(64):
            if not self._sweep():
                break
        return self._need(b)[axis]

    def _sweep(self):
        changed = False
        for o in reversed(self.ops):
            if _walked(o):
                it = self._iteration(o)
                for k, m in enumerate(_maps(o)):
                    if self._reads(o, k):
                        changed |= self._ask(o, k, [None if d is None else it[d] for d in m])
            elif o.name == _TRANSFER:
                if not _is_load(o):
                    changed |= self._ask(o, _sram_slot(o), self._stored(o))
            elif _is_broadcast_copy(o):
                changed |= self._ask(o, 0, None)
            else:
                for k, v in enumerate(o.operands):
                    if _is_tensor(v):
                        changed |= self._ask(o, k, (_window_reach(o) or _table_reach(o)) if k == 0 else None)
        return changed

    def _ask(self, o, k, extents):
        """The tile `o` takes at operand `k` is read for `extents` of it (None: all of it); True if that
        is news."""
        ref = self.ref_at(o, k)
        if ref is None:
            for b in self._roots_under(o.operands[k]):
                if self._raise(b, self.shape[b]):
                    return True
            return False
        b, axes = ref
        want = self._need(b)
        for i, a in enumerate(axes):
            if a is None:
                continue
            if isinstance(a, tuple):
                if a[0] == MERGED:
                    subview = self._subview(b, a[1])
                    for x in a[1]:
                        e = None if subview is None or x != subview[0] or extents is None else extents[i]
                        want[x] = self.shape[b][x] if e is None else max(
                            want[x], min(-(-e // subview[1]), self.shape[b][x]))
                if step := self._step(a):
                    count = self.shape[b][a[1]] // step
                    e = count if extents is None or extents[i] is None else extents[i]
                    want[a[1]] = max(want[a[1]], min(e, count) * step)
                continue
            e = self.shape[b][a] if extents is None or extents[i] is None else extents[i]
            want[a] = max(want[a], min(e, self.shape[b][a]))
        return self._raise(b, want)

    def _step(self, a):
        """The elements of its tile axis a step of view axis `a` passes over; None but for the outer part of a split."""
        kind = a[0] if isinstance(a, tuple) else None
        return self.lanes if kind == LANE_ROUND else a[2] if kind == OUTER else None

    def _raise(self, b, want):
        changed = False
        for a, w in enumerate(want):
            t = self.tied.find((b, a))
            if w > self.need.get(t, 0):
                self.need[t] = w
                changed = True
        return changed

    def _subview(self, b, merged):
        """(axis, scale) by which a view merging `b`'s axes `merged` (row-major in a lane's bank) is
        trimmed: its outermost axis but the lane axis, to a size `scale` times smaller than the view's;
        the other merged axes stay whole. None when they are out of order or the lane axis wraps."""
        lane = 0 if not is_uniform_shape(self.shape[b]) else None
        if list(merged) != sorted(merged) or lane in merged and self.shape[b][0] > self.lanes:
            return None
        axis = next((x for x in merged if x != lane), None)
        if axis is None:
            return None
        return axis, math.prod(self.shape[b][x] for x in merged if x != axis)

    def _roots_under(self, v):
        """The tiles a value this does not follow is made from: the one each op making it takes in
        place, or its first operand."""
        seen = []
        while _is_tensor(v):
            o = producer(v)
            if o is None or not len(o.operands):
                break
            k = _tied_operand(o, v.result_number)
            k = 0 if k is None else k
            ref = self.ref_at(o, k)
            if ref is not None:
                seen.append(ref[0])
                break
            v = o.operands[k]
        return seen

    def _stored(self, tx):
        """What a store out of the scratchpad takes of its tile, per tile axis."""
        shape = list(_shape(tx.operands[_sram_slot(tx)]))
        if not _whole_tile(tx, self.known):
            return None
        out = list(shape)
        for a, (lo, hi) in _bounds(tx).items():
            most = self._most(hi)
            if interval(lo, self.known) is not None and most is not None:
                out[a] = max(0, min(shape[a], most))
        return out

    def _most(self, v):
        """The most the integer `v` can be, over the trips of the loops around it too; None when that is not known."""
        if v not in self.ends:
            most = highest(linear(v, {}, casts=True), self.known)
            if most is None:
                most = max(values_of(v, self.known) or (), default=value_range(v)[1])
            self.ends[v] = None if most == math.inf else most
        return self.ends[v]

    def _iteration(self, o):
        """How far `o` has to run along each of its dims for its readers."""
        maps = _maps(o)
        n_in = _n_ins(o)
        full = _iter_shape(o, maps)
        outs = list(range(n_in, len(o.operands)))
        refs = {k: self.ref_at(o, k) for k in outs}
        if not any(r is not None and self._has_readers(r[0]) for r in refs.values()):
            return full
        it = [0] * len(full)
        for k in outs:
            if refs[k] is None:
                return full
            b, axes = refs[k]
            need = self._need(b)
            for i, d in enumerate(maps[k]):
                if d is not None:
                    a = axes[i]
                    subview = self._subview(b, a[1]) if isinstance(a, tuple) and a[0] == MERGED else None
                    it[d] = max(it[d], need[subview[0]] * subview[1] if subview
                                else full[d] if a is None or isinstance(a, tuple) and not self._step(a)
                                else -(-need[a[1]] // self._step(a)) if isinstance(a, tuple)
                                else need[a])
        if _gathers_windows(o):
            it[0] = next((n for n in _table_reach(o) or () if n is not None), full[0])
        for d in _split_dims(o):
            it[d] = full[d]
        for d in self._reduced(o):
            it[d] = max(it[d], self._reduce_reach(o, d, maps, full[d]))
        lane = maps[-1][0] if maps[-1] and not self._uniform(o, len(o.operands) - 1) else None
        if self.exact:
            return [min(n, f) if n > 0 else f for n, f in zip(it, full)]
        for d in range(len(it)):
            if d == lane:
                it[d] = self._lane_trim(it[d], full[d])
            elif it[d] <= 0 or it[d] >= full[d]:
                it[d] = full[d]
        return it

    def _uniform(self, o, k):
        """Is the tile `o` takes at `k` held by one lane: its key's shape one bank, whatever a view says."""
        ref = self.ref_at(o, k)
        under = [ref[0]] if ref is not None else self._roots_under(o.operands[k])
        return is_uniform_shape(self.shape[under[0]] if under else list(_shape(o.operands[k])))

    def _lane_trim(self, want, full):
        """The size a lane axis is trimmed to: `want` in whole lane rounds, the ones a loop over it walks."""
        n = self.lanes
        return min(-(-want // n) * n, full) if n and 0 < want < full and full > n else full

    def _reduced(self, o):
        if o.name == _DOT:
            maps = _maps(o)
            return sorted({d for m in maps[:-1] for d in m if d is not None} - set(maps[-1]))
        if o.name == "linalg.reduce":
            return list(int_array(o.attributes["dimensions"]))
        if o.name == "linalg.generic":
            from mlir.ir import ArrayAttr, Attribute
            return [d for d, t in enumerate(ArrayAttr(o.attributes["iterator_types"]))
                    if t == Attribute.parse("#linalg.iterator_type<reduction>")]
        return []

    def _reduce_reach(self, o, d, maps, full):
        """Where the inputs of a reduce over `d` stop holding data: past it they hold the
        combiner's identity, so the reduce need not read them; `full` when that is not known."""
        if o.name == "linalg.generic":
            return self._generic_reach(o, d, full)
        if self.exact:
            return full
        if o.name == _DOT:
            return self._dot_reach(o, d, maps, full)
        if o.name != "linalg.reduce" or len(o.operands) != 2:
            return full
        body = [x.operation for x in o.regions[0].blocks[0].operations]
        if len(body) != 2 or body[0].name not in _IDENTITY:
            return full
        ref = self.ref_at(o, 0)
        if ref is None:
            return full
        a = ref[1][maps[0].index(d)]
        if isinstance(a, tuple) and not self._step(a):
            return full
        pad = self._padding(o.operands[0], ref[0], a[1] if isinstance(a, tuple) else a)
        if pad is None or not _IDENTITY[body[0].name](pad[1]):
            return full
        if isinstance(a, tuple):
            return pad[0] // self._step(a) if pad[0] % self._step(a) == 0 else full
        return pad[0]

    def _dot_reach(self, o, d, maps, full):
        """Where a matmul's product over `d` is 0: past where either input's padding along `d` holds 0."""
        reach = full
        for k in range(_n_ins(o)):
            ref = self.ref_at(o, k)
            if ref is None or d not in maps[k]:
                continue
            a = ref[1][maps[k].index(d)]
            if a is None or isinstance(a, tuple):
                continue
            pad = self._padding(o.operands[k], ref[0], a)
            if pad is not None and pad[1] == 0:
                reach = min(reach, pad[0])
        return reach

    def _generic_reach(self, o, d, full):
        """A reducing generic reads nothing past C along `d` for a result its body combines `select(index d < C, x,
        identity)` into: the furthest C of the results that reduce `d`, `full` where one is made another way."""
        body, n_in, maps = o.regions[0].blocks[0], _n_ins(o), _maps(o)
        made, reach = [x.operation for x in body.operations][-1], 0
        for k in range(len(o.results)):
            if d in maps[n_in + k]:
                continue
            comb, acc = producer(made.operands[k]), body.arguments[n_in + k]
            if comb is None or comb.name not in _IDENTITY or len(comb.operands) != 2 or acc not in list(comb.operands):
                return full
            sel = producer(comb.operands[1] if comb.operands[0] == acc else comb.operands[0])
            if sel is None or sel.name != "arith.select":
                return full
            value, trim = _float_const(sel.operands[2]), self._mask_end(o, sel.operands[0], d)
            if value is None or trim is None or not _IDENTITY[comb.name](value):
                return full
            reach = max(reach, trim)
        return min(reach, full) if reach else full

    def _mask_end(self, o, cond, d):
        """_mask_trim of `cond` in the body of `o` along its dim `d`, also where `cond` is an element of a tile that
        another generic made of such a compare; None when that is not known."""
        from mlir.ir import BlockArgument
        if not isinstance(cond, BlockArgument):
            return _mask_trim(cond, d, self.known)
        k, of = cond.arg_number, _maps(o)
        if k >= _n_ins(o) or d not in of[k]:
            return None
        v, ref = o.operands[k], self.ref_at(o, k)
        while producer(v) is not None and producer(v).name in _VIEWS:
            v = producer(v).operands[0]
        w, own = producer(v), self.root(v)
        a = ref[1][of[k].index(d)] if ref is not None else None
        axis = a[1] if self._step(a) else a
        if not isinstance(axis, int) or w is None or w.name != "linalg.generic" or own is None or own[0] != ref[0] or (
                axis not in own[1]):
            return None
        made = [x.operation for x in w.regions[0].blocks[0].operations][-1].operands[v.result_number]
        at = _maps(w)[_n_ins(w) + v.result_number][own[1].index(axis)]
        end = None if isinstance(made, BlockArgument) or at is None else _mask_trim(made, at, self.known)
        return end if end is None or axis is a else -(-end // self._step(a))

    def _padding(self, v, b, axis, seen=()):
        """(size, value): past `size` along axis `axis` of tile `b` the op that wrote `v` (through views)
        leaves `value`: a masked load that fills, a generic that selects, either one through relayouts, copies along
        new axes and, of zeros, casts, or both writers of a loop's carried tile."""
        while producer(v) is not None and producer(v).name in _VIEWS:
            v = producer(v).operands[0]
        w = producer(v)
        if w is None:
            return self._carried_padding(v, b, axis, seen)
        ref = self.root(v) if w is not None else None
        if ref is None or ref[0] != b or axis not in ref[1]:
            return None
        j = ref[1].index(axis)
        moved = (0, False) if _is_relayout(w) else _moved_operand(w, v.result_number)
        if moved is not None:
            k, casts = moved
            of, to = _maps(w)[k], _maps(w)[_n_ins(w) + v.result_number]
            src, i = self.ref_at(w, k), of.index(to[j]) if to[j] is not None and to[j] in of else None
            if src is None or i is None or not isinstance(src[1][i], int):
                return None
            pad = self._padding(w.operands[k], src[0], src[1][i], seen)
            return None if casts and pad is not None and pad[1] != 0 else pad
        if w.name == _TRANSFER:
            if not _whole_tile(w, self.known) or "pad" not in w.attributes:
                return None
            if "dyn_pad" in w.attributes:
                return None
            got = _bounds(w).get(j)
            if got is None:
                return None
            most = self._most(got[1])
            if interval(got[0], self.known) != (0, 0) or most is None:
                return None
            from mlir.ir import IntegerAttr, ShapedType
            bits = IntegerAttr(w.attributes["pad"]).value
            value = _pad(bits, ShapedType(v.type).element_type)
            if value is None:
                return None
            return min(most, self.shape[b][axis]), value
        if w.name == "linalg.generic":
            d = _maps(w)[_n_ins(w) + v.result_number][j]
            ys = [x.operation for x in w.regions[0].blocks[0].operations][-1]
            sel = producer(ys.operands[v.result_number])
            if d is None or sel is None or sel.name != "arith.select":
                return None
            value = _float_const(sel.operands[2])
            trim = self._mask_end(w, sel.operands[0], d)
            if value is None or trim is None:
                return None
            return min(trim, self.shape[b][axis]), value
        return None

    def _carried_padding(self, v, b, axis, seen):
        """_padding of tile `v` an scf.for carries: that of its init and of what a trip yields, to the longer size; None
        where they lead back to one of `seen`, the carried tiles that led here."""
        host, ref = op_of(v.owner.owner), self.root(v)
        if v in seen or host.name != "scf.for" or v.arg_number < FOR_ARGS or (
                ref is None or ref[0] != b or axis not in ref[1]):
            return None
        k, pads = v.arg_number - FOR_ARGS, []
        for x in (host.operands[FOR_INITS + k], _terminator(v.owner).operands[k]):
            own = self.root(x)
            at = own[1][ref[1].index(axis)] if own is not None and len(own[1]) == len(ref[1]) else None
            pads.append(self._padding(x, own[0], at, (*seen, v)) if isinstance(at, int) else None)
        if None in pads or pads[0][1] != pads[1][1]:
            return None
        return max(pads)

    # ---- trimming -----------------------------------------------------------------------------

    def _sizes(self):
        """{key: new shape}: axes one op walks with one dim, or a region carries as one, form a class trimmed to
        the most any needs (a merged view axis joins by its _subview), a lane axis to _lane_trim's or, where only dots
        sum over it, to what is read. Kept, and logged: walked with a view not followed, pinned (_tie), disagreeing on
        size or scale, or with no subview."""
        from fractions import Fraction
        from mlir.ir import ShapedType
        parent, rel, why, clash, vectors, looped, split = {}, {}, {}, [], set(), set(), {}
        alike, carried = _Union(), []

        def find(x):
            """(root, f): one element of `x` is f of `root`'s."""
            f = Fraction(1)
            while parent.setdefault(x, x) != x:
                f *= rel[x]
                x = parent[x]
            return x, f

        def join(x, sx, y, sy):
            (rx, fx), (ry, fy) = find(x), find(y)
            r = Fraction(sx * fy) / (sy * fx)
            if rx == ry:
                if r != 1:
                    clash.append(x)
            else:
                parent[rx], rel[rx] = ry, r

        for b, shape in self.shape.items():
            for a in range(len(shape)):
                find((b, a))
                if self.tied.find((b, a)) != (b, a):
                    join((b, a), 1, self.tied.find((b, a)), 1)
                    alike.join((b, a), self.tied.find((b, a)))
                if b in self.pinned:
                    why.setdefault((b, a), []).append(self.pinned[b])
        for o in self.ops:
            if not _walked(o):
                continue
            by_dim, kept = {}, {}
            inner = max((d for m in _maps(o) for d in m if d is not None), default=None)
            for k, m in enumerate(_maps(o)):
                v = o.operands[k]
                ref = self.ref_at(o, k)
                for i, d in enumerate(m):
                    if d is None or not _is_tensor(v):
                        continue
                    a = None if ref is None else ref[1][i]
                    subview = (self._subview(ref[0], a[1]) if isinstance(a, tuple) and a[0] == MERGED
                           else None)
                    if subview is not None:
                        by_dim.setdefault(d, []).append(((ref[0], subview[0]), subview[1]))
                    elif step := self._step(a):
                        by_dim.setdefault(d, []).append(((ref[0], a[1]), Fraction(1, step)))
                        if a[0] == OUTER:
                            split[(ref[0], a[1])] = math.lcm(split.get((ref[0], a[1]), 1), step)
                    elif ref is None or isinstance(a, tuple) and a[0] == MERGED:
                        if _shape(v)[i] != 1:
                            kept.setdefault(d, []).append(
                                f"{o.name} walks dim {d} through {v.type}, a view this does not cut")
                    elif isinstance(a, tuple) and a[0] == INNER:
                        kept.setdefault(d, []).append(
                            f"{o.name} walks dim {d}, an inner part of an axis of {ref[0][0].type}")
                    elif a is not None and not isinstance(a, tuple):
                        by_dim.setdefault(d, []).append(((ref[0], a), 1))
            vectors.update(k for k, _ in by_dim.get(inner, ()))
            depth = self._reduced(o) if o.name == _DOT else ()
            looped.update(k for d, keys in by_dim.items() if d not in depth for k, _ in keys)
            for d, keys in by_dim.items():
                for k, sc in keys[1:]:
                    join(k, sc, *keys[0])
                    if _is_relayout(o):
                        carried.append((keys[0][0], k))
                    else:
                        alike.join(k, keys[0][0])
                for w in kept.get(d, []):
                    why.setdefault(keys[0][0], []).append(w)
        classes, pops = {}, self._pops()
        for key in parent:
            root, f = find(key)
            classes.setdefault(root, []).append((key, f))
        out = {b: list(s) for b, s in self.shape.items()}
        for root, keys in sorted(classes.items(), key=lambda c: any(k in pops for k, _ in c[1])):
            unit = math.lcm(*(f.denominator for _, f in keys))
            members = [(b, a, int(f * unit)) for (b, a), f in keys]
            reasons = [w for k in why if find(k)[0] == root for w in why[k]]
            if reasons:
                self._keep(members, "; ".join(dict.fromkeys(reasons)))
                continue
            if any(find(k)[0] == root for k in clash):
                self._keep(members, "its axes are walked at different scales")
                continue
            sizes = {self.shape[b][a] * sc for b, a, sc in members}
            if len(sizes) != 1:
                if unit != 1 or any(sc != 1 for _, _, sc in members):
                    self._keep(members, f"its axes walk different extents {sorted(sizes)}")
                continue
            full = sizes.pop()
            need = max(self._need(b)[a] * sc for b, a, sc in members)
            last = [(b, a, sc) for b, a, sc in members if a == len(self.shape[b]) - 1 or (b, a) in vectors]
            grain = {(b, a): _pop_step(pops[(b, a)], out[b], self._need(b)[a])
                     for b, a, _ in last if (b, a) in pops}
            fine = min(grain.values(), default=_VECTOR_GRAIN)
            grain.update({(b, a): 1 for b, a, sc in last if sc != 1})
            parts = [split[(b, a)] * sc for b, a, sc in members if (b, a) in split]
            step = math.lcm(*parts, *(sc for _, _, sc in members), *(
                sc * grain.get((b, a), min(fine, _VECTOR_GRAIN)) if a == len(self.shape[b]) - 1
                else math.lcm(sc, min(fine, _VECTOR_GRAIN)) for b, a, sc in last))
            want = -(-need // step) * step
            if any(a == 0 and not is_uniform_shape(self.shape[b]) for b, a, _ in members):
                bits = min(ShapedType(b[0].type).element_type.width for b, _, _ in members)
                exact = 0 < need < full and need * bits % 32 == 0 and not any((b, a) in looped for b, a, _ in members)
                want = need if exact else self._lane_trim(want, full)
            elif not grain and not parts and 0 < need < want and all(sc == 1 for _, _, sc in members):
                for b, a in self._exact_rows([(b, a) for b, a, _ in members], alike, carried):
                    out[b][a] = need
                members = [m for m in members if out[m[0]][m[1]] == full]
            if not 0 < want < full:
                members = self._behind_relayouts(members, alike, carried, step, full) or members
                want = max((-(-self._need(b)[a] * sc // step) * step for b, a, sc in members), default=full)
            if 0 < want < full:
                for b, a, sc in members:
                    out[b][a] = want // sc
            elif any(sc != 1 for _, _, sc in members):
                least = min(self._need(b)[a] * sc for b, a, sc in members)
                if 0 < least < full:
                    self._keep(members, f"{least} of {full} has no box in steps of {step}")
        return out

    def _pops(self):
        """{(a tile a dot makes, its last axis): the rows a pop of the matrix unit brings}."""
        from mlir.ir import RankedTensorType
        from ..target_specific import target
        out = {}
        for o in self.ops:
            rows = target().dot_rows(RankedTensorType(o.operands[0].type).element_type) if o.name == _DOT else None
            ref = self.ref_at(o, 2) if rows else None
            if ref is not None:
                out[(ref[0], len(self.shape[ref[0]]) - 1)] = rows
        return out

    def _exact_rows(self, members, alike, carried):
        """The axes of a class no dot makes, trimmed to the very rows read: each set walked alike that holds a tile's rows,
        every one a vector of work, whichever tiles have it as their last axis. A relayout between a set of last axes alone, which
        stays whole, and an exact one reads a window of its source, so its source is never the smaller."""
        sets = {alike.find(m) for m in members}
        whole = sets - {alike.find((b, a)) for b, a in members if a < len(self.shape[b]) - 1}
        for _ in sets:
            whole |= {alike.find(s) for s, d in carried if alike.find(d) in whole}
        return [m for m in members if alike.find(m) not in whole]

    def _behind_relayouts(self, members, alike, carried, step, full):
        """Those of a class' (tile, axis, scale) `members` that no more than relayouts tie to the ones read whole: each
        set walked alike that is read for less than `full`, and no relayout's source where the destination stays whole,
        as a relayout reads a window of its source."""
        sets, need = {alike.find((b, a)) for b, a, _ in members}, {}
        for b, a, sc in members:
            of = alike.find((b, a))
            need[of] = max(need.get(of, 0), -(-self._need(b)[a] * sc // step) * step)
        whole = {of for of in sets if not 0 < need[of] < full}
        for _ in sets:
            whole |= {alike.find(s) for s, d in carried if alike.find(d) in whole}
        return [m for m in members if alike.find(m[:2]) not in whole]

    def _keep(self, members, reason):
        """Log that the class of `members` keeps its size, and why, when a member needs less."""
        if any(self._need(b)[a] < self.shape[b][a] for b, a, _ in members):
            LOG.warning("%s keeps %s whole: %s", NAME, ", ".join(
                f"axis {a} of {b[0].type}" for b, a, _ in members), reason)

    def _trim(self, shapes):
        """Every value of a trimmed tile retyped, its views' output shapes with it; a fresh tensor whose uses
        are trimmed apart made again for each size but its first use's."""
        from mlir.ir import DenseI64ArrayAttr, RankedTensorType
        trim = {b: s for b, s in shapes.items() if s != self.shape[b]}
        relayouts = [o for o in self.ops if _is_relayout(o)]
        if trim:
            whole = [(o, [d for d in window_axes(o)[0] if d < len(_shape(o.operands[1]))]) for o in self.ops
                     if window_axes(o) is not None]
            plan = []
            for v in [r for o in walk(self.func.operation) for r in o.results] + [
                    a for o in walk(self.func.operation) if o.name in _REGIONS
                    for r in o.regions for blk in r.blocks for a in blk.arguments]:
                ref = self.root(v)
                if ref is None or ref[0] not in trim:
                    continue
                s = _view_shape(list(_shape(v)), ref[1], trim[ref[0]], self.lanes)
                if s != list(_shape(v)):
                    plan.append((v, s))
            for e, uses in list(self.fresh.items()):
                by_shape = {}
                for n, use in enumerate(uses):
                    by_shape.setdefault(tuple(trim.get((e, n), self.shape[(e, n)])), []).append(n)
                for i, (s, ns) in enumerate(by_shape.items()):
                    plan.append((self._split(e, ns) if i else e, list(s)))
            for v, s in plan:
                t = RankedTensorType(v.type)
                v.set_type(RankedTensorType.get(s, t.element_type, t.encoding))
                o = producer(v)
                if o is not None and "static_output_shape" in o.attributes:
                    o.attributes["static_output_shape"] = DenseI64ArrayAttr.get(s)
            for o, axes in whole:
                sizes, now = list(int_array(o.attributes["static_sizes"])), list(_shape(o.operands[1]))
                o.attributes["static_sizes"] = DenseI64ArrayAttr.get(
                    [now[d] if d in axes else n for d, n in enumerate(sizes)])
            for o in relayouts:
                src, dst = (logical_shape(list(_shape(o.operands[k])), perm_of(o, p))
                            for k, p in enumerate(("src_perm", "dst_perm")))
                if src != dst:
                    for name, v in (("offsets", [0] * len(dst)), ("sizes", dst), ("strides", [1] * len(dst))):
                        o.attributes[f"static_{name}"] = DenseI64ArrayAttr.get(v)
            self._trim_subviews()
        self.refs = {}
        self._fold_bodies()
        self.func.operation.verify()

    def _trim_subviews(self):
        """The transfers of a part of a trimmed tile end with it, and those of a part it no longer has go."""
        from mlir.ir import ArrayAttr, DenseI64ArrayAttr
        for o in [o for o in self.ops if o.name == _TRANSFER and "subview" in o.attributes]:
            shape = _shape(o.operands[_sram_slot(o)])
            parts = [list(DenseI64ArrayAttr(a)) for a in ArrayAttr(o.attributes["subview"])]
            if any(part and part[0] >= n for part, n in zip(parts, shape)):
                if len(o.results):
                    o.results[0].replace_all_uses_with(o.operands[_sram_slot(o)])
                self.ops.remove(o)
                o.erase()
            elif any(part and part[1] > n for part, n in zip(parts, shape)):
                o.attributes["subview"] = ArrayAttr.get([DenseI64ArrayAttr.get(
                    [part[0], min(part[1], n)] if part else []) for part, n in zip(parts, shape)])

    def _split(self, e, ns):
        """A copy of fresh tensor `e` for its uses `ns`, each now the copy's, its tile the same."""
        from mlir.ir import InsertionPoint
        made = producer(e).clone(ip=InsertionPoint(producer(e))).results[0]
        self.fresh[made] = []
        for n in ns:
            o, k = self.fresh[e][n]
            o.operands[k] = made
            new = (made, len(self.fresh[made]))
            self.fresh[made].append((o, k))
            self.shape[new] = list(self.shape[(e, n)])
            self.group.join(new, (e, n))
            for a in range(len(self.shape[new])):
                self.tied.join((new, a), ((e, n), a))
        return made

    def _fold_bodies(self):
        """Every generic's masks that hold all over its (new) sizes, or nowhere in them, folded, its body simplified;
        one left with one value for a mask is that value in the generics that read it."""
        from mlir.ir import IntegerAttr, IntegerType, InsertionPoint
        from mlir.dialects import arith
        folded = []
        for o in list(self.ops):
            if o.name != "linalg.generic":
                continue
            it = _iter_shape(o, _maps(o))
            steps = [x.operation for x in o.regions[0].blocks[0].operations]
            known = known_of({x.results[0]: (0, it[_index_dim(x.results[0])] - 1)
                              for x in steps if x.name == "linalg.index"}, self.known)
            for x in steps:
                if x.name != "arith.cmpi":
                    continue
                pred = IntegerAttr(x.attributes["predicate"]).value
                c = _int_const(x.operands[1])
                lhs = interval(x.operands[0], known)
                if c is not None and lhs is not None and (lhs[1] < c or lhs[0] >= c) and (
                        pred == _SLT or pred == _ULT and lhs[0] >= 0):
                    with InsertionPoint(o):
                        t = arith.ConstantOp(IntegerType.get_signless(1), int(lhs[1] < c)).result
                    x.results[0].replace_all_uses_with(t)
                    folded.append(o)
            _simplify(o)
            folded += _inline_constant_mask(o)
            _erase_unused_views(o.results[0])
            if not any(list(v.uses) for v in o.results):
                folded = [x for x in folded if x != o]
                self._replace(o, lambda gone: gone.erase())
        for o in dict.fromkeys(folded):
            o = self._replace(o, remove_unused_inputs)
            chain = _copy_chain(o)
            if chain is not None:
                self._forward(o, chain)

    def _replace(self, o, rewrite):
        """What `rewrite` makes of the generic `o`, None where it erases it, in the place of `o` in the ops and among
        the uses of the fresh tensors."""
        at, n_in = self.ops.index(o), _n_ins(o)
        uses = [(v, n, k - n_in) for v, of in self.fresh.items() for n, (p, k) in enumerate(of)
                if p is not None and p == o]
        made = rewrite(o)
        made = None if made is None else op_of(made)
        self.ops[at:at + 1] = [] if made is None else [made]
        for v, n, out in uses:
            self.fresh[v][n] = (None, 0) if made is None or out < 0 else (made, _n_ins(made) + out)
        return made

    def _forward(self, cp, casts):
        """An elementwise generic whose mask folded only copies its input, or casts it (`casts`, in
        order): the ops that read what it made read its input through the same views instead, each cast
        made in their body as they read it, and the generic goes. A generic kept carries COPY_KEPT, why."""
        from mlir.ir import StringAttr

        def keep(why):
            cp.attributes[COPY_KEPT] = StringAttr.get(why)
        self.refs = {}
        src, made = cp.operands[0], cp.results[0]
        mine, theirs = self.ref_at(cp, 1), self.root(src)
        if mine is None or theirs is None:
            return keep("it writes or reads a view this pass does not follow")
        source = producer(src)
        if cp.parent.name != "func.func" and (source is None or source.parent != cp.parent):
            return keep("its input is made outside the loop or the branch it is in")
        order = walk(self.func.operation)
        at = {o: k for k, o in enumerate(order)}
        writers = {}
        for o in order:
            for k in range(len(o.operands)):
                ref = self.ref_at(o, k) if _carries(o, k) else None
                if ref is not None:
                    writers.setdefault(self.group.find(ref[0]), []).append(o)
        if any(w.name not in _LINALG and not _is_broadcast_copy(w)
               for w in writers.get(self.group.find(mine[0]), [])):
            return keep("its buffer is also written in part (a transfer or a window)")
        uses = _uses_through_views(made)
        ours = {self.group.find(mine[0]), self.group.find(theirs[0])}
        if any(r.parent != cp.parent or any(_carries(r, j) and self.group.find(
                (self.ref_at(r, j) or (None,))[0]) in ours for j in range(len(r.operands))) for r, _ in uses):
            return keep("a reader is in a loop or a branch, or writes its input or its buffer")
        last = max((at[r] for r, _ in uses), default=at[cp])
        if any(at[cp] < at[w] < last for w in writers.get(self.group.find(theirs[0]), [])):
            return keep("its input is written again before a reader")
        if casts:
            for r, k in uses:
                if r.name not in ("linalg.generic", "linalg.reduce") or k >= _n_ins(r):
                    return keep(f"a cast it makes would go into a {r.name} that does not walk it")
                if r.name == "linalg.reduce" and reduces_lane_dim(r):
                    return keep("a cast it makes would go into a fold across the lanes")
        for r, k in uses:
            r.operands[k] = _view_again(r.operands[k], made, src, r)
            if casts:
                _cast_in_body(r, k, casts)
        _erase_unused_views(made)
        self._replace(cp, lambda gone: gone.erase())
        self.refs = {}


# ---- small facts ------------------------------------------------------------------------------

class _Union:
    """A union-find over hashable keys."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        while self.parent.setdefault(x, x) != x:
            x = self.parent[x]
        return x

    def join(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


def _pop_step(rows, shape, need):
    """The step of a dot's last axis, `need` of it read, that leaves its in-lane axes together, the others cut as
    in `shape`, whole pops of `rows`, and each of its runs whole vectors, as the v6e's tiles keep all sublanes of an
    axis; a vector's for a tile of less than a pop."""
    others = math.prod(shape[1:-1])
    return _VECTOR_GRAIN if others * need < rows else max(rows // math.gcd(rows, others), _VECTOR_GRAIN)


def _is_tensor(v):
    from mlir.ir import RankedTensorType
    return v is not None and isinstance(v.type, RankedTensorType)


def _is_fresh(o):
    """A fresh tensor: one whose elements nothing has written (or are undefined), so bufferize allocates
    for each writer."""
    from mlir.dialects import bufferization, tensor, ub
    fresh = (tensor.EmptyOp, bufferization.AllocTensorOp, ub.PoisonOp)
    return o is not None and isinstance(op_of(o).opview, fresh) and not len(o.operands)


def _terminator(block):
    return block.operations[len(block.operations) - 1].operation


def _tied_operand(o, i):
    """The operand `o` writes in place for its tensor result `i`, or None."""
    if o.name in _LINALG:
        return _n_ins(o) + i
    if o.name in (_DOT, "pytorchsim.gather", "pytorchsim.scatter", "pytorchsim.convert_layout"):
        from ...dialect.pytorchsim import operand_number
        return operand_number(o, {"pytorchsim.convert_layout": "dst"}.get(o.name, "init"))
    if o.name == _TRANSFER:
        return _sram_slot(o)
    if o.name in _INTO_DEST:
        return 1
    return None


def _carries(o, k):
    """Does `o` write the tile it takes at operand `k` in place, or carry it on as a loop's or a branch's?"""
    if o.name in _REGIONS:
        return o.name != "scf.for" or k >= FOR_INITS
    return any(_tied_operand(o, i) == k for i in range(len(o.results)))


def _view_shape(old, axes, trim, lanes):
    """The shape of a value whose axes are `axes` of a tile trimmed to `delinearize`."""
    return [old[i] if a is None else lanes if isinstance(a, tuple) and a[0] == LANE
            else a[2] if isinstance(a, tuple) and a[0] == INNER
            else math.prod(trim[x] for x in a[1]) if isinstance(a, tuple) and a[0] == MERGED
            else trim[a[1]] // (a[2] if a[0] == OUTER else lanes) if isinstance(a, tuple) else trim[a]
            for i, a in enumerate(axes)]


def _uses_through_views(v):
    """(op, operand) of each use of `v` but by a view, and of each use of its views'."""
    out = []
    for u in v.uses:
        o = op_of(u.owner)
        if o.name in _VIEWS:
            out += _uses_through_views(o.results[0])
        else:
            out.append((o, u.operand_number))
    return out


def _erase_unused_views(v):
    for u in list(v.uses):
        o = op_of(u.owner)
        if o.name in _VIEWS:
            _erase_unused_views(o.results[0])
            if not list(o.results[0].uses):
                o.erase()


def _is_broadcast_copy(o):
    """A pytorchsim.convert_layout that broadcasts (added_dims) into the whole of its destination."""
    return (o.name == "pytorchsim.convert_layout" and "added_dims" in o.attributes
            and "into_window" not in o.attributes and "static_offsets" not in o.attributes)


def _same_elements(src, dst):
    """The shortest runs of adjacent axes of two shapes that hold the same elements, as pairs of axis lists; None where
    the shapes hold different counts."""
    if math.prod(src) != math.prod(dst):
        return None
    groups, i, j = [], 0, 0
    while i < len(src):
        s, d = [i], [j]
        while (n := math.prod(src[k] for k in s)) != (m := math.prod(dst[k] for k in d)):
            (s if n < m else d).append((s if n < m else d)[-1] + 1)
        groups.append((s, d))
        i, j = s[-1] + 1, d[-1] + 1
    return groups


def _split_dims(o):
    """The dims of a copy's destination whose axes its source splits otherwise: it writes them whole."""
    if o.name != "pytorchsim.convert_layout" or "added_dims" in o.attributes:
        return []
    src, dst = _copy_maps(o) or ([], [])
    return [d for d, n in zip(dst, _shape(o.operands[1])) if n != 1 and d not in src]


def _is_relayout(o):
    """A pytorchsim.convert_layout of the same logical shape on both sides, whole."""
    return o.name == "pytorchsim.convert_layout" and kind_of(o) == "relayout"


def _moved_operand(o, n):
    """(the input whose elements result `n` of linalg.generic `o` holds, whether cast); None where it computes them."""
    if o.name != "linalg.generic":
        return None
    body, casts = o.regions[0].blocks[0], False
    v = [x.operation for x in body.operations][-1].operands[n]
    while producer(v) is not None and producer(v).name in CASTS:
        v, casts = producer(v).operands[0], True
    k = next((k for k, a in enumerate(list(body.arguments)[:_n_ins(o)]) if a == v), None)
    return None if k is None else (k, casts)


def _window_reach(o):
    """How far a pytorchsim.convert_layout of a window of its source reads each source axis; None for another op."""
    if o.name != "pytorchsim.convert_layout" or "static_offsets" not in o.attributes or "into_window" in o.attributes:
        return None
    ends = [lo + (n - 1) * step + 1 for lo, n, step in zip(*window_of(o))]
    return [ends[axis] for axis in perm_of(o, "src_perm")]


def _table_reach(o):
    """How far a pytorchsim.gather of windows reads its table: along its axis, to the last window its index can name;
    None for another op, or where nothing bounds the index."""
    from mlir.ir import IntegerAttr
    from ...dialect.pytorchsim import gathers_windows
    end = value_range(o.operands[1], _value_range)[1] if gathers_windows(o) else math.inf
    if end == math.inf:
        return None
    axis = IntegerAttr(o.attributes["axis"]).value
    return [max(end, 0) + 1 if a == axis else None for a in range(len(_shape(o.operands[0])))]


def _value_range(v):
    """value_range of `v`, a value or a tensor, through the ops of tensors that hold what they are given."""
    o = producer(v)
    if o is not None and o.name == "linalg.generic":
        return value_range(_terminator(o.regions[0].blocks[0]).operands[v.result_number], _value_range)
    if o is not None and (o.name in _VIEWS or _is_relayout(o)):
        return value_range(o.operands[0], _value_range)
    return -math.inf, math.inf


def _shape(v):
    from mlir.ir import ShapedType
    return ShapedType(v.type).shape


def _walked(o):
    """Whether the analysis walks `o` by its maps: a linalg op, a matmul whose maps cover every axis of its
    operands (a batched one is left to the lowering's refusal), a copy that is no window."""
    if o.name == _DOT:
        maps = indexing_maps(o)
        return maps is not None and all(len(m.results) == len(_shape(v)) for m, v in zip(maps, o.operands))
    return o.name in _LINALG or _gathers_windows(o) or _copy_maps(o) is not None or window_axes(o) is not None


def _gathers_windows(o):
    """Whether `o` is a pytorchsim.gather of windows, an entry of its one row of indices a window: it walks its table's
    gathered axis first, then the axes of what it leaves."""
    from ...dialect.pytorchsim import gathers_windows
    return gathers_windows(o) and all(n == 1 for n in _shape(o.operands[1])[:-1])


def window_axes(o):
    """[source dims, destination dims] of a tensor.insert_slice at constant places, its dims the destination's axes:
    a source axis walks the destination's it fills whole, else a dim of its own; None for any other op."""
    if o.name != "tensor.insert_slice" or len(o.operands) != 2:
        return None
    src, dst = list(_shape(o.operands[0])), list(_shape(o.operands[1]))
    offs, sizes, steps = (list(int_array(o.attributes[a]))
                          for a in ("static_offsets", "static_sizes", "static_strides"))
    spare = len(dst) - len(src)
    dropped = [d for d, n in enumerate(sizes) if n == 1 and dst[d] != 1]
    dropped = (dropped + [d for d, n in enumerate(sizes) if n == 1 and dst[d] == 1])[:spare]
    kept = [d for d in range(len(dst)) if d not in dropped]
    if [sizes[d] for d in kept] != src or any(s != 1 for s in steps):
        return None
    return [[d if offs[d] == 0 and sizes[d] == dst[d] else len(dst) + i for i, d in enumerate(kept)],
            list(range(len(dst)))]


def _copy_maps(o):
    """[source dims, destination dims] of a pytorchsim.convert_layout that is no window, its dims the
    destination's logical axes: a broadcast's source axes land on the axes it does not add, a copy's on its
    equal logical axes (unit axes left out), one of an axis the two sides split unlike on a dim of its own; None for a
    window or a reshape that leaves no axis as it is."""
    if o.name != "pytorchsim.convert_layout" or "into_window" in o.attributes or "static_offsets" in o.attributes:
        return None
    sp, dp = list(int_array(o.attributes["src_perm"])), list(int_array(o.attributes["dst_perm"]))
    ss, ds = _shape(o.operands[0]), _shape(o.operands[1])
    if len(sp) != len(ss) or len(dp) != len(ds):
        return None
    src_l, dst_l = [0] * len(ss), [0] * len(ds)
    for s_, l in enumerate(sp):
        src_l[l] = ss[s_]
    for t, l in enumerate(dp):
        dst_l[l] = ds[t]
    if "added_dims" in o.attributes:
        added = set(int_array(o.attributes["added_dims"]))
        kept = [j for j in range(len(dst_l)) if j not in added]
        if [dst_l[j] for j in kept] != src_l:
            return None
        to = dict(enumerate(kept))
    else:
        big_s = [i for i, e in enumerate(src_l) if e != 1]
        big_d = [j for j, e in enumerate(dst_l) if e != 1]
        groups = _same_elements([src_l[i] for i in big_s], [dst_l[j] for j in big_d])
        if groups is None or all(len(s) + len(d) > 2 for s, d in groups) and groups:
            return None
        to = {big_s[i]: big_d[d[0]] if len(s) + len(d) == 2 else len(dst_l) + big_s[i] for s, d in groups for i in s}
    return [[to.get(l) for l in sp], list(dp)]


def _n_ins(o):
    if o.name in ("pytorchsim.convert_layout", "tensor.insert_slice"):
        return 1
    if o.name == _DOT or o.name == "pytorchsim.gather":
        return 2
    if o.name == "linalg.fill":
        return 1
    if o.name == "linalg.reduce":
        return len(o.operands) // 2
    return o.attributes["operandSegmentSizes"][0]


def _reads_init(o, k):
    """Whether linalg op `o`'s body reads its `outs` operand `k`."""
    body = o.regions[0].blocks[0]
    return k < len(body.arguments) and bool(list(body.arguments[k].uses))


def _maps(o):
    """Per operand, the iteration dim each of its axes walks (None for a constant 0)."""
    from mlir.ir import AffineConstantExpr, AffineDimExpr
    if o.name == "pytorchsim.convert_layout":
        return _copy_maps(o)
    if o.name == "tensor.insert_slice":
        return window_axes(o)
    if o.name == "pytorchsim.gather":
        from mlir.ir import IntegerAttr
        axis, dims = IntegerAttr(o.attributes["axis"]).value, [d + 1 for d in range(len(_shape(o.operands[2])))]
        return [[0 if d == axis + 1 else d for d in dims],
                [None] * (len(_shape(o.operands[1])) - 1) + [axis + 1], dims]
    if o.name in ("linalg.generic", _DOT):
        out = []
        for m in indexing_maps(o):
            out.append([None if isinstance(r, AffineConstantExpr) else
                        r.position if isinstance(r, AffineDimExpr) else -1 for r in m.results])
        return out
    if o.name == "linalg.reduce":
        rank = len(_shape(o.operands[0]))
        red = list(int_array(o.attributes["dimensions"]))
        n = len(o.operands) // 2
        return [list(range(rank))] * n + [[d for d in range(rank) if d not in red]] * n
    return [[], list(range(len(_shape(o.operands[1]))))]


def _iter_shape(o, maps):
    nd = 1 + max((d for m in maps for d in m if d is not None and d >= 0), default=-1)
    ext = [1] * nd
    for v, m in zip(o.operands, maps):
        if not _is_tensor(v):
            continue
        for ax, d in enumerate(m):
            if d is not None and d >= 0 and _shape(v)[ax] != 1:
                ext[d] = _shape(v)[ax]
    return ext


def _is_load(tx):
    from ...dialect.pytorchsim import is_load
    return is_load(tx)


def _sram_slot(tx):
    from ...dialect.pytorchsim import operand_number
    return operand_number(tx, "sram")


def _index_slot(tx):
    """Where a transfer's gather index operand sits, None when it has none."""
    from ...dialect.pytorchsim import operand_number
    k = operand_number(tx, "gather_indices")
    return k if operand_number(tx, "bounds") > k else None


def _steps_over_lanes(layout, step):
    """Whether a step of `step` elements goes to another lane of the slot laid out as `layout`."""
    return bool(layout.element(step) % layout.columns and layout.element(step) % layout.lanes)


def _ends_past_a_row(layout, first, n):
    """Whether `n` elements over the lanes of slot `layout`, from its element `first` off lane 0, end past the row."""
    return layout.position(first)[0] != 0 and first % layout.columns + n > layout.columns


def _whole_tile(tx, known):
    """A transfer of its whole scratchpad tile, at its start: no gather, subtile or chunk. A trim may stay:
    it says only where in DRAM each element is, and a fit keeps dram_offset and every tile coordinate."""
    from ...dialect.pytorchsim import operand_number
    for name in ("chunk_sizes", "gather_dim", "subview"):
        if name in tx.attributes:
            return False
    idx = tx.operands[operand_number(tx, "sram_offset")]
    return interval(idx, known) == (0, 0)


def _last_steps(tx, known):
    """How many elements past the first of a transfer's tile the last index of each axis that its bounds leave is."""
    shape, steps = list(_shape(tx.operands[_sram_slot(tx)])), int_array(tx.attributes["dram_strides"])
    for a, (_, high) in _bounds(tx).items():
        shape[a] = max(1, min(shape[a], max(values_of(high, known) or [shape[a]])))
    return [step * (n - 1) for step, n in zip(steps, shape)]


def _starts_of(tx, axis, unbounded, last, known):
    """The elements a transfer's tile axis `axis` starts at, from each start the launch and the loops give, with every
    other axis at its first index and at its last: `last` elements on, or where its bound then ends it, if it is not
    one of the axes `unbounded`."""
    steps = int_array(tx.attributes["dram_strides"])
    bounds = {a: b for a, b in _bounds(tx).items() if a != axis and a not in unbounded}
    ends = [0 if a == axis else n for a, n in enumerate(last)]
    cases = cases_of([tx.operands[1], *(high for _, high in bounds.values())], known)
    if cases is None:
        cases = [(first, *(None for _ in bounds)) for first in values_of(tx.operands[1], known) or {0}]
    for first, *highs in cases:
        at = {a: steps[a] * max(high - 1, 0) for a, high in zip(bounds, highs) if high is not None}
        first = max(first, 0)
        yield from (first, first + sum(min(n, at.get(a, n)) for a, n in enumerate(ends)))


def _bounds(tx):
    """{tile axis: (low, high)} of a masked transfer."""
    if "bounded_dims" not in tx.attributes:
        return {}
    axes = list(int_array(tx.attributes["bounded_dims"]))
    bounds = list(tx.opview.bounds)
    return {a: (bounds[2 * i], bounds[2 * i + 1]) for i, a in enumerate(axes)}


def _without_bounds(tx, axes, pad=True):
    """`tx` made again without its bounds on tile axes `axes`, and with no pad when none is left or `pad` is off."""
    from ...dialect.pytorchsim import TransferOp
    from mlir.ir import AttrBuilder, DenseI32ArrayAttr, InsertionPoint, Operation
    left = {a: b for a, b in _bounds(tx).items() if a not in axes}
    seg = operand_segments(tx)
    at, attrs, operands = sum(seg[:6]), dict(tx.attributes.items()), list(tx.operands)
    operands[at:at + seg[6]] = [v for b in left.values() for v in b]
    if left:
        attrs["bounded_dims"] = AttrBuilder.get("I64ArrayAttr")(list(left), context=None)
    else:
        del attrs["bounded_dims"]
    seg[6] = 2 * len(left)
    if not left or not pad:
        del operands[at + seg[6]:at + seg[6] + seg[7]]
        attrs.pop("pad", None)
        seg[7] = 0
    attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get(seg)
    with InsertionPoint(tx), tx.location:
        new = Operation.create(TransferOp.OPERATION_NAME, results=[r.type for r in tx.results], operands=operands,
                               attributes=attrs)
    tx.results[0].replace_all_uses_with(new.results[0])
    tx.erase()


def _copy_chain(o):
    """The casts, in order, by which a generic writes its one input into its one output of the
    same shape, walked alike ([] when it copies it as it is); None for any other generic."""
    from mlir.ir import ArrayAttr
    body = o.regions[0].blocks[0]
    ops_ = [x.operation for x in body.operations]
    maps = _maps(o)
    if not (_n_ins(o) == 1 and len(o.operands) == 2 and len(o.results) == 1
            and ops_[-1].name == "linalg.yield" and _shape(o.operands[0]) == _shape(o.operands[1])
            and maps[0] == maps[1] and sorted(maps[1]) == list(range(len(maps[1])))
            and all(t == parallel_iterator() for t in ArrayAttr(o.attributes["iterator_types"]))):
        return None
    cur = body.arguments[0]
    for x in ops_[:-1]:
        if x.name not in CASTS or len(x.operands) != 1 or x.operands[0] != cur:
            return None
        cur = x.results[0]
    if ops_[-1].operands[0] != cur:
        return None
    if not ops_[:-1] and o.operands[0].type != o.operands[1].type:
        return None
    return ops_[:-1]


def _view_again(v, made, src, at):
    """`v`, a view of `made` (or `made` itself), made again on `src` before `at`: the same reshapes,
    of `src`'s element type."""
    from mlir.ir import InsertionPoint, Operation, RankedTensorType
    chain = []
    while v != made:
        chain.append(producer(v))
        v = chain[-1].operands[0]
    y = src
    elt = RankedTensorType(src.type).element_type
    with InsertionPoint(at):
        for p in reversed(chain):
            old = RankedTensorType(p.results[0].type)
            ty = RankedTensorType.get(list(old.shape), elt, old.encoding)
            y = Operation.create(p.name, results=[ty], operands=[y],
                                 attributes=dict(p.attributes.items())).results[0]
    return y


def _cast_in_body(r, k, casts):
    """Reader `r`'s body takes its operand `k` as the casts' input and makes the casts first."""
    from mlir.ir import InsertionPoint, Operation, ShapedType
    body = r.regions[0].blocks[0]
    arg = body.arguments[k]
    arg.set_type(ShapedType(r.operands[k].type).element_type)
    with InsertionPoint.at_block_begin(body):
        cur, made = arg, []
        for c in casts:
            made.append(Operation.create(c.name, results=[c.results[0].type], operands=[cur]))
            cur = made[-1].results[0]
    arg.replace_all_uses_with(cur)
    made[0].operands[0] = arg


def _simplify(gen):
    """A generic's body after its masks folded: a select on a constant is its value, an `and` with one that or
    its other operand, as an add of +0.0 is (a zero-filled accumulator fusion folded into a constant), unused arith
    ops and indices erased."""
    body = gen.regions[0].blocks[0]
    for x in [x.operation for x in body.operations]:
        if x.name == "arith.select" and (holds := _int_const(x.operands[0])) is not None:
            x.results[0].replace_all_uses_with(x.operands[1 if holds else 2])
        elif x.name == "arith.andi" and str(x.results[0].type) == "i1":
            for i in (0, 1):
                if (holds := _int_const(x.operands[i])) is not None:
                    x.results[0].replace_all_uses_with(x.operands[1 - i if holds else i])
                    break
        elif x.name == "arith.addf":
            for i in (0, 1):
                z = _float_const(x.operands[i])
                if z == 0.0 and math.copysign(1.0, z) > 0:
                    x.results[0].replace_all_uses_with(x.operands[1 - i])
                    break
    _erase_dead(body)


def _inline_constant_mask(gen):
    """The generics that read `gen` and now have its value in their body, where that is one constant i1."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint
    values = list(gen.regions[0].blocks[0].operations)[-1].operands
    holds = _int_const(values[0]) if len(values) == 1 and str(values[0].type) == "i1" else None
    readers = [] if holds is None else [
        (r, k) for r, k in _uses_through_views(gen.results[0]) if r.name == "linalg.generic" and k < _n_ins(r)]
    for r, k in readers:
        with InsertionPoint(r):
            value = arith.ConstantOp(values[0].type, int(bool(holds))).result
        r.regions[0].blocks[0].arguments[k].replace_all_uses_with(value)
    return [r for r, _ in readers]


def _erase_dead(block):
    """The body's arith ops and linalg.index left with no use (a folded mask's compare and what fed
    it), erased until none is."""
    while True:
        dead = [x.operation for x in block.operations
                if (x.operation.name.startswith("arith.") or x.operation.name == "linalg.index")
                and x.operation.results and not any(list(r.uses) for r in x.operation.results)]
        if not dead:
            return
        for x in dead:
            x.erase()


def _pad(bits, elem):
    """A transfer's `pad` -- the element's bit pattern -- as the number it is."""
    import struct
    from mlir.ir import BF16Type, F16Type, F32Type, IntegerType
    if isinstance(elem, F32Type):
        return struct.unpack("<f", (bits & 0xFFFFFFFF).to_bytes(4, "little"))[0]
    if isinstance(elem, BF16Type):
        return struct.unpack("<f", ((bits & 0xFFFF) << 16).to_bytes(4, "little"))[0]
    if isinstance(elem, F16Type):
        return struct.unpack("<e", (bits & 0xFFFF).to_bytes(2, "little"))[0]
    if isinstance(elem, IntegerType):
        w = IntegerType(elem).width
        v = bits & ((1 << w) - 1)
        return float(v - (1 << w) if v >> (w - 1) else v)
    return None


def _int_const(v):
    c = const_int(v)
    if c is not None:
        return c
    o = producer(v)
    if o is not None and o.name in ("arith.index_cast", "arith.extsi", "arith.extui"):
        return _int_const(o.operands[0])
    return None


def _float_const(v):
    from mlir.ir import FloatAttr, IntegerAttr
    o = producer(v)
    if o is None or o.name != "arith.constant":
        return None
    a = o.attributes["value"]
    try:
        return FloatAttr(a).value
    except ValueError:
        try:
            return float(IntegerAttr(a).value)
        except ValueError:
            return None


def _index_dim(v):
    """The iteration dim `v` is, when it is `linalg.index d` (through an index cast)."""
    o = producer(v)
    while o is not None and o.name in ("arith.index_cast", "arith.index_castui"):
        o = producer(o.operands[0])
    if o is None or o.name != "linalg.index":
        return None
    from mlir.ir import IntegerAttr
    return IntegerAttr(o.attributes["dim"]).value


def _mask_trim(cond, d, known):
    """The size along dim `d` past which `cond` is false: of a compare of a linear function of the indices, none with a
    negative coefficient, and of values `known` to be some least, with a constant, or of an `and` with such a compare on
    one side; else None."""
    from mlir.ir import IntegerAttr
    o = producer(cond)
    if o is None:
        return None
    if o.name == "arith.andi":
        trims = [c for c in (_mask_trim(x, d, known) for x in o.operands)
                if c is not None]
        return min(trims) if trims else None
    if o.name != "arith.cmpi":
        return None
    pred = IntegerAttr(o.attributes["predicate"]).value
    bound, (terms, offset) = _int_const(o.operands[1]), linear(o.operands[0], {}, casts=True)
    if pred not in _FOLD_LT or bound is None or offset < 0 or min(terms.values(), default=0) < 0:
        return None
    coefficients = {}
    for v, c in terms.items():
        least = interval(v, known) if _index_dim(v) is None else None
        if least is not None:
            offset += c * least[0]
        else:
            coefficients[_index_dim(v)] = c
    if d not in coefficients or None in coefficients:
        return None
    return max(0, -((offset - bound) // coefficients[d]))
