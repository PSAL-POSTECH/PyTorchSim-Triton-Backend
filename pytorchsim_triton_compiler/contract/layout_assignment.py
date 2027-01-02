"""Which dimension of each tensor of a graph lies over the lanes, which over a lane's rows, and where a tensor is
copied to another layout: XLA's LayoutAssignment as the v6e's compiler runs it (tpu-reversing-notes,
evidence/layout-dot-conv.md and layout-assignment.md), on the graph alone. A layout is XLA's minor_to_major: the
dimension over the lanes first."""
import math
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

from pytorchsim_triton_compiler.contract.scratchpad import SUBLANES

GRANULES = 16
"""The 32-byte granules, SUBLANES rows of the lanes, that a row of tiles holds for each sublane."""

INPUT, SOURCE, SAME, RESHAPE, TRANSPOSE, BROADCAST, REDUCE, DOT, CONVOLUTION, CALL = (
    "input", "source", "same", "reshape", "transpose", "broadcast", "reduce", "dot", "convolution", "call")
"""The kinds of Op: a graph's input; one laid out as it likes; one laid out as what it reads; and as they are named, a
CONVOLUTION making its image, the channels last, row by row, of what it reads with the channels, `dims`, over the lanes,
a CALL, a kernel of its own, also taking tensors so, or, as a scatter, with one dimension the major one."""


class Dot(NamedTuple):
    """The dimensions of a dot, each its last or least padded one: of its left operand the rows and what is summed, of
    its right one what is summed and the columns, of its result the rows and the columns."""
    left_row: int
    left_sum: int
    right_sum: int
    right_column: int
    row: int
    column: int


@dataclass(eq=False)
class Op:
    """An instruction that makes one tensor of `shape` from those of `args`. `dims`: a TRANSPOSE's permutation, the
    result's dimensions a BROADCAST's operand has, those a REDUCE sums, the channels of each operand of a CONVOLUTION, the
    major one of a CALL and of what it reads of as many dimensions. `part`: a SAME that takes or joins parts, "slice",
    "pad" or "concatenate", the last along `axis`, as a "scan" goes, a slice also the whole of a tensor one is written
    into, the second operand, or makes each element from a "window" of its operand; a CALL that is a "scatter" of what
    it reads, whose layout is propagated last, or a "sort" along `dims`, as is a SAME that is another of its results.
    `selects`: whether a SAME takes each element from one of two operands by a third. `steps`: how many ops
    that compute XLA has for a SAME, and how many of their results selects read. `layouts`: those of a CONVOLUTION's
    result and of its operands, where its dimensions are in another order than that it makes and reads them in."""
    kind: str
    shape: tuple
    bits: int = 32
    args: tuple = ()
    dims: tuple = ()
    part: str = ""
    axis: int = -1
    dot: Dot = None
    selects: bool = False
    steps: tuple = (1, 0)
    layouts: tuple = ()
    users: list = field(default_factory=list, repr=False)


@dataclass
class _Constraint:
    layout: tuple
    mandatory: bool
    first: bool = True
    set_by: object = None
    changes: int = 1


def row_major(shape):
    return tuple(range(len(shape) - 1, -1, -1))


def _with_major(shape, dims):
    """The row_major layout of a tensor, its dimensions `dims` the major ones."""
    return tuple(sorted(row_major(shape), key=lambda d: d in dims))


def _units_major(shape):
    """The row_major layout of a tensor, its unit dimensions the major ones."""
    return tuple(sorted(row_major(shape), key=lambda d: shape[d] == 1))


def _moves_units(op):
    """Whether reshape `op` only adds or drops unit dimensions, or reads a row: XLA propagates a layout through it at
    once, through another after all else."""
    return len(op.args[0].shape) == 1 or [k for k in op.args[0].shape if k != 1] == [k for k in op.shape if k != 1]


def dot_dimensions(left, right, left_sums, right_sums, batch, lanes):
    """The Dot of operands of shapes `left` and `right`, their first `batch` dimensions common, that sums `left_sums`
    with `right_sums`; None where an operand has only those."""
    def least_padded(shape, dims, unit):
        return min(reversed(dims), key=lambda d: -(-shape[d] // unit) * unit / shape[d])

    rows = [d for d in range(batch, len(left)) if d not in left_sums]
    columns = [d for d in range(batch, len(right)) if d not in right_sums]
    if not rows or not columns:
        return None
    summed, column = least_padded(left, list(left_sums), lanes), least_padded(right, columns, lanes)
    row = least_padded(left, rows, lanes if left[summed] < lanes and right[column] < lanes else SUBLANES)
    return Dot(row, summed, right_sums[list(left_sums).index(summed)], column,
               batch + rows.index(row), batch + len(rows) + columns.index(column))


def _is_repeated(op):
    """Whether `op` repeats a number or a row, which is made in any layout."""
    return op.kind == BROADCAST and (not op.args or len(op.args[0].shape) < 2)


def _is_of_a_row(op):
    """Whether `op` is computed element by element, or cut, from reshapes of tensors of one dimension alone, which have
    but one layout: it takes the one its readers ask, copied behind the reshape. A slice of such a reshape does not."""
    if op.kind != SAME or op.part not in ("", "slice") or op.part and op.args[0].kind == RESHAPE:
        return False
    todo, seen, sources = [op], set(), []
    for made in todo:
        for x in made.args:
            if x.kind != BROADCAST and x not in seen:
                seen.add(x)
                (todo if x.kind == SAME and x.part in ("", "slice") else sources).append(x)
    return bool(sources) and all(x.kind == RESHAPE and len(x.args[0].shape) == 1 for x in sources)


def _is_made_by_a_dot(op, layout):
    """Whether the dot `op` can write its result laid out as `layout`: a convolution has its spatial dimensions, a batch's
    matrices and the parts its columns are cut into, the major ones."""
    return len(op.shape) == 2 or op.dot is not None and {*layout[:2]} == {op.dot.row, op.dot.column}


def assign_layouts(ops, outputs, lanes):
    """({op: layout}, {(op, operand's place): the layout it reads it in where that is another}, {output: that of the
    least room, a graph's own, where that is another}) of `ops`, in program order, `outputs` among them. Where all that
    reads a dot's result reads a copy in one layout the dot can write, its rows and its columns the minor dimensions,
    that is the dot's own, and so is a copy of an operand element by element that the dot alone reads, or one of an op
    element by element that reads copies of tensors in that very layout. A dot reads no copy to other lanes of what has
    one of its two minor dimensions over them (layout_fixup). What reads a reshape that is no view of its operand's
    tiles reads a copy, that reshape done; of a copy before a reshape and one behind it, all that reads it, the first alone
    is left where the reshape is a view of it in the layout of the second."""
    found = _Assignment(ops, lanes)
    layouts, reads, leaves = found.run(outputs)
    for (op, i), layout in [*reads.items()]:
        if op.kind == DOT and (over := layouts[op.args[i]][0]) in layout[:2]:
            reads[op, i] = over, *(d for d in layout if d != over)
            if reads[op, i] == layouts[op.args[i]]:
                del reads[op, i]
    for made in ops:
        at = [(user, i) for user in made.users for i, x in enumerate(user.args) if x is made]
        copies = {reads.get(place) for place in at}
        if made not in outputs and len(copies) == 1 and None not in copies and (
                made.kind == DOT and all(_is_made_by_a_dot(made, layout) for layout in copies)
                or made.kind == SAME and not made.part and [user.kind for user in made.users] == [DOT]):
            if made.kind == DOT:
                layouts[made], = copies
            for place in at:
                del reads[place]
        elif made not in outputs and len(copies) == 1 and None not in copies and made.kind == SAME and not made.part:
            turned = [i for i, x in enumerate(made.args) if not _is_repeated(x)]
            if turned and all((made, i) in reads and layouts[made.args[i]] in copies for i in turned):
                layouts[made], = copies
                for place in [*at, *((made, i) for i in turned)]:
                    del reads[place]
    for op in ops:
        if op.kind == RESHAPE:
            asked = {reads.get((user, i)) for user in op.users for i, x in enumerate(user.args) if x is op}
            if (op, 0) in reads and op not in outputs and len(asked) == 1 and None not in asked and (
                    given := _reshaped(op.shape, *asked, op.args[0].shape)) and found.is_a_view(op, given, *asked):
                layouts[op], = asked
                reads[op, 0] = given
                for user in op.users:
                    for i, x in enumerate(user.args):
                        if x is op:
                            del reads[user, i]
            read = reads.get((op, 0)) or layouts.get(op.args[0]) or row_major(op.args[0].shape)
            made = layouts.get(op) or row_major(op.shape)
            if not found.is_a_view(op, read, made):
                reads.update({(user, i): made for user in op.users for i, x in enumerate(user.args)
                              if x is op and (user, i) not in reads})
    return layouts, reads, leaves


def _factors(a, b):
    """The bounds (i, j) of the smallest groups of dimensions of shapes `a` and `b` that hold the same elements."""
    out, i, j, pa, pb = [(0, 0)], 0, 0, 1, 1
    while i < len(a) or j < len(b):
        if pa == pb and (i, j) != out[-1]:
            out.append((i, j))
            pa = pb = 1
        if j >= len(b) or pa <= pb and i < len(a):
            pa, i = pa * a[i], i + 1
        else:
            pb, j = pb * b[j], j + 1
    return out + [(i, j)] * ((i, j) != out[-1])


def _reshaped(shape, layout, to):
    """The layout of a tensor of shape `to` that a reshape of one of `shape` laid out as `layout` makes where nothing
    moves, its unit dimensions the major ones; None where something would (ShapeUtil::AlignLayouts)."""
    if not math.prod(shape):
        return row_major(to)
    given, made = ([d for d, n in enumerate(of) if n != 1] for of in (shape, to))
    layout = tuple(given.index(d) for d in layout if d in given)
    bounds, group, out, i = _factors([shape[d] for d in given], [to[d] for d in made]), {}, [], 0
    for g, ((first, _), (end, _)) in enumerate(zip(bounds, bounds[1:])):
        group.update(dict.fromkeys(range(first, end), g))
        at = layout.index(first)
        if layout[max(at - (end - first - 1), 0):at + 1] != tuple(range(end - 1, first - 1, -1)):
            return None
    while i < len(layout):
        (first, start), (end, stop) = bounds[group[layout[i]]:][:2]
        out += [made[d] for d in range(stop - 1, start - 1, -1)]
        i += end - first
    return (*out, *(d for d in row_major(to) if to[d] == 1))


class _Assignment:
    """The constraints on every tensor and every operand, as they are propagated."""

    def __init__(self, ops, lanes):
        self.ops, self.lanes, self.joined, self.whole, self.groups, self.scans = ops, lanes, {}, {}, {}, {}
        for op in ops:
            op.users = []
        for op in ops:
            for made in dict.fromkeys(op.args):
                made.users.append(op)

    def run(self, outputs):
        """Assign until every reshape moves nothing, no join wastes room and no group of ops element by element more
        than turning what stands around it takes, each found to laid out for itself, the first op of them propagated
        first. A slice that is a result of the graph is laid out first, in the least room."""
        self.outputs, self.results = {*outputs}, [op for op in outputs if op.part == "slice"]
        self._assign()
        while not self._is_valid(outputs):
            self._assign()
        for op in self.ops:
            if op.part == "sort":
                self._turn_sort(op)
        layouts = {op: at.layout for op, at in self.tensors.items()}
        reads = {at: held.layout for at, held in self.operands.items() if self._is_copied(*at)}
        return layouts, reads, {op: least for op in outputs if len(op.shape) > 1
                                and layouts[op] != (least := self._least_room(op))}

    def _is_copied(self, op, i):
        held, made = self.operands[op, i].layout, self.tensors[op.args[i]].layout
        if held == made or op.kind != RESHAPE or op not in self.tensors:
            return held != made
        after = self.tensors[op].layout
        return not self._is_in_place(op, made, after) or not self._has_equal_tiles(op.args[0], op, (made, after))

    @staticmethod
    def _is_in_place(op, read, made):
        """Whether reshape `op` moves nothing from an operand laid out as `read` to a result laid out as `made`."""
        asked = _reshaped(op.args[0].shape, read, op.shape)
        return asked is not None and [d for d in asked if op.shape[d] != 1] == [d for d in made if op.shape[d] != 1]

    def _assign(self):
        self.tensors, self.operands, self.shared = {}, {}, []
        self.work = deque()
        for op in self.ops:
            if op.kind == INPUT and len(op.shape) > 1:
                self._set_tensor(op, self._least_room(op), True)
        for op in self.results:
            self._set_tensor(op, self._least_room(op), True)
        for op in reversed(self.ops):
            if op.kind == CONVOLUTION and self._wastes_lanes(op):
                self._set_tensor(op, self._convolved(op)[0], True)
        for op in reversed(self.ops):
            if op.kind == CALL and op.dims:
                self._lay_out_call(op)
        for op in reversed(self.ops):
            if op in self.whole:
                self._set_operand(op, 0, self.whole[op][0], True)
                self._set_tensor(op, self.whole[op][1], True)
            elif self.joined.get(op):
                self._set_tensor(op, self.joined[op], True)
        for op, layout in reversed(self.scans.items()):
            self._set_operand(op, 0, layout, True)
            self._set_tensor(op, layout, True)
        for op in reversed(self.ops):
            if op.kind == DOT and (self.whole or self.joined or not self._is_in_a_chain(op)):
                self._lay_out_dot(op)
        for op in reversed(self.ops):
            if op.kind == CONVOLUTION:
                made, *reads = self._convolved(op)
                for i, layout in enumerate(reads):
                    self._set_operand(op, i, layout, True)
                if not self._wastes_lanes(op):
                    self._set_tensor(op, made, True)
        for op in reversed(self.ops):
            if op.kind == CALL and not op.dims:
                self._lay_out_call(op)
        for op, layout in reversed(self.groups.items()):
            self._set_tensor(op, layout)
        self._propagate()
        for op, layout in self.shared:
            self._set_operand(op, 0, layout, True)
        self._propagate()
        for op in self.ops:
            if op not in self.tensors:
                self._set_tensor(op, self._least_room(op))
                self._propagate()

    def _turn_sort(self, op):
        """Lay `op`, a sort or a result of one, a row a lane once all is laid out, as XLA turns a sort behind its
        LayoutAssignment. What reads it still reads it with what it sorts along over the lanes, from a copy."""
        turned = _with_major(op.shape, op.dims)
        self.tensors[op] = _Constraint(turned, True)
        self.operands[op, 0] = _Constraint(turned, True)

    def _convolved(self, op):
        """The layouts of the result and the operands of convolution `op`, those of its own with the two minor
        dimensions the other way round where the tensor then takes less room, or as much and the result's are so."""
        if not op.layouts:
            return row_major(op.shape), *((at, *(d for d in row_major(read.shape) if d != at))
                                          for at, read in zip(op.dims, op.args))
        turned = [(layout[1], layout[0], *layout[2:]) for layout in op.layouts]
        made = self._room(op, turned[0]) < self._room(op, op.layouts[0])
        out = [turned[0] if made else op.layouts[0]]
        for i, (read, own, other) in enumerate(zip(op.args, op.layouts[1:], turned[1:])):
            both = (other, own) if made and not i else (own, other)
            out.append(min(both, key=lambda layout: self._room(read, layout)))
        return tuple(out)

    def _wastes_lanes(self, op):
        """Whether the channels of convolution `op`, the last dimension, leave lanes empty that another one would fill:
        what stands behind it then has its own layout before the convolution's."""
        rooms = {x: self._room(op, x, False) for x in self._layouts(op)}
        return min(room for x, room in rooms.items() if x[0] == len(op.shape) - 1) > min(rooms.values())

    def _lay_out_call(self, op):
        """Have call `op` read and make its tensors with its `dims` the major ones, a sort row by row (_turn_sort). One
        with any, as a scatter, is laid out before the reshapes, the joins and the dots, so that theirs are propagated
        first; what a scatter writes and a sort are propagated last."""
        major, first = () if op.part == "sort" else op.dims, op.part not in ("scatter", "sort")
        for i, made in enumerate(op.args):
            whole = len(made.shape) == len(op.shape)
            self._set_operand(op, i, _with_major(made.shape, major if whole else ()), True, first)
        self._set_tensor(op, _with_major(op.shape, major), True, first=op.part != "sort")

    def _is_valid(self, outputs):
        """Whether all is laid out well; else what is not is given a layout of its own for the next round."""
        before = len(self.whole), len(self.joined), len(self.groups)
        scans = {op: self._scanned(op, self.operands[op, 0].layout) for op in self.ops if op.part == "scan"
                 and len(op.shape) > 1 and op not in self.scans}
        if turned := {op: layout for op, layout in scans.items() if layout != self.operands[op, 0].layout}:
            self.scans.update(turned)
            return False
        for op in reversed(self.ops):
            if op.kind != RESHAPE or op in self.whole or self._is_an_update(op):
                continue
            if min(len(op.shape), len(op.args[0].shape)) < 2:
                if self._turns_a_row(op):
                    self.whole[op] = row_major(op.args[0].shape), row_major(op.shape)
                continue
            read, made = self.operands.get((op, 0), self.tensors[op.args[0]]).layout, self.tensors[op].layout
            room = self._room(op.args[0], read) + self._room(op, made)
            least = self._room(op.args[0], self._least_room(op.args[0])) + self._room(op, self._least_room(op))
            is_bitcast = not self._is_turned(op, 0) or self.is_a_view(op, read, made)
            if not self._is_in_place(op, read, made) or not is_bitcast or least < room and not self._has_equal_tiles(
                    op.args[0], op, (read, made)):
                self.whole[op] = self._reshape_in_place(op)
        for op in self.ops:
            if op.part == "concatenate" and len(op.shape) > 1 and op not in self.joined:
                made = self.tensors[op].layout
                least = min(self._layouts(op), key=lambda x: (self._room_of_parts(op, x), self._cost(op, x)))
                if self._room(op, made) >= self._room(op, least) and self._room_of_parts(
                        op, made) > 2 * self._room_of_parts(op, least):
                    self.joined[op] = least
        if (len(self.whole), len(self.joined)) == before[:2]:
            for op, layout in self.joined.items():
                if layout and len(op.shape) > 2 and self._is_copied_around(op):
                    self.joined[op] = None
                    return False
        if (len(self.whole), len(self.joined)) == before[:2] and not self.groups:
            self.groups = self._wasteful_groups(outputs)
        return (len(self.whole), len(self.joined), len(self.groups)) == before

    @staticmethod
    def _is_an_update(op):
        """Whether reshape `op` only gives what parts of tensors are set to the unit dimensions of those, which XLA's
        has itself."""
        return _moves_units(op) and len(op.args[0].shape) > 1 and bool(op.users) and all(
            user.part == "slice" and user.args[0] is not op for user in op.users)

    def _scanned(self, op, layout):
        """The layout scan `op` reads and makes where what it reads has `layout`: that, but with the dimension it goes
        along over a lane's rows, not over the lanes, where the tensor then takes no more than twice the room."""
        if layout[0] != op.axis or len(layout) == 2 and op.shape[op.axis] >= self.lanes:
            return layout
        turned = layout[1], layout[0], *layout[2:]
        return turned if self._room(op, turned, False) <= 2 * self._room(op, layout, False) else layout

    def _is_copied_around(self, op):
        """Whether both an operand of `op` and its result are read in another layout than they have."""
        return any(self._is_turned(op, i) for i in range(len(op.args))) and any(
            self._is_turned(user, i) for user in op.users for i, x in enumerate(user.args) if x is op)

    def _turns_a_row(self, op):
        """Whether what reshape `op` cuts a row into, or joins to one, is not laid out row by row, or takes more than the
        least room so, unless its rows are the lanes."""
        whole = op if len(op.shape) > 1 else op.args[0]
        if len(whole.shape) < 2:
            return False
        held = self.tensors[op] if whole is op else self.operands.get((op, 0), self.tensors[whole])
        order = [d for d in held.layout if whole.shape[d] != 1]
        return order != sorted(order, reverse=True) or len(order) > 1 and whole.shape[-1] != self.lanes and self._room(
            whole, held.layout) > self._room(whole, self._least_room(whole))

    def _wasteful_groups(self, outputs):
        """{the first op: its _least_room} of each group of neighbours computed element by element, a row or a number
        repeated among them and no selects, whose layout wastes more room, once for each op, than what stands around it
        takes in both layouts: a dot or a reshape twice, a copy already there not at all, and of selects that read it the
        tensors they read, each once."""
        found, seen = {}, set()

        def is_in_one(op):
            return _is_repeated(op) or op.kind == SAME and not op.part and not op.selects and [*outputs] != [op]

        for first in self.ops:
            if len(first.shape) < 2 or first in seen or not is_in_one(first):
                continue
            group, around, readers = [first], {}, set()
            seen.add(first)
            for op in group:
                if op in outputs:
                    around["results"] = 5
                beside = [(op, i, x) for i, x in enumerate(op.args)] if op.kind != BROADCAST else []
                for user, i, other in beside + [
                        (user, i, user) for user in op.users for i, x in enumerate(user.args) if x is op]:
                    if self._is_turned(user, i):
                        continue
                    if other.selects and other is user:
                        around[op] = 1
                        readers.add(other)
                    elif not is_in_one(other):
                        around[other] = 2 if other.kind in (DOT, CONVOLUTION, RESHAPE) else 1
                    elif other not in seen:
                        group.append(other)
                        seen.add(other)
            least = self._least_room(first)
            room, less = (self._room(first, layout, False) for layout in (self.tensors[first].layout, least))
            computed, read = (sum(op.steps[i] for op in group if op.kind == SAME) for i in (0, 1))
            copied = read + sum(weight for x, weight in around.items() if x not in readers)
            if computed * (room - less) > copied * (room + less) and not any(
                    x != "results" and x.part == "window" for x in around):
                found[first] = least
        return found

    def _is_turned(self, op, i):
        """Whether `op` reads its operand `i` in another layout than that has, unit dimensions aside."""
        held, read = self.operands.get((op, i)), op.args[i]
        return held is not None and [d for d in held.layout if read.shape[d] != 1] != [
            d for d in self.tensors[read].layout if read.shape[d] != 1]

    @staticmethod
    def _tile(op, layout):
        """The elements of a tensor over the lanes and over a lane's rows."""
        return *(op.shape[d] for d in layout[:2]), *(1,) * (2 - len(layout))

    def _room(self, op, layout, compact=True):
        """The elements a tensor takes: its lanes filled, its rows in whole tiles or, half a one's or less and
        `compact`, in words; one of no elements none."""
        if not math.prod(op.shape):
            return 0
        (column, row), word = self._tile(op, layout), max(32 // op.bits, 1)
        unit = word if compact and row <= SUBLANES // 2 else SUBLANES
        return math.prod(op.shape) // column // row * (-(-column // self.lanes) * self.lanes) * (-(-row // unit) * unit)

    def _cost(self, op, layout):
        """_room, and 6% more of a tensor with too few rows for a whole tile, as XLA weighs a reshape's layouts."""
        return self._room(op, layout) * (53 if self._tile(op, layout)[1] <= SUBLANES // 2 else 50)

    def _has_equal_tiles(self, read, made, layouts):
        """Whether two tensors laid out so are the same tiles: as much room, their rows as many or whole tiles of
        words, or one, two or four rows of words, which lie as a whole tile's do."""
        rooms = {self._room(x, layout) for x, layout in zip((read, made), layouts)}
        rows = [self._tile(x, layout)[1] for x, layout in zip((read, made), layouts)]
        return len(rooms) == 1 and (rows[0] == rows[1] or not any(
            n % (SUBLANES * max(32 // read.bits, 1)) and (read.bits < 32 or n not in (1, 2, 4)) for n in rows))

    def is_a_view(self, op, read, made):
        """Whether reshape `op` of an operand laid out as `read` to `made` leaves every element where it is."""
        return self._placed(op.args[0], read) == self._placed(op, made)

    def _placed(self, op, layout):
        """Where the tiles put the elements of a tensor laid out so, unit dimensions aside: the runs (elements a step, how
        many steps, words or their parts a step in memory), joined where one goes on as the one before it. A tile has
        its rows, a power of two up to SUBLANES and no fewer than a lane packs, of the lanes."""
        steps = {d: math.prod(op.shape[d + 1:]) for d in layout}
        dims = [d for d in layout if op.shape[d] != 1]
        if len(dims) < 2:
            return [(steps[d], op.shape[d], 1) for d in dims]
        (column, row, *outer), size = dims, op.shape.__getitem__
        tile = max(min(1 << (size(row) - 1).bit_length(), SUBLANES), 32 // op.bits)
        rounds, tiles = -(-size(column) // self.lanes), -(-size(row) // tile)
        runs = [(steps[column], min(size(column), self.lanes), 1), (steps[column] * self.lanes, rounds, tile * self.lanes),
                (steps[row], min(size(row), tile), self.lanes), (steps[row] * tile, tiles, tile * self.lanes * rounds)]
        if rounds == 1:
            runs[2:] = [(steps[row], size(row), self.lanes)]
        memory = tiles * tile * self.lanes * rounds
        for d in outer:
            runs.append((steps[d], size(d), memory))
            memory *= size(d)
        joined = []
        for step, n, far in sorted(run for run in runs if run[1] != 1):
            if joined and (step, far) == tuple(joined[-1][1] * joined[-1][k] for k in (0, 2)):
                joined[-1] = joined[-1][0], joined[-1][1] * n, joined[-1][2]
            else:
                joined.append((step, n, far))
        return joined

    @staticmethod
    def _layouts(op):
        """The layouts of a tensor that are row_major but for the two minor dimensions."""
        own = row_major(op.shape)
        return [own, *((a, b, *(d for d in own if d not in (a, b))) for a in own for b in own if a != b)]

    def _room_of_parts(self, op, layout):
        """The elements that what concatenation `op` joins takes, all laid out as `layout`: the lanes filled."""
        return sum(math.prod(x.shape) // x.shape[layout[0]] * -(-x.shape[layout[0]] // self.lanes) * self.lanes
                   for x in op.args if len(x.shape) == len(layout) and math.prod(x.shape))

    def _least_room(self, op):
        """The layout that takes the least room, row_major but for its two minor dimensions."""
        return min(self._layouts(op), key=lambda layout: self._room(op, layout))

    def _reshape_in_place(self, op):
        """The layouts of the operand and the result of reshape `op` that take the least room of those by which it moves
        nothing: row by row, the _least_room of each, or a group of dimensions, or two, the minor ones."""
        read, given, made = op.args[0], *([d for d, n in enumerate(x.shape) if n != 1] for x in (op.args[0], op))
        bounds = _factors([read.shape[d] for d in given], [op.shape[d] for d in made])
        groups = [(given[first:a][::-1], made[start:b][::-1]) for (first, start), (a, b) in zip(bounds, bounds[1:])]

        def with_minor(*minor):
            fronts = [[d for g in minor for d in groups[g][side]] for side in (0, 1)]
            return tuple((*front, *(d for d in _units_major(x.shape) if d not in front))
                         for front, x in zip(fronts, (read, op)))

        least = sorted(self._least_room(read), key=lambda d: read.shape[d] == 1)
        tries = [(_units_major(read.shape), _units_major(op.shape)), (tuple(least), self._least_room(op))]
        for g, sides in enumerate(groups):
            others = range(len(groups)) if min(map(len, sides)) < 2 else ()
            tries += [with_minor(g), *(with_minor(g, h) for h in others if h != g)]

        def cost(pair):
            return (self._cost(read, pair[0]) + self._cost(op, pair[1])) * (
                97 if self.is_a_view(op, *pair) else 100)

        return min((pair for pair in tries if self._is_in_place(op, *pair)), key=cost)

    def _set_tensor(self, op, layout, mandatory=False, by=None, first=True):
        """Lay the tensor of `op` out as `layout`, asked by op `by`, unless what it has outranks that."""
        if len(op.shape) > 1:
            self._set(self.tensors, op, (op, None), _Constraint(layout, mandatory, first, by), lambda held: (
                self._gives_way(op, layout, held, by)))

    def _set_operand(self, op, i, layout, mandatory=False, first=True):
        """Have `op` read its operand `i` in `layout`, unless what it has outranks that; propagated next, or last."""
        if len(op.args[i].shape) > 1:
            self._set(self.operands, (op, i), (op, i), _Constraint(layout, mandatory, first), lambda held: (
                self._operand_gives_way(op, i, layout, held)))

    def _set(self, constraints, key, item, new, gives_way):
        """Set the constraint of `key` to `new`, where there is none or it `gives_way`, and have `item` propagated."""
        held = constraints.get(key)
        if held is not None and constraints is self.tensors and self.joined.get(key):
            return
        if held is not None and held.layout == new.layout:
            if new.mandatory <= held.mandatory and new.first <= held.first:
                return
            new = _Constraint(new.layout, new.mandatory or held.mandatory, new.first or held.first,
                              new.set_by if new.mandatory > held.mandatory else held.set_by, held.changes)
        elif held is not None:
            if not new.mandatory and (held.changes > 2 or not gives_way(held)):
                return
            new.changes = held.changes + 1
        constraints[key] = new
        if item in self.work:
            self.work.remove(item)
        (self.work.appendleft if new.first else self.work.append)(item)

    def _gives_way(self, op, layout, held, by):
        """Whether a tensor laid out by one op is laid out anew because another, `by`, would have it so. A reshape takes
        its operand's layout over a reader's that has the same tiles, other dimensions in another order."""
        if by is not None and (by.kind == SAME or by.kind == RESHAPE and _moves_units(by)) and _is_of_a_row(op):
            return True
        if by is not None and by.kind == RESHAPE and self._cuts_over_a_unit(op, layout, held.layout):
            return True
        if by is op and op.kind == RESHAPE and layout[:2] == held.layout[:2]:
            return True
        if by is None or op.kind not in (SAME, BROADCAST, TRANSPOSE) or self._keeps(op, by) or (
                op.part == "slice" and self._never_changes(op.args[0])):
            return False
        if held.set_by is by:
            return True
        others = [user for user in op.users if user is not by]
        if others and all(self._keeps(user, op) for user in others) or any(self._keeps(x, op) for x in op.args):
            return False
        if (op.part == "pad" or op.kind == BROADCAST) and len(op.users) < 2:
            return True
        return self._saves_enough(op, op.args[0] if op.part == "slice" else op, layout, held.layout)

    def _operand_gives_way(self, op, i, layout, held):
        """Whether `op` reads its operand `i` as that is laid out anew."""
        if op.kind == SAME and _is_of_a_row(op.args[i]):
            return True
        if self._cuts_alike(op, layout, held.layout):
            return True
        if self._cuts_a_view_for_views(op):
            return not self._cuts_over_a_unit(op, layout, held.layout)
        if op.kind not in (SAME, REDUCE, TRANSPOSE) or self._keeps(op.args[i], op):
            return False
        if op.kind == REDUCE:
            return True
        others = [x for j, x in enumerate(op.args) if j != i and x.kind != BROADCAST]
        if not op.part and len(others) > 1 or sum(self._keeps(user, op) for user in op.users) > 1 or any(
                len(x.shape) > 1 and (len(x.users) > 1 or self._keeps(x, op)) for x in others):
            return False
        return self._saves_enough(op, op if op.part else op.args[i], layout, held.layout)

    @staticmethod
    def _cuts_a_view_for_views(op):
        """Whether slice `op` of a reshape is read by reshapes alone: it is cut as the reshape lies, and they turn it."""
        return (op.part == "slice" and len(op.args) == 1 and op.args[0].kind == RESHAPE and bool(op.users)
                and all(user.kind == RESHAPE for user in op.users))

    @staticmethod
    def _cuts_alike(op, one, other):
        """Whether what slice `op` cuts out of a tensor is the same in layouts `one` and `other` of that, which differ in
        a dimension it has one element of, not the one over the lanes."""
        return op.part == "slice" and len(op.args) == 1 and one[0] == other[0] and [
            d for d in one if op.shape[d] != 1] == [d for d in other if op.shape[d] != 1]

    def _cuts_over_a_unit(self, op, one, other):
        """Whether slice `op`, cut from a view for views, leaves several dimensions, ordered alike in layouts `one` and
        `other`, and one element of what either has over the lanes: XLA copies the whole for its readers, then cuts."""
        left = [[d for d in layout if op.shape[d] != 1] for layout in (one, other)]
        return self._cuts_a_view_for_views(op) and one[0] != other[0] and left[0] == left[1] and len(left[0]) > 1

    def _saves_enough(self, op, tensor, layout, held):
        """Whether `layout` takes a sixth of the room of `held` for each copy around `op` it may make."""
        copies = sum(x.kind != BROADCAST for x in op.args) - 1 + len(op.users)
        return op.kind in (SAME, BROADCAST) and self._room(tensor, held, False) >= max(
            6 * copies, 1) * self._room(tensor, layout, False)

    @staticmethod
    def _never_changes(op):
        return op.kind in (INPUT, RESHAPE, CALL) or op.part == "pad"

    def _keeps(self, op, by):
        """Whether `op` is not laid out anew for its neighbour `by`."""
        if len(op.shape) < 2 or self._never_changes(op) or by.kind in (BROADCAST, DOT, RESHAPE, SOURCE):
            return True
        if op.kind == REDUCE or op.kind == SAME and op.part in ("", "slice"):
            return any(x is not by and self._never_changes(x) for x in op.args)
        return len(op.users) > 1 if op.kind == BROADCAST else op.kind != SOURCE

    def _propagate(self):
        while self.work:
            op, i = self.work.popleft()
            if i is None:
                self._from_tensor(op, self.tensors[op].layout)
            else:
                self._from_operand(op, i, self.operands[op, i].layout)

    def _from_tensor(self, op, layout):
        """What the layout of a tensor asks of the operands of its `op` and of its readers."""
        for i, read in enumerate(op.args):
            if op.kind == BROADCAST:
                self._set_operand(op, i, tuple(op.dims.index(d) for d in layout if d in op.dims), True, first=False)
            elif op.kind == TRANSPOSE:
                self._set_operand(op, i, tuple(op.dims[d] for d in layout), True)
            elif op.kind == RESHAPE:
                if min(len(op.shape), sum(k != 1 for k in read.shape)) > 1 and (
                        asked := _reshaped(op.shape, layout, read.shape)):
                    self._set_operand(op, i, asked, first=_moves_units(op))
            elif op.kind == SAME and len(read.shape) == len(op.shape):
                made = self.tensors.get(read)
                if not made or not self._cuts_alike(op, layout, made.layout):
                    self._set_operand(op, i, layout, True)
        for user in op.users:
            for i, read in enumerate(user.args):
                if read is op:
                    self._set_operand(user, i, layout)

    def _from_operand(self, op, i, layout):
        """What the layout `op` reads its operand `i` in asks of that, of its other operands and of its result."""
        read = op.args[i]
        self._set_tensor(read, layout, by=op)
        if self.joined.get(op):
            return
        if op.kind == SAME:
            if op.part == "slice" and i and self._room(op, layout) > self._room(op, self._least_room(op)):
                return
            if op.part == "concatenate" and any(x.shape[op.axis] > read.shape[op.axis] for x in op.args):
                return
            for j, x in enumerate(op.args):
                if j != i and len(x.shape) == len(read.shape):
                    self._set_operand(op, j, layout, True)
            if len(op.shape) == len(read.shape):
                self._set_tensor(op, layout, True, op)
        elif op.kind == TRANSPOSE:
            self._set_tensor(op, tuple(op.dims.index(d) for d in layout), by=op)
        elif op.kind == REDUCE:
            left = [d for d in range(len(read.shape)) if d not in op.dims]
            self._set_tensor(op, tuple(left.index(d) for d in layout if d in left), True, op)
        elif op.kind == RESHAPE and len(op.shape) > 1 and (made := _reshaped(read.shape, layout, op.shape)):
            self._set_tensor(op, made, by=op, first=_moves_units(op))

    def _is_in_a_chain(self, op):
        """Whether a dot's result goes to one more dot alone, no reshape between: the first round leaves it to others.
        What is a result of the graph too has two users."""
        while len(op.users) == 1 and op not in self.outputs:
            op = op.users[0]
            if op.kind in (RESHAPE, DOT):
                return op.kind == DOT
        return False

    def _lay_out_dot(self, op):
        """Lay out what dot `op` makes and, where that or an operand is no matrix, what it reads: over the lanes the
        rows or the columns, over a lane's rows the other, whichever pads less. A left operand that another dot reads too
        is asked for (`shared`) once the rest is laid out, so that it is as what computes it, and the dots copy it."""
        def layout(shape, *minor):
            return (*minor, *(d for d in row_major(shape) if d not in minor))

        (left, right), at = op.args, op.dot
        over_columns = self._has_columns_over_lanes(op)
        self._set_tensor(op, layout(op.shape, *((at.column, at.row) if over_columns else (at.row, at.column))), True)
        if len(op.shape) == len(left.shape) == 2:
            return
        rows, sums, more = left.shape[at.left_row], left.shape[at.left_sum], right.shape[at.right_column]
        a, b = self._tiles(sums, rows, True), self._tiles(rows, sums, True)
        over_sums = a < b or a == b and (over_columns or self._is_before(left, at.left_row, at.left_sum))
        minor = (at.left_sum, at.left_row) if over_sums else (at.left_row, at.left_sum)
        if sum(user.kind == DOT for user in left.users) > 1:
            self.shared.append((op, layout(left.shape, *minor)))
        else:
            self._set_operand(op, 0, layout(left.shape, *minor), True)
        a, b = self._tiles(more, sums, True), self._tiles(sums, more, True)
        over_more = a < b or a == b and over_columns and self._is_before(right, at.right_sum, at.right_column)
        self._set_operand(op, 1, layout(right.shape, *(
            (at.right_column, at.right_sum) if over_more else (at.right_sum, at.right_column))), True)

    @staticmethod
    def _is_before(read, one, other):
        """Whether dimension `one` of `read` is before `other` where a dot reads it: XLA folds a transpose of an operand
        into the dot, which then reads what that transposes, but one of a repeated tensor, which it repeats turned."""
        is_folded = read.kind == TRANSPOSE and read.args[0].kind != BROADCAST
        return read.dims[one] < read.dims[other] if is_folded else one < other

    def _has_columns_over_lanes(self, op):
        """Whether the columns of dot `op`, not its rows, lie over the lanes: the order of the two that takes fewer
        tiles at the end of the ops element by element behind it; of a tie the longer columns, else what its readers
        want."""
        end = op
        while len(end.users) == 1 and end.users[0].kind == SAME and end.users[0].part in ("", "slice") and not end.part:
            end = end.users[0]
        rows, columns = end.shape[op.dot.row], end.shape[op.dot.column]
        if columns == 1 and rows == SUBLANES:
            return True
        a, b = self._tiles(columns, rows, op.bits == 16), self._tiles(rows, columns, op.bits == 16)
        if a != b:
            return a < b
        return op.shape[op.dot.column] > op.shape[op.dot.row] or self._votes_for_columns(op) >= 0

    def _tiles(self, over_lanes, over_rows, halves):
        """What the v6e's compiler takes for the room of a tile: whole tiles, or the rows of less than half a one."""
        across = -(-over_lanes // self.lanes)
        if over_rows > SUBLANES // 2:
            return GRANULES * SUBLANES * across * -(-over_rows // SUBLANES)
        return across * -(-over_rows // (2 if halves else 1))

    def _votes_for_columns(self, op):
        """What the readers of dot `op`, through ops that keep both its dimensions, make of its columns over the lanes
        (LeftDimReductions): against it a reduction of them, a reshape that splits them and leaves the rows, a part that
        takes fewer tiles with the rows over the lanes, a join along them; for it the same of its rows."""
        votes, todo, seen = 0, [(user, op, op.dot.row, op.dot.column) for user in op.users], set()
        while todo:
            user, read, row, column = todo.pop(0)
            if user in seen:
                continue
            seen.add(user)
            if user.kind == RESHAPE:
                given, made = ([d for d, n in enumerate(of.shape) if n != 1] for of in (read, user))
                bounds = _factors([read.shape[d] for d in given], [user.shape[d] for d in made])
                kept = {given[a]: made[b] for (a, b), (c, d) in zip(bounds, bounds[1:]) if c - a == d - b == 1}
                if (row in kept) != (column in kept):
                    d = row if row in kept else column
                    votes += (100 if d == column else -100) * (read.shape[d] >= self.lanes)
                row, column = kept.get(row), kept.get(column)
            elif user.kind == TRANSPOSE:
                row, column = user.dims.index(row), user.dims.index(column)
            elif user.kind == REDUCE:
                votes += (row in user.dims) - (column in user.dims)
                continue
            elif user.kind != SAME or len(user.shape) != len(read.shape):
                continue
            elif user.part:
                a = self._tiles(user.shape[row], user.shape[column], True)
                b = self._tiles(user.shape[column], user.shape[row], True)
                if a != b or user.axis in (row, column):
                    votes += (100 if a > b else -100) if a != b else 1 if user.axis == row else -1
                    continue
            if None not in (row, column):
                todo += [(after, user, row, column) for after in user.users]
        return votes
