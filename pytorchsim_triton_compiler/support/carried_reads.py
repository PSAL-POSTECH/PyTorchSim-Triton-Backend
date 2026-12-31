"""A tile a loop reads from a scratchpad argument's slot for its next trip is read by the trip that takes it: a read
ahead hides the latency of DRAM, and one from the slot is only a copy. read_where_taken rewrites the loops of a function
so; the canonicalizer drops the tiles they carried."""
from mlir.ir import InsertionPoint, IntegerAttr

from ..dialect.pytorchsim import TransferOp, effects_list, is_load, operand_number
from .ir_utils import const_int, defined_outside, is_get_global, op_of, producer, walk
from .scratchpad_arguments import is_scratchpad_access, slot_of

_FOR_INITS = 3
# arith's signed predicates: the relation, and whether its sides are swapped.
_COMPARES = {2: ("<", False), 3: ("<=", False), 4: ("<", True), 5: ("<=", True)}


def read_where_taken(func):
    """Each loop, outermost first, that carries a tile read from a slot nothing writes, where the read before the loop
    is the one a trip ends with, of the values the loop starts from."""
    read_only = _slots_only_read(func)
    for loop in [o for o in walk(func.operation) if o.name == "scf.for"] if read_only else ():
        for k in range(len(loop.results)):
            _read_in_its_trip(loop, k, read_only)


def _slots_only_read(func):
    """The symbols of the slots of `func` whose every use is a transfer that loads."""
    slots, written = set(), set()
    for o in [o for o in walk(func.operation) if is_get_global(o)]:
        slots.add(slot_of(o.results[0]))
        if not all(_is_slot_load(op_of(u.owner)) for u in o.results[0].uses):
            written.add(slot_of(o.results[0]))
    return slots - written


def _is_slot_load(o):
    return o is not None and o.name == TransferOp.OPERATION_NAME and is_scratchpad_access(o) and is_load(o.opview)


def _read_in_its_trip(loop, k, read_only):
    """The tile `loop` carries as its value `k`, read in the trip that takes it, before the first op that does."""
    block = loop.regions[0].blocks[0]
    end = op_of(list(block.operations)[-1])
    carried, first, last = block.arguments[1 + k], producer(loop.operands[_FOR_INITS + k]), producer(end.operands[k])
    if not _is_slot_load(first) or not _is_slot_load(last) or slot_of(last.operands[0]) not in read_only or \
            last.block != block or list(loop.results[k].uses):
        return
    trips = _Trips(loop, block, end)
    needed = trips.needed_by(last)
    if needed is None or not _is_same_read(first, last, trips):
        return
    uses = [(op_of(u.owner), u.operand_number) for u in carried.uses]
    if uses:
        tile = trips.build_again(last, needed, _first_of([o for o, _ in uses], block))
        for o, n in uses:
            o.operands[n] = tile
    end.operands[k] = carried
    loop.operands[_FOR_INITS + k] = first.operands[operand_number(first, "sram")]
    for read in (last, first):
        if not list(read.results[0].uses):
            read.erase()


def _is_same_read(first, last, trips):
    """Whether `first`, before the loop, reads what `last` would at the end of a trip before the first."""
    tile = operand_number(last, "sram")
    return _attributes(first) == _attributes(last) and len(first.operands) == len(last.operands) and all(
        n == tile or _expression(a) == _expression(b, trips.before_the_first)
        for n, (a, b) in enumerate(zip(first.operands, last.operands)))


def _first_of(ops, block):
    """The op the first of `ops` is, or is held by: in the block that holds them all, or in `block`."""
    if any(o.block != ops[0].block for o in ops):
        ops = [_held_in(o, block) for o in ops]
    order = [op_of(o) for o in ops[0].block.operations]
    return min(ops, key=order.index)


def _held_in(o, block):
    while o.block != block:
        o = op_of(o.parent)
    return o


class _Trips:
    """What a value made at the end of a trip of `loop` is in the terms of the next one: a value the trip yields is the
    one the loop carries then, and the loop's variable has stepped."""

    def __init__(self, loop, block, end):
        self.block, self.iv, self.step = block, block.arguments[0], const_int(loop.operands[2])
        yielded = [each for each in zip(end.operands, list(block.arguments)[1:], list(loop.operands)[_FOR_INITS:])
                   if not defined_outside(each[0], block)]
        self.next = {v: a for v, a, _ in yielded}
        self.before_the_first = {v: _expression(i) for v, _, i in yielded}
        self.before_the_first[self.iv] = _sum([(_expression(loop.operands[0]), 1)], -(self.step or 0))

    def needed_by(self, read):
        """The pure ops of the loop's block that `read` is computed by, in order; None where it needs another, or a
        value of the trip the next one does not know."""
        needed, todo = [], [v for n, v in enumerate(read.operands) if n != operand_number(read, "sram")]
        while todo:
            v = todo.pop()
            if v == self.iv and self.step is not None or v in self.next or defined_outside(v, self.block):
                continue
            o = producer(v)
            if o is None or len(o.regions) or effects_list(o) != []:
                return None
            if o not in needed:
                needed.append(o)
                todo += list(o.operands)
        order = {op_of(o): n for n, o in enumerate(self.block.operations)}
        return sorted(needed, key=order.get)

    def build_again(self, read, needed, before):
        """`read` before the op `before`, as the trip before would have made it; a compare known to hold there is so."""
        from mlir.dialects import arith
        with InsertionPoint(before):
            back = arith.ConstantOp(self.iv.type, IntegerAttr.get(self.iv.type, -self.step or 0)).result
            now, facts = {**self.next, self.iv: arith.AddIOp(self.iv, back).result}, _facts_at(before)
            for o in [*needed, producer(read.operands[operand_number(read, "sram")]), read]:
                new = op_of(o.clone(InsertionPoint(before)))
                for n, v in enumerate(list(new.operands)):
                    if v in now:
                        new.operands[n] = now[v]
                now[o.results[0]] = new.results[0]
                if o.name == "arith.cmpi" and _expression(new.results[0]) in facts:
                    held = arith.ConstantOp(new.results[0].type, IntegerAttr.get(new.results[0].type, 1)).result
                    now[o.results[0]] = held
        return now[read.results[0]]


def _facts_at(o):
    """The _expressions of the compares that hold where `o` is: each loop's variable is under its end, and the condition
    of an scf.if holds in its first region."""
    facts = set()
    while o.name != "func.func":
        block, o = o.block, op_of(o.parent)
        if o.name == "scf.for":
            facts.add(("<", _expression(block.arguments[0]), _expression(o.operands[1])))
        elif o.name == "scf.if" and block == o.regions[0].blocks[0]:
            facts.add(_expression(o.operands[0]))
    return facts


def _attributes(o):
    return sorted((name, str(a)) for name, a in o.attributes.items())


def _expression(v, known=None):
    """`v` as a value equal for two that compute the same: a sum of terms, a compare one way round, any other pure op by
    its name, attributes and operands. `known` gives those of some values."""
    if known and v in known:
        return known[v]
    c, o = const_int(v), producer(v)
    if c is not None:
        return _sum([], c)
    if o is None or len(o.regions) or len(o.results) != 1 or effects_list(o) != []:
        return _sum([(v, 1)], 0)
    terms = [_expression(x, known) for x in o.operands]
    if o.name in ("arith.addi", "arith.subi"):
        return _sum([(terms[0], 1), (terms[1], 1 if o.name == "arith.addi" else -1)], 0)
    if o.name == "arith.muli" and const_int(o.operands[1]) is not None:
        return _sum([(terms[0], const_int(o.operands[1]))], 0)
    if o.name == "arith.cmpi" and IntegerAttr(o.attributes["predicate"]).value in _COMPARES:
        relation, swapped = _COMPARES[IntegerAttr(o.attributes["predicate"]).value]
        return relation, *(reversed(terms) if swapped else terms)
    return _sum([((o.name, str(_attributes(o)), *terms), 1)], 0)


def _sum(terms, constant):
    """The sum of `terms`, (term, times) each, sums among them opened, and `constant`, as ("+", its terms, constant)."""
    times = {}
    for term, by in terms:
        inner, more = (term[1], term[2]) if isinstance(term, tuple) and term[0] == "+" else ({(term, 1)}, 0)
        constant += by * more
        for x, n in inner:
            times[x] = times.get(x, 0) + by * n
    return "+", frozenset((x, n) for x, n in times.items() if n), constant
