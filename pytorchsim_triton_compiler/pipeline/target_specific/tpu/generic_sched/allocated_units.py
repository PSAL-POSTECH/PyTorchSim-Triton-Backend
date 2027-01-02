"""What the declarations of the machine's units say of the instructions llc has written for them, for their order behind
its vector registers (OrderRun.cpp). Such an instruction is known by its form and its fields alone: whatever wrote it,
an op of the target's dialect or a call a kernel states, the unit whose encodings cover it takes it. What it costs and
what it stays behind depend on what its unit holds, so the declarations' state machines run over a function, in the
order given."""
import bisect
import math

from . import scheduler
from .encoding import find, values_of
from .issue_slots import ARITHMETIC
from .order import cells_of

EVERY_CHAIN = (1 << 32) - 1     # an instruction no unit declares may touch any's state
UNTIMED = ((), 1, False)        # what a unit in a state that is not known makes of one (OrderRun.h, UnitFacts)


class _Instruction:
    """An instruction as a declaration reads an op: a vector is (its registers, an element's bits), its length an int.
    """

    def __init__(self, form, fields, made, read, length, width):
        self.attributes = _values(form, fields, made)
        self.unit, self.role, self.name = _taken_by(_names(form, made), self.attributes)
        self.operands = [*((registers, width) for registers in read), length or None]
        self.results = [(registers, width) for registers in made]
        self.slots = find(scheduler.UNITS[self.unit]["slots"], self.name, self.attributes) if self.unit else None


class _Ctx(scheduler.Ctx):
    """What a declaration asks of an _Instruction."""

    def __init__(self, machine):
        super().__init__(None, lambda length: length, lambda: machine.vlen_bits, machine)
        self.keep_reads(True)
        self.unit_slots = scheduler.issue_model(machine)["unit_slots"]

    def registers(self, value):
        return value[0]

    def elem_bits(self, value):
        return value[1]

    def int_attr(self, op, name):
        return op.attributes[name]


def _names(form, made):
    """The VCIX dialect's ops an instruction of `form` may be: it calls those that make a vector of two alike."""
    return ["vcix." + form] + (["vcix.v.sv"] if made and form in ("v.vv", "v.xv") else [])


def _values(form, fields, made):
    """encoding.values_of an instruction by the integers its text gives, which stand in the order of VCIX's formats."""
    letters = form.removeprefix("v.")
    names = (["opcode"] + ["rs2"] * (len(letters) == 1) + ["rd"] * (len(letters) < 3 and not made)
             + ["imm"] * letters.startswith("i"))
    return values_of(dict(zip(names, fields, strict=True)))


def _taken_by(names, values):
    """(unit, role, name) of an instruction with these values that is one of `names`; the unit None: no unit's."""
    for name in names:
        if role := find(scheduler.ROLES, name, values):
            return *role[:2], name
        if unit := find(scheduler.PURE, name, values):
            return unit, "pure", name
    return None, None, names[0]


def facts(blocks, machine):
    """OrderRun.h's UnitFacts of each unit instruction of a function. `blocks`: (its unit instructions, the places of
    its successors) of each."""
    scheduler.load_units(scheduler.machine_units(machine.accel))
    c, known, chains, parts, out = _Ctx(machine), {}, {}, {}, []
    of_unit = {name: [[] for _ in blocks] for name in scheduler.UNITS}
    for b, (instructions, _) in enumerate(blocks):
        for told in instructions:
            i = known.get(told) or known.setdefault(told, _Instruction(*told))
            if i.unit:
                of_unit[i.unit][b].append((len(out), i))
            out.append((EVERY_CHAIN, (), (), 0, *UNTIMED))
    for name, mine in of_unit.items():
        if not any(mine):
            continue
        unit = scheduler.UNITS[name]
        room = {r: most[0] if isinstance(most, tuple) else most for r, most in unit["resources"](c, {}).items()}
        every = dict.fromkeys(cell for of in mine for _, i in of for cell in _cells(unit, i, c))
        for instructions, ways in zip(mine, _entered(unit, mine, [to for _, to in blocks], room, c)):
            walks = [_walk(unit, instructions, held, room, c)[0] for held in ways]
            for (number, i), walked in zip(instructions, zip(*walks)):
                steps, behind, takes = zip(*walked)
                out[number] = (_chains(unit, i, steps, every, chains, c), sorted(set().union(*behind)),
                               sorted(set().union(*takes)), _slots(i),
                               *(_times(unit, i, steps[0], parts, c) if steps[0] else UNTIMED))
    return out


def _slots(i):
    """The vector ALU slots `i` takes, for each register it makes, or reads where it makes none."""
    return _registers(i) if i.slots == ARITHMETIC else 0


def _registers(i):
    """Those `i` makes, or reads where it makes none."""
    return (i.results + i.operands)[0][0]


def _entered(unit, blocks, successors, room, c):
    """What `unit` may hold where each block is entered (_walk): in a loop, what its first trip finds and what its
    others do. Where a block may be entered with more than two such, it is not known."""
    entered, found = [[] for _ in blocks], [(0, (unit["start"](c), dict.fromkeys(room, 0)))]
    while found:
        b, held = found.pop()
        if held not in entered[b] and len(entered[b]) > 1:
            held = None
        if held not in entered[b]:
            entered[b].append(held)
            left = _walk(unit, [(None, i) for _, i in blocks[b]], held, room, c)[1] if successors[b] else None
            found += [(to, left) for to in successors[b]]
    return entered


def _walk(unit, instructions, held, room, c):
    """([(its Step, the numbers of those it stays behind, of the pushes among them whose data it takes)] of a block's
    instructions, each (its number, _Instruction), what `unit` holds behind them): its state and {a resource: the
    amount}, `held` in front of them. None, for a Step too: it is not known, from the first instruction on that the
    unit does not take."""
    out, pops = [], {r: ([], [0]) for r in room}       # r: the pops' numbers, and what they take together up to each
    for number, i in instructions:
        step, behind, takes = None, [], []
        if held:
            try:
                step = unit["step"](i, i.role, held[0], number if i.role == "push" else None, c)
            except ValueError:          # its length is not known
                step = {"fault": True}
            changes = step.get("delta", {})
            amounts = {r: amount + changes.get(r, 0) for r, amount in held[1].items()}
            if step.get("fault") or step.get("short") or any(amounts[r] > room[r] for r in room):
                step = None
            held = step and (step["state"], amounts)
        if step:
            behind = [push for push, _, _ in step.get("src", ()) if push is not None]
            takes = [push for push, _, share in step.get("src", ()) if push is not None and share]
            for r, by in changes.items():
                if by > 0:
                    behind += _makes_room(*pops[r], amounts[r], room[r])
                elif by < 0:
                    numbers, taken = pops[r]
                    numbers.append(number)
                    taken.append(taken[-1] - by)
        out.append((step, behind, takes))
    return out, held


def _makes_room(numbers, taken, amount, most):
    """[the last of the pops `numbers`, which take `taken` together up to each, that a push stays behind for its unit
    never to hold more than `most`], which holds `amount` with the push behind them all; []: it has room without them."""
    at = bisect.bisect_left(taken, taken[-1] + amount - most) - 1
    return [numbers[at]] if at >= 0 else []


def _cells(unit, i, c):
    """The cells of its unit that `i` uses."""
    return () if i.role == "pure" else cells_of(unit, i, i.role, c)


def _chains(unit, i, steps, every, chains, c):
    """A bit for each chain that `i` is one of, one a cell of its unit: those it uses, or `every` one the function uses
    where a Step is not known, or says that what `i` does depends on more than whose data it takes."""
    own = all(step and not step.get("limit") and step.get("bind") is None for step in steps)
    mine = _cells(unit, i, c) if own or i.role == "pure" else every
    return sum(1 << chains.setdefault((i.unit, cell), len(chains)) for cell in mine)


def _times(unit, i, step, parts, c):
    """(holds, delay, timed) of `i` by its Step; `parts`: {a part of a unit: its number}."""
    rates = unit["rates"](c) if unit["rates"] else {}
    starts = unit["starts"](i, i.role, c) if unit["starts"] else {}
    used = {rate: amount / rates[rate] for rate, amount in step.get("use", {}).items()}
    ports = step.get("port")
    taken = {**{("port", p): (step.get("interval", 0), step.get("ahead", 0))
                for p in (sorted(ports) if isinstance(ports, frozenset) else (ports,))},
             **{("rate", rate): (cycles, 0) for rate, cycles in used.items()},
             **{("start", part): held for part, held in starts.items()}}
    holds = [(parts.setdefault((i.unit, *part), len(parts)), float(cycles), ahead)
             for part, (cycles, ahead) in taken.items() if cycles or part[0] == "start"]
    if a_cycle := c.unit_slots.get(i.slots):      # which all units share
        holds.append((parts.setdefault(("slots", i.slots), len(parts)), _registers(i) / a_cycle, 0))
    delay = math.ceil(max([step.get("delay", 0), i.role != "push", *used.values()]))
    return holds, delay, all(push is not None for push, _, _ in step.get("src", ()))
