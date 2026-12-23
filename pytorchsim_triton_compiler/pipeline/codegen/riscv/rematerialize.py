"""Values made again at their readers instead of kept or spilled, as the reference compiler does before it stores one.
In llc's MIR after its registers are given (allocated_mir), whether llc spilled them or not:

  a scalar known to be a constant, or the address of a global plus a constant, is made at its readers by one or two
  instructions that read nothing. An unrolled block has an address an access, more than there are registers;
  a vector register group read back from its spill slot, whose value a buffer still holds (it was loaded from there or
  stored there, and nothing wrote those bytes since), is loaded from the buffer.

A store to a slot nothing reads any more goes, and so does an instruction whose result nothing reads any more. What the
registers and the slots hold is followed through one block from its start, where nothing is known. A value made again
costs instructions of its own: order_allocated takes a block so changed only where its order is then the shorter."""
import functools
import re

from .allocated_mir import MEMORY_OPERAND, REG, Instruction, registers, split

FIRST_NEW = 32
"""Registers numbered from here on are none of the core's: values made here, still to be given a register."""

_LOAD_GROUP, _STORE_GROUP = re.compile(r"^VL([1248])RE\d+_V$"), re.compile(r"^VS([1248])R_V$")
_MOVE_GROUP = re.compile(r"^VMV[1248]R_V$")
_MAKES_SCALAR = ("LUI", "AUIPC", "ADDI", "ADDIW", "ADD", "SLLI")
_HIGH = re.compile(r"^target-flags\(riscv-pcrel-hi\) (@[\w.$]+)(?: ([+-]) (\d+))?$")
_LABEL = re.compile(r"<mcsymbol ([^>]+)>")


def _signed(x, bits):
    return (x + (1 << bits - 1)) % (1 << bits) - (1 << bits - 1)


def _meet(a, b):
    """Whether the bytes `a` and `b`, (object, first, how many or None: all), have one in common."""
    return a[0] == b[0] and (a[2] is None or b[2] is None or (a[1] < b[1] + b[2] and b[1] < a[1] + a[2]))


@functools.lru_cache(1 << 16)
def _vectors(regs):
    return tuple(dict.fromkeys(r for r in regs if re.match(r"^v\d+$", r)))


@functools.lru_cache(None)
def _whole_group(op):
    """(registers a load, a store of whole registers moves, else 0; whether `op` copies such a group)."""
    load, store = _LOAD_GROUP.match(op), _STORE_GROUP.match(op)
    return int(load.group(1)) if load else 0, int(store.group(1)) if store else 0, bool(_MOVE_GROUP.match(op))


class _Reading:
    """An instruction, its operation and operands, the bytes it accesses (object, first byte, bytes) when they are all it
    accesses and known, and those bytes again as `slot` when it loads or stores a scalar of the frame. `before`: the instructions that make what it
    reads; `drops`: it only makes a scalar, and goes when nothing reads that; `reads_spill`: it takes an address in the
    spill area, and which bytes it reads is not known."""

    def __init__(self, i, vlen):
        self.i, self.before, self.reads_spill = i, [], False
        self.op, self.operands = i.op, []
        one = i.memory[0] if len(i.memory) == 1 else None
        self.place = one[1:] if one and one[1] is not None and one[3] is not None else None
        self.slot = self.place if self.place and self.place[0].startswith("%stack.") and self.op in ("LD", "SD") and (
            not i.stays) else None
        self.drops = not i.stays and (self.op in _MAKES_SCALAR or (self.op == "LD" and self.slot is not None))
        load, store, self.moves = _whole_group(self.op)
        whole = bool(self.place and not i.stays and (load or store)) and self.place[2] == (load or store) * vlen // 8
        if self.drops or self.slot or whole or self.moves:
            body = i.text.partition(" :: ")[0]
            self.operands = split(body[body.index(self.op, body.find(" = ") + 1) + len(self.op):])
        self.loads, self.stores = whole and load > 0, whole and store > 0

    def memory_operand(self):
        """Its memory operand, as a load's."""
        text = MEMORY_OPERAND.findall(self.i.text.partition(" :: ")[2])[0]
        return text.replace("store ", "load ", 1).replace(" into ", " from ", 1)


class _Known:
    """What is held at a point of a block. A scalar: (global or "", byte). A register group, and the bytes of a buffer:
    the number of the value they hold. A frame slot, by its bytes: the scalar in it."""

    def __init__(self, spill):
        self.spill, self.scalar, self.slot, self.high = spill, {}, {}, {}
        self.group, self.memory, self.values = {}, {}, 0

    def of(self, operand):
        """The value of a scalar operand, or None."""
        if re.match(r"^-?\d+$", operand):
            return "", int(operand)
        m = REG.search(operand)
        return None if not m else ("", 0) if m.group(2) == "x0" else self.scalar.get(m.group(2))

    def made(self, r):
        """The value the instruction read as `r` makes, or None."""
        if not r.drops:
            return None
        if r.op == "LD":
            return self.slot.get(r.slot)
        if r.op == "LUI":
            return ("", _signed(int(r.operands[0]) << 12, 32)) if r.operands[0].isdigit() else None
        if r.op == "AUIPC":
            m = _HIGH.match(r.operands[0])
            if m:
                self.high[_LABEL.search(r.i.text).group(1)] = m.group(1), int((m.group(2) or "") + (m.group(3) or "0"))
            return None
        if "riscv-pcrel-lo" in r.operands[1]:
            return self.high.get(_LABEL.search(r.operands[1]).group(1))
        a, b = self.of(r.operands[0]), self.of(r.operands[1])
        if a is None or b is None or (a[0] and (b[0] or r.op in ("ADDIW", "SLLI"))) or (
                b[0] and r.op != "ADD"):
            return None
        byte = a[1] << b[1] if r.op == "SLLI" else a[1] + b[1]
        if r.op == "ADDIW":
            byte = _signed(byte, 32)
        return (a[0] or b[0], byte) if _signed(byte, 32) == byte else None

    def elsewhere(self, r):
        """The bytes of a buffer that hold what `r` reads back from the spill area, or None."""
        if not (r.loads and r.place[0] == self.spill and r.place in self.memory):
            return None
        value = self.memory[r.place]
        return next((p for p, v in self.memory.items() if v == value and p[0] != self.spill), None)

    def value(self, held, key):
        """The number of the value `held` (group or memory) has at `key`; a new one when it is not known."""
        if key not in held:
            self.values += 1
            held[key] = self.values
        return held[key]

    def after(self, r, made):
        """What is held once the instruction read as `r`, whose scalar result is `made`, is done."""
        i, group = r.i, None
        to = given = _vectors(i.defs)
        if r.loads:         # the group the instruction names, whatever wider one it also states it touches
            to = _vectors(registers(REG.search(i.text).group(2)))
            group = self.value(self.memory, r.place)
        elif r.stores:
            group = self.value(self.group, _vectors(registers(REG.search(r.operands[0]).group(2))))
        elif r.moves:
            to = _vectors(registers(REG.search(i.text).group(2)))
            group = self.group.get(_vectors(registers(REG.search(r.operands[0]).group(2))))
        stored = self.of(r.operands[0]) if r.op == "SD" and r.slot else None
        for d in i.defs:
            self.scalar.pop(d, None)
        if given:
            for regs in [regs for regs in self.group if not set(given).isdisjoint(regs)]:
                del self.group[regs]
        if i.stays and re.search(r"CALL|TAIL", r.op):
            self.scalar, self.group = {}, {}
        for access in i.memory:
            if access is None or access[0]:
                self._written(*(access or (True, None, 0, None))[1:])
        if i.stays:
            self._written(None, 0, None)
        if r.stores:
            self.memory[r.place] = group
        elif group is not None:
            self.group[to] = group
        if "%stack." in i.text and r.op != "LD":
            touched = re.findall(r"%stack\.\d+", i.text)
            self.slot = {s: v for s, v in self.slot.items() if s[0] not in touched or (
                r.slot and not _meet(s, r.slot))}
            if stored is not None:
                self.slot[r.slot] = stored
        if made is not None:
            self.scalar[i.defs[0]] = made

    def _written(self, obj, at, size):
        """Bytes of `obj` written, or of an object not known: of any but the spill area, which llc alone accesses."""
        for p in list(self.memory):
            if (p[0] != self.spill if obj is None else p[0] == obj and (
                    size is None or (p[1] < at + size and at < p[1] + p[2]))):
                del self.memory[p]


class _Maker:
    """New instructions of a function, each value in a new register."""

    def __init__(self, function, vlen):
        self.function, self.vlen, self.next, self.labels = function, vlen, FIRST_NEW, 0

    def scalar(self, value):
        """(the instructions that make `value`, its register)."""
        symbol, byte = value
        reg, low = f"x{self.next}", _signed(byte, 12)
        self.next += 1
        if symbol:
            self.labels += 1
            label = f"<mcsymbol .L{self.function}_remade{self.labels}>"
            at = f" {'+' if byte > 0 else '-'} {abs(byte)}" if byte else ""
            code = [("AUIPC", f"target-flags(riscv-pcrel-hi) {symbol}{at}, pre-instr-symbol {label}", ()),
                    ("ADDI", f"${reg}, target-flags(riscv-pcrel-lo) {label}", (reg,))]
        elif low == byte:
            code = [("ADDI", f"$x0, {byte}", ())]
        else:
            code = [("LUI", f"{(byte - low >> 12) & 0xfffff}", ())]
            code += [("ADDIW", f"${reg}, {low}", (reg,))] if low else []
        return [Instruction.scalar(f"    ${reg} = {op} {of}", op, (reg,), uses) for op, of, uses in code], reg

    def load(self, r, place, operand):
        """The register group `r` loads, loaded from `place` instead."""
        code, reg = self.scalar(place[:2])
        left, wide = r.i.text.partition(" = ")[0], _LOAD_GROUP.match(r.op).group(1)
        new = _Reading(Instruction(f"{left} = VL{wide}RE8_V ${reg} :: {operand}", self.vlen), self.vlen)
        new.before = code
        return new


def _made_at_readers(instructions, maker, spill):
    """(the instructions of a block (_Reading) as they are; they again, what is known made before each that reads it: but
    for a scalar in its register since before the last instruction that stays, which is there to read at once)."""
    now, given, out, operand, recent = _Known(spill), [], [], {}, set()
    for r in (_Reading(i.copy(), maker.vlen) for i in instructions):
        given.append(r)
        made, place = now.made(r), now.elsewhere(r)
        reads = {} if r.i.stays or made is not None else {
            u: now.scalar[u] for u in dict.fromkeys(r.i.uses) if u in now.scalar and u in recent}
        r.reads_spill = r.place is None and not r.drops and any(
            now.scalar.get(u, ("",))[0] == spill for u in r.i.uses)
        now.after(r, made)
        if r.i.stays:
            recent = set()
        else:
            recent.update(r.i.defs)
        if (r.loads or r.stores) and r.place[0] != spill:
            operand[r.place] = r.memory_operand()
        if place is not None:
            r = maker.load(r, place, operand[place])
        elif reads:
            to = {}
            for u, value in reads.items():
                code, to[u] = maker.scalar(value)
                r.before += code
            r.i.rename({}, to)
        out.append(r)
    return given, out


def _read_by_something(readings, live):
    """`readings` less the instructions that only make a scalar nothing reads; `live`: the registers read after them."""
    out, live = [], set(live)
    for r in reversed(readings):
        if r.drops and live.isdisjoint(r.i.defs):
            continue
        live.difference_update(r.i.defs)
        live.update(r.i.uses)
        out.append(r)
    return out[::-1]


def _stores_read(readings, spill, after):
    """(`readings` less the stores to a slot or to the spill area that nothing reads before they are written over, the
    bytes read from there that the block has not written); `after`: the bytes read once the block is done. Bytes are
    (object, first, how many or None: all)."""
    out, live = [], set(after)
    for r in reversed(readings):
        slot = r.op == "SD" and r.slot
        if slot or (r.stores and r.place[0] == spill):
            obj, at, size = r.place
            if not any(_meet(r.place, other) for other in live):
                continue
            live = {(o, start, n) for o, start, n in live if not (
                o == obj and n is not None and at <= start and start + n <= at + size)}
        elif r.slot:
            live.add(r.slot)
        else:
            if "%stack." in r.i.text:
                live.update((o, 0, None) for o in re.findall(r"%stack\.\d+", r.i.text))
            if r.reads_spill or (spill in r.i.text and r.op != "AUIPC"):
                live.add(r.place or (spill, 0, None))
        out.append(r)
    return out[::-1], live


def rematerialize(blocks, function, vlen):
    """{block: its instructions with what need not be kept made again}, of the `blocks` ({number: (live-ins, successors,
    instructions)}) of `function` this changes; the scalars made are in registers from FIRST_NEW on. The instructions
    given are as they were, and either form of a block may stand beside either form of another."""
    spill, maker = f"@{function}.vspill", _Maker(function, vlen)        # llc's spill area of vector registers
    both = {b: _made_at_readers(ins, maker, spill) for b, (_, _, ins) in blocks.items()}
    # behind a block that has a successor, whatever any block as given reads that it has not written may be read
    entering = set().union(*(_stores_read(given, spill, ())[1] for given, _ in both.values()))
    out = {}
    for b, (_, successors, ins) in blocks.items():
        made = _read_by_something(both[b][1], set().union(*(blocks[s][0] for s in successors)))
        made = _stores_read(made, spill, entering if successors else ())[0]
        if len(made) < len(ins) or any(r.before for r in made):
            out[b] = [i for r in made for i in (*r.before, r.i)]
    return out
