"""Whether llc's machine IR still does its work once the instructions of its runs are ordered again
(pipeline/codegen/riscv/order_allocated.py): neither llc nor its verifier compares two texts. This knows nothing of how
the order was made. It gives every result a name, made of the operation, its immediates and the names of all it read --
the bytes in memory for a load, whose data it takes for an instruction of a unit -- and asks for the same names in both
texts: of the instructions between two that nothing passes (a transfer, a wait, a tile's mark, a call, a branch), and of
the registers, the memory and the units at each such place and behind the block. Registers, stack slots, how many
registers one store or load spills and addresses made again may differ; each instruction of the text ordered has
registers its encoding allows, and finds its unit in a state that takes it, with room for what it gives, whatever way
its block is entered.

    python3 tests/runtime/order_check.py DIR ...    every *.allocated.mir below DIR, and the *.ordered.mir beside it
exit 0 iff no pair differs."""
import bisect
import functools
import glob
import os
import re
import sys
from collections import Counter, defaultdict, namedtuple
from itertools import zip_longest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched.encoding import (  # noqa: E402
    find, values_of)

_FLAGS = r"(?:(?:implicit-def|implicit|dead|killed|undef|renamable|def|early-clobber|internal) )*"
_REGISTER = re.compile(
    rf"({_FLAGS})(\$[a-z]\w*|%(?:fixed-)?stack\.\d+|%(?:\d+|[a-z]\w*)(?![\w.-]))(?::\w+)?")
_LINE = re.compile(rf"(?:((?:{_FLAGS}[$%]\w+(?::\w+)?(?:, )?)+) = )?((?:[a-z][a-z-]* )*)([A-Z]\w*)(?: |$)(.*)$")
_HIGH = re.compile(
    r"AUIPC target-flags\(riscv-pcrel-hi\) (@[\w.$]+)(?: ([+-]) (\d+))?, pre-instr-symbol <mcsymbol (\S+)>")
_LOW = re.compile(r"riscv-pcrel-lo\) <mcsymbol (\S+)>")

_SCALAR = re.compile(r"(?:ADDI?W?|SUBW?|MUL(?:H|HU|HSU|W)?|(?:DIV|REM)U?W?|ANDI?|ORI?|XORI?|S(?:LL|RL|RA)I?W?|SLTI?U?|"
                     r"LUI|AUIPC|F(?!ENCE)[A-Z]+_\w+)$")
_MOVES = re.compile(r"(?:Pseudo(?:V|SF_VC_)\w+|V[LS][1248]R\w*|VMV[1248]R_V|COPY|IMPLICIT_DEF|INIT_UNDEF|L[BHWD]U?|"
                    r"S[BHWD]|F[LS][HWD])$")
_MASK_RESULT = re.compile(r"PseudoVM(?:S[A-Z]+|F(?:EQ|NE|LT|LE|GT|GE)|N?ANDN?|N?ORN?|XN?OR|ADC|SBC|SET|CLR)_")
_MASKED = re.compile(r"_MASK(?:_TIED)?$|_V(?:V|X|I|FPR\d+)M_")  # its last vector operand is the mask of its elements
_WIDENS = re.compile(r"PseudoV(?:F?W|[SZ]EXT)")
_NO_OVERLAP = re.compile(r"PseudoV(?:RGATHER|F?SLIDEUP|F?SLIDE1UP|COMPRESS|IOTA|MS[BIO]F)")
_ONE_STEP = re.compile(r"PseudoV[LS]E\d+_V_M(F?)(\d)")
_WHOLE = re.compile(r"V[LS][1248]R")                        # it moves whole registers to or from memory
_UNIT = re.compile(r"PseudoSF_VC_(V_)?([XIFV])(V{0,2})(?:_SE)?_")
_CALLEE_SAVED = tuple(f"$x{n}" for n in (1, 2, 8, 9, *range(18, 28)))

Access = namedtuple("Access", "writes object first bytes")       # object None: not said; bytes None: not said
NOTHING = 0, 0      # what a vector register holds that nothing was written to


def _parts(s):
    """`s` cut at its commas outside every bracket."""
    out, depth, start = [], 0, 0
    for k, c in enumerate(s):
        depth += (c in "([{<") - (c in ")]}>")
        if c == "," and not depth:
            out.append(s[start:k].strip())
            start = k + 1
    return out + [s[start:].strip()]


def _type_bytes(t):
    m = re.fullmatch(r"\[(\d+) x (.+)\]", t)
    if m:
        return int(m[1]) * _type_bytes(m[2])
    return {"half": 2, "bfloat": 2, "float": 4, "double": 8, "ptr": 8}.get(t) or int(t[1:]) // 8


def _constant(e):
    """(global, byte) of an address in LLVM IR: a global, or a getelementptr to an element or a packed struct's field.
    """
    e = re.sub(r"^ptr (addrspace\(\d+\) )?", "", e)
    if e.startswith("@"):
        return e, 0
    parts = _parts(re.fullmatch(r"getelementptr [a-z ]*\((.*)\)", e)[1])
    of, index = _constant(parts[1]), [int(p.split()[1]) for p in parts[2:]]
    if len(index) == 1:
        return of[0], of[1] + index[0] * _type_bytes(parts[0])
    fields = _parts(re.fullmatch(r"<\{ (.*) \}>", parts[0])[1])
    return of[0], of[1] + sum(map(_type_bytes, fields[:index[1]]))


@functools.lru_cache(None)
def _access(said, vlen):
    """The Access a memory operand states; None for one that is no plain load or store."""
    m = re.fullmatch(
        r"\(((?:[a-z-]+ )*)(load|store) (?:\((<[^>]*>|\w+)\)|unknown-size)(?: (?:from|into) (.*))?\)", said)
    if not m or "volatile" in m[1]:
        return None
    size = re.fullmatch(r"<?(vscale x )?(?:(\d+) x )?s(\d+)>?", m[3] or "")
    many = size and (vlen // 64 if size[1] else 1) * int(size[2] or 1) * int(size[3])
    at, _, byte = (_parts(m[4] or "")[0]).partition(" + ")
    if at.startswith("`"):
        of = _constant(at.strip("`"))
    else:
        named = re.match(r"%(?:fixed-)?stack\.\d+|@\S+$", at)
        of = (named[0], 0) if named else (None, 0)
    return Access(m[2] == "store", of[0], of[1] + int(byte or 0), many and (many + 7) // 8)


@functools.lru_cache(None)
def registers(name):
    """What a register's name covers: the numbers of vector registers, or the one name."""
    parts = [re.fullmatch(r"v(\d+)(?:m([248]))?", p) for p in name[1:].split("_")]
    if name[0] == "$" and all(parts):
        return tuple(int(p[1]) + k for p in parts for k in range(int(p[2] or 1)))
    return (re.sub(r"^(\$[xf]\d+)_[whfd]$", r"\1", name),)


Operand = namedtuple("Operand", "name registers flags")


class Instruction:
    """One line of the text: its operation, `form` (the text with a mark for each register that may be another), the
    registers it reads and writes, the memory it accesses, and whether nothing may pass it."""

    def __init__(self, line, vlen):
        self.line = line.strip()
        body, _, memory = self.line.partition(" :: ")
        body = re.sub(r'&"[^"]*"', lambda m: m[0].replace("$", "~").replace("%", "~"), body)
        made, words, self.op, rest = _LINE.match(body).groups()
        self.reads, self.writes = [], []

        def mark(m, written=False):
            flags, name = m[1].split(), m[2]
            of = Operand(name, registers(name), flags)
            if name != "$sf_vcix_state":        # the units' (Units)
                (self.writes if written or {"def", "implicit-def"} & set(flags) else self.reads).append(of)
            kept = [f for f in flags if f not in ("killed", "renamable")]
            if not isinstance(of.registers[0], int):
                return " ".join(kept + ["x"])
            return " ".join(kept + ["V%d" % len(of.registers) if "renamable" in flags else name])
        made = _REGISTER.sub(lambda m: mark(m, True), made or "")
        self.form = f"{made} = {self.op} {_REGISTER.sub(mark, rest)}"
        said = _parts(memory) if memory else []
        self.memory = [_access(s, vlen) for s in said if s.startswith("(")]
        if m := _ONE_STEP.match(self.op):       # its length not said, it reaches no further than its registers
            most = vlen // 8 // int(m[2]) if m[1] else vlen // 8 * int(m[2])
            self.memory = [a._replace(bytes=most) if a and a.bytes is None else a for a in self.memory]
        self.scalar = bool(_SCALAR.match(self.op))
        self.stays = ("frame-" in words or None in self.memory or not (self.scalar or _MOVES.match(self.op)))

    @functools.cached_property
    def integers(self):
        """The integers among its operands, in the text's order."""
        return [int(p.split()[0]) for p in _parts(self.form.partition(f"{self.op} ")[2]) if re.match(r"-?\d+\b", p)]


Block = namedtuple("Block", "number head entering successors instructions")     # entering: its live-in registers


class Function:
    """The blocks of one function's body, and of its frame the spill slots only whole registers go to and come from, by
    their bytes."""

    def __init__(self, header, body, vlen):
        self.slots, self.blocks, self.width = {}, [], vlen // 8
        for entry in re.findall(r"^  - (\{ id: .*?\})", header.partition("\nstack:")[2], re.M | re.S):
            said = dict(re.findall(r"([\w-]+): ([^,\s]+)", entry))
            if said.get("type") == "spill-slot" and said["stack-id"] == "scalable-vector":
                self.slots[f"%stack.{said['id']}"] = int(said["size"]) * vlen // 64
        for line in body.splitlines():
            if m := re.match(r"  bb\.(\d+)", line):
                self.blocks.append(Block(int(m[1]), [line], set(), [], []))
            elif line.startswith("    successors:") or line.startswith("    liveins:"):
                self.blocks[-1].head.append(line)
                self.blocks[-1].entering.update(r for m in _REGISTER.finditer(line) for r in registers(m[2]))
                self.blocks[-1].successors.extend(map(int, re.findall(r"%bb\.(\d+)", line)))
            elif line.startswith("    "):
                self.blocks[-1].instructions.append(Instruction(line, vlen))
        for i in (i for b in self.blocks for i in b.instructions if not _WHOLE.match(i.op)):
            for a in filter(None, i.memory):
                self.slots.pop(a.object, None)
        self.highs = {m[4]: (m[1], int((m[2] or "") + (m[3] or "0")))
                      for b in self.blocks for i in b.instructions if (m := _HIGH.search(i.line))}
        self.constants = self._constants()

    def _constants(self):
        """Of the virtual registers written once: those that hold a number or an address, and which."""
        written = Counter(r for b in self.blocks for i in b.instructions for w in i.writes for r in w.registers)
        makers = [i for b in self.blocks for i in b.instructions
                  if i.writes and written[i.writes[0].name] == 1 and i.writes[0].name[0] == "%"]
        out, size = {}, -1
        while len(out) != size:
            size = len(out)
            for i in makers:
                held = [_known(o.registers[0]) or out.get(o.registers[0]) for o in i.reads]
                got = None if None in held else number(i, held, self.highs)
                if got and not isinstance(got[0], int):
                    out[i.writes[0].name] = got
        return out

    def _spilled(self, i, writes):
        """The (spill slot, first byte) of each register that `i` stores there, or loads."""
        return {(a.object, a.first + k) for a in i.memory if a and a.writes == writes and a.object in self.slots
                for k in range(0, a.bytes, self.width)}

    def entering(self):
        """{block: what is read in it or behind it before it is written}: registers, and those spilled."""
        reads, writes = {}, {}
        for b in self.blocks:
            r, w = reads[b.number], writes[b.number] = set(), set()
            for i in b.instructions:
                read = {x for o in i.reads if "undef" not in o.flags for x in o.registers if not _known(x)}
                r |= (read | self._spilled(i, False)) - w
                w |= {x for o in i.writes for x in o.registers} | self._spilled(i, True)
        changes = True
        while changes:
            changes = False
            for b in reversed(self.blocks):
                behind = set().union(*(reads[s] for s in b.successors)) if b.successors else set(_CALLEE_SAVED)
                new = behind - writes[b.number] - reads[b.number]
                reads[b.number] |= new
                changes |= bool(new)
        return reads


def functions(text, vlen):
    """{name: Function} of a machine IR text."""
    out = {}
    for document in re.split(r"^---.*$", text, flags=re.M):
        header, found, body = document.partition("\nbody:")
        if found:
            name = re.search(r"^name: +(\S+)", header, re.M)[1]
            out[name] = Function(header, body.partition("\n")[2].partition("\n...")[0], vlen)
    return out


def _known(r):
    """What the register x0 holds, and the address of an object of the frame; None for any other name."""
    return (None, 0) if r == "$x0" else (r, 0) if str(r).startswith(("%stack.", "%fixed-stack.")) else None


def _signed(n, bits):
    return (n + (1 << bits - 1)) % (1 << bits) - (1 << bits - 1)


def number(i, held, highs):
    """What the scalar operation `i` makes of the scalars `held`, each (what it counts from, how far), a constant's from
    None and an address's from its global or slot; None when it is not told."""
    if i.op == "COPY":
        return held[0]
    if i.op == "LUI" and len(i.integers) == 1:
        return None, _signed(i.integers[0] << 12, 32)
    if high := _HIGH.search(i.line):
        return f"above {high[4]}", 0
    if low := _LOW.search(i.line):      # of the AUIPC its label names
        return highs.get(low[1]) if held[0][0] == f"above {low[1]}" else None
    if i.op == "ADDI" and len(i.integers) == 1:
        return held[0][0], _signed(held[0][1] + i.integers[0], 64)
    if i.op == "ADD" and None in (held[0][0], held[1][0]):
        return held[1][0] if held[0][0] is None else held[0][0], _signed(held[0][1] + held[1][1], 64)
    if i.op in ("ADDIW", "SLLI") and held[0][0] is None and len(i.integers) == 1:
        a, b = held[0][1], i.integers[0]
        return None, _signed(a + b, 32) if i.op == "ADDIW" else _signed(a << b, 64)
    return None


class Memory:
    """What was stored, each object's as pieces (first byte, bytes, value, byte of the value), over what was there."""

    def __init__(self, names):
        self.names, self.before, self.objects = names, 0, {}

    def _object(self, object):
        """[the pieces' first bytes, the pieces, the value under them]."""
        return self.objects.setdefault(object, [[], {}, 0])

    def load(self, object, first, many):
        """The pieces of the bytes, and what is known of those no store wrote; all of the object for `many` None."""
        starts, pieces, under = self._object(object)
        if many is None:
            return under or ("before", self.before, object), *((a, *pieces[a]) for a in starts)
        out, at = [], first
        for a in starts[max(bisect.bisect_right(starts, first) - 1, 0):bisect.bisect_left(starts, first + many)]:
            size, value, byte = pieces[a]
            lo, hi = max(a, first), min(a + size, first + many)
            if lo < hi:
                if at < lo:
                    out.append((at - first, lo - at, under or ("before", self.before, object), at))
                out.append((lo - first, hi - lo, value, byte + lo - a))
                at = hi
        if at < first + many:
            out.append((at - first, first + many - at, under or ("before", self.before, object), at))
        return tuple(out)

    def store(self, object, first, many, value):
        starts, pieces, _ = record = self._object(object)
        if many is None:
            record[:] = [], {}, value
            return
        for a in starts[max(bisect.bisect_right(starts, first) - 1, 0):bisect.bisect_left(starts, first + many)]:
            size, of, byte = pieces[a]
            if a + size <= first:
                continue
            del pieces[a]
            starts.remove(a)
            for lo, hi in ((a, first), (first + many, a + size)):
                if lo < hi:
                    pieces[lo] = hi - lo, of, byte + lo - a
                    bisect.insort(starts, lo)
        pieces[first] = many, value, 0
        bisect.insort(starts, first)

    def all(self):
        """What it holds, as a value that two orders of independent stores share."""
        return self.before, frozenset((o, self.load(o, 0, None)) for o, (starts, _, under) in self.objects.items()
                                      if starts or under)

    def forget(self, before):
        self.before, self.objects = before, {}


class Run:
    """A block carried out on names: a register holds (a value's name, which of its registers), a scalar (what it counts
    from, how far). `stops`: at each instruction nothing passes, what was done since the one before and what holds.
    `spills`: of each register stored to a spill slot (the stops before, what it held, where); `held`: {where: what is
    held} there in front of the block. `states`: what each unit holds there; `refused`: (a unit, the first instruction
    it does not take)."""

    def __init__(self, names, function, block, units, held, states):
        self.names, self.function, self.block, self.units = names, function, block, units
        self.states, self.refused = dict(states), []
        self.registers, self.since = {}, ("entry", block.number)
        self.makes = {r for i in block.instructions for o in i.writes for r in o.registers}
        self.memory, self.slots, self.given = Memory(names), dict(held), {}
        self.empty = set()      # the registers that were loaded from a slot that held nothing
        self.done, self.said, self.stops, self.spills, self.faults = Counter(), {}, [], [], []
        for i in block.instructions:
            self._step(i)
        self._stop(None, None)

    def name(self, *what):
        return self.names.setdefault(what, len(self.names) + 1)

    def held(self, r):
        known = _known(r) or self.registers.get(r)
        if not known:       # made in another block, or not made yet
            known = None if r in self.makes else self.function.constants.get(r)
            if isinstance(r, int) and (r not in self.block.entering or self.since != ("entry", self.block.number)):
                known = NOTHING
            known = self.registers[r] = known or (self.name(self.since, r), 0)
        return known

    def _place(self, i, a, read):
        """(object, first byte) of the access: what its address says where that is known, else its memory operand."""
        scalars = [r[0] for o, r in zip(i.reads, read) if not isinstance(o.registers[0], int) and o.name[1:3] != "f"
                   and "implicit" not in o.flags]
        base = scalars[-1] if i.op in ("SB", "SH", "SW", "SD") else scalars[0]
        if _LOW.search(i.line):
            base = number(i, [base], self.function.highs) or (0, 0)
        if not isinstance(base[0], str):
            if a.object in self.function.slots:
                self.faults.append(f"the address of a spill slot is not known: {i.line}")
            return a.object, a.first
        byte = base[1] + (i.integers[0] if re.match(r"F?[LS][BHWD]U?$", i.op) and i.integers else 0)
        if a.object is not None and (a.object, a.first) != (base[0], byte):
            self.faults.append(f"the address is {base[0]} + {byte}, the memory operand's is another: {i.line}")
        return base[0], byte

    def _step(self, i):
        read = tuple("undef" if "undef" in o.flags else tuple(map(self.held, o.registers)) for o in i.reads)
        if not i.stays and (i.scalar or i.op == "COPY" and not isinstance(i.writes[0].registers[0], int)):
            made = number(i, [r[0] for r in read], self.function.highs) if "undef" not in read else None
            self.registers[i.writes[0].registers[0]] = made or (self.name(i.form, read), 0)
            return
        places = [(a, *self._place(i, a, read)) for a in i.memory if a]
        spills = bool(places) and places[0][1] in self.function.slots
        self.faults += [f"it reads {o.name}, which holds nothing: {i.line}" for o, r in zip(i.reads, read)
                        if set(r) == {NOTHING} and not (spills and self.empty.issuperset(o.registers))]
        if spills:
            self._spill(i, *places[0])
            return
        partly = i.op.endswith("_MASK") or any(a.bytes is None for a, _, _ in places)
        found = tuple(self.memory.load(o, f, a.bytes) if o else self.memory.all()
                      for a, o, f in places if not a.writes or partly or not o)
        if i.stays:
            made = self._stop(i, (i.form, read, found))
        else:
            made = self._made(i, read, found)
            self.done[made] += 1
            self.said.setdefault(made, i.line)
        for a, o, f in places:
            if a.writes and not o:
                self.memory.forget(made)
            elif a.writes:
                self.memory.store(o, f, a.bytes, made)
        n = 0
        for o in i.writes:
            for r in o.registers:
                self.registers[r] = (made, n) if isinstance(r, int) else (self.name("of", made, n), 0)
                n += 1

    def _made(self, i, read, found):
        """The name of what `i` makes of what it `read` and of the memory it `found`: for a unit's instruction, of whose
        data it takes, what it does with them, and the ones before it that the same cell of the unit was given."""
        op = self.units.of(i, self.function)
        cells = self.units.cells(op) if op else ()
        made = self.name(i.form, read, found, tuple(map(self.given.get, cells)))
        if op and op.unit in self.states:
            before, (step, self.states[op.unit]) = self.states[op.unit], self.units.step(op, self.states[op.unit], made)
            if step:
                made = self.name(made, tuple(step.get("src", ())), step.get("bind"))
            else:       # what the unit makes of it is not known
                cells = self.units.cells(op, every=True)
                made = self.name(made, tuple(map(self.given.get, cells)))
                self.refused += [(op.unit, i.line)] if before else []
        self.given.update(dict.fromkeys(cells, made))
        return made

    def _spill(self, i, a, slot, first):
        """Registers stored to a spill slot, or loaded from there: a load gives back what the registers held."""
        for k, r in enumerate((i.reads if a.writes else i.writes)[0].registers):
            at = slot, first + k * self.function.width
            if a.writes:
                self.slots[at] = self.held(r)
                self.spills.append((len(self.stops), self.held(r), at))
            else:
                self.registers[r] = self.slots.get(at, NOTHING)
                if self.registers[r] == NOTHING:
                    self.empty.add(r)

    def _stop(self, i, read):
        """What was done since the last stop and what holds at the instruction `i`, which nothing passes; its name."""
        self.stops.append((i, self.done, {"its operands": read, "the memory": self.memory.all(),
                                          "what the units were given": tuple(sorted(self.given.items()))}))
        self.done, made = Counter(), self.name("behind", self.block.number, len(self.stops))
        self.memory.forget(made)
        if i and ("csr_" in i.form or "CustomRegMask" in i.form):       # a call: what it need not save is gone
            self.registers = {r: v for r, v in self.registers.items() if r in _CALLEE_SAVED or str(r)[0] == "%"}
            self.since = made
        return made


class Op:
    """An instruction of a unit as the units' declarations read an op, its unit None where none declares it."""

    def __init__(self, unit, role, name, attributes, operands, results):
        self.unit, self.role, self.name = unit, role, name
        self.attributes, self.operands, self.results = attributes, operands, results


class _Ctx(scheduler.Ctx):
    """What a declaration asks of an Op, whose vectors are (registers, an element's bits) and its length an int."""

    def __init__(self, subtarget):
        super().__init__(None, lambda length: length, lambda: subtarget.vlen_bits, subtarget)
        self.keep_reads(True)

    def registers(self, value):
        return value[0]

    def elem_bits(self, value):
        return value[1]

    def int_attr(self, op, name):
        return op.attributes[name]


class Units:
    """The machine's units, by their declarations: whose an instruction is, and what it does to what its unit holds."""

    def __init__(self, subtarget):
        scheduler.load_units(scheduler.machine_units(subtarget.accel))
        self.vlen, self.c, self.known = subtarget.vlen_bits, _Ctx(subtarget), {}
        self.stateful = {n: u for n, u in scheduler.UNITS.items() if set(u["ops"].values()) != {"pure"}}
        self.all = {n: {c for of in (u["cells"] or {"": ("",)}).values() for c in of} for n, u in self.stateful.items()}

    def of(self, i, function):
        """`i` as an Op; None: it is none, or has no order of its own."""
        m = _UNIT.match(i.op)
        if not m:
            return None
        *_, length, width = (p for p in _parts(i.line.partition(f"{i.op} ")[2]) if not p.startswith("implicit"))
        if told := re.match(r"-?\d+", length):
            length = int(told[0])
        else:
            base, length = function.constants.get(_REGISTER.match(length)[2], (0, None))
            length = length if base is None else None
        key = i.form, length
        if key not in self.known:
            self.known[key] = self._of(m[1] or "", m[2] + m[3], i, length, 1 << int(width.split()[0]))
        return self.known[key]

    def _of(self, result, form, i, length, width):
        if length == -1:        # as many elements as its registers hold
            of = re.search(r"_M(F?)(\d)$", i.op)
            length = self.vlen // width // int(of[2]) if of[1] else self.vlen // width * int(of[2])
        fields = ["opcode", "rs2"] + ["rd"] * (not result) if len(form) == 1 else (
            ["opcode"] + ["rd"] * (not result and len(form) == 2))
        values = values_of(dict(zip(fields + ["imm"] * form.startswith("I"), i.integers)))
        read, made = ([(len(o.registers), width) for o in of if isinstance(o.registers[0], int)]
                      for of in (i.reads, i.writes))
        names = [f"vcix.{'v.' if result else ''}{form.lower()}"]
        if result and form in ("VV", "XV"):
            names.append("vcix.v.sv")
        for name in names:
            for unit, declared in scheduler.UNITS.items():
                if role := find(declared["ops"], name, values):
                    return Op(unit, role, name, values, [*read, length], made) if role != "pure" else None
        return Op(None, "", "", values, [*read, length], made)

    def cells(self, op, every=False):
        """The cells of its unit that `op` uses (scheduler.UNIT_OPTIONAL), or `every` one; every unit's for one that
        none declares."""
        own = self.stateful[op.unit]["cells"] if op.unit and not every else None
        return [("any", ""), *((unit, c) for unit in ([op.unit] if op.unit else self.stateful)
                               for c in sorted(own[op.role] if own else self.all[unit]))][bool(op.unit):]

    def step(self, op, held, token):
        """(the Step of `op`, a push called `token`, what its unit holds behind it): its state and {a resource: the
        amount}, `held` in front of it; None for both where the unit does not take it, or that is not known."""
        if not held:
            return None, None
        unit, (state, amounts) = self.stateful[op.unit], held
        try:
            step = unit["step"](op, op.role, state, token if op.role == "push" else None, self.c)
        except ValueError:      # its length is not known
            return None, None
        amounts = {r: amounts.get(r, 0) + step.get("delta", {}).get(r, 0) for r in unit["resources"](self.c, {})}
        room = {r: most[0] if isinstance(most, tuple) else most for r, most in unit["resources"](self.c, {}).items()}
        if step.get("fault") or step.get("short") or any(amounts[r] > most for r, most in room.items()):
            return None, None
        return step, (step["state"], amounts)

    def ways(self, function):
        """{a block: all that the units may hold where it is entered}, by a walk of every way through `function`."""
        at, out = {b.number: b for b in function.blocks}, {b.number: [] for b in function.blocks}
        found = [(function.blocks[0].number, {n: (u["start"](self.c), {}) for n, u in self.stateful.items()})]
        while found:
            block, states = found.pop()
            if states in out[block]:
                continue
            out[block].append(states)
            for i in at[block].instructions:
                op = self.of(i, function)
                if op and op.unit:
                    states = {**states, op.unit: self.step(op, states[op.unit], None)[1]}
            found += [(to, states) for to in at[block].successors]
        return out


def misplaced(i):
    """Why the vector registers of `i` are none its encoding allows; None when they are."""
    vectors = [o for o in i.reads if isinstance(o.registers[0], int) and "implicit" not in o.flags]
    for o in (*i.writes, *vectors):
        n = len(o.registers)
        if isinstance(o.registers[0], int) and "_" not in o.name and o.registers[0] % n:
            return f"{o.name} starts at no multiple of {n}"
    made = [o for o in i.writes if isinstance(o.registers[0], int) and "implicit-def" not in o.flags]
    if len(made) != 1 or not _MOVES.match(i.op) or i.op in ("COPY", "IMPLICIT_DEF") or i.op[0] == "V":
        return None
    to, mask = made[0], bool(_MASK_RESULT.match(i.op))
    unit, masked = _UNIT.match(i.op), bool(_MASKED.search(i.op))
    tied = len(vectors) and not (mask and not i.op.endswith("_MASK")) and not (unit and len(unit[3]) < 2)
    if tied and vectors[0].registers != to.registers:
        return f"its result {to.name} is not in the register of the operand tied to it, {vectors[0].name}"
    if "RED" in i.op:       # its result is one element, which may lie anywhere
        return None
    by = vectors[-1] if masked else None
    if by and by.registers[0] >= 16:
        return f"it reads its mask from {by.name}, past v15"
    if by and not mask and set(by.registers) & set(to.registers):
        return f"its result {to.name} holds the mask it reads"
    for o in vectors[1 if tied else 0:]:
        both = set(o.registers) & set(to.registers)
        if "undef" in o.flags or not both or o is by:
            continue
        many, of = len(to.registers), len(o.registers)
        if many == of:
            allowed = o.registers == to.registers and not _WIDENS.match(i.op)
        else:       # over the first registers of a wider operand, or with a narrower one in its last
            allowed = o.registers[0] == to.registers[0] if many < of else o.registers[-1] == to.registers[-1]
        if not allowed or "early-clobber" in to.flags or _NO_OVERLAP.match(i.op):
            return f"its result {to.name} lies over its operand {o.name}"
    return None


def _in_order(function):
    """The function's blocks, each behind one that leads to it."""
    at, seen, out = {b.number: b for b in function.blocks}, set(), []
    stack = [(function.blocks[0], iter(function.blocks[0].successors))]
    seen.add(function.blocks[0].number)
    while stack:
        block, left = stack[-1]
        to = next((s for s in left if s not in seen), None)
        if to is None:
            out.append(block.number)
            stack.pop()
        else:
            seen.add(to)
            stack.append((at[to], iter(at[to].successors)))
    return out[::-1]


def _differ(old, new):
    """What the stops of one block's two runs differ in."""
    for a, b in zip_longest(old.stops, new.stops):
        if a is None or b is None:
            yield f"{len(old.stops) - 1} instructions nothing passes became {len(new.stops) - 1}"
            return
        where = f"before {b[0].line}" if b[0] else "at the end"
        more, less = b[1] - a[1], a[1] - b[1]
        for run, of, says in ((new, more, "the text given has no such instruction"),
                              (old, less, "is gone or reads another value")):
            if of:
                yield f"{where}: {says}: {run.said[next(iter(of))]}"
        for what in a[2]:
            if a[2][what] != b[2].get(what):
                yield f"{where}: {what} differ"
        if more or less or a[2] != b[2]:
            return


def _function_differences(old, new, units):
    # where: (spill slot, first byte) of a register stored in the text given -> that of the other; None: held nothing
    names, where = {}, {}
    a_at, b_at = ({b.number: b for b in f.blocks} for f in (old, new))
    if [b.head for b in old.blocks] != [b.head for b in new.blocks]:
        yield "the blocks, their successors or their live-ins changed"
        return
    enters, enters_new, ways = old.entering(), new.entering(), units.ways(old)
    for n in _in_order(old):
        a, b = a_at[n], b_at[n]
        for i in b.instructions:
            if why := misplaced(i):
                yield f"bb.{n}: {why}: {i.line}"
        held = {at: (names.setdefault(("spilled", n, at), len(names) + 1), 0) for at in enters[n]
                if isinstance(at, tuple) and where.get(at, at)}
        found = []
        for states in ways[n]:
            one = Run(names, old, a, units, held, states)
            two = Run(names, new, b, units, {where[at]: v for at, v in held.items() if at in where}, states)
            found += [*two.faults, *_differ(one, two)]
            found += [f"the unit {unit} has no room for it there, or does not take it: {line}"
                      for unit, line in two.refused if unit not in dict(one.refused)]
        left = defaultdict(list)
        for stop, value, at in two.spills:
            left[stop, value].append(at)
        for stop, value, at in sorted(one.spills, key=lambda s: not where.get(s[2])):       # those known first
            to = left[stop, value]
            if where.get(at) in to:
                to.remove(where[at])
            elif not where.get(at):
                where[at] = to.pop(0) if to and value != NOTHING else None
        behind = set().union(*(enters_new[s] for s in b.successors)) if b.successors else set(_CALLEE_SAVED)
        for r in sorted((r for r in behind if not isinstance(r, tuple)), key=str):
            if one.held(r) != two.held(r):
                found.append(f"{r if isinstance(r, str) else f'$v{r}'} holds another value behind it")
        for at in sorted(where.keys() & set().union(*(enters[s] for s in b.successors))):
            value = one.slots.get(at, NOTHING)
            if value != NOTHING and value != two.slots.get(where[at]):
                found.append(f"what {at[0]} + {at[1]} kept for a block behind is not kept")
        for i in b.instructions:
            for x in i.memory:
                if x and x.object in new.slots and x.first + (x.bytes or 0) > new.slots[x.object]:
                    found.append(f"outside its stack object: {i.line}")
        for f in found:
            yield f"bb.{n}: {f}"


def differences(before, after, subtarget):
    """What the machine IR text `after` does otherwise than `before`, one line each; none when it does the same."""
    units, vlen = Units(subtarget), subtarget.vlen_bits
    old, new = functions(before, vlen), functions(after, vlen)
    if list(old) != list(new):
        return ["the functions differ"]
    return [f"{name}: {d}" for name in old for d in _function_differences(old[name], new[name], units)]


def main():
    from pytorchsim_triton_compiler.contract import machine
    pairs = sorted(f for d in sys.argv[1:] for f in glob.glob(os.path.join(d, "**", "*.allocated.mir"), recursive=True))
    wrong = 0
    for given in pairs:
        with open(given) as a, open(given.replace(".allocated.", ".ordered.")) as b:
            found = differences(a.read(), b.read(), machine.subtarget())
        wrong += bool(found)
        for d in found[:5]:
            print(f"{given}: {d}")
    print(f"{len(pairs) - wrong} of {len(pairs)} texts do the work of the ones they were made from")
    return 1 if wrong or not pairs else 0


if __name__ == "__main__":
    sys.exit(main())
