"""An instruction of llc's machine IR (MIR, its text after the registers are given) and what it touches: registers,
bytes of memory, the slot it issues on. order_allocated and rematerialize read and write a function through these."""
import functools
import re

_FLAGS = r"(?:implicit-def|implicit|dead|killed|undef|renamable|def|early-clobber|internal)\s+"
REG = re.compile(rf"((?:{_FLAGS})*)\$([A-Za-z0-9_]+)")
_DEFS = re.compile(rf"^(?:{_FLAGS})*\$\w+(?:, (?:{_FLAGS})*\$\w+)*$")
_OPCODE = re.compile(r"^((?:[a-z][a-z-]* )*)([A-Z]\w*)")
_VECTOR_REG = re.compile(r"^v(\d+)(?:m(\d))?$")
MEMORY_OPERAND = re.compile(r"\((?:[^()`]|`[^`]*`|\([^()]*\))*\)")
_ACCESS = re.compile(r"^(?:dereferenceable |invariant |non-temporal )*(load|store) (?:\((<[^>]*>|\w+)\)|unknown-size)"
                     r"(?: (?:from|into) (.*))?$")

_VSET = re.compile(r"^PseudoVSET(IVLI|VLIX0X0|VLIX0|VLI)$")
_UNIT = re.compile(r"^PseudoSF_VC_(V_)?[A-Z]+(_SE)?_MF?\d$")
_LOAD_STORE = re.compile(r"^(V[LS][1248]R(E\d+)?_V|PseudoV[LS]S?E\d+_V_\w+|L[BHWD]U?|S[BHWD]|F[LS][HWD])$")
_VECTOR = re.compile(r"^(VMV[1248]R_V|PseudoV(?!SET|[LS]S?E\d|[LS](SEG|SSEG|[UO]X)|[LS]M_V|LE\d+FF)\w+)$")
_SCALAR = re.compile(r"^(ADDI?W?|SUBW?|MUL(H|HU|HSU|W)?|(DIV|REM)U?W?|ANDI?|ORI?|XORI?|S(LL|RL|RA)I?W?|SLTI?U?|LUI|AUIPC|"
                     r"F(ADD|SUB|MUL|DIV|MIN|MAX|SGNJN?X?|MADD|MSUB|NMADD|NMSUB|SQRT|CVT|EQ|LT|LE|MV|CLASS)_\w+|"
                     r"INIT_UNDEF)$")
"""The operations that touch nothing their operands do not name. One of no kind here stays in place."""

_TWO_WIDTHS = re.compile(r"^PseudoV(W|FW|NSR[AL]|NCLIP|FNCVT)")     # one side is a group twice as wide as the other
_COMPARE = re.compile(r"^PseudoVMF?(S|EQ|NE|LT|LE|GT|GE)")
_VECTOR_CLASS = (("vector_div", re.compile(r"^PseudoV(F?R?DIV|REM)")),
                 ("vector_mul", re.compile(r"^PseudoV(F?W?N?M(UL|ACC|ADD|SAC|SUB)|SMUL|FSQRT)")),
                 ("vector_reduce", re.compile(r"^PseudoVF?W?RED")),
                 ("vector_misc", re.compile(r"^(VMV\d|PseudoV(F?[WN]?CVT|[SZ]EXT|F?MV_|F?SLIDE|RGATHER|COMPRESS|ID_))")))
_SCALAR_CLASS = (("scalar_fp", re.compile(r"^F")), ("scalar_div", re.compile(r"^(DIV|REM)")),
                 ("scalar_mul", re.compile(r"^MUL")))


@functools.lru_cache(None)
def _operation(op):
    """(kind of slot, micro-ops, whether its result is its last micro-op's, latency class (scheduler.LATENCY_KEYS), known)
    of the machine operation `op`. The micro-ops are gem5's: one a register of its group; twice that between two
    widths, one more for a compare, one a pair of registers for a gather. The scheduler before llc counts one a
    register for each (Sched.micro_ops): it sees ops, not yet the instructions they become."""
    lmul = int((re.search(r"_M(\d)(?:_|$)", op) or [0, 1])[1])
    if _LOAD_STORE.match(op):
        whole = re.match(r"^V[LS](\d)R", op)
        return "load", int(whole.group(1)) if whole else lmul, False, None, True
    if _VSET.match(op):
        return "vset", 1, False, None, True
    if _VECTOR.match(op) and not _UNIT.match(op):
        whole, compare = re.match(r"^VMV(\d)R", op), _COMPARE.match(op)
        gather = "VRGATHER" in op
        n = (int(whole.group(1)) if whole else lmul * lmul if gather else 2 * lmul if _TWO_WIDTHS.match(op) else
             lmul + 1 if compare else lmul)
        cls = next((c for c, names in _VECTOR_CLASS if names.match(op)), "vector_add")
        return "valu", n, bool(compare or gather or cls == "vector_reduce"), cls, True
    scalar = _SCALAR.match(op)
    cls = next((c for c, names in _SCALAR_CLASS if scalar and names.match(op)), "scalar_int")
    return "other", 0 if op == "INIT_UNDEF" else 1, False, cls, bool(scalar or _UNIT.match(op))


@functools.lru_cache(None)
def registers(name):
    """The registers the MIR register `name` covers; x0 holds nothing."""
    out = []
    for part in name.split("_"):
        v = _VECTOR_REG.match(part)
        if v:
            out += [f"v{int(v.group(1)) + k}" for k in range(int(v.group(2) or 1))]
        elif re.match(r"^[xf]\d+$", part):
            out.append(part)
        elif part not in ("w", "h", "f", "d"):
            return (name,)
    return tuple(r for r in out if r != "x0")


def split(s):
    """`s` cut at its commas outside every bracket."""
    out, depth, start = [], 0, 0
    for k, ch in enumerate(s):
        depth += (ch in "([{<") - (ch in ")]}>")
        if ch == "," and not depth:
            out.append(s[start:k].strip())
            start = k + 1
    return out + [s[start:].strip()]


def _type_bytes(t):
    array = re.match(r"^\[(\d+) x (.*)\]$", t)
    if array:
        return int(array.group(1)) * _type_bytes(array.group(2))
    return {"half": 2, "bfloat": 2, "float": 4, "double": 8, "ptr": 8}.get(t) or int(t[1:]) // 8


@functools.lru_cache(None)
def _constant_address(e):
    """(object, byte) of a global, or of a getelementptr of constants by one index or to a packed struct's field."""
    if re.match(r"^@[\w.$]+$", e):
        return e, 0
    ty, base, *index = split(re.match(r"^(?:ptr(?: addrspace\(\d+\))? )?getelementptr[a-z ]* \((.*)\)$", e).group(1))
    obj, at = _constant_address(re.sub(r"^ptr(?: addrspace\(\d+\))? ", "", base))
    index = [int(i.split()[1]) for i in index]
    if len(index) == 1:
        return obj, at + index[0] * _type_bytes(ty)
    if len(index) == 2 and index[0] == 0 and ty.startswith("<{"):
        return obj, at + sum(map(_type_bytes, split(ty[2:-2])[:index[1]]))
    raise ValueError(e)


@functools.lru_cache(None)
def _access(operand, vlen):
    """(writes, object or None, first byte, bytes or None) of a memory operand, None where it does not say; None for
    one that is no plain access."""
    m = _ACCESS.match(operand)
    if not m:
        return None
    writes, size, at = m.group(1) == "store", None, re.sub(r", (?:align|basealign|addrspace|!\w+) .*$", "", m.group(3) or "")
    ty = re.match(r"^(?:<(vscale x )?(\d+) x )?s(\d+)>?$", m.group(2) or "")
    if ty:
        size = ((vlen // 64 if ty.group(1) else 1) * int(ty.group(2) or 1) * int(ty.group(3)) + 7) // 8
    place = re.match(r"^(.*?)(?: \+ (\d+))?$", at)
    name, offset = place.group(1), int(place.group(2) or 0)
    if name.startswith("`"):
        try:
            name, byte = _constant_address(name[1:-1])
        except (ValueError, AttributeError):
            return writes, None, 0, None
        return writes, name, offset + byte, size
    if name.startswith(("%stack.", "%fixed-stack.", "@")):
        return writes, name, offset, size
    return writes, None, 0, None


@functools.lru_cache(1 << 16)
def _operands(body):
    """(operation, what it defines, what it uses, whether one operand is several scalar registers, whether it is the
    frame's own) of an instruction's text without its memory operands."""
    left, eq, right = body.partition(" = ")
    if not (eq and _DEFS.match(left)):
        left, right = "", body
    head = _OPCODE.match(right)
    defs, uses, wide = [], [], False
    for side in (left, right):
        for flags, name in REG.findall(side):
            regs = registers(name)
            wide |= len(regs) > 1 and regs[0][0] == "x"
            if side is left or "implicit-def" in flags or re.search(r"\bdef\b", flags):
                defs += regs
            elif "undef" not in flags and name != "noreg":
                uses += regs
    return head.group(2) if head else "", tuple(defs), tuple(uses), wide, bool(head) and "frame-" in head.group(1)


@functools.lru_cache(1 << 16)
def _accesses(memory, vlen):
    """The _access of each memory operand of `memory`, the text behind an instruction's ` :: `."""
    return tuple(_access(o[1:-1], vlen) for o in MEMORY_OPERAND.findall(memory))


class Instruction:
    """A line of MIR: its operation, what it defines, uses and accesses, the kind of slot it issues on, its micro-ops and latency class
    (_operation); `pops` when its result comes from a unit; `stays` when it may not move."""
    __slots__ = ("text", "op", "defs", "uses", "memory", "kind", "micro_ops", "late", "latency_class", "pops", "stays")

    def __init__(self, line, vlen):
        self.text = re.sub(r"\bkilled ", "", line) if "killed " in line else line
        body, _, memory = self.text.strip().partition(" :: ")
        self.op, self.defs, self.uses, wide, frame = _operands(body)
        self.memory = _accesses(memory, vlen) if memory else ()
        self.kind, self.micro_ops, self.late, self.latency_class, known = _operation(self.op)
        self.pops = self.op.startswith("PseudoSF_VC_V_")
        accesses = self.kind == "load"
        if accesses and self.memory and self.memory[0] and self.memory[0][0]:
            self.kind = "store"
        self.stays = (not known or wide or None in self.memory or not bool(memory) == bool(self.memory) == accesses
                      or frame or "x2" in self.defs)

    @classmethod
    def scalar(cls, text, op, defs, uses):
        """The instruction `text`, a known scalar operation `op` that accesses no memory, of what it defines and uses."""
        new = object.__new__(cls)
        new.text, new.op, new.defs, new.uses, new.memory, new.pops, new.stays = text, op, defs, uses, (), False, False
        new.kind, new.micro_ops, new.late, new.latency_class, _ = _operation(op)
        return new

    def works(self):
        """Whether it is vector work of the program's: not a spill, a reload or an address llc added."""
        return self.kind in ("valu", "load", "store") and not any(
            obj and (obj.startswith("%stack.") or obj.endswith(".vspill")) for _, obj, _, _ in filter(None, self.memory))

    def copy(self):
        new = object.__new__(Instruction)
        new.text, new.op, new.defs, new.uses, new.memory = self.text, self.op, self.defs, self.uses, self.memory
        new.kind, new.micro_ops, new.late = self.kind, self.micro_ops, self.late
        new.latency_class, new.pops, new.stays = self.latency_class, self.pops, self.stays
        return new

    def rename(self, defs, uses):
        """Its scalar registers by other names: {register: its new name}, of what it defines and of what it uses."""
        if all(r == to for names in (defs, uses) for r, to in names.items()):
            return
        body, sep, memory = self.text.partition(" :: ")
        left = body.find(" = ")

        def other(m):
            flags, name = m.groups()
            to = defs if m.start() < left or "implicit-def" in flags else uses
            regs = registers(name)
            return f"{flags}${to[regs[0]]}{name[len(regs[0]):]}" if len(regs) == 1 and regs[0] in to else m.group(0)
        self.text = REG.sub(other, body) + sep + memory
        self.defs, self.uses = tuple(defs.get(r, r) for r in self.defs), tuple(uses.get(r, r) for r in self.uses)
