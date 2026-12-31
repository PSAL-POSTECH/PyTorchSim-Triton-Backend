"""The object llc made, refused when its code moves a vector element into a scalar register: the 128
lanes share one scalar register file, so the value would be lane 0's alone. Read off the ELF's
executable sections and the RVV encoding, never off the assembly text."""
import struct

from ....contract.stage_error import StageError

SHF_EXECINSTR = 0x4
SHT_SYMTAB = 2
STT_FUNC = 2
PT_LOAD = 1
ET_EXEC = 2

OP_V = 0x57
VWXUNARY0 = 0x10
"""funct6 of the OPMVV/OPFVV unary group whose results go to x or f: vmv.x.s, vcpop.m, vfirst.m and
vfmv.f.s, told apart by vs1."""
OPFVV, OPMVV = 1, 2
SCALAR_RESULT = {(OPMVV, 0x00): "vmv.x.s", (OPMVV, 0x10): "vcpop.m", (OPMVV, 0x11): "vfirst.m",
                 (OPFVV, 0x00): "vfmv.f.s"}


class LaneValueMadeScalar(StageError):
    """The kernel's code moves a vector element into a scalar register, which every lane's one
    shared scalar register file holds for lane 0 only; `moves` lists (function, offset, mnemonic)."""

    def __init__(self, stage, message, moves, **kw):
        super().__init__(stage, message, **kw)
        self.moves = moves


def refuse_lane_moves(obj, stage="codegen"):
    """Raise LaneValueMadeScalar when the object `obj` holds a vector-to-scalar move."""
    moves = vector_to_scalar_moves(obj)
    if moves:
        shown = ", ".join(f"{m} in {f}+0x{o:x}" for f, o, m in moves[:4])
        raise LaneValueMadeScalar(
            stage, f"llc moved a vector element into a scalar register {len(moves)} time(s), which "
            f"every lane's one shared scalar register file holds for lane 0 only: {shown}",
            moves, artifact=obj)


def vector_to_scalar_moves(obj):
    """(function, offset in it, mnemonic) of every instruction of `obj` that writes a vector's
    element to an x or f register."""
    got = []
    for func, off, word in instruction_words(obj):
        if word is None or word & 0x7F != OP_V or word >> 26 != VWXUNARY0:
            continue
        name = SCALAR_RESULT.get(((word >> 12) & 7, (word >> 15) & 0x1F))
        if name:
            got.append((func, off, name))
    return got


def instruction_words(obj):
    """(function, offset in it, 32-bit word or None for a 16-bit one) of every instruction in an
    executable section of the ELF64 little-endian object `obj`; the word that widens a vector instruction's
    register numbers is passed over, any other encoding over 32 bits is an error."""
    with open(obj, "rb") as f:
        data = f.read()
    sections = _sections(data)
    funcs = _functions(data, sections)
    for idx, (flags, off, size) in enumerate((s[1], s[2], s[3]) for s in sections):
        if not flags & SHF_EXECINSTR:
            continue
        starts = sorted(funcs.get(idx, []))
        pos = 0
        while pos < size:
            half = struct.unpack_from("<H", data, off + pos)[0]
            func, base = _owner(starts, pos)
            if half & 3 != 3:
                yield func, pos - base, None
                pos += 2
            elif half & 0x7F == 0x3F:   # the word in front of a vector instruction: that one is next
                pos += 4
            elif half & 0x1F == 0x1F:
                raise ValueError(f"{obj}: an instruction over 32 bits at 0x{pos:x} of section {idx}")
            else:
                yield func, pos - base, struct.unpack_from("<I", data, off + pos)[0]
                pos += 4


def elf_is_executable(elf):
    """Whether the ELF64 little-endian file `elf` is a fixed-address executable, not a position-independent one."""
    with open(elf, "rb") as f:
        data = f.read(0x12)
    return data[:4] == b"\x7fELF" and struct.unpack_from("<H", data, 0x10)[0] == ET_EXEC


def section_size(elf, name):
    """The size in the section header of the section `name` of the ELF64 little-endian file `elf`; 0 when
    it has none."""
    with open(elf, "rb") as f:
        data = f.read()
    for sec_name, _, _, size in _named_sections(data):
        if sec_name == name:
            return size
    return 0


def load_segments(elf):
    """(vaddr, memsz) of every PT_LOAD segment of the ELF64 little-endian file `elf`."""
    with open(elf, "rb") as f:
        data = f.read()
    phoff, = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    out = []
    for i in range(phnum):
        typ, _, _, vaddr, _, _, memsz, _ = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phentsize)
        if typ == PT_LOAD:
            out.append((vaddr, memsz))
    return out


def symbol_values(elf):
    """{name: value} of every defined named symbol of the ELF64 little-endian file `elf`."""
    with open(elf, "rb") as f:
        data = f.read()
    sections = _sections(data)
    out = {}
    for typ, _, off, size, link in sections:
        if typ != SHT_SYMTAB:
            continue
        strtab = sections[link][2]
        for e in range(off, off + size, 24):
            name, _, _, shndx, value = struct.unpack_from("<IBBHQ", data, e)
            if name and shndx:
                out[data[strtab + name:data.index(b"\0", strtab + name)].decode()] = value
    return out


def stack_sizes(obj):
    """The frame size in bytes of every function of the object `obj`, from the .stack_sizes section llc writes
    under --stack-size-section: (address, ULEB128 size) per function."""
    with open(obj, "rb") as f:
        data = f.read()
    sizes = []
    for name, _, off, size in _named_sections(data):
        if name != ".stack_sizes":
            continue
        at = off + 8
        while at < off + size:
            value, shift = 0, 0
            while True:
                byte = data[at]
                at += 1
                value |= (byte & 0x7F) << shift
                shift += 7
                if not byte & 0x80:
                    break
            sizes.append(value)
            at += 8
    return sizes


def _named_sections(data):
    """(name, type, offset, size) of every section header."""
    _sections(data)
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    heads = [struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)]
    strtab = heads[shstrndx][4]
    return [(data[strtab + h[0]:data.index(b"\0", strtab + h[0])].decode(), h[1], h[4], h[5]) for h in heads]


def _sections(data):
    """(type, flags, offset, size, link) of every section header."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian object")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    out = []
    for i in range(shnum):
        _, typ, flags, _, off, size, link = struct.unpack_from("<IIQQQQI", data, shoff + i * shentsize)
        out.append((typ, flags, off, size, link))
    return out


def _functions(data, sections):
    """{section index: [(offset, name)]} of every STT_FUNC symbol."""
    out = {}
    for typ, _, off, size, link in sections:
        if typ != SHT_SYMTAB:
            continue
        strtab = sections[link][2]
        for e in range(off, off + size, 24):
            name, info, _, shndx, value = struct.unpack_from("<IBBHQ", data, e)
            if info & 0xF == STT_FUNC:
                end = data.index(b"\0", strtab + name)
                out.setdefault(shndx, []).append((value, data[strtab + name:end].decode()))
    return out


def _owner(starts, pos):
    """(name, start) of the last function of `starts` beginning at or before `pos`."""
    got = ("?", 0)
    for value, name in starts:
        if value > pos:
            break
        got = (name, value)
    return got
