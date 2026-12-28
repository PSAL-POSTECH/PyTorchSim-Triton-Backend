"""What a listing does when it runs: its control flow taken, every address known, as vector operations on values with the
transfers and waits between them.

A bundle reads every register before any of its operations writes one, so registers are renamed to values and the operations
of a bundle can then be written one after another. An operation without a rule here stops the run."""
import re
import struct
from dataclasses import dataclass, field

from .scalars import HBM, Machine

LANES, SUB = 128, 8                 # a register: 8 words in each of 128 lanes
GRANULE = 32                        # bytes, of a transfer's sizes and strides


class Untranslated(Exception):
    """What in a listing has no translation."""


@dataclass
class Op:
    name: str                       # a name of RULES, or dma, wait
    dst: int = None                 # a value
    src: tuple = ()                 # values
    at: tuple = None                # (allocation, word in the lane) of vld and vst
    unit: int = 0                   # which MXU
    info: dict = field(default_factory=dict)
    bundle: int = 0
    text: str = ""


V, M, NUM = r"%v?\d+_(v\d+)", r"%vm\d+_(vm\d+)", r"(-?[\d.]+(?:e[+-]?\d+)?)"
MEM = r"\[vmem:\[(.+?)\](?: ss:\$(\d+))? sm:\$(0x\w+)\]"
VN = rf"(?:{V}|{NUM})"              # a register, or the same number in every word


def bits(x):
    """The word a number of a listing stands for: a single if it is written as one, else the bits."""
    return struct.unpack("<I", struct.pack("<f", float(x)))[0] if "." in x or "e" in x else int(x) & 0xFFFFFFFF


def memory(x, at):
    n = int(x[at + 2], 16)
    if n & (n + 1):
        raise Untranslated(f"a mask of words that do not start at the first: {x[0]}")
    return {k: v for k, v in (("stride", int(x[at + 1] or 1)), ("rows", n.bit_length())) if v != {"stride": 1, "rows": SUB}[k]}


def both(x):
    """An operation of two operands, of which one may be a number: which one, and its word."""
    return {k: bits(x[g]) for k, g in (("a", 4), ("b", 6)) if x[g]}


# (what the operation looks like, its name, which groups are the result, the sources in order, the address; unit; info)
RULES = [(re.compile(p), n, d, s, a, u, i) for p, n, d, s, a, u, i in (
    (rf"{V} = vld {MEM}", "vld", 1, (), 2, 0, lambda x: memory(x, 2)),
    (rf"%\d+ = vst {MEM} *{V}", "vst", 0, (4,), 1, 0, lambda x: memory(x, 1)),
    (rf"%\d+ = vmatprep\.(subr|mubr)\.bf16\.mxu(\d) {V}", "prep", 0, (3,), 0, 2, lambda x: {"inputs": x[1] == "mubr"}),
    (rf"%\d+ = vmatprep\.mubr\.f32\.mxu(\d) {V}", "prep", 0, (2,), 0, 1, lambda x: {"inputs": True, "f32": True}),
    (rf"%\d+ = vmatpush([12])\.bf16\.msra\.mxu(\d) {V}", "push", 0, (3,), 0, 2, lambda x: {"half": int(x[1])}),
    (rf"%\d+ = vmatpush3\.bf16\.xpose\.msra\.mxu(\d) {V}", "push", 0, (2,), 0, 1, lambda x: {"half": 3, "xpose": True}),
    (rf"%\d+ = vmatmul\.mubr\.bf16(\.vlgmr\.msra)?\.gmra\.mxu(\d) {V}", "matmul", 0, (3,), 0, 2, lambda x: {"latch": bool(x[1])}),
    (rf"%\d+ = vmatmul\.mubr\.f32(\.vlgmr\.msra)?\.gmra\.mxu(\d) {V}", "matmul", 0, (3,), 0, 2, lambda x: {"latch": bool(x[1]), "f32": True}),
    (rf"{V} = vpop\.f32\.mrf\.mxu(\d)", "pop", 1, (), 0, 2, None),
    (rf"{V} = vpack\.c\.f32\.bf16 {V}, {V}", "pack", 1, (3, 2), 0, 0, None),             # low words first
    (rf"{V} = vpack\.c\.b32\.b16 {V}, {V}", "pack16", 1, (3, 2), 0, 0, None),
    (rf"{V} = vunpack\.c\.([lu])\.bf16\.f32 {V}", "unpack", 1, (3,), 0, 0, lambda x: {"upper": x[2] == "u"}),
    (rf"{V} = vunpack\.c\.([lu])\.s16\.s32 {V}", "sext16", 1, (3,), 0, 0, lambda x: {"upper": x[2] == "u"}),
    (rf"{V} = vunpack\.c\.l\.s4\.s8 {V}", "sext4", 1, (2,), 0, 0, None),
    (rf"{V} = vunpack\.c\.0\.s8\.s32 {V}", "sext8", 1, (2,), 0, 0, None),
    (rf"{V} = vcombine\.(low|high) {V}, {V}", "combine", 1, (3, 4), 0, 0, lambda x: {"upper": x[2] == "high"}),
    (rf"{V} = vrot\.slane {V}, {V}", "rotate", 1, (2, 3), 0, 0, None),
    (rf"{V} = vadd\.f32 {V}, {V}", "add", 1, (2, 3), 0, 0, None),
    (rf"{V} = vsub\.f32 {V}, {V}", "sub", 1, (2, 3), 0, 0, None),
    (rf"{V} = vmul\.f32 {NUM}, {V}", "mul", 1, (3,), 0, 0, lambda x: {"by": float(x[2])}),
    (rf"{V} = vmax\.f32 {V}, {NUM}", "max", 1, (2,), 0, 0, lambda x: {"by": float(x[3])}),
    (rf"{V} = vmax\.f32 {V}, {V}", "max", 1, (2, 3), 0, 0, None),
    (rf"{V} = v(add|sub|mul|max)\.bf16 {VN}, {VN}", "bf16", 1, (3, 5), 0, 0, lambda x: {"do": x[2], **both(x)}),
    (rf"{V} = v(add|sub|and|shrl|shra)\.([su]\d+) {VN}, {VN}", "int", 1, (4, 6), 0, 0,
     lambda x: {"do": x[2], "width": int(x[3][1:]), **{k: bits(x[g]) for k, g in (("a", 5), ("b", 7)) if x[g]}}),
    (rf"{M} = vcmp\.(\w\w)\.s(\d+)\.totalorder {V}, {VN}", "cmp", 1, (4, 5), 0, 0,
     lambda x: {"do": x[2], "width": int(x[3]), **({"b": bits(x[6])} if x[6] else {})}),
    (rf"{M} = vnez\.u8 {V}", "nez", 1, (2,), 0, 0, None),
    (rf"{V} = vsel {M}, {VN}, {VN}", "sel", 1, (2, 3, 5), 0, 0, lambda x: {k: bits(x[g]) for k, g in (("a", 4), ("b", 6)) if x[g]}),
    (rf"{V} = vmov {NUM}", "const", 1, (), 0, 0, lambda x: {"word": bits(x[2])}),
    (rf"{V} = vstv (%\S+)", "splat", 1, (), 0, 0, lambda x: {"scalar": x[2]}),
    (rf"{V} = vlaneseq\.(b32|i\.b16|c\.b16)", "laneseq", 1, (), 0, 0, lambda x: {"of": x[2]}),
    (rf"%\d+ = vexp2\.f32 {V}", "exp_push", 0, (1,), 0, 0, None),
    (rf"%\d+ = v(exp2|rcp)\.bf16 {V}", "exp_push", 0, (2,), 0, 0, lambda x: {"do": x[1], "bf16": True}),
    (rf"{V} = vpop\.erf %\d+", "exp_pop", 1, (), 0, 0, None),
    (rf"%\d+ = v(max|add)\.xlane\.(f32|bf16)\.xlu(\d) {V}", "fold", 0, (4,), 0, 3, lambda x: {"do": x[1], "bf16": x[2] == "bf16"}),
    (rf"{V} = vpop\.xlane\.xlu(\d) %\d+", "fold_pop", 1, (), 0, 2, None),
)]
PRED = re.compile(r" ?\((!?)%p\d+_(p\d+)\),?(?= |$)")
NOT_VECTOR = ("vsyncpa", "vsyncadd", "vtrace")


def words(o):
    """The words in the lane that a load or a store touches, in the order of the register's."""
    return range(o.at[1], o.at[1] + o.info.get("stride", 1) * o.info.get("rows", SUB), o.info.get("stride", 1))


def rule(at, text):
    """(name, result register, source registers, address terms, unit, info, predicate) of a vector operation."""
    p = PRED.search(text)
    plain = re.sub(r"\s+", " ", PRED.sub("", text, count=1)) if p else text
    for pattern, name, d, s, a, u, info in RULES:
        if x := pattern.fullmatch(plain):
            return (name, x[d] if d else None, tuple(x[i] for i in s if x[i]), x[a].split(" + ") if a else None, int(x[u]) if u else 0,
                    info(x) if info else {}, p and (p[2], p[1] == "!"), text)
    raise Untranslated(f"bundle {at}: no translation of: {text}")


class Listing(Machine):
    def __init__(self, path, operands=None):
        with open(path) as fh:
            text = fh.read()
        super().__init__(text, operands)
        self.vector, scalar = [], []
        for at, label, ops in self.bundles:
            ops = [re.sub(r"\s+", " ", o) for o in ops]
            is_vector = [re.search(r"(?:^|= )(v\w*)", o) for o in ops]
            is_vector = [bool(x) and x[1] not in NOT_VECTOR for x in is_vector]
            self.vector.append([rule(at, o) for o, v in zip(ops, is_vector) if v])
            scalar.append((at, label, [o for o, v in zip(ops, is_vector) if not v and "vtrace" not in o]))
        self.bundles = scalar
        self.operand_shape = {int(i): (t, tuple(map(int, d.split(",")))) for t, d, i in
                              re.findall(r"inlined_call_operand\.hbm \[shape: (\w+)\[([\d,]+)\], index: (\d+)", text)}
        # an output that is an input's memory: {output: input}
        self.alias = {max(p): min(p) for p in (tuple(map(int, x.split(","))) for x in re.findall(r"may-alias: \{(\d+,\d+)\}", text))}
        self.names = {}

    def name(self, sym):
        if len(self.names) != len(self.sym):
            self.names = {v >> 24: k for k, v in self.sym.items()}
        return self.names[sym]

    def place(self, address):
        """(allocation, word) of a scratchpad address."""
        return self.name(address >> 24), address & 0xFFFFFF

    def step_op(self, op, writes, events):
        try:
            super().step_op(op, writes, events)
        except (TypeError, KeyError, ValueError, AttributeError, IndexError):
            raise Untranslated(f"bundle {self.at}: a scalar operation of a form not seen yet: {op}") from None
        if self.unknown:
            raise Untranslated(f"bundle {self.at}: no translation of: {op}")

    def transfer(self, e):
        """The transfer's operand, where in it, its scratchpad side, and [(count, stride in HBM, in the scratchpad)], in bytes."""
        name, granules, src, dst, flag, rest = e
        word = LANES * 4 // GRANULE                                      # of the scratchpad, over the lanes
        if name == "dma.general":
            s0, d0, n1, s1, d1, n2, s2, d2, chunk = (self.smem[rest[1] + i] for i in range(9))
            chunk *= word
        elif name in ("dma.hbm_to_vmem", "dma.vmem_to_hbm"):
            s0, d0, chunk = (rest[0], rest[1], rest[2] * word) if rest else (0, 0, granules)
            n1, s1, d1, n2, s2, d2 = 1, 0, 0, 1, 0, 0
        else:
            raise Untranslated(f"bundle {self.at}: no translation of: {name}")
        load = src >> 32 >= HBM
        if load == (dst >> 32 >= HBM):
            raise Untranslated(f"bundle {self.at}: a transfer that is not between HBM and the scratchpad")
        levels = [(granules // (chunk * n1 * n2), s0, d0), (n1, s1, d1), (n2, s2, d2)]
        far, near = (src, dst) if load else (dst, src)
        allocation, word = self.place(near >> 4)
        return Op("dma", info={"load": load, "operand": (far >> 32) - HBM, "offset": (far & 0xFFFFFFFF) * GRANULE, "at": (allocation, word),
                               "chunk": chunk * GRANULE, "flag": flag, "bytes": granules * GRANULE,
                               "levels": [(n, (s if load else d) * GRANULE, (d if load else s) * GRANULE) for n, s, d in levels]})

    def ops(self):
        """Every operation as it runs. `self.now` is the value each register holds, `self.ran` counts the bundles."""
        self.now, self.ran, n = {}, 0, 0
        steps = self.steps()
        while True:
            # the generator runs a bundle's scalars after giving its number: the vector ones read the registers before that
            pc = next(steps, None)
            if pc is None:
                return
            self.ran += 1
            writes, out = {}, []
            for name, d, s, address, unit, info, pred, text in self.vector[pc]:
                if pred and bool(self.reg[pred[0]]) == pred[1]:
                    continue
                try:
                    if "scalar" in info:
                        info = {"word": self.val(info["scalar"]) & 0xFFFFFFFF}
                    o = Op(name, None, tuple(self.now[r] for r in s), None, unit, info, pc, text)
                except KeyError as e:
                    raise Untranslated(f"bundle {pc}: {e} is read before it is written") from None
                if address:
                    o.at = self.place(sum(self.val(f"[{t}]" if t[0] == "#" else t) for t in address))
                if d:
                    n += 1
                    o.dst = writes[d] = n
                out.append(o)
            stores = {(o.at[0], w) for o in out if o.name == "vst" for w in words(o)}
            if stores and stores & {(o.at[0], w) for o in out if o.name == "vld" for w in words(o)}:
                raise Untranslated(f"bundle {pc} loads and stores one address")
            yield from out
            for e in next(steps):
                if e[0] == "dma.done.wait":
                    yield Op("wait", info={"flag": e[1]}, bundle=pc)
                elif e[0].startswith("dma"):
                    o = self.transfer(e)
                    o.bundle = pc
                    yield o
            self.now.update(writes)

    def steps(self, limit=5_000_000):
        """A bundle's number, then its events once its scalar operations have run. A taken branch lands after 4 more bundles."""
        pc, pending, n = 0, None, 0
        while pc < len(self.bundles):
            if n == limit:
                raise Untranslated(f"still running after {limit} bundles")
            yield pc
            self.at, writes, events = pc, {}, []
            for op in self.bundles[pc][2]:
                self.step_op(op, writes, events)
            for k, x in writes.items():
                if isinstance(k, tuple):
                    self.smem[k[1]] = x
                else:
                    self.reg[k] = x
            yield events
            n += 1
            for e in events:
                if e[0] == "sbr" and e[1]:
                    target = e[2]
                    if target < 0:                                       # a loop's region: its LB
                        target = max(i for i, b in enumerate(self.bundles) if b[1] == "LB" and i <= pc)
                    elif target > pc and "bundleno" in " ".join(self.bundles[pc][2]):
                        target = next(x for x in self.labels if x > pc)  # not this file's numbering: the next label
                    pending = [4, target]
            if pending:
                if not pending[0]:
                    pc, pending = pending[1], None
                    continue
                pending[0] -= 1
            pc += 1
