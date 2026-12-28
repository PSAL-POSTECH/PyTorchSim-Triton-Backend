"""Run the scalar half of a final_bundles listing: the s and p registers, scalar memory and branches. Vector operations are
left to trace.py. A copy of the group's llo_run.py (experiment/llo_tog_measured/src), its marker and count parts removed."""
import re
from collections import Counter

BUNDLE = re.compile(r"^\s*(0x[0-9a-f]+|\d+)\s+(L[HBE]|P[BF]|CT)?:?\s*(>*)\s*\{(.*?)\}[ \t]*$", re.M | re.S)
M32 = 0xFFFFFFFF
HBM = 1 << 20                       # operand i of HBM is at (HBM + i) << 32: above every allocation, each at a multiple of 1 << 24


def strip(s):
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"/\*(?:(?!/\*|\*/).)*\*/", "", s, flags=re.S)
    return s


def phys(tok):
    """'%s9368_s11' -> 's11'; '%132' -> None."""
    m = re.fullmatch(r"%[a-z]?\d+_([a-z]+\d+)", tok)
    return m.group(1) if m else None


def s32(x):
    x &= M32
    return x - (1 << 32) if x >> 31 else x


class Machine:
    def __init__(self, text, operands=None):
        self.operands = operands or {}
        self.bundles = []
        for m in BUNDLE.finditer(strip(text)):
            ops = [o.strip() for o in m.group(4).split(";;") if o.strip()]
            self.bundles.append((int(m.group(1), 0), m.group(2), ops))
        assert [b[0] for b in self.bundles] == list(range(len(self.bundles))), "bundle numbers are not 0..n-1"
        self.region = {}
        cur = None
        for line in text.splitlines():
            m = re.match(r"\s*(0x[0-9a-f]+|\d+)\s+(?:L[HBE]|P[BF]|CT)?:?\s*>*\s*\{", line)
            if m:
                cur = int(m.group(1), 0)
            for r in re.findall(r"Start(?:/End empty)? region (\d+)", line):
                self.region.setdefault(int(r), cur)
        self.labels = [i for i, b in enumerate(self.bundles) if b[1] in ("PF", "CT")]
        self.reg = Counter()
        self.sym = {}
        self.smem = {}
        self.unknown = Counter()

    def val(self, tok):
        tok = tok.strip().rstrip(",")
        if not tok.startswith("["):
            tok = tok.split(" [#")[0]
        if tok.startswith("%"):
            return self.reg[phys(tok)]
        if tok.startswith("["):  # [#allocation5], [#allocation5 + $0x1c0], [#allocation5 + %s8], [smem:[...]]
            inner = re.fullmatch(r"\[(?:smem:\[)?(.*?)\]?\]", tok).group(1)
            return sum(self.sym.setdefault(t[1:], (len(self.sym) + 1) << 24) if t.startswith("#") else self.val(t)
                       for t in inner.split(" + "))
        x = int(tok.lstrip("$"), 0)
        return x - (1 << 32) if (1 << 31) <= x < (1 << 32) else x

    def pred(self, text):
        """'(%p12820_p10)' or '(!%p9424_p6)' -> bool."""
        m = re.fullmatch(r"\((!?)(%\S+?)\)", text)
        v = bool(self.reg[phys(m.group(2))])
        return (not v) if m.group(1) else v

    def step_op(self, op, writes, events):
        m = re.fullmatch(r"(?:(%\S+) = )?([a-z][\w.]*)\s*(.*)", op, re.S)
        dst, name, rest = m.group(1), m.group(2), m.group(3).strip()
        args = [a.strip() for a in re.sub(r"\s+", " ", rest).split(", ")] if rest else []
        fam = name.split(".")[0]
        d = phys(dst) if dst else None
        v = self.val
        if args and re.fullmatch(r"\(!?%\S+?\)", args[-1]) and len(args) == 1 and " " in rest and fam == "sld":
            pass
        m2 = re.fullmatch(r"(.*\]) (\(!?%\S+?\))", rest)
        if m2 and fam in ("sld",):
            if not self.pred(m2.group(2)):
                return
            rest = m2.group(1)
        if args and re.fullmatch(r"\(!?%\S+?\)", args[0]) and fam not in ("dma", "sbr", "shalt"):
            if not self.pred(args[0]):
                return
            args = args[1:]
        if fam == "vtrace":  # a trace marker: 0xB8000000 + id opens region id, 0xC8000000 + id closes it
            events.append(("vtrace", int(args[-1], 0)))
            return
        if name[0] == "v" and fam not in ("vsyncpa", "vsyncadd"):
            if fam in ("vmatmul", "vmatpush1", "vmatpush2", "vmatprep") or (fam == "vpop" and ".mxu" in name):
                events.append((name,))
            return
        if fam in ("sphi", "int_to_ptr", "vsyncpa", "vsyncadd", "sfence", "shalt", "inlined_call_operand"):
            if fam == "inlined_call_operand" and d:
                i = int(re.search(r"index: (\d+)", rest).group(1))
                if ".hbm" in name:
                    writes[d] = (HBM + i) << 32
                elif ".vmem" in name:
                    writes[d] = (0x70 + i) << 20
                else:
                    writes[d] = self.operands[i][0] if isinstance(self.operands[i], list) else self.operands[i]
            return
        if fam == "smov":
            if args[0].startswith("("):  # smov (%p, %old), new
                p = bool(self.reg[phys(args[0].lstrip("(!"))]) ^ args[0].startswith("(!")
                writes[d] = v(args[2]) if p else self.reg[phys(args[1].rstrip(")"))]
            else:
                writes[d] = v(args[0])
        elif fam in ("sadd", "ssub", "smul", "sshll", "sshra", "sshrl", "sand", "sor", "sxor", "scalar_lea"):
            a, b = v(args[0]), v(args[1])
            if fam.startswith("ssh"):
                b &= 31
            if fam in ("sadd", "scalar_lea"):
                r = a + b
            elif fam == "ssub":
                r = a - b
            elif fam == "smul":
                r = a * b
            elif fam == "sshll":
                r = a << b
            elif fam == "sshra":
                r = a >> b
            elif fam == "sshrl":
                r = (a & M32) >> b
            else:
                r = {"sand": a & b, "sor": a | b, "sxor": a ^ b}[fam]
            writes[d] = r
        elif fam == "scmp":
            a, b = v(args[0]), v(args[1])
            writes[d] = {"ge": a >= b, "lt": a < b, "eq": a == b, "ne": a != b, "le": a <= b, "gt": a > b}[name.split(".")[1]]
        elif fam == "pmov":
            writes[d] = bool(v(args[0]))
        elif fam in ("pnand", "por", "pand", "pneg"):
            a = bool(v(args[0]))
            b = bool(v(args[1])) if len(args) > 1 else None
            writes[d] = {"pnand": lambda: not (a and b), "por": lambda: a or b, "pand": lambda: a and b, "pneg": lambda: not a}[fam]()
        elif fam == "scalar_select":
            writes[d] = v(args[1]) if v(args[0]) else v(args[2])
        elif fam == "sst":  # sst [smem:[#alloc]] %src
            ms = re.fullmatch(r"(\[.*?\]\]?)\s*(?:(\(!?%\S+?\)),)?\s*(\S+)", rest)
            if ms.group(2) and not self.pred(ms.group(2)):  # sst [smem:[#a]] (!%p), %src
                return
            writes[("smem", v(ms.group(1)))] = v(ms.group(3))
        elif fam == "sld":
            try:
                writes[d] = self.smem.get(v(rest), 0)
            except AttributeError:
                raise SystemExit("sld form: " + repr(op))
        elif fam == "dma":
            args = [a.strip() for a in re.sub(r"\s+", " ", re.sub(r"\[thread:\$\d+\]", "", rest)).strip().split(", ")]
            if args and args[0].startswith("("):
                if not self.pred(args[0]):
                    return
                args = args[1:]
            if name == "dma.hbm_to_smem":
                for i, x in enumerate(self.operands[(v(args[0]) >> 32) - HBM]):
                    writes[("smem", v(args[2]) + i)] = x
            elif name == "dma.vmem_to_smem":
                arr = self.operands[(v(args[0]) >> 24) - 0x70]
                for i, x in enumerate(arr):
                    writes[("smem", v(args[2]) + i)] = x
            elif name == "dma.done.wait":
                events.append((name, v(args[0]), v(args[1])))
            else:
                events.append((name, v(args[1]), v(args[0]), v(args[2]), v(args[3]), [v(a) for a in args[4:]]))
        elif fam == "sbr":
            m = re.match(r"\((!?%\S+)\) target (?:bundleno = (\d+)|= \$region(\d+))", rest)
            p = m.group(1)
            taken = bool(self.reg[phys(p.lstrip("!"))]) ^ p.startswith("!")
            events.append(("sbr", taken, int(m.group(2)) if m.group(2) else self.region.get(int(m.group(3)), -1)))
        else:
            self.unknown[name] += 1
