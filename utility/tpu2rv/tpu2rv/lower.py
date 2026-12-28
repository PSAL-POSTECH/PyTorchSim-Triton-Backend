"""Write the operations of one tile as RISC-V: vector instructions of LMUL 1 and libtpuv6e's words.

The listing's order is kept. Its 64 registers become 32, so a value whose register is taken comes back from memory: one a load
made is loaded again, any other is stored first. A load with no register free waits for its reader."""
import collections
import struct

from . import order
from .expand import E32, HALF, expand
from .trace import SUB, Untranslated, words
BYTES = 4 * SUB                     # of a register, in a lane
SPILL = "rv_spill"
# libtpuv6e's words (Coprocessor, examples/tpu/{mxu,misc,sfu}.hpp): vs2 24:20, rs1 or the field 19:15, rd 11:7
IV = lambda match, vs2, field, rd=0: match | vs2 << 20 | (field & 31) << 15 | rd << 7
BF16, INPUTS, UPPER, LATCH, XPOSE = 3, 4, 4, 4, 4
EUP, FOLD, LAST = {"exp2": 0, "rcp": 8}, {"max": 0, "add": 1}, 16
FREGS = [f"fa{i}" for i in range(8)] + [f"ft{i}" for i in range(12)]


class Homes(dict):
    """{value: where memory has it}, with the values of each allocation."""
    def __init__(self):
        self.of = collections.defaultdict(dict)

    def __setitem__(self, v, at):
        self.pop(v)
        self.of[at[0]][v] = None
        super().__setitem__(v, at)

    def pop(self, v, default=None):
        if v not in self:
            return default
        self.of[self[v][0]].pop(v)
        return super().pop(v)


class Lower:
    def __init__(self, ops, base, registers):
        self.ops, self.base, self.nreg = ops, base, registers
        masks = {o.dst for o in ops if "defines_mask" in o.info}
        self.free, self.reg, self.home, self.lines = list(range(bool(masks), registers)), {}, Homes(), []
        self.rows = {o.dst: o.info["rows"] for o in ops if o.name == "vld" and "rows" in o.info}
        self.count, self.slots, self.scalar = collections.Counter(), {}, 0
        self.uses = collections.defaultdict(collections.deque)
        for i, o in enumerate(ops):
            for v in o.src:
                self.uses[v].append(i)
        self.half, self.fconst, self.slots_used = [0, 0], {}, set()
        self.vtype, self.v0, self.direct, self.stride = E32, None, self.in_v0(masks), None
        for o in ops:                       # an instruction with a scalar has it in a register: these first
            x = o.info["f"] if "f" in o.info else number(o.info["by"]) if "by" in o.info else None
            if x is not None and self.constant(x) is None:
                raise Untranslated("more scalar constants than registers")

    def in_v0(self, masks):
        """The masks that v0 can hold from where they are made: no other is used from then until their last use."""
        used = [(i, o.src[0]) for i, o in enumerate(self.ops) if "mask" in o.info]
        made = {o.dst: i for i, o in enumerate(self.ops) if o.dst in masks}
        out, before, seen = set(), -1, collections.Counter(v for _, v in used)
        for k, (i, v) in enumerate(used):
            if k == 0 or used[k - 1][1] != v:
                run = next((n for n, (_, w) in enumerate(used[k:]) if w != v), len(used) - k)
                if run == seen[v] == len(self.uses[v]) and made.get(v, -1) > before:
                    out.add(v)
            before = i
        return out

    def set(self, vtype):
        if vtype != self.vtype:
            sew, lmul, vl, tail = self.vtype = vtype
            # the assembler has no name for Zvfbfa's vtype: altfmt, ma, ta, e16, m1
            self.put(f"vsetivli zero, {vl}, 0x1c8" + " " * 13 + "# bf16" if sew == "bf16" else f"vsetivli zero, {vl}, e{sew}, {lmul}, {tail}, ma")
            self.count["vsetivli"] += 1

    def put(self, text, why=""):
        self.lines.append(f"    {text:<34}# {why}" if why else f"    {text}")

    def word(self, w, why):
        self.put(f".word 0x{w:08x}", why)

    def address(self, at):
        """The lane's address of a word, in one of eight registers used in turn."""
        r = order.ADDRESS[self.scalar % 8]
        self.scalar += 1
        self.put(f"addi {r}, a0, {self.base[at[0]] + 4 * at[1] - 2048}") if self.base[at[0]] + 4 * at[1] < 4096 else self.put(
            f"li {r}, SPAD + {self.base[at[0]] + 4 * at[1]}")
        self.count["address"] += 1
        return r

    def next_use(self, v):
        return self.uses[v][0] if self.uses[v] else float("inf")

    def take(self, keep, only_later_than=None):
        """A register: a free one, else that of the value read last from now, one memory still has before any other. With a
        bound, None unless such a value is read after it."""
        if self.free:
            return self.free.pop(0)
        for held in (True, False):
            out = [v for v in self.reg if v not in keep and (v in self.home) == held]
            if only_later_than is not None:
                out = [v for v in out if self.next_use(v) > only_later_than] if held else []
            if out:
                v = max(out, key=self.next_use)
                if not held:
                    slot = next(i for i in range(len(self.slots) + 1) if i not in self.slots.values())
                    self.slots[v] = slot
                    self.slots_used.add(slot)
                    self.home[v] = (SPILL, slot * SUB)
                    self.put(f"vs1r.v v{self.reg[v]}, ({self.address(self.home[v])})", "kept: 32 registers")
                    self.count["spill store"] += 1
                return self.reg.pop(v)
        if only_later_than is not None:
            return None
        raise Untranslated("one operation needs more registers than there are")

    def load(self, v, r, why, kind):
        at = self.home[v]
        if at[0] == "number":
            self.set(E32)
            f = self.constant(at[1])
            self.put(f"vmv.v.i v{r}, 0" if at[1] == 0 else f"vfmv.v.f v{r}, {f}" if f else f"{self.integer(at[1])}", why)
            if at[1] and not f:
                self.put(f"vmv.v.x v{r}, {self.last}")
        elif len(at) > 2:
            self.set(E32)
            if self.stride != at[2]:
                self.stride = at[2]
                self.put(f"li a6, {4 * at[2]}")
            self.put(f"vlse32.v v{r}, ({self.address(at)}), a6", why)
        else:
            self.put(f"vl1re32.v v{r}, ({self.address(at)})", why)
        self.reg[v] = r
        self.count[kind] += 1

    def bring(self, v, keep):
        if v not in self.reg:
            again = {SPILL: "spill load", "number": "number again"}.get(self.home[v][0], "load at its reader")
            self.load(v, self.take(keep), again, again)
        return self.reg[v]

    def drop(self, v):
        if v in self.reg:
            self.free.append(self.reg.pop(v))       # the longest free is taken first: what fills it can go early
        self.home.pop(v, None)
        self.slots.pop(v, None)

    def run(self):
        for i, o in enumerate(self.ops):
            why = f"{o.bundle:#x}: {o.text}"
            if o.name == "vld":
                if not self.uses[o.dst]:
                    continue
                self.home[o.dst] = o.at + ((o.info["stride"],) if "stride" in o.info else ())
                r = self.take({o.dst}, self.next_use(o.dst))
                if r is not None:
                    self.load(o.dst, r, why, "load")
                continue
            if o.name == "const":
                if self.uses[o.dst]:
                    self.home[o.dst] = "number", o.info["word"]
                    r = self.take({o.dst}, self.next_use(o.dst))
                    if r is not None:
                        self.load(o.dst, r, why, "const")
                continue
            if o.name == "vst":             # what it overwrites may be the home of a value still to be read
                for v in [v for v in self.home.of[o.at[0]] if self.meet(v, o)]:
                    self.bring(v, set(o.src) | {v})
                    self.home.pop(v)
            keep, tie = set(o.src), o.info.get("tie")
            s = [None if v in self.direct else self.bring(v, keep) for v in o.src]
            if "mask" in o.info and self.v0 != o.src[0]:
                self.put(f"vmv1r.v v0, v{s[0]}")
                self.v0 = o.src[0]
                self.count["mask to v0"] += 1
            d = None
            if tie is not None and not (len(self.uses[o.src[tie]]) == 1 and o.src.count(o.src[tie]) == 1):
                d = self.take(keep)
                self.put(f"vmv1r.v v{d}, v{s[tie]}")
                self.count["copy"] += 1
            elif "early" in o.info:
                d = self.take(keep)
            for v in set(o.src):
                while self.uses[v] and self.uses[v][0] == i:
                    self.uses[v].popleft()
                if not self.uses[v]:
                    self.drop(v)
            if tie is not None and d is None:   # its register is free now
                d = s[tie]
                self.free.remove(d)
            if o.dst in self.direct:
                d, self.v0 = 0, o.dst
            elif o.dst is not None:
                d = self.reg[o.dst] = self.take(set()) if d is None else d
            self.emit(o, s, d, why)
            if o.dst is not None and not self.uses[o.dst]:
                self.drop(o.dst)
        return self

    def meet(self, v, o):
        """Whether a store writes a word that the home of v has."""
        at, n = self.home[v], self.rows.get(v, SUB)
        step = at[2] if len(at) > 2 else 1
        return any((w - at[1]) % step == 0 and 0 <= (w - at[1]) // step < n for w in words(o))

    def integer(self, x):
        self.last = f"a{1 + self.count['number'] % 5}"
        self.count["number"] += 1
        return f"li {self.last}, {x - (1 << 32) if x >> 31 else x}"

    def emit(self, o, s, d, why):
        n = o.name
        if n == "rv":
            keys = {"d": f"v{d}"}
            if "x" in o.info:
                self.put(self.integer(o.info["x"]))
                keys["x"] = self.last
            if "f" in o.info:
                keys["f"] = self.constant(o.info["f"])
            self.set(o.info["vtype"])
            self.put(o.info["rv"].format(*(f"v{r}" for r in s), **keys), why)
            self.count[o.info["rv"].split()[0]] += 1
            return
        if n == "vst":
            if o.info.get("rows", SUB) < SUB:
                a = self.address(o.at)
                self.set((32, "m1", o.info["rows"], "ta"))
                self.put(f"vse32.v v{s[0]}, ({a})", why)
            else:
                self.put(f"vs1r.v v{s[0]}, ({self.address(o.at)})", why)
            self.count[n] += 1
            return
        self.set((32, "m1", o.info["vl"], "ta") if "vl" in o.info else o.info.get("vtype", E32))
        if n == "lane":
            self.set((64, "m1", 4, "ta"))
            self.word(0x0000305B | d << 7, why)
        elif n == "prep":
            self.word(IV(0x2A00305B, s[0], (0 if "f32" in o.info else BF16) | (INPUTS if o.info["inputs"] else 0), o.unit), why)
        elif n == "push":
            self.word(IV(0x2600305B, s[0], BF16 | o.info["half"] << 3 | (XPOSE if "xpose" in o.info else 0), o.unit), why)
        elif n == "matmul":
            self.word(IV(0x2200305B, s[0], (0 if "f32" in o.info else BF16) | (LATCH if o.info["latch"] else 0), o.unit), why)
        elif n == "pop":                    # the listing's queue gives the lower and the upper columns in turn
            self.word(IV(0x0800305B, o.unit, UPPER if self.half[o.unit] else 0, d), why)
            self.half[o.unit] ^= 1
        elif n == "pack":
            self.word(IV(0x2800005B, s[0], s[1], d), why)
        elif n == "add":
            self.put(f"vfadd.vv v{d}, v{s[0]}, v{s[1]}", why)
        elif n == "sub":
            self.put(f"vfsub.vv v{d}, v{s[0]}, v{s[1]}", why)
        elif n == "unpack":
            self.word((0x2804B05B if o.info["upper"] else 0x2804305B) | s[0] << 20 | d << 7, why)
        elif n == "fold":
            self.word(IV(0xAA00305B, s[0], FOLD[o.info["do"]] | o.unit << 3 | LAST, s[0]), why)
        elif n == "fold_pop":
            self.word(IV(0x0400305B, o.unit, 0, d), why)
        elif n == "mul":
            self.put(f"vfmul.vf v{d}, v{s[0]}, {self.constant(number(o.info['by']))}", why)
        elif n == "max":                    # differs from vmax.f32 for a NaN only: it drops it
            self.put(f"vfmax.vf v{d}, v{s[0]}, {self.constant(number(o.info['by']))}" if "by" in o.info else f"vfmax.vv v{d}, v{s[0]}, v{s[1]}", why)
        elif n == "exp_push":
            self.word(IV(0x2E00005B, s[0], s[0], EUP[o.info.get("do", "exp2")]), why)
        elif n == "exp_pop":
            self.word(IV(0x0C00405B, 0, 0, d), why)
        else:
            raise Untranslated(f"{n} as RISC-V")
        self.count[n] += 1

    def constant(self, x):
        """The scalar register with a word as a single, or None when they are all taken."""
        if x not in self.fconst and len(self.fconst) < len(FREGS):
            self.fconst[x] = FREGS[len(self.fconst)]
        return self.fconst.get(x)


def number(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def translate(tile, machine, registers=32, by="tpu", hoist=6, exact=True, zvfbfa=False, early=0, bases=False, bf16_units=False, f32_mxu=False):
    """(assembly, C header, {what was counted}) of a tiles.Tile."""
    size, uses = collections.Counter(), collections.Counter()
    for o in tile.ops:
        if o.at:
            uses[o.at[0]] += 1
            size[o.at[0]] = max(size[o.at[0]], words(o)[-1] * 4 + 4, o.at[1] * 4 + BYTES)
    base, at = {}, 0
    for k in sorted(size, key=lambda k: (-uses[k] / size[k], k)):        # one instruction makes an address of the first 4 KB
        base[k], at = at, at + size[k]
    base[SPILL] = at
    body, planned = expand(tile.ops, exact, zvfbfa, bf16_units, f32_mxu), None
    if by == "ours":
        if any(o.name == "rv" for o in body):
            raise Untranslated("--order ours has no rule for: " + next(o.text for o in body if o.name == "rv"))
        body, planned = order.schedule(body, machine, registers)
    low = Lower(body, base, registers).run()
    if early:
        low.lines = order.reload_early(low.lines, early)
    if bases:
        low.lines = order.addresses(low.lines, min(hoist, 7))
    elif hoist:
        low.lines = order.hoist(low.lines, min(hoist, 7))
    save = [f"    {{}} {r}, {8 * i}(sp)" for i, r in enumerate(order.BASES)] if bases else []
    size = 8 * len(save)
    head = [f"    addi sp, sp, -{size}"] * bool(save) + [l.format("sd") for l in save] + ["    li a0, SPAD + 2048"]
    low.lines += [l.format("ld") for l in save] + [f"    addi sp, sp, {size}"] * bool(save)
    for x, r in low.fconst.items():
        head += [f"    li t0, 0x{x & HALF - 1:08x}", f"    fmv.{'h' if x & HALF else 'w'}.x {r}, t0"]
    text = ("# Translated from a v6e final_bundles listing. Each line's comment is its bundle and operation there.\n"
            "    .option norvc\n    .equ SPAD, 0x40000000\n    .section pytorchsim_compute_kernel, \"ax\"\n    .p2align 12\n"
            "    .globl kernel\nkernel:\n" + "\n".join(head) + "\n    vsetvli t0, zero, e32, m1, ta, ma\n"
            + "\n".join(low.lines) + "\n    ret\n")
    used = at + BYTES * (1 + max(low.slots_used, default=0))
    header = f"#define SPAD_BYTES {-(-used // 65536) * 65536}\n#define INPUTS {len(tile.reads)}\n#define OUTPUTS {len(tile.writes)}\n"
    for name, regions in (("inputs", tile.reads), ("outputs", tile.writes)):
        rows = ", ".join(f"{{{base[k] + 4 * first}, {4 * n}}}" for k, first, n in regions) or "{0, 0}"
        header += f"static const struct {{ unsigned at, bytes; }} {name}[] = {{{rows}}};\n"
    return text, header, {"operations": len(tile.ops), "planned_cycles": planned, "scratchpad_bytes_a_lane": used, "instructions": dict(low.count)}
