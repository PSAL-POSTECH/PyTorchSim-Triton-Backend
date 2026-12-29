"""Rewrite the TPU's operations that our core has no instruction for as ones it has, before registers are given out.

`exact`: what RISC-V needs for the same values. Otherwise each such operation is one instruction of the same unit and the same
registers, for its time only: the values are wrong, and the difference to `exact` is what the missing instructions cost.
With `zvfbfa` the core adds, subtracts, multiplies and takes the maximum of bf16 itself, 16 to a register.
An operation named "rv" is one vector instruction: info has its text, its vtype and what its result may not share."""
import collections

from .trace import SUB, Op, Untranslated, words

E32, E32TU4, BF16 = (32, "m1", SUB, "ta"), (32, "m1", 4, "tu"), ("bf16", "m1", 2 * SUB, "ta")
HALF = 1 << 32                      # marks a scalar constant that is 16 bits, not a word
VTYPE = {32: E32, 16: (16, "m1", 2 * SUB, "ta"), 8: (8, "m1", 4 * SUB, "ta")}
BF16_OP = {"add": "vfadd", "sub": "vfsub", "mul": "vfmul", "max": "vfmax"}


def splat(word, width):
    """The number that is in every element of `width` bits of a word, or None."""
    x = word & (1 << width) - 1
    return x if all(word >> k & (1 << width) - 1 == x for k in range(0, 32, width)) else None


def small(x, width):
    x -= (x >> width - 1) << width
    return x if -16 <= x < 16 else None


class Expand:
    def __init__(self, ops, exact, zvfbfa=False, bf16_units=False, f32_mxu=False):
        self.zvfbfa, self.bf16_units, self.f32_mxu = zvfbfa, bf16_units, f32_mxu
        self.exact, self.out, self.n = exact, [], 1 + max((o.dst for o in ops if o.dst is not None), default=0)
        self.numbers, self.word, self.width, self.ones, self.memory = {}, {}, {}, {}, {}
        self.index, self.nibbles, self.held, self.halfmat = {}, {}, {}, {}
        self.exp, self.folds = collections.deque(), (collections.deque(), collections.deque())
        self.quarter, push = set(), {}               # preps of weights whose push is the diagonal one
        for o in reversed(ops):
            if o.name == "push":
                push[o.unit] = "xpose" in o.info
            elif o.name == "prep" and not o.info["inputs"] and push[o.unit]:
                self.quarter.add(id(o))
        for o in ops:
            self.o = o
            getattr(self, o.name, self.same)(o)
        for u in list(self.halfmat):
            self.alone(u)

    def new(self):
        self.n += 1
        return self.n - 1

    def put(self, name, src, dst=None, unit=0, at=None, **info):
        self.out.append(Op(name, dst, tuple(src), at, unit, info, self.o.bundle, self.o.text))
        return dst

    def rv(self, text, src, dst=None, vtype=E32, **info):
        return self.put("rv", src, self.new() if dst is None else dst, rv=text, vtype=vtype, **info)

    def number(self, word):
        """A register with a word in every place: made once, made again where its register is taken."""
        if word not in self.numbers:
            self.numbers[word] = self.put("const", (), self.new(), word=word)
            self.word[self.numbers[word]] = word
        return self.numbers[word]

    def same(self, o):
        self.out.append(o)

    # memory, with what is known of a mask kept in it
    def vst(self, o):
        for w in words(o):
            self.memory.pop((o.at[0], w), None)
        if o.src[0] in self.ones:
            self.memory[o.at] = self.ones[o.src[0]]
        if not self.exact:
            o = Op("vst", None, o.src, o.at, 0, {}, o.bundle, o.text)
        self.out.append(o)

    def vld(self, o):
        if o.at in self.memory:
            self.ones[o.dst] = self.memory[o.at]
        if not self.exact:
            o = Op("vld", o.dst, (), o.at, 0, {}, o.bundle, o.text)
        self.out.append(o)

    def const(self, o):
        self.word[o.dst] = o.info["word"]
        self.put("const", (), o.dst, word=o.info["word"])
    splat = const

    def laneseq(self, o):
        lane = self.rv("vrgather.vi {d}, {0}, 0", [self.put("lane", (), self.new())], early=True)
        s = self.rv("vid.v {d}", ())
        row = self.rv("vadd.vv {d}, {0}, {1}", [self.rv(f"vsll.vi {{d}}, {{0}}, {8 if o.info['of'] == 'c.b16' else 7}", [s]), lane],
                      o.dst if o.info["of"] == "b32" else None)
        if o.info["of"] != "b32":
            up = self.rv("vadd.vx {d}, {0}, {x}", [row], x=128 if o.info["of"] == "c.b16" else 1024)
            self.rv("vor.vv {d}, {0}, {1}", [row, self.rv("vsll.vi {d}, {0}, 16", [up])], o.dst)

    # words and masks
    def int(self, o):
        w, do, src = o.info["width"], {"shrl": "srl", "shra": "sra"}.get(o.info["do"], o.info["do"]), o.src
        if len(src) == 2:
            self.rv(f"v{do}.vv {{d}}, {{0}}, {{1}}", src, o.dst, VTYPE[w])
            return
        if "a" in o.info and do not in ("add", "and"):
            raise Untranslated(f"bundle {o.bundle}: no translation of: {o.text}")
        x = splat(o.info.get("a", o.info.get("b")), w)
        if x is None:
            self.rv(f"v{do}.vv {{d}}, {{0}}, {{1}}", [src[0], self.number(o.info.get("a", o.info.get("b")))], o.dst, VTYPE[w])
        elif do in ("srl", "sra") or do == "add" and small(x, w) is not None:
            self.rv(f"v{do}.vi {{d}}, {{0}}, {small(x, w) if do == 'add' else x}", src, o.dst, VTYPE[w])
        else:
            self.rv(f"v{do}.vx {{d}}, {{0}}, {{x}}", src, o.dst, VTYPE[w], x=x)

    def cmp(self, o):
        w = self.width[o.dst] = o.info["width"]
        if "b" in o.info:
            x = splat(o.info["b"], w)
            if o.info["do"] not in ("ne", "eq") or x is None or small(x, w) is None:
                raise Untranslated(f"bundle {o.bundle}: no translation of: {o.text}")
            self.rv(f"vms{o.info['do']}.vi {{d}}, {{0}}, {small(x, w)}", o.src, o.dst, VTYPE[w], defines_mask=True)
        else:
            a, b = o.src
            text, src = {"lt": ("vmslt", (a, b)), "gt": ("vmslt", (b, a)), "le": ("vmsle", (a, b)), "ge": ("vmsle", (b, a)),
                         "eq": ("vmseq", (a, b)), "ne": ("vmsne", (a, b))}[o.info["do"]]
            self.rv(text + ".vv {d}, {0}, {1}", src, o.dst, VTYPE[w], defines_mask=True)

    def nez(self, o):
        w = self.width[o.dst] = self.ones.get(o.src[0], 8)
        self.rv("vmsne.vi {d}, {0}, 0", o.src, o.dst, VTYPE[w], defines_mask=True)

    def sel(self, o):
        src = list(o.src)
        mask = src.pop(0)
        w = self.width[mask]
        a = src.pop(0) if "a" not in o.info else None
        b = src.pop(0) if "b" not in o.info else self.number(o.info["b"])
        if a is None and o.info["a"] == 0xFFFFFFFF and self.word.get(b) == 0:
            self.ones[o.dst] = w
        x = splat(o.info["a"], w) if a is None else None
        if a is None and x is None:
            a = self.number(o.info["a"])
        if a is not None:
            self.rv("vmerge.vvm {d}, {1}, {2}, v0", [mask, b, a], o.dst, VTYPE[w], mask=True)
        elif small(x, w) is not None:
            self.rv(f"vmerge.vim {{d}}, {{1}}, {small(x, w)}, v0", [mask, b], o.dst, VTYPE[w], mask=True)
        else:
            self.rv("vmerge.vxm {d}, {1}, {x}, v0", [mask, b], o.dst, VTYPE[w], mask=True, x=x)

    # places in the lane
    def rotate(self, o):
        v, n = o.src
        if n not in self.index:
            self.index[n] = self.rv("vand.vi {d}, {0}, 7", [self.rv("vadd.vv {d}, {0}, {1}", [n, self.rv("vid.v {d}", ())])])
        self.rv("vrgather.vv {d}, {0}, {1}", [v, self.index[n]], o.dst, early=True)

    def combine(self, o):
        if not self.exact:
            self.rv("vrgather.vv {d}, {0}, {1}", o.src, o.dst, early=True)
        elif o.info["upper"]:
            self.rv("vslidedown.vi {d}, {0}, 4", o.src, o.dst, E32TU4, tie=1)
        else:
            self.rv("vslideup.vi {d}, {1}, 4", o.src, o.dst, tie=0)

    def pack16(self, o):
        if not self.exact:
            self.put("pack", o.src, o.dst)
            return
        half = (16, "mf2", SUB, "ta")
        lo, hi = (self.rv("vnsrl.wi {d}, {0}, 0", [v], None, half) for v in o.src)
        self.rv("vslideup.vi {d}, {1}, 4", [lo, hi], o.dst, tie=0)

    def sext16(self, o):
        v = o.src[0]
        if o.info["upper"] and self.exact:
            v = self.rv("vslidedown.vi {d}, {0}, 4", [v])
        self.rv("vsext.vf2 {d}, {0}", [v], o.dst, early=True)

    def sext4(self, o):
        self.nibbles[o.dst] = o.src[0]

    def sext8(self, o):                         # of a word's nibbles: one in each word of the register
        if o.src[0] not in self.nibbles:
            raise Untranslated(f"bundle {o.bundle}: no translation of: {o.text}")
        all_ = self.rv("vrgather.vi {d}, {0}, 0", [self.nibbles[o.src[0]]], early=True)
        up = self.rv("vsll.vi {d}, {0}, 2", [self.rv("vid.v {d}", ())])
        self.rv("vsra.vi {d}, {0}, 28", [self.rv("vsll.vi {d}, {0}, 28", [self.rv("vsrl.vv {d}, {0}, {1}", [all_, up])])], o.dst)

    # bf16: no arithmetic of it in the vector unit
    def halves(self, v):
        return [self.put("unpack", [v], self.new(), upper=u) for u in (False, True)]

    def bf16(self, o):
        f, k = BF16_OP[o.info["do"]], next((k for k in "ab" if k in o.info), None)
        x = None if k is None else splat(o.info[k], 16)
        if k is not None and (x is None or o.info["do"] == "sub"):
            raise Untranslated(f"bundle {o.bundle}: no translation of: {o.text}")
        def one(src, dst=None):
            vtype, scalar = (BF16, None if x is None else x | HALF) if self.zvfbfa else (E32, None if x is None else x << 16)
            return self.rv(f"{f}.vv {{d}}, {{0}}, {{1}}", src, dst, vtype) if k is None else self.rv(f"{f}.vf {{d}}, {{0}}, {{f}}", src, dst, vtype, f=scalar)
        if self.zvfbfa or not self.exact:
            one(o.src, o.dst)
        else:
            self.put("pack", [one(s) for s in zip(*map(self.halves, o.src))], o.dst)

    def whole(self, bf16):
        """The vtype of a register of bf16 that the exponential unit or a lane sum takes or gives as it is."""
        return {"vtype": BF16 if self.zvfbfa else (16, "m1", 2 * SUB, "ta")} if bf16 and self.exact and self.bf16_units else {}

    def exp_push(self, o):
        wide = "bf16" in o.info and self.exact and not self.bf16_units
        self.exp.append((wide, self.whole("bf16" in o.info)))
        for v in self.halves(o.src[0]) if wide else o.src:
            self.put("exp_push", [v], do=o.info.get("do", "exp2"), **self.exp[-1][1])

    def exp_pop(self, o):
        wide, whole = self.exp.popleft()
        if wide:
            self.put("pack", [self.put("exp_pop", (), self.new()) for _ in range(2)], o.dst)
        elif whole:
            self.put("exp_pop", (), o.dst, **whole)
        else:
            self.same(o)

    def fold(self, o):
        wide = o.info["bf16"] and self.exact and not self.bf16_units
        self.folds[o.unit].append((wide, self.whole(o.info["bf16"])))
        for v in self.halves(o.src[0]) if wide else o.src:
            self.put("fold", [v], None, o.unit, do=o.info["do"], **self.folds[o.unit][-1][1])

    def fold_pop(self, o):
        wide, whole = self.folds[o.unit].popleft()
        if wide:
            self.put("pack", [self.put("fold_pop", (), self.new(), o.unit) for _ in range(2)], o.dst)
        elif whole:
            self.put("fold_pop", (), o.dst, o.unit, **whole)
        else:
            self.same(o)

    # the matrix unit: no f32 operand, so two of 8 rows go as one of 16 in bf16; no weights in two quarters at once
    def prep(self, o):
        if "f32" in o.info and not self.f32_mxu or id(o) in self.quarter:
            self.held[o.unit, o.info["inputs"]] = o
        else:
            if o.info["inputs"] and o.unit in self.halfmat:
                self.alone(o.unit)
            self.same(o)

    def push(self, o):
        if o.unit in self.halfmat:
            self.alone(o.unit) if self.halfmat[o.unit][0].info["latch"] else None
        prep = lambda v: self.put("prep", [v], None, o.unit, inputs=False)
        if "xpose" not in o.info:
            self.same(o)
            return
        held = self.held.pop((o.unit, False))
        if self.exact:
            prep(self.number(0))
            self.put("push", o.src, None, o.unit, half=1, xpose=True)
            prep(held.src[0])
            self.put("push", [self.number(0)], None, o.unit, half=2, xpose=True)
        else:
            prep(held.src[0])
            self.put("push", o.src, None, o.unit, half=2, xpose=True)

    def alone(self, u):
        """An f32 operand with no other to go with: its 8 rows as 4 words of bf16."""
        o, h = self.halfmat.pop(u)
        for name, v, info in (("prep", h, {"inputs": True}), ("matmul", o.src[0], {"latch": o.info["latch"]})):
            self.put(name, [self.put("pack", [v, v], self.new())], None, u, vl=4, **info)

    def matmul(self, o):
        if "f32" not in o.info or self.f32_mxu:
            if o.unit in self.halfmat:
                self.alone(o.unit)
            self.same(o)
            return
        h = self.held.pop((o.unit, True)).src[0]
        if o.unit in self.halfmat and o.info["latch"]:
            self.alone(o.unit)
        if o.unit not in self.halfmat:
            self.halfmat[o.unit] = o, h
            return
        a, ha = self.halfmat.pop(o.unit)
        self.put("prep", [self.put("pack", [ha, h], self.new())], None, o.unit, inputs=True)
        self.put("matmul", [self.put("pack", [a.src[0], o.src[0]], self.new())], None, o.unit, latch=a.info["latch"])

    def pop(self, o):
        self.same(o)


def expand(ops, exact=True, zvfbfa=False, bf16_units=False, f32_mxu=False):
    return Expand(ops, exact, zvfbfa, bf16_units, f32_mxu).out
