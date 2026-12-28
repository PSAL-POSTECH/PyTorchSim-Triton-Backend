"""Run a listing's operations as they are, on numpy: what the programs' outputs are compared with."""
import numpy as np

from . import data
from .trace import LANES, SUB, Untranslated, words


class Mxu:
    def __init__(self):
        self.held, self.staged, self.active, self.out = {}, np.zeros((256, 256), np.float32), None, []


CMP = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal}
FLOAT = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "max": np.maximum, "exp2": np.exp2, "rcp": np.reciprocal}
INT = {"add": np.add, "sub": np.subtract, "and": np.bitwise_and, "shrl": np.right_shift, "shra": np.right_shift}


def operand(o, s, k):
    """The first ("a") or the second ("b") operand of one of two: its number, or the next of the values."""
    return np.full((SUB, LANES), o.info[k], np.uint32) if k in o.info else s.pop(0)


def f16(reg):
    """A register's bf16 as f32, [sublane, lane, half]."""
    return data.f32(reg.view(np.uint16).reshape(SUB, LANES, 2))


def reg16(x):
    return np.ascontiguousarray(data.bf16(x)).view(np.uint32).reshape(SUB, LANES)


def rows(reg):
    """A register of words of two bf16 rows, as 16 rows of 128."""
    h = reg.view(np.uint16).reshape(SUB, LANES, 2)
    return data.f32(h.transpose(0, 2, 1).reshape(16, LANES))


class Emulator:
    def __init__(self, hbm):
        """`hbm`: {operand: bytes}. `vmem`: {allocation: words of every lane}."""
        self.hbm, self.vmem, self.val, self.mxu, self.exp, self.fold = hbm, {}, {}, [Mxu(), Mxu()], [], [[], []]

    def words(self, allocation, end):
        a = self.vmem.get(allocation)
        if a is None or len(a) < end:
            b = np.zeros((max(end, 2 * len(a) if a is not None else 0), LANES), np.uint32)
            if a is not None:
                b[:len(a)] = a
            a = self.vmem[allocation] = b
        return a

    def transfer(self, i):
        (a, word), (n0, h0, v0), (n1, h1, v1), (n2, h2, v2), c = i["at"], *i["levels"], i["chunk"]
        reach = (n0 - 1) * v0 + (n1 - 1) * v1 + (n2 - 1) * v2 + c
        near = self.words(a, word + reach // (4 * LANES)).view(np.uint8).reshape(-1)[word * 4 * LANES:]
        far = self.hbm[i["operand"]][i["offset"]:]
        for x in range(n0):
            for y in range(n1):
                for z in range(n2):
                    h, v = x * h0 + y * h1 + z * h2, x * v0 + y * v1 + z * v2
                    if i["load"]:
                        near[v:v + c] = far[h:h + c]
                    else:
                        far[h:h + c] = near[v:v + c]

    def run(self, ops, keep=None):
        """`keep`: the values read after these operations; with it, any other is forgotten once it is read last."""
        val, mxu, exp = self.val, self.mxu, self.exp
        last = {v: i for i, o in enumerate(ops) for v in (*o.src, o.dst)} if keep is not None else {}
        for i, o in enumerate(ops):
            for v in ops[i - 1].src + (ops[i - 1].dst,) if last and i else ():
                if last.get(v) == i - 1 and v not in keep:
                    val.pop(v, None)
            s = [val[v] for v in o.src]
            m, n = mxu[o.unit], o.name
            if n == "vld":                  # the words its mask leaves out are zero
                at = words(o)
                val[o.dst] = np.zeros((SUB, LANES), np.uint32)
                val[o.dst][:len(at)] = self.words(o.at[0], at[-1] + 1)[at]
            elif n == "vst":
                at = words(o)
                self.words(o.at[0], at[-1] + 1)[at] = s[0][:len(at)]
            elif n == "prep":
                m.held[o.info["inputs"]] = s[0].view(np.float32) if "f32" in o.info else rows(s[0])
            elif n == "push" and "xpose" in o.info:  # both halves of the diagonal: columns, their depths the lanes
                m.staged[:, 16:128], m.staged[:, 144:] = m.staged[:, :112].copy(), m.staged[:, 128:240].copy()
                m.staged[:, :16], m.staged[:, 128:144] = 0, 0
                m.staged[:128, :16], m.staged[128:, 128:144] = rows(s[0]).T, m.held.pop(False).T
            elif n == "push":
                w, lo = np.hstack([rows(s[0]), m.held.pop(False)]), 128 * (o.info["half"] - 1)
                m.staged[lo:lo + 128] = np.vstack([w, m.staged[lo:lo + 112]])
            elif n == "matmul":
                if o.info["latch"]:
                    m.active = m.staged.copy()
                x = np.hstack([s[0].view(np.float32) if "f32" in o.info else rows(s[0]), m.held.pop(True)])
                if "f32" in o.info:
                    x = data.f32(data.bf16(x))
                r = x @ m.active
                m.out += [r[i:i + SUB, c:c + LANES] for i in range(0, len(r), SUB) for c in (0, LANES)]
            elif n == "pop":
                val[o.dst] = np.ascontiguousarray(m.out.pop(0)).view(np.uint32)
            elif n == "pack":
                h = data.bf16(np.vstack([x.view(np.float32) for x in s]))
                val[o.dst] = np.ascontiguousarray(h.reshape(SUB, 2, LANES).transpose(0, 2, 1)).view(np.uint32).reshape(SUB, LANES)
            elif n == "pack16":
                h = np.vstack(s) & 0xFFFF
                val[o.dst] = h[::2] | h[1::2] << 16
            elif n in ("unpack", "sext16"):
                h = s[0].view(np.uint16).reshape(SUB, LANES, 2).transpose(0, 2, 1).reshape(2 * SUB, LANES)[SUB if o.info["upper"] else 0:][:SUB]
                val[o.dst] = h.astype(np.uint32) << 16 if n == "unpack" else h.astype(np.int16).astype(np.int32).view(np.uint32)
            elif n == "sext4":                  # a word's 8 nibbles, lowest first, are the bytes of two
                b = s[0][:SUB // 2].repeat(2, 0) >> (16 * (np.arange(SUB) % 2))[:, None].astype(np.uint32)
                val[o.dst] = np.bitwise_or.reduce([(((b >> np.uint32(4 * k) & 15 ^ 8) - 8).astype(np.uint32) & 0xFF) << np.uint32(8 * k) for k in range(4)])
            elif n == "sext8":
                val[o.dst] = np.ascontiguousarray(s[0][:2]).view(np.int8).reshape(2, LANES, 4).transpose(0, 2, 1).reshape(SUB, LANES).astype(np.int32).view(np.uint32)
            elif n == "combine":
                half = slice(4, 8) if o.info["upper"] else slice(0, 4)
                val[o.dst] = np.vstack([s[0][half], s[1][half]])
            elif n == "rotate":
                val[o.dst] = np.take_along_axis(s[0], ((s[1] + np.arange(SUB, dtype=np.uint32)[:, None]) % SUB).astype(int), 0)
            elif n == "const" or n == "splat":
                val[o.dst] = np.full((SUB, LANES), o.info["word"], np.uint32)
            elif n == "laneseq":
                r = np.arange(SUB * LANES, dtype=np.uint32).reshape(SUB, LANES)
                rows_ = np.arange(SUB, dtype=np.uint32)[:, None] * LANES
                lo, hi = (rows_, rows_ + SUB * LANES) if o.info["of"] == "i.b16" else (2 * rows_, 2 * rows_ + LANES)
                val[o.dst] = r if o.info["of"] == "b32" else (lo + r % LANES) | (hi + r % LANES) << 16
            elif n in ("add", "sub", "mul", "max"):
                y = np.float32(o.info["by"]) if "by" in o.info else s[1].view(np.float32)
                val[o.dst] = FLOAT[n](s[0].view(np.float32), y).astype(np.float32).view(np.uint32)
            elif n == "bf16":
                x, y = operand(o, s, "a"), operand(o, s, "b")
                val[o.dst] = reg16(FLOAT[o.info["do"]](f16(x), f16(y)))
            elif n == "int":
                kind = np.dtype(f"{'i' if o.info['do'] == 'shra' else 'u'}{o.info['width'] // 8}")
                x, y = (np.ascontiguousarray(operand(o, s, k)).view(kind) for k in "ab")
                val[o.dst] = np.ascontiguousarray(INT[o.info["do"]](x, y).astype(kind)).view(np.uint32).reshape(SUB, LANES)
            elif n == "cmp":                    # a mask is all ones or zeros in each byte
                kind = np.dtype(f"i{o.info['width'] // 8}")
                x, y = (np.ascontiguousarray(operand(o, s, k)).view(kind) for k in "ab")
                val[o.dst] = (-CMP[o.info["do"]](x, y).astype(kind)).view(np.uint32).reshape(SUB, LANES)
            elif n == "nez":
                val[o.dst] = np.where(s[0].view(np.uint8) != 0, 255, 0).astype(np.uint8).view(np.uint32).reshape(SUB, LANES)
            elif n == "sel":
                mask = s.pop(0)
                val[o.dst] = mask & operand(o, s, "a") | ~mask & operand(o, s, "b")
            elif n == "exp_push":
                f = FLOAT[o.info.get("do", "exp2")]
                exp.append(reg16(f(f16(s[0]))) if "bf16" in o.info else f(s[0].view(np.float32)).view(np.uint32))
            elif n == "exp_pop":
                val[o.dst] = exp.pop(0)
            elif n == "fold":
                x = f16(s[0]) if o.info["bf16"] else s[0].view(np.float32)[:, :, None]
                x = np.broadcast_to((x.sum(1, keepdims=True) if o.info["do"] == "add" else x.max(1, keepdims=True)), x.shape)
                self.fold[o.unit].append(reg16(x) if o.info["bf16"] else np.ascontiguousarray(x[:, :, 0]).view(np.uint32))
            elif n == "fold_pop":
                val[o.dst] = self.fold[o.unit].pop(0)
            else:
                raise Untranslated(f"{n} on numpy")
