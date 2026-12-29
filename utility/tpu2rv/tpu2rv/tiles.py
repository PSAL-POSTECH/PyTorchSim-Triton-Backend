"""Cut a listing's run at its transfers and waits into compute tiles, and find the tiles that are the same code.

A tile's allocations are renamed and moved to where it first uses them, so the two halves of a double buffer give one tile.
A register live across a cut goes through memory of its own (`live`)."""
import collections
import itertools

from .trace import SUB, Op, Untranslated, words


class Tile:
    def __init__(self, ops):
        self.ops, self.reads, self.writes, self.home = ops, [], [], {}


def cut(ops):
    """["tile", [Op]], ["dma", Op], ["wait", Op] in the order they run."""
    out, tile, held = [], [], []
    pops, exps, staged = collections.Counter(), 0, collections.Counter()
    for o in itertools.chain(ops, [None]):
        n = o.name if o else None
        busy = any(pops.values()) or exps or any(staged.values())
        if held and not busy or o is None:
            if tile and held:
                out.append(["tile", tile])
                tile = []
            out += [["dma", x] for x in held]
            held = []
        if o is None:
            break
        if n in ("dma", "wait"):
            if busy:                        # results still in a unit's queue: a transfer can go when they are out, a wait cannot
                if n == "wait":
                    raise Untranslated(f"bundle {o.bundle}: a wait with results in a unit's queue")
                held.append(o)
                continue
            if tile:
                out.append(["tile", tile])
                tile = []
            out.append([n, o])
            continue
        tile.append(o)
        if n == "prep":
            staged[o.unit, o.info["inputs"]] += 1
        elif n == "push":
            staged[o.unit, False] -= 1
            staged[o.unit, "rows"] = 1
        elif n == "matmul":
            staged[o.unit, True] -= 1
            if o.info["latch"]:
                staged[o.unit, "rows"] = 0
            pops[o.unit] += 2 if "f32" in o.info else 4
        elif n == "pop":
            pops[o.unit] -= 1
        exps += (n in ("exp_push", "fold")) - (n in ("exp_pop", "fold_pop"))
    if tile:
        out.append(["tile", tile])
    return out


def pieces(words):
    """[(first, count)] of consecutive words."""
    out = []
    for w in sorted(words):
        if out and out[-1][0] + out[-1][1] == w:
            out[-1][1] += 1
        else:
            out.append([w, 1])
    return [tuple(x) for x in out]


def tiles(steps):
    """Per step ("tile", number of the code, {renamed allocation: (its name, first word)}, live values in, out) or the transfer or
    wait as it was; and the codes, each a Tile whose addresses are the renamed ones."""
    made, last = {}, {}
    for i, (kind, x) in enumerate(steps):
        for o in x if kind == "tile" else ():
            for v in o.src:
                last[v] = i
            if o.dst is not None:
                made[o.dst] = i
    # a slot of the TPU's own spills that a later tile reads is memory like any other
    exposed = set()
    for kind, x in steps:
        if kind == "tile":
            seen = set()
            for o in x:
                if o.at and o.name == "vst":
                    seen.add(o.at)
                elif o.at and o.at not in seen:
                    exposed.add(o.at[0])
    codes, out = {}, []
    for i, (kind, x) in enumerate(steps):
        if kind != "tile":
            out.append((kind, x))
            continue
        active = set()
        for o in x:
            if o.name == "matmul" and not o.info["latch"] and o.unit not in active:
                raise Untranslated(f"bundle {o.bundle}: a tile multiplies by weights an earlier one loaded")
            if o.name == "matmul":
                active.add(o.unit)
        into = list(dict.fromkeys(v for o in x for v in o.src if made[v] < i))
        outof = [o.dst for o in x if o.dst is not None and last.get(o.dst, i) > i]
        low = {}
        for o in x:
            if o.at:
                low[o.at[0]] = min(low.get(o.at[0], o.at[1]), o.at[1])
        name = {a: f"m{k}" + ("_spill" if a.endswith("_spill") and a not in exposed else "") for k, a in enumerate(low)}
        ident = {v: k for k, v in enumerate(into)}
        ops = [Op("vld", k, (), ("live", k * SUB), text="live in") for k in range(len(into))]
        for o in x:
            src = tuple(ident[v] for v in o.src)
            if o.dst is not None:
                ident[o.dst] = len(ident)
            ops.append(Op(o.name, None if o.dst is None else ident[o.dst], src, o.at and (name[o.at[0]], o.at[1] - low[o.at[0]]),
                          o.unit, o.info, o.bundle, o.text))
        ops += [Op("vst", None, (ident[v],), ("live", (len(into) + k) * SUB), text="live out") for k, v in enumerate(outof)]
        key = tuple((o.name, o.dst, o.src, o.at, o.unit, tuple(o.info.items())) for o in ops)
        if key not in codes:
            codes[key] = Tile(ops)
            codes[key].number, codes[key].first = len(codes) - 1, i
            wrote, read = set(), set()
            for o in ops:
                if o.at:
                    at = {(o.at[0], w) for w in words(o)}
                    if o.name == "vld":
                        read |= at - wrote
                    else:
                        wrote |= at
            group = lambda s: [(a, *p) for a in sorted({a for a, _ in s}) for p in pieces(w for b, w in s if a == b)]
            codes[key].reads, codes[key].writes = group(read), group(wrote)
        out.append(("tile", codes[key].number, {name[a]: (a, low[a]) for a in low}, into, outof))
    return out, list(codes.values())
