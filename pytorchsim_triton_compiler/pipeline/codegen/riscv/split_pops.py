"""A pop of the cross-lane unit whose value only goes to a store, taken a few registers at a time, each piece stored as it
comes: a pop ends when its last byte is out, and until then no later instruction commits."""
import re

from .pack_conversions import FUNCTION

_POP = re.compile(r"^(\s+)(%\S+) = (?:tail )?call <(\d+) x i16> @llvm\.riscv\.sf\.vc\.v\.i\.se\.v\d+i16\.i64\.i64\.i64\(i64 1, i64 (\d+), i64 (\d+), i64 (\d+)\)")
_CAST = re.compile(r"^\s+(%\S+) = bitcast <(\d+) x i16> (%\S+) to <\d+ x bfloat>")
_STORE = re.compile(r"^\s+store <(\d+) x bfloat> (%\S+), ptr addrspace\(1\) (?:(@[\w.]+)|getelementptr inbounds(?: nuw)? "
                    r"\(i8, ptr addrspace\(1\) (@[\w.]+), i64 (\d+)\)), align \d+")


def split(ll, n):
    """`ll` with each such pop of more than `n` 16-bit values taken `n` at a time."""
    declared = f"declare <{n} x i16> @llvm.riscv.sf.vc.v.i.se.v{n}i16.i64.i64.i64(i64 immarg, i64 immarg, i64 immarg, i64)"
    out = FUNCTION.sub(lambda m: _split_function(m[0], n), ll)
    return out if out == ll or declared.split("(")[0] in out else f"{out}\n{declared}\n"


def _split_function(ll, n):
    lines = ll.split("\n")
    pops, casts, stores, uses = {}, {}, {}, {}
    for i, l in enumerate(lines):
        if m := _POP.match(l):
            pops[m[2]] = (i, m)
        elif (m := _CAST.match(l)) and m[3] in pops:
            casts[m[3]] = (i, m[1])
        elif (m := _STORE.match(l)):
            stores[m[2]] = (i, m)
    want = {v for v in pops} | {c for _, c in casts.values()}
    for l in lines:
        for v in re.findall(r"%[\w.]+", l):
            if v in want:
                uses[v] = uses.get(v, 0) + 1
    drop, put, k = set(), {}, 0
    for v, (i, m) in pops.items():
        size = int(m[3])
        if size <= n or int(m[6]) != size or size % n or v not in casts:
            continue
        j, c = casts[v]
        if uses[v] != 2 or uses[c] != 2 or c not in stores or not i < j < stores[c][0]:
            continue
        s, w = stores[c]
        name, at = w[3] or w[4], int(w[5] or 0)
        near = all(x == j for x in range(i + 1, s))
        out, late = [], []
        for q in range(size // n):
            out += [f"  %xp{k}.{q} = call <{n} x i16> @llvm.riscv.sf.vc.v.i.se.v{n}i16.i64.i64.i64(i64 1, i64 {m[4]}, i64 {m[5]}, i64 {n})",
                    f"  %xb{k}.{q} = bitcast <{n} x i16> %xp{k}.{q} to <{n} x bfloat>"]
            (out if near else late).append(
                    f"  store <{n} x bfloat> %xb{k}.{q}, ptr addrspace(1) getelementptr inbounds nuw (i8, ptr addrspace(1) {name}, i64 {at + 2 * n * q}), align 2")
        k += 1
        drop |= {i, j, s}
        put[i] = out
        put[s] = late
    return "\n".join(x for i, l in enumerate(lines) for x in (put.get(i, []) if i in put else [] if i in drop else [l]))
