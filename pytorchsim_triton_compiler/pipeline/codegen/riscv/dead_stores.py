"""Stores to the scratchpad nothing reads: the next access to any byte of the place, in the same block, writes all of it.
Only buffers every mention of which is a load or a store at a constant place: no transfer, call or pointer sees them."""
import bisect
import re

_BYTES = {"i8": 1, "i16": 2, "half": 2, "bfloat": 2, "i32": 4, "float": 4, "i64": 8, "double": 8}
_PLACE = r"ptr addrspace\(1\) (?:(@[\w.]+)|getelementptr inbounds(?: nuw)? \(i8, ptr addrspace\(1\) (@[\w.]+), i64 (\d+)\)), align \d+"
_TYPE = r"(?:<(\d+) x (\w+)>|(\w+))"
_STORE = re.compile(rf"^\s+store {_TYPE} (?:%[\w.]+|zeroinitializer|splat \([^)]*\)), {_PLACE}(?:, ![^,]*)*$")
_LOAD = re.compile(rf"^\s+%[\w.]+ = load {_TYPE}, {_PLACE}(?:, ![^,]*)*$")
_GLOBAL = re.compile(r"^(@[\w.]+) = .*\bglobal\b")


def drop(ll):
    """`ll` without them. `over`: buffer -> (the places written over behind a line before they are read, sorted; the
    longest one's length)."""
    lines = ll.split("\n")
    names = {m[1] for m in map(_GLOBAL.match, lines) if m and "addrspace(1)" in m.string and "external" not in m.string}
    access, seen = {}, set()
    for i, l in enumerate(lines):
        if "@" not in l or _GLOBAL.match(l):
            continue
        s = _STORE.match(l)
        m = s or _LOAD.match(l)
        n = _BYTES.get(m[2] or m[3]) if m else None
        if n and l.count("@") == 1:
            at = int(m[6] or 0)
            access[i] = (bool(s), m[4] or m[5], at, at + int(m[1] or 1) * n)
        else:
            seen |= set(re.findall(r"@[\w.]+", l))
    names -= seen
    dead, over = set(), {}
    for i in range(len(lines) - 1, -1, -1):
        l = lines[i]
        if not l.startswith("  ") or re.match(r"\s+(br|ret|switch|unreachable|indirectbr)\b", l) or l.endswith(":"):
            over = {}
            continue
        if i not in access or access[i][1] not in names:
            continue
        store, g, a, b = access[i]
        places, longest = over.get(g, ([], 0))
        if store:
            first, last = bisect.bisect_left(places, (b - longest,)), bisect.bisect_left(places, (a + 1,))
            if any(b <= y for _, y in places[first:last]):
                dead.add(i)
                continue
            bisect.insort(places, (a, b))
            over[g] = places, max(longest, b - a)
        else:
            near = slice(bisect.bisect_right(places, (a - longest,)), bisect.bisect_left(places, (b,)))
            places[near] = [(x, y) for x, y in places[near] if y <= a]
    return "\n".join(l for i, l in enumerate(lines) if i not in dead)
