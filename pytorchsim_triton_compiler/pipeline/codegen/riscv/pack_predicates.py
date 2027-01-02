"""Predicates a kernel keeps in the scratchpad, one bit each instead of one byte. A buffer is taken only if it is the
kernel's own (section .spad: other kernels read an argument's bytes) and the kernel does nothing with it but store
predicates widened to bytes and load them to narrow them again, whole bytes of predicates at constant places, a power of
two of them at once (llc moves no other number of bits by a vlm.v or a vsm.v): its bytes are 0 or 1, and nothing else (a
transfer, a call) sees them. A read is then vlm.v alone, where it was a load of bytes, an and, a compare, and the vector
configuration for bytes."""
import re

_GLOBAL = re.compile(r'^(@\w+) = .*addrspace\(1\) global \[(\d+) x i8\] zeroinitializer, section "\.spad"')
_PLACE = r"(?:(@\w+)|getelementptr inbounds nuw \(i8, ptr addrspace\(1\) (@\w+), i64 (\d+)\))"
_LOAD = re.compile(r"^(\s+)(%\S+) = load <(\d+) x i8>, ptr addrspace\(1\) " + _PLACE + r", align \d+(.*)$")
_STORE = re.compile(r"^(\s+)store <(\d+) x i8> (%\S+), ptr addrspace\(1\) " + _PLACE + r", align \d+(.*)$")
_TRUNC = re.compile(r"^(\s+)(%\S+) = trunc <(\d+) x i8> (%\S+) to <\d+ x i1>(.*)$")
_ZEXT = re.compile(r"^\s+(%\S+) = zext <(\d+) x i1> (%\S+) to <\d+ x i8>")


def pack(ll):
    lines = ll.split("\n")
    names = {m[1] for m in map(_GLOBAL.match, lines) if m}
    bad, loads, truncs, zexts, stores, uses = set(), {}, {}, {}, {}, {}
    fn = 0
    for i, l in enumerate(lines):
        fn += l.startswith("define ")
        if _GLOBAL.match(l):
            continue
        body = l.split(" = ", 1)[-1]
        for v in set(re.findall(r"%[\w.]+", body)):
            uses.setdefault((fn, v), []).append(i)
        here = set(re.findall(r"@\w+", l)) & names
        m, s, t, z = _LOAD.match(l), _STORE.match(l), _TRUNC.match(l), _ZEXT.match(l)
        if t:
            truncs[i] = t
        if z:
            zexts[fn, z[1]] = z
        a = m or s
        if a and here:
            n, at = int(a[3] if m else a[2]), int(a[6] or 0)
            if n % 8 or n & (n - 1) or at % 8:
                bad |= here
            (loads if m else stores)[i] = (fn, a)
        else:
            bad |= here
    for i, (f, m) in loads.items():
        if not all(k in truncs for k in uses.get((f, m[2]), [])):
            bad.add(m[4] or m[5])
    for i, (f, s) in stores.items():
        if (f, s[3]) not in zexts:
            bad.add(s[4] or s[5])

    def place(a):
        g, at = a[4] or a[5], int(a[6] or 0)
        return f"getelementptr inbounds nuw (i8, ptr addrspace(1) {g}, i64 {at // 8})" if at else g

    for i, (f, m) in loads.items():
        if (m[4] or m[5]) in bad:
            continue
        lines[i] = f"{m[1]}{m[2]} = load <{m[3]} x i1>, ptr addrspace(1) {place(m)}, align 1{m[7]}"
        for k in uses.get((f, m[2]), []):
            t = truncs[k]
            lines[k] = f"{t[1]}{t[2]} = or <{t[3]} x i1> {t[4]}, zeroinitializer"
    for i, (f, s) in stores.items():
        if (s[4] or s[5]) not in bad:
            lines[i] = f"{s[1]}store <{s[2]} x i1> {zexts[f, s[3]][3]}, ptr addrspace(1) {place(s)}, align 1{s[7]}"
    return "\n".join(lines)
