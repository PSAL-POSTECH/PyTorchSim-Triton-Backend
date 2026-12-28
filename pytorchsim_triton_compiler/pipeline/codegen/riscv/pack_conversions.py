"""f32 -> bf16 and back by the machine's pack and unpack (Coprocessor examples/tpu/misc.hpp), as the v6e's vpack and vunpack: both run
under the vector configuration of the f32 values, where vfncvtbf16 and vfwcvtbf16 run under half its element width, a vsetvli each way.
pack rounds two values into the words of one; two narrowings side by side go into one."""
import re

FUNCTION = re.compile(r"^define .*?^}$", re.M | re.S)
_TRUNC = re.compile(r"^\s+(%\S+) = fptrunc <(\d+) x float> (%\S+) to <\d+ x bfloat>$")
_EXT = re.compile(r"^\s+(%\S+) = fpext <(\d+) x bfloat> (%\S+) to <\d+ x float>$")
_STORE = re.compile(r"^\s+store <(\d+) x bfloat> (%\S+), ptr addrspace\(1\) (?:(@[\w.]+)|getelementptr inbounds(?: nuw)? "
                    r"\(i8, ptr addrspace\(1\) (@[\w.]+), i64 (\d+)\)), align \d+$")
_VALUE = re.compile(r"%[\w.]+")
_PACK, _UNPACK = "llvm.riscv.sf.vc.v.vv.v{0}i32.i64.v{0}i32.i64", "llvm.riscv.sf.vc.v.iv.v{0}i32.i64.v{0}i32.i64"


def _part(first, n):
    return f"<{n} x i32> <" + ", ".join(f"i32 {first + i}" for i in range(n)) + ">"


def rewrite(ll):
    called = set()
    ll = FUNCTION.sub(lambda m: _rewrite_function(m[0], called), ll)
    return ll + "".join(f"\ndeclare {of}\n" for of in sorted(called) if f"@{of.partition('@')[2].partition('(')[0]}(" not in
                        "".join(l for l in ll.split("\n") if l.startswith("declare ")))


def _whole(n):
    """Whether one register group holds `n` elements and nothing else, as the instructions' intrinsics take them."""
    return n & (n - 1) == 0


def _rewrite_function(ll, called):
    """`ll`, a function: its values' names are its own. `called`: what it calls that a declaration has to say is added."""
    lines, out, k, i = ll.split("\n"), [], 0, 0
    uses = {}
    for l in lines:
        for v in _VALUE.findall(l):
            uses[v] = uses.get(v, 0) + 1

    def pack(a, b, n):
        nonlocal k
        k += 1
        called.add(f"<{n} x i32> @{_PACK.format(n)}(i64 immarg, <{n} x i32>, <{n} x i32>, i64)")
        out.extend([f"  %pk{k}.a = bitcast <{n} x float> {a} to <{n} x i32>",
                    f"  %pk{k}.b = bitcast <{n} x float> {b} to <{n} x i32>",
                    f"  %pk{k} = call <{n} x i32> @{_PACK.format(n)}(i64 2, <{n} x i32> %pk{k}.a, <{n} x i32> %pk{k}.b, i64 {n})"])
        return f"%pk{k}"

    def half(words, first, n, to):
        out.extend([f"  {words}.h{first} = bitcast <{n} x i32> {words} to <{2 * n} x bfloat>",
                    f"  {to} = shufflevector <{2 * n} x bfloat> {words}.h{first}, <{2 * n} x bfloat> poison, {_part(first, n)}"])

    def stored(at):
        """(the narrowing at line `at`, its store when that is its one reader and stands next)"""
        t = _TRUNC.match(lines[at]) if at < len(lines) else None
        t = t if t and _whole(int(t[2])) else None
        s = _STORE.match(lines[at + 1]) if t and at + 1 < len(lines) else None
        return t, s if s and s[2] == t[1] and uses[t[1]] == 2 else None

    renamed = {}
    while i < len(lines):
        t, s = stored(i)
        if t:
            n = int(t[2])
            t2, s2 = stored(i + 2) if s else (None, None)
            if s2 and t2[2] == t[2] and n >= 16:
                (a, at), (b, bt) = (((x[3], (y[3] or y[4], int(y[5] or 0)))) for x, y in ((t, s), (t2, s2)))
                if at[0] == bt[0] and abs(at[1] - bt[1]) == 2 * n and min(at[1], bt[1]) % 4 == 0:
                    if at[1] > bt[1]:
                        a, b = b, a
                    w = pack(a, b, n)
                    out.append(f"  store <{n} x i32> {w}, ptr addrspace(1) getelementptr inbounds nuw (i8, ptr addrspace(1) {at[0]}, i64 {min(at[1], bt[1])}), align 4")
                else:
                    w = pack(a, b, n)
                    for x, y, first in ((t, s, 0), (t2, s2, n)):
                        half(w, first, n, f"{w}.s{first}")
                        out.append(lines[i + 1 if y is s else i + 3].replace(x[1] + ",", f"{w}.s{first},"))
                i += 4
                continue
            w = pack(t[3], t[3], n)
            half(w, 0, n, w + ".s")
            renamed[t[1]] = w + ".s"
        elif (e := _EXT.match(lines[i])) and _whole(int(e[2])):
            n, k = int(e[2]), k + 1
            called.add(f"<{n} x i32> @{_UNPACK.format(n)}(i64 immarg, <{n} x i32>, i64, i64)")
            out.extend([f"  %up{k}.w = shufflevector <{n} x bfloat> {e[3]}, <{n} x bfloat> poison, <{2 * n} x i32> <"
                        + ", ".join([f"i32 {q}" for q in range(n)] + ["i32 poison"] * n) + ">",
                        f"  %up{k}.i = bitcast <{2 * n} x bfloat> %up{k}.w to <{n} x i32>",
                        f"  %up{k} = call <{n} x i32> @{_UNPACK.format(n)}(i64 2, <{n} x i32> %up{k}.i, i64 8, i64 {n})",
                        f"  %up{k}.f = bitcast <{n} x i32> %up{k} to <{n} x float>"])
            renamed[e[1]] = f"%up{k}.f"
        else:
            out.append(lines[i])
        i += 1
    # numbers have to go up in the text, gaps allowed: the values made here have names
    return "\n".join(_VALUE.sub(lambda m: renamed.get(m[0], m[0]), l) if "%" in l else l for l in out)
