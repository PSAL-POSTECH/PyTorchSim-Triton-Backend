"""Put a region's operations in an order for our core: a list schedule over the machine description's resources.

What must stay is kept as edges: values, memory, the order each MXU takes its operands and gives its results, the exponential
unit's order. An operation that would hold more registers than there are waits. The TPU's own spills are values again."""
import collections
import heapq
import re

from .trace import SUB, Untranslated


def machine(path):
    m = {}
    for l in open(path):
        k, _, v = l.partition(":")
        m[k.strip()] = int(v) if v.strip().isdigit() else v.strip()
    return m


def unspill(ops):
    """Forward what the TPU's compiler stored to a slot of its own to the loads of it."""
    held, alias, out = {}, {}, []
    for o in ops:
        o.src = tuple(alias.get(v, v) for v in o.src)
        if o.at and o.at[0].endswith("_spill"):
            if o.name == "vst":
                held[o.at] = o.src[0]
            else:
                alias[o.dst] = held[o.at]                # tiles.py: such a slot is written before it is read
            continue
        out.append(o)
    return out


def edges(ops, m):
    """[{successor: cycles}] and, for a result of the MXU, (its matmul, cycles after that one starts)."""
    succ, made, pop_of = [{} for _ in ops], {}, {}
    last, mats, npop, npush = {}, collections.defaultdict(list), collections.Counter(), []
    mem, nerf = collections.defaultdict(list), 0        # accesses by the register-sized piece of memory they start in

    def edge(a, b, n):
        succ[a][b] = max(n, succ[a].get(b, 0))
    for i, o in enumerate(ops):
        for v in o.src:
            edge(made[v], i, 1)
        if o.at:
            name, word = o.at
            for j in (j for k in (-1, 0, 1) for j in mem[name, word // SUB + k]):
                if abs(ops[j].at[1] - word) < SUB and "vst" in (o.name, ops[j].name):
                    edge(j, i, 1)
            mem[name, word // SUB].append(i)
        if o.name in ("prep", "push", "matmul"):
            if ("in", o.unit) in last:
                edge(last["in", o.unit], i, 0)
            last["in", o.unit] = i
            if o.name == "matmul":
                mats[o.unit].append(i)
        if o.name == "pop":                 # 8 rows of one half: four to a matmul of 16, two rows a cycle
            n = npop[o.unit]
            npop[o.unit] += 1
            pop_of[i] = (mats[o.unit][n // 4], m["tpu_mxu_delay_cycles"] + 4 * (n % 4 // 2 + 1))
            edge(pop_of[i][0], i, pop_of[i][1])
            if ("out", o.unit) in last:
                edge(last["out", o.unit], i, 1)
            last["out", o.unit] = i
        if o.name == "exp_push":
            if npush:
                edge(npush[-1], i, 1)
            npush.append(i)
        if o.name == "exp_pop":
            edge(npush[nerf], i, m["tpu_sfu_latency_cycles"] + 2)
            if nerf:
                edge(last["exp"], i, 1)
            last["exp"], nerf = i, nerf + 1
        if o.dst is not None:
            made[o.dst] = i
    return succ, pop_of


def schedule(ops, m, registers):
    ops = unspill(ops)
    succ, pop_of = edges(ops, m)
    room = {"load": m["vpu_spad_load_ports"], "store": m["vpu_spad_store_ports"], "access": m["vpu_spad_access_ports"],
            "valu": m["vpu_valu_slots"], "mxu": m["tpu_mxu_issue_slots"], "misc": m["tpu_misc_issue_width"], "issue": m["vpu_issue_width"]}
    # one slot: a push or a pop of the exponential unit a cycle; two: one of each
    one = m["tpu_sfu_issue_slots"] == 1
    room.update({"exp": 1} if one else {"exp_push": 1, "exp_pop": 1})
    takes = {"vld": ("load", "access"), "vst": ("store", "access"), "prep": ("mxu",), "push": ("mxu",), "matmul": ("mxu",), "pop": (),
             "pack": ("misc",), "exp_push": ("exp" if one else "exp_push",), "exp_pop": ("exp" if one else "exp_pop",)}
    height = [0] * len(ops)
    for i in range(len(ops) - 1, -1, -1):
        height[i] = max((n + height[j] for j, n in succ[i].items()), default=0)
    need = collections.Counter(j for s in succ for j in s)
    left = collections.Counter(v for o in ops for v in set(o.src))
    early, start = [0] * len(ops), {}                                     # start: when a matmul's rows enter the array
    ready, later = collections.defaultdict(list), []                     # heaps: by kind, highest first; by time, not yet possible
    put = lambda i: heapq.heappush(ready[ops[i].name], (-height[i], i))
    for i in range(len(ops)):
        if not need[i]:
            put(i)
    out, live, t, idle, waiting, free_at = [], 0, 0, 0, 0, collections.Counter()
    while later or any(ready.values()):
        while later and later[0][0] <= t:
            put(heapq.heappop(later)[1])
        used, issued = collections.Counter(), 0
        shut, aside = set(), []                                          # kinds, and single operations, that cannot go now
        while used["issue"] < room["issue"]:
            kinds = [k for k, h in ready.items() if h and k not in shut]
            if not kinds:
                break
            kind = min(kinds, key=lambda k: ready[k][0])
            i = ready[kind][0][1]
            o, use = ops[i], takes.get(kind, ("valu",)) + ("issue",)
            grow = (o.dst is not None) - sum(left[v] == 1 for v in set(o.src))
            if any(used[r] >= room[r] for r in use) or (kind == "exp_push" and waiting >= m["tpu_sfu_queue_registers"]):
                shut.add(kind)
                continue
            if grow > 0 and live + grow > registers:
                if o.src:
                    aside.append(i)
                    heapq.heappop(ready[kind])
                else:
                    shut.add(kind)
                continue
            heapq.heappop(ready[kind])
            waiting += (kind == "exp_push") - (kind == "exp_pop")
            for r in use:
                used[r] += 1
            live += grow
            for v in set(o.src):
                left[v] -= 1
            at = t
            if kind == "matmul":
                at = start[i] = max(t, free_at[o.unit])
                free_at[o.unit] = at + SUB
            for j, n in succ[i].items():
                early[j] = max(early[j], (at if j in pop_of and pop_of[j][0] == i else t) + n)
                need[j] -= 1
                if not need[j]:
                    put(j) if early[j] <= t else heapq.heappush(later, (early[j], j))
            out.append(o)
            issued, idle = issued + 1, 0
            shut.clear()                                                 # its registers or its queue entry may let one go
            while aside:
                put(aside.pop())
        while aside:
            put(aside.pop())
        idle += not issued
        if idle > 400:                      # longer than any latency: every register waits for a value that needs one
            raise Untranslated(f"no order of ours in {registers} registers: they are all held after {len(out)} of {len(ops)} operations; use --order tpu")
        t += 1
    if len(out) != len(ops):
        raise Untranslated("the order leaves operations out")
    return out, t


ADDRESS = ("t0", "t1", "t2", "t3", "t4", "t5", "t6", "a7")


AGAIN = ("load at its reader", "spill load", "number again")


def registers(text):
    """The vector registers an instruction names, read or written."""
    if text.startswith(".word"):
        w = int(text.split()[1], 16)
        return {w >> 7 & 31, w >> 15 & 31, w >> 20 & 31}
    return {int(r) for r in re.findall(r"\bv(\d+)\b", text)}


def reload_early(lines, ahead):
    """Move what brings a value back to a register up to `ahead` vector instructions, so that its reader need not wait for it:
    not past an instruction that names the register, a store to the words it reads, or, unless it is a whole register's load, a
    change of vtype. Lines are as Lower makes them: an address is made just before its use."""
    items, stride = [], 0                   # [lines, registers, kind, first byte, end, may move, needs the vtype]
    addr = {}
    for l in lines:
        text, _, why = l.partition("#")
        text, why = text.strip(), why.strip()
        f = text.split()
        if f[0] in ("addi", "li") and f[1].rstrip(",") in ADDRESS:
            addr = {"line": l, "at": int(f[-1]) + (2048 if f[0] == "addi" else 0), "reg": f[1].rstrip(",")}
            continue
        if f[0] == "li" and f[1] == "a6,":
            stride = int(f[2])
        use = re.search(r"\((\w+)\)", text)
        kind = "vset" if f[0].startswith("vset") else "scalar" if f[0] == "li" else "store" if re.match(r"vs(1r|e32)\.v", f[0]) else "vector"
        first = end = 0
        if use:
            assert use[1] == addr["reg"]
            first = addr["at"]
            end = first + (7 * stride + 4 if f[0] == "vlse32.v" else 32)
        elif kind == "vset" and addr:       # between a store's address and the store
            items.append([[l], set(), "vset", 0, 0, False, False])
            continue
        whole = f[0] == "vl1re32.v"
        moves = why in AGAIN and f[0] in ("vl1re32.v", "vlse32.v", "vfmv.v.f", "vmv.v.i")
        items.append([[addr["line"], l] if use else [l], registers(text), kind, first, end, moves, not whole])
        if use:
            addr = {}
    out = []
    for it in items:
        at = len(out)
        if it[5]:
            passed = 0
            while at and passed < ahead:
                b = out[at - 1]
                if b[1] & it[1] or b[2] == "store" and b[3] < it[4] and it[3] < b[4] or it[6] and b[2] in ("vset", "scalar"):
                    break
                passed += b[2] in ("vector", "store")
                at -= 1
        out.insert(at, it)
    flat, n, name = [], 0, {}
    for l in (l for it in out for l in it[0]):      # the address registers in turn again
        f = l.split("#")[0].split()
        if f[0] in ("addi", "li") and f[1].rstrip(",") in ADDRESS:
            old, new = f[1].rstrip(","), ADDRESS[n % 8]
            name, n = {old: new}, n + 1
            l = re.sub(rf"\b{old}\b", new, l, count=1)
        elif (use := re.search(r"\((\w+)\)", l.split("#")[0])):
            l = l.replace(f"({use[1]})", f"({name[use[1]]})", 1)
        flat.append(l)
    return flat


BASES = [f"s{i}" for i in range(12)]


def addresses(lines, ahead):
    """Make the addresses again with fewer instructions: BASES hold multiples of 4 KB (one lui each), an address is one addi from
    one of them, and none while a register still has it. Each is made behind the memory instruction `ahead` before its own."""
    body, at, users = [], [], []            # users: the lines with an address, in order
    for l in lines:
        text = l.split("#")[0]
        f = text.split()
        if f and f[0] in ("addi", "li") and f[1].rstrip(",") in ADDRESS:
            made = int(f[-1]) + (2048 if f[0] == "addi" else 0)
            continue
        if "(" in text:
            users.append(len(body))
            at.append(made)
        body.append(l)

    def following(keys):                    # for each use, the next one of the same key
        out, seen = [0] * len(keys), {}
        for k in range(len(keys) - 1, -1, -1):
            out[k] = seen.get(keys[k], len(keys))
            seen[keys[k]] = k
        return out
    page = [(a + 2048) >> 12 for a in at]
    next_at, next_page = following(at), following(page)
    held, bases = {}, {}                    # {register: [address or page, its next use, its last use]}
    behind = [[] for _ in range(len(at) + 1)]
    place = 0
    for k, a in enumerate(at):
        r = next((r for r, h in held.items() if h[0] == a), None)
        if r is None:
            old = [r for r in ADDRESS if r not in held or held[r][2] <= k - ahead]
            r = max(old, key=lambda r: held[r][1] if r in held else len(at) + 1) if old else min(held, key=lambda r: held[r][2])
            place = max(k - ahead + 1, held[r][2] + 1 if r in held else 0, place)       # in order: the bases change
            b = next((b for b, h in bases.items() if h[0] == page[k]), None)
            if b is None:
                b = next((b for b in BASES if b not in bases), None) or max(bases, key=lambda b: bases[b][1])
                bases[b] = [page[k], 0, 0]
                behind[place].append(f"    lui {b}, (SPAD >> 12) + {page[k]}")
            behind[place].append(f"    addi {r}, {b}, {a - (page[k] << 12)}")
        if page[k] in (h[0] for h in bases.values()):
            next(h for h in bases.values() if h[0] == page[k])[1] = next_page[k]
        held[r] = [a, next_at[k], k]
        body[users[k]] = re.sub(r"\(\w+\)", f"({r})", body[users[k]], count=1)
    out, k = list(behind[0]), 0
    for i, l in enumerate(body):
        out.append(l)
        if k < len(users) and users[k] == i:
            k += 1
            out += behind[k]
    return out


def hoist(lines, ahead):
    """Move each address up to just behind the memory instruction `ahead` before its own: not in the way of its reader."""
    out, uses = [], []
    for l in lines:
        s = l.split("#")[0].split()
        if s and s[0] in ("addi", "li") and s[1].rstrip(",") in ADDRESS:
            at = uses[-ahead] + 1 if len(uses) >= ahead else 0
            out.insert(at, l)
            uses = [u + (u >= at) for u in uses[-ahead:]]
        else:
            out.append(l)
            if "(" in l.split("#")[0]:
                uses.append(len(out) - 1)
    return out
