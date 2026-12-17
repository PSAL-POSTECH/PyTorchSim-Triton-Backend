"""Offline replica of the generic scheduler's block clock (scheduler.Sched.advance, paired), driven by a
dumped block (cpdump) and an order: each op's cost in turn, a pop waiting for the pushes it takes, a unit op
waiting for the interval a sync op of its unit holds the unit (the dump's "sync": (delay, interval)). Also the
register count and unit levels. Returns the start (issue) time of every op too. Not replayed: the interval of a
unit's pure ops (the dump does not record them; an ordinary op's cost, which the scheduler waits on only when
the interval is longer), and a sync or pure op's delay, which the scheduler's clock does not wait for either (its
placement reads it as a load's load-to-use, to rank)."""
import json


def load(path):
    d = json.load(open(path))
    why = no_replay(d)
    if why:
        raise ValueError("%s: %s" % (path, why))
    return d


def no_replay(d):
    """None when this replica's clock is the scheduler's for the dump; else why not. The replica is the fixed-cost
    clock only: a dump made under the in-order issue clock (core issue_width stated) is not replayed by it, nor are
    the pop result delays, per-port intervals and rates that clock and the unit Steps add (the dump does not record
    them)."""
    if (d.get("core") or {}).get("issue_width"):
        return ("the dump's clock is the in-order issue clock (vpu_issue_width %s), which this replica does not "
                "model" % d["core"]["issue_width"])
    return None


def no_bound(d):
    """None when the block can be bounded; else why not: it holds opaque ops (the scheduler's OPAQUE_DOC: a unit op
    no declaration names, or a region op holding one), whose cost is not known -- the dump's "cost" for them is
    the ordinary op's convention the scheduler ranks with, not a cost of the op -- so no bound is one of the
    block. The replay (replay) still replays the scheduler's clock, convention included."""
    idx = [i for i, o in enumerate(d["ops"]) if o.get("opaque")]
    if not idx:
        return None
    return "no lower bound: the block holds %d opaque op(s) of unknown cost (%s)" % (
        len(idx), ", ".join(sorted({d["ops"][i]["name"] for i in idx})))


def replay(d, order, check=True, novset=False):
    ops = d["ops"]
    n = d["n"]
    init = d["init"]
    t = init["t0"]
    t0 = t
    wait = 0.0
    vt = tuple(init["vt0"]) if init["vt0"] else None
    fifo = {u: list(v) for u, v in init["fifo0"].items()}
    busy = {}
    vset = d["vset_loop"] if init["loop"] else d["vset"]
    if novset:
        vset = 0.0      # the CP model's clock: vtype changes at the block's own level cost nothing
    nvset = 0
    pos = {i: k for k, i in enumerate(order)}
    assert sorted(order) == list(range(n))
    if check:
        for i in range(n):
            for p in ops[i]["preds"]:
                if pos[p] > pos[i]:
                    raise ValueError("order breaks dependency %d -> %d" % (p, i))
    users = [[] for _ in range(n)]
    for i in range(n):
        for p in ops[i]["reads"]:
            users[p].append(i)
    uses_left = [len(u) for u in users]
    live = peak = 0
    held = {(u, r): v for u, r, v in init["held0"]}
    budget = {(u, r): v for u, r, v in init["budget"]}
    over = []
    start = {}

    for i in order:
        o = ops[i]
        role = o["role"]
        if users[i] or o["escapes"]:
            live += o["regs"]
        for p in o["reads"]:
            uses_left[p] -= 1
            if uses_left[p] == 0 and not ops[p]["escapes"]:
                live -= ops[p]["regs"]
        peak = max(peak, live)
        if role:
            for u, r, dd in o["amt"]:
                held[(u, r)] = held.get((u, r), 0) + dd
                if held[(u, r)] > budget[(u, r)] + 1e-9:
                    over.append((i, u, r, held[(u, r)]))
            un = o["unit"] or {}
            if busy.get(role[0], t) > t:
                wait += busy[role[0]] - t
                t = busy[role[0]]
            if role[1] == "sync":
                start[i] = t - t0
                _, interval = un.get("sync", (0, 0))
                if interval:
                    busy[role[0]] = t + interval
                t += d["core"]["sync"]
            elif role[1] == "push":
                start[i] = t - t0
                t += d["core"]["push"]
                base = t
                k, delay = un.get("push", (0, 0))
                if k:
                    fifo.setdefault(role[0], []).extend([base + delay] * k)
            else:
                k = un.get("pop", 0)
                q = fifo.get(role[0])
                ready = t
                for _ in range(k):
                    if q:
                        ready = max(ready, q.pop(0))
                if ready > t:
                    wait += ready - t
                    t = ready
                start[i] = t - t0
                t += d["core"]["pop"]
            continue
        rg = o.get("region")
        if rg:
            fv = tuple(rg["first_vt"]) if rg["first_vt"] else None
            if fv and vt is not None and fv != vt:
                t += vset
                nvset += 1
            start[i] = t - t0
            t += rg["inner"]
            wait += rg["wait"]
            nvset += rg["nvset"]
            if rg["exit_vt"]:
                vt = tuple(rg["exit_vt"])
            continue
        v = tuple(o["vt"]) if o["vt"] else None
        if v and v != vt:
            if vt is not None:
                t += vset
                nvset += 1
            vt = v
        start[i] = t - t0
        t += o["cost"]
    return {"est": t - t0, "wait": wait, "nvset": nvset, "peak": peak, "over": over, "start": start}


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        d = load(f)
        r = replay(d, d["order"])
        r.pop("start")
        print(f.split("/")[-1], "replay", r, "| dump est", d["est"], "wait", d["wait"], "nvset", d["nvset"], "peak", d["peak"])
