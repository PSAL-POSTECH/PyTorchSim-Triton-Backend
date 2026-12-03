"""Offline replica of the generic scheduler's block clock (scheduler.Sched.advance, paired), driven by a
dumped block (cpdump) and an order: each op's cost in turn, a pop waiting for the pushes it takes. Also the
register count and unit levels. Returns the start (issue) time of every op too."""
import json


def load(path):
    return json.load(open(path))


def replay(d, order, check=True, novset=False):
    ops = d["ops"]
    n = d["n"]
    init = d["init"]
    t = init["t0"]
    t0 = t
    wait = 0.0
    vt = tuple(init["vt0"]) if init["vt0"] else None
    fifo = {u: list(v) for u, v in init["fifo0"].items()}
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
            if role[1] == "push":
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
