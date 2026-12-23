"""Simple lower bounds of a dumped block's makespan on the model clock (vtype changes not counted):
  work      sum of the kept ops' clock costs (single issue)
  cpath     longest path through the DG with op costs and unit result delays (infinite issue width)
  cp+work   max over pops p of: head(p) + work of ops that must follow p (incl. p)  [head = longest path to p's start]
A block that holds an opaque op (clock.no_bound) has none: every bound is None and "no_bound" says why."""
import json, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
import clock
import cpsolve


def bounds(d):
    from clock import no_replay
    why = no_replay(d)
    if why:
        return {"refused": why}
    why = clock.no_bound(d)
    if why:
        return {"work": None, "cpath": None, "head_plus_tail_work": None, "no_bound": why}
    ops = d["ops"]; n = d["n"]
    dur = [cpsolve.dur_of(d, i) for i in range(n)]
    # FIFO entry of each pop (same as cpsolve)
    entries, head_ = {}, {}
    for u, rd in d["init"]["fifo0"].items():
        entries[u] = [("fixed", r - d["init"]["t0"]) for r in rd]
    for i in range(n):
        o = ops[i]
        if o["role"] and o["role"][1] == "push":
            k, delay = (o["unit"] or {}).get("push", (0, 0))
            entries.setdefault(o["role"][0], []).extend([("push", i, delay)] * k)
    extra = {}
    for j in range(n):
        o = ops[j]
        if o["role"] and o["role"][1] == "pop":
            u = o["role"][0]; k = (o["unit"] or {}).get("pop", 0); h = head_.get(u, 0)
            extra[j] = entries.get(u, [])[h:h + k]; head_[u] = h + k
            f = (o["unit"] or {}).get("from")
            if f is not None:
                # the pop waits for the push the dump pairs it with, not for an entry of the unit's FIFO
                extra[j] = extra[j] + [("push", f, (ops[f]["unit"] or {}).get("push", (0, 0))[1])]
    est = [0.0] * n
    for j in range(n):
        e = 0.0
        for p in ops[j]["preds"]:
            e = max(e, est[p] + dur[p])
        for x in extra.get(j, []):
            e = max(e, x[1] if x[0] == "fixed" else est[x[1]] + dur[x[1]] + x[2])
        est[j] = e
    cpath = max(est[i] + dur[i] for i in range(n))
    # successors closure work: ops that must come after j (descendants incl. FIFO edges)
    succ = [[] for _ in range(n)]
    for j in range(n):
        for p in ops[j]["preds"]:
            succ[p].append(j)
        for x in extra.get(j, []):
            if x[0] == "push":
                succ[x[1]].append(j)
    best = 0.0
    import functools
    desc = [None] * n
    for i in range(n - 1, -1, -1):
        s = 1 << i
        for c in succ[i]:
            s |= desc[c]
        desc[i] = s
    for j in range(n):
        if ops[j]["role"] and ops[j]["role"][1] == "pop":
            w = sum(dur[k] for k in range(n) if (desc[j] >> k) & 1)
            best = max(best, est[j] + w)
    return {"work": sum(dur), "cpath": cpath, "head_plus_tail_work": best}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f.split("/")[-1], json.dumps(bounds(json.load(open(f)))))
