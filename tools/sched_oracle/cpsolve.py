"""CP-SAT oracle for one dumped block (the generic scheduler's PYTORCHSIM_UNIT_SCHED_DUMP) on its model clock.

Model (times in clock steps x S, S the least integer making every duration integral):
  - one interval per kept op, duration = its clock cost (push/pop/vector/scalar; a region op: its recorded inner time);
    ops of cost 0 with no unit role and no registers (constants) are dropped and put back before their first user
  - single issue: NoOverlap over all intervals (the clock issues one op at a time)
  - precedence: s_j >= s_i + d_i for every dependency (the scheduler's DG after the relax edges)
  - unit results: a pop that takes FIFO entry e (entries in push order, k per push as the pairing gave) starts at or
    after the end of e's push plus the push's declared delay
  - unit resources: per (unit, resource) a reservoir over op start times with the declared amounts, level within
    [0, guaranteed budget] (starting at the block's entry level)
  - vector registers: cumulative over live intervals [issue, last use) with the value's registers, capacity CAP
  - NOT modelled: vtype-change cost (a setup; dropping it keeps the lower bound valid), and the interval a sync op
    holds its unit (Step "interval"; dropping it keeps the bound valid too). The CP order is replayed on the exact
    clock replica (clock.py), which charges both.
Objective: makespan. Hint: the heuristic's order (its replayed start times).
A block that holds an opaque op (clock.no_bound: a unit op no declaration names, of unknown cost) is not solved:
the result says "no_bound" and gives no bound and no order."""
import json
import math
import sys
import time
from fractions import Fraction

sys.path.insert(0, __import__("os").path.dirname(__file__))
import clock


def scale_of(vals, cap=1024):
    den = 1
    for v in vals:
        f = Fraction(v).limit_denominator(cap)
        if abs(float(f) - v) > 1e-9:
            raise ValueError("value %r not a fraction with denominator <= %d" % (v, cap))
        den = den * f.denominator // math.gcd(den, f.denominator)
    return den


def starts_of(d, order):
    """Start time of every op in `order` on the exact clock (the replica's), for the hint."""
    ops = d["ops"]
    st = {}
    # re-run the replica, recording starts: copy of clock.replay's walk
    init = d["init"]
    t = init["t0"]; t0 = t
    vt = tuple(init["vt0"]) if init["vt0"] else None
    fifo = {u: list(v) for u, v in init["fifo0"].items()}
    pushed = {}       # push -> when its results are ready (a pop the dump pairs with it waits for it: "from")
    vset = d["vset_loop"] if init["loop"] else d["vset"]
    for i in order:
        o = ops[i]
        role = o["role"]
        if role:
            un = o["unit"] or {}
            if role[1] == "sync":
                # the replica of clock.replay without the unit interval (the CP model has none either)
                st[i] = t - t0
                t += d["core"]["sync"]
            elif role[1] == "push":
                st[i] = t - t0
                t += d["core"]["push"]
                k, delay = un.get("push", (0, 0))
                pushed[i] = t + delay
                if k:
                    fifo.setdefault(role[0], []).extend([t + delay] * k)
            else:
                k = un.get("pop", 0)
                q = fifo.get(role[0]); ready = t
                if un.get("from") is not None:
                    ready = max(ready, pushed[un["from"]])
                for _ in range(k):
                    if q:
                        ready = max(ready, q.pop(0))
                t = max(t, ready)
                st[i] = t - t0
                t += d["core"]["pop"]
            continue
        rg = o.get("region")
        if rg:
            fv = tuple(rg["first_vt"]) if rg["first_vt"] else None
            if fv and vt is not None and fv != vt:
                t += vset
            st[i] = t - t0
            t += rg["inner"]
            if rg["exit_vt"]:
                vt = tuple(rg["exit_vt"])
            continue
        v = tuple(o["vt"]) if o["vt"] else None
        if v and v != vt:
            if vt is not None:
                t += vset
            vt = v
        st[i] = t - t0
        t += o["cost"]
    return st


def dur_of(d, i):
    """The op's length on the single issue line: its cost (a region op: its recorded inner time)."""
    o = d["ops"][i]
    if o.get("region"):
        return o["region"]["inner"]
    if o["role"]:
        return d["core"][o["role"][1]]
    if o.get("region"):
        return o["region"]["inner"]
    return o["cost"]


def build_and_solve(d, cap, limit_s, workers=8, hint=True, log=False, fix_hint=False, skip=(), lul=False):
    why = clock.no_bound(d)
    if why:
        return {"status": "NO_BOUND", "no_bound": why, "cp_lower_bound": None}
    try:
        from ortools.sat.python import cp_model
    except ModuleNotFoundError:
        raise SystemExit("cpsolve: the CP-SAT solver is the optional dependency ortools: pip install '.[sched-oracle]' "
                         "at the repository root (or pip install 'ortools>=9.15')")
    ops = d["ops"]; n = d["n"]
    users = [[] for _ in range(n)]
    for i in range(n):
        for p in ops[i]["reads"]:
            users[p].append(i)
    dropped = set(i for i in range(n) if not ops[i]["role"] and not ops[i].get("region") and ops[i]["cost"] == 0
                  and (ops[i]["regs"] == 0 or not (users[i] or ops[i]["escapes"])))
    keep = [i for i in range(n) if i not in dropped]
    # dependencies among kept ops: through dropped ops, transitively
    kpred = {}
    for i in range(n):
        ps = set()
        for p in ops[i]["preds"]:
            if p in dropped:
                ps |= kpred.get(p, set())
            else:
                ps.add(p)
        kpred[i] = ps
    delays = [o["unit"]["push"][1] for o in ops if o["unit"] and "push" in o["unit"]]
    S = scale_of([dur_of(d, i) for i in keep] + delays + [d["vset"]])
    amts = [a[2] for o in ops for a in o["amt"]] + [h[2] for h in d["init"]["held0"]] + [b[2] for b in d["init"]["budget"]]
    A = scale_of(amts)
    dur = {i: int(round(dur_of(d, i) * S)) for i in keep}
    heur = clock.replay(d, d["order"])
    hst = heur.pop("start")
    H = int(math.ceil((heur["est"] + 1) * S)) + sum(dur.values())
    m = cp_model.CpModel()
    s = {i: m.NewIntVar(0, H, "s%d" % i) for i in keep}
    iv = {i: m.NewFixedSizeIntervalVar(s[i], dur[i], "iv%d" % i) for i in keep}
    m.AddNoOverlap([iv[i] for i in keep])
    for j in keep:
        for p in kpred[j]:
            m.Add(s[j] >= s[p] + dur[p])
    # lul: a loaded vector's use issues no earlier than load_to_use after the load's issue (the scheduler ranks by
    # this distance -- Sched.stall -- but its clock does not charge it: lulclock=0)
    n_lul = 0
    if lul:
        L = int(round(d["core"]["load_to_use"] * S))
        for j in keep:
            for p in set(ops[j]["reads"]):
                if p in s and ops[p]["load"] and ops[p]["regs"]:
                    m.Add(s[j] >= s[p] + L)
                    n_lul += 1
    # FIFO entries per unit: initial entries (fixed ready times), then the pushes in their order
    t0 = d["init"]["t0"]
    entries = {}
    for u, rd in d["init"]["fifo0"].items():
        entries[u] = [("fixed", r - t0) for r in rd]
    pushes = sorted(i for i in keep if ops[i]["role"] and ops[i]["role"][1] == "push")
    for i in pushes:
        k, delay = (ops[i]["unit"] or {}).get("push", (0, 0))
        entries.setdefault(ops[i]["role"][0], []).extend([("push", i, delay)] * k)
    pops = sorted(i for i in keep if ops[i]["role"] and ops[i]["role"][1] == "pop")
    head = {}
    n_wait_cons = 0
    for j in pops:
        u = ops[j]["role"][0]
        k = (ops[j]["unit"] or {}).get("pop", 0)
        q = entries.get(u, [])
        h = head.get(u, 0)
        f = (ops[j]["unit"] or {}).get("from")
        # a pop the dump pairs with a push ("from") waits for that push, not for an entry of the unit's FIFO
        paired = [("push", f, (ops[f]["unit"] or {}).get("push", (0, 0))[1])] if f is not None and f in s else []
        for e in q[h:h + k] + paired:
            if "pop" in skip:
                continue
            if e[0] == "fixed":
                m.Add(s[j] >= int(math.ceil(e[1] * S)))
            else:
                m.Add(s[j] >= s[e[1]] + dur[e[1]] + int(round(e[2] * S)))
            n_wait_cons += 1
        head[u] = h + k
    # unit reservoirs
    held0 = {(u, r): v for u, r, v in d["init"]["held0"]}
    for u, r, b in ([] if "res" in skip else d["init"]["budget"]):
        ev = [(i, a[2]) for i in keep for a in ops[i]["amt"] if a[0] == u and a[1] == r and a[2]]
        if not ev:
            continue
        h0 = held0.get((u, r), 0)
        m.AddReservoirConstraint([s[i] for i, _ in ev], [int(round(x * A)) for _, x in ev],
                                 int(round(-h0 * A)), int(math.floor((b - h0) * A + 1e-6)))
    # registers
    M = m.NewIntVar(0, H, "makespan")
    for i in keep:
        m.Add(M >= s[i] + dur[i])
    rint, rdem = [], []
    for i in keep:
        rg = ops[i]["regs"]
        if not rg or not (users[i] or ops[i]["escapes"]):
            continue
        if ops[i]["escapes"]:
            e = M
        else:
            us = [u for u in users[i] if u in s]
            if not us:
                continue
            e = m.NewIntVar(0, H, "e%d" % i)
            m.AddMaxEquality(e, [s[u] for u in us])
        sz = m.NewIntVar(0, H, "z%d" % i)
        rint.append(m.NewIntervalVar(s[i], sz, e, "r%d" % i))
        rdem.append(rg)
    if rint and cap and "cum" not in skip:
        m.AddCumulative(rint, rdem, cap)
    m.Minimize(M)
    if hint:
        for i in keep:
            m.AddHint(s[i], int(round(hst[i] * S)))
            if fix_hint:
                m.Add(s[i] == int(round(hst[i] * S)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = limit_s
    solver.parameters.num_workers = workers
    solver.parameters.log_search_progress = log
    t_ = time.time()
    status = solver.Solve(m)
    wall = time.time() - t_
    out = {"status": solver.StatusName(status), "wall": wall, "S": S, "A": A, "kept": len(keep), "dropped": len(dropped),
           "cap": cap, "lul": lul, "lul_edges": n_lul, "limit_s": limit_s, "workers": workers, "hint": hint,
           "heur_replay": heur, "work_sum": sum(dur.values()) / S}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out["cp_model_makespan"] = solver.Value(M) / S
        out["cp_lower_bound"] = solver.BestObjectiveBound() / S
        korder = sorted(keep, key=lambda i: (solver.Value(s[i]), i))
        order = reinsert(d, korder, dropped, users)
        out["order"] = order
        out["cp_replay"] = {k_: v_ for k_, v_ in clock.replay(d, order).items() if k_ != "start"}
    else:
        out["cp_lower_bound"] = solver.BestObjectiveBound() / S
    # the heuristic's own makespan in the CP model (no vset): its replay minus vset charges
    top_vset = heur["nvset"] - sum(o["region"]["nvset"] for o in ops if o.get("region"))
    out["heur_model_makespan"] = clock.replay(d, d["order"], novset=True)["est"]
    if "order" in out:
        out["cp_replay_novset"] = clock.replay(d, out["order"], novset=True)["est"]
    return out


def reinsert(d, korder, dropped, users):
    """Dropped ops (constants) put back right before their first user, after their own preds."""
    ops = d["ops"]
    before = {}
    tail = []
    pos = {i: k for k, i in enumerate(korder)}
    for i in sorted(dropped):
        us = [u for u in users[i] if u in pos]
        if us:
            before.setdefault(min(us, key=lambda u: pos[u]), []).append(i)
        else:
            tail.append(i)
    out = []
    placed = set()
    for i in korder:
        for c in before.get(i, []):
            out.append(c)
        out.append(i)
    out = [c for c in tail] + out if all(not ops[c]["preds"] for c in tail) else out + tail
    # make sure dropped ops come after their preds (move forward if needed)
    for _ in range(3):
        pos = {i: k for k, i in enumerate(out)}
        bad = [c for c in dropped if any(pos[p] > pos[c] for p in ops[c]["preds"])]
        if not bad:
            break
        for c in bad:
            out.remove(c)
            pos = {i: k for k, i in enumerate(out)}
            k = max(pos[p] for p in ops[c]["preds"]) + 1
            out.insert(k, c)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dump"); ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--time", type=float, default=60); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--nohint", action="store_true"); ap.add_argument("--lul", action="store_true"); ap.add_argument("--out"); ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    d = clock.load(a.dump)
    cap = a.cap or d["vector_registers"]
    if a.cap == -1:
        cap = max(d["limit"], d["peak"])      # what the heuristic itself was held to / reached
    r = build_and_solve(d, cap, a.time, a.workers, not a.nohint, a.log, lul=a.lul)
    r["dump"] = a.dump; r["sig"] = d["sig"]; r["n"] = d["n"]
    print(json.dumps({k: v for k, v in r.items() if k != "order"}))
    if a.out:
        json.dump(r, open(a.out, "w"))
