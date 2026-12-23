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
    """None when this replica's clock is the scheduler's for the dump; else why not. Two clocks: the fixed-cost one
    (replay) and the in-order issue one (core issue_width stated: replay_inorder), which needs the facts a dump
    records since the scheduler states each op's issue slot, result latency and unit rates (ops' "slot", "lat",
    "unit"."clk"; init "cyc0", "rate0"). Not replayed by either: a kept loop's own body (a region op is its recorded
    time, its exit state shifted with it)."""
    if (d.get("core") or {}).get("issue_width") and ("cyc0" not in d["init"] or any("slot" not in o for o in d["ops"])):
        return ("the dump's clock is the in-order issue clock (vpu_issue_width %s) and the dump predates the facts "
                "its replay reads (an op's slot, result latency and unit rates)" % d["core"]["issue_width"])
    return None


def _capacity():
    """The scheduler's rate arithmetic (generic_sched/capacity.py), loaded from the tree this tool is in."""
    import importlib.util
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "..", "pytorchsim_triton_compiler", "targets", "tpu", "generic_sched",
                        "capacity.py")
    spec = importlib.util.spec_from_file_location("generic_sched_capacity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ops that are no instruction (scheduler.NO_INSTRUCTION): no slot, no vector configuration of their own
NO_INSTRUCTION = {"arith.bitcast", "vector.shape_cast", "arith.constant"}


def _issue_facts(o):
    """(slot class, micro-ops, vtype) of a dumped op as the scheduler's clock reads them. A dump that predates the
    micro-op split (no "mops") is read as the scheduler now reads the op: an op of NO_INSTRUCTION takes no slot and
    has no vtype, a unit's instruction (a pure op: its "clk" with no role) is one "unit" micro-op, an ordinary op
    with a vector configuration a "valu" one per register of its value."""
    vt = tuple(o["vt"]) if o["vt"] else None
    if "mops" in o:
        return o["slot"], o["mops"], vt
    if o["name"] in NO_INSTRUCTION:
        return None, 1, None
    slot = o["slot"]
    if slot is None or o["role"] or o.get("region"):
        return slot, 1, vt
    if (o["unit"] or {}).get("clk"):
        return "unit", 1, vt
    if slot == "op" and vt:
        slot = "valu"
    return slot, (vt[1] if vt else 1), vt


def replay_inorder(d, order, check=True, lat=True, split=True, vset=True, issue=None):
    """The in-order issue clock (scheduler.Sched.take_slot, advance and schedule's issue1, with issue_width
    stated) over `order`: an op waits for the operands it reads (a load's load_to_use, a unit or pure op's result,
    an ordinary op's result latency -- `lat` False leaves the last out, the clock before it was added), then issues
    its micro-ops (_issue_facts; `split` False: one), each a slot of the width (a vector load or store's also one of
    lsq_request_entries, a vector ALU one's one of the VALU slots; a constant none), a vtype change one more and the
    vsetvli's stall (the dump's issue "vset_cycles" from its issue; `vset` False: none), a unit or pure op first
    waiting for room on its rates and taking them. `issue`: {"valu_slots", "vset_cycles"} in place of the dump's
    (a dump that predates them states none)."""
    import math
    cap = _capacity()
    ops, n, init, core = d["ops"], d["n"], d["init"], d["core"]
    width, vmem, lul = core["issue_width"], core.get("lsq_request_entries"), core.get("load_to_use")
    iss = dict(d.get("issue") or {})
    iss.update(issue or {})
    valu = iss.get("valu_slots")
    vset_cycles = iss.get("vset_cycles") if vset else None
    ports = iss.get("spad_ports")
    port = {}

    def take_port(load, k):
        # scheduler.Sched.take_port: each micro-op a slot of the width alone, served at the first cycle from its
        # issue with a port of its kind and one of both left; a load's value counts from the last one served
        done = s["cyc"]
        for _ in range(k):
            c = take_slot("op")
            while True:
                n_ = port.get(c, (0, 0))
                if n_[0] + n_[1] < ports[2] and (n_[0] < ports[0] if load else n_[1] < ports[1]):
                    break
                c += 1
            port[c] = (n_[0] + 1, n_[1]) if load else (n_[0], n_[1] + 1)
            done = max(done, c)
        return done
    pos = {i: k for k, i in enumerate(order)}
    assert sorted(order) == list(range(n))
    if check:
        for i in range(n):
            for p in ops[i]["preds"]:
                if pos[p] > pos[i]:
                    raise ValueError("order breaks dependency %d -> %d" % (p, i))
    s = {"t": init["t0"], "cyc": init["cyc0"], "used": init["used0"], "cls": dict(init["cls0"]), "wait": 0.0}
    t0 = init["t0"]
    last = init["last0"]
    rate = {k: tuple(v) for k, v in init["rate0"].items()}
    fifo = {u: list(v) for u, v in init["fifo0"].items()}
    vt = tuple(init["vt0"]) if init["vt0"] else None
    nvset = 0
    ready, start = {}, {}
    pushed = {}       # push -> when its results are ready (a pop the dump pairs with it waits for it: "from")
    users = [[] for _ in range(n)]
    for i in range(n):
        for p in ops[i]["reads"]:
            users[p].append(i)
    uses_left = [len(u) for u in users]
    live = peak = 0

    def take_slot(cls, k=1):
        lim = vmem if cls == "vmem" else valu if cls == "valu" else None
        first = None
        for _ in range(k):
            c = math.floor(s["t"] + 1e-9)
            if c > s["cyc"]:
                s["cyc"], s["used"], s["cls"] = c, 0, {}
            frac = s["t"] - s["cyc"]
            if frac > s["used"] / width + 1e-9:
                s["used"], s["cls"] = math.ceil(frac * width - 1e-9), {}
            while s["used"] >= width or (lim and s["cls"].get(cls, 0) >= lim):
                s["cyc"], s["used"], s["cls"] = s["cyc"] + 1, 0, {}
            s["used"] += 1
            s["cls"][cls] = s["cls"].get(cls, 0) + 1
            s["t"] = s["cyc"] + s["used"] / width
            first = s["cyc"] if first is None else first
        return first

    def go_to(t):
        if t > s["t"]:
            s["wait"] += t - s["t"]
            s["t"] = t

    def room(clk):
        t = s["t"]
        for k, c in clk["room"]:
            t = max(t, cap.rate_room(rate.get(k), c, t, True))
        go_to(t)

    def take_rates(clk, at):
        end = at
        for k, c, a, use in clk["held"]:
            rate[k], _, e = cap.rate_take(rate.get(k), c, a, at, True)
            if use:
                end = max(end, e)
        return end

    for i in order:
        o = ops[i]
        if users[i] or o["escapes"]:
            live += o["regs"]
        for p in o["reads"]:
            uses_left[p] -= 1
            if uses_left[p] == 0 and not ops[p]["escapes"]:
                live -= ops[p]["regs"]
        peak = max(peak, live)
        role, un = o["role"], o["unit"] or {}
        if not role and not o.get("region"):
            # the op's vsetvli first: it waits for none of the op's operands (scheduler.Sched.vset_before)
            slot, k, v = _issue_facts(o)
            # a load or store keeps the configuration when its vl is the clock's (scheduler.Sched.vt_holds)
            if v and v != vt and not (slot == "vmem" and vt is not None and v[2] == vt[2]):
                if vt is not None:
                    c = take_slot("op")
                    if vset_cycles:
                        go_to(c + vset_cycles)
                    nvset += 1
                vt = v
        if o["name"] in NO_INSTRUCTION:
            # no instruction: it waits for nothing, its result is ready when its operands are
            start[i] = s["t"] - t0
            if any(p in ready for p in o["reads"]):
                ready[i] = max(ready.get(p, 0.0) for p in o["reads"])
            continue
        # an async op's dependents wait for it (scheduler.ROLE_DOC async)
        after = list(o["reads"]) + [p for p in o["preds"] if ops[p].get("async")]
        go_to(max([ready.get(p, 0.0) for p in after] + [s["t"]]))
        rr = None
        if role:
            clk = un["clk"]
            room(clk)
            if role[1] == "push":
                at = take_slot("unit")
                start[i] = at - t0
                base = s["t"]
                end = take_rates(clk, at)
                k, delay = un.get("push", (0, 0))
                pushed[i] = max(base + delay, end)
                if k:
                    fifo.setdefault(role[0], []).extend([max(base + delay, end)] * k)
            elif role[1] == "sync":
                at = take_slot("unit")
                start[i] = at - t0
                end = take_rates(clk, at)
                rr = max(at + clk["delay"], end)
            else:
                q = fifo.get(role[0])
                rd = s["t"]
                if un.get("from") is not None:
                    rd = max(rd, pushed[un["from"]])
                for _ in range(un.get("pop", 0)):
                    if q:
                        rd = max(rd, q.pop(0))
                go_to(rd)
                room(clk)
                at = take_slot("unit")
                start[i] = at - t0
                end = take_rates(clk, at)
                if clk["delay"] or end > at:
                    rr = max(at + clk["delay"], end)
        elif o.get("region"):
            rg = o["region"]
            shift = s["t"] - rg["t_in"]
            start[i] = s["t"] - t0
            s["t"] += rg["inner"]
            s["wait"] += rg["wait"]
            s["cyc"], s["used"], s["cls"] = rg["cyc"] + shift, rg["used"], dict(rg["cls"])
            rate.update({k: (v[0] + shift, v[1]) for k, v in rg["rate"].items()})
            nvset += rg["nvset"]
            if rg["exit_vt"]:
                vt = tuple(rg["exit_vt"])
        else:
            clk = un.get("clk")
            if clk:
                room(clk)
            if slot is None:
                last = s["t"]
                start[i] = last - t0
            else:
                if slot == "vmem" and ports and not clk:
                    c0 = math.floor(s["t"] + 1e-9)
                    served = take_port(bool(o["load"]), k if split else 1)
                    start[i] = max(c0, s["cyc"] if (k if split else 1) == 1 else c0) - t0
                    last = served if o["load"] else s["cyc"]
                else:
                    start[i] = take_slot(slot, k if split else 1) - t0
                    last = s["cyc"] if not clk else start[i] + t0
            if clk and clk.get("async"):
                rr = take_rates(clk, last) + clk["delay"]
            elif clk:
                rr = max(last + clk["delay"], take_rates(clk, last))
        if o.get("async"):
            ready[i] = rr
        elif lul and o["regs"] and o["load"]:
            ready[i] = last + lul
        elif o["regs"] and rr is not None:
            ready[i] = rr
        elif lat and o.get("lat") and not role:
            ready[i] = last + o["lat"]
    return {"est": s["t"] - t0, "wait": s["wait"], "nvset": nvset, "peak": peak, "over": [], "start": start}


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
    if d["core"].get("issue_width"):
        return replay_inorder(d, order, check=check)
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
    pushed = {}       # push -> when its results are ready (a pop the dump pairs with it waits for it: "from")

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
                pushed[i] = base + delay
                if k:
                    fifo.setdefault(role[0], []).extend([base + delay] * k)
            else:
                k = un.get("pop", 0)
                q = fifo.get(role[0])
                ready = t
                if un.get("from") is not None:
                    ready = max(ready, pushed[un["from"]])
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
