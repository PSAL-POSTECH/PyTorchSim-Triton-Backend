"""The placement generic-critical (generic_sched/critical.py) run offline on dumped blocks: the module the
compiler runs, not a replica.

  python3 critical_check.py <dump.json | directory of dumps> ... [--set name=value ...] [--json out.json]
                            [--detail] [--no-list]

A dump is what a compile with PYTORCHSIM_UNIT_SCHED_DUMP=<dir> writes a block (scheduler.Sched.dump_block). One
written under generic-critical holds the block's model ("critical": {"model": ...}) and is ordered from it. An older
one (written under the list placement) is read into a model here (model_from_dump), with what such a dump does not
record taken as follows, each a limit of the check on OLD dumps only:
  - whether an op has a result: every op but a store, a push, an async op, an op of unknown effects and a region op;
  - a vector mask result: none (the dump has no result types);
  - a value's registers: the dump's, which the list placement zeroed for a value whose uses are far apart
    (scheduler.Sched.schedule's `far` rule). Column `peak*` counts with them put back from the op's vector
    configuration; `peak` with the dump's own, as the dump's own `peak` field was counted;
  - binds and faults: not in a dump (a function of the unit's state): the offline check cannot walk the
    declarations as the compiler does after ordering.

Per block and per order (program order; the dumped list placement; stage 1 alone; stages 1 + 2), it reports
  valid     critical.check_order: a permutation, every dependence forward, each pop behind its producer, each unit's
            pushes / pops / sync ops in program order, no unit resource above its budget
  peak      the most vector registers live at once (critical.live_registers), median, 90th percentile, and the ops
            issued with more live than the core has
  forced    stage 2's placements made without a free cycle (phase D), and the virtual length (the last virtual cycle)
and, with --detail, what is live at the peak and the distances in instructions from a producer to its first user.
Decides nothing; nothing here is a measurement of the simulator."""
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from pytorchsim_triton_compiler.targets.tpu.generic_sched import critical  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu.generic_sched import scheduler  # noqa: E402


def on_demand_units():
    """The units whose declaration states ordering: on_demand (read from the unit files, none registered)."""
    return {n for n in scheduler.unit_files() if scheduler._declaration(n).get("ordering") == "on_demand"}


def _ceil(x):
    return int(math.ceil(float(x) - 1e-9))


def model_from_dump(d, on_demand):
    """The block model (critical.FIELDS) of a dump; see the module's doc for what an old dump leaves out."""
    if (d.get("critical") or {}).get("model"):
        return critical.model_from_json(d["critical"]["model"]), False
    ops, n = d["ops"], d["n"]
    core, iss = d["core"], d.get("issue") or {}
    if not core.get("issue_width"):
        raise SystemExit("%s: the dump's core states no issue_width: generic-critical needs the issue model" % d["sig"])
    m = {k: [None] * n for k in ("kind", "region", "span_cycles", "preds", "reads", "noinst", "const", "cls", "mops",
                                 "lat", "role", "asyn", "async_lat", "push_delay", "holds", "room", "producer", "amt",
                                 "regs", "escapes", "vt", "load", "store", "mask", "vector", "result", "assoc")}
    lul = _ceil(core.get("load_to_use") or 0)
    for i, o in enumerate(ops):
        u = o.get("unit") or {}
        clk = u.get("clk") or {}
        role = tuple(o["role"]) if o["role"] else None
        region = o.get("region") is not None
        noinst = o["name"] in scheduler.NO_INSTRUCTION
        held = [(k, c, a, use) for k, c, a, use in clk.get("held", [])]
        used = max([_ceil(a / c) for _, c, a, use in held if use] + [0])
        cls, lat = None, 0
        if noinst or region:
            pass
        elif role or (clk and not o["async"]):
            cls = "unit"
            lat = 0 if (role and role[1] == "push") else max(_ceil(clk.get("delay", 0)), used)
        elif o["slot"] == "vmem":
            cls, lat = ("load", lul) if o["load"] else ("store", 0)
        else:
            cls, lat = ("valu" if o["slot"] == "valu" else "op"), int(o.get("lat") or 0)
        store = o["slot"] == "vmem" and not o["load"]
        m["kind"][i], m["region"][i] = o["kind"], region
        m["span_cycles"][i] = _ceil((o["region"] or {}).get("inner", 0)) if region else 0
        m["preds"][i], m["reads"][i] = list(o["preds"]), list(o["reads"])
        m["noinst"][i], m["const"][i] = noinst, o["name"] == "arith.constant"
        m["cls"][i], m["mops"][i], m["lat"][i] = cls, int(o.get("mops") or 1), lat
        m["role"][i], m["asyn"][i] = role, bool(o["async"])
        m["async_lat"][i] = (_ceil(max([a / c for _, c, a, _ in held] + [0.0]) + clk.get("delay", 0))
                             if o["async"] else 0)
        m["push_delay"][i] = max(_ceil((u.get("push") or (0, 0))[1]), used) if role and role[1] == "push" else 0
        m["holds"][i] = [] if o["async"] else [(k, c, a) for k, c, a, _ in held]
        m["room"][i] = [] if o["async"] else [(k, c) for k, c in clk.get("room", [])]
        frm = u.get("from")
        m["producer"][i] = frm if isinstance(frm, int) and not isinstance(frm, bool) else None
        m["amt"][i] = [tuple(a) for a in o["amt"]]
        m["regs"][i], m["escapes"][i] = int(o["regs"]), bool(o["escapes"])
        m["vt"][i] = tuple(o["vt"]) if o["vt"] else None
        m["load"][i], m["store"][i], m["mask"][i] = bool(o["load"]), store, False
        m["vector"][i] = bool(o["regs"] or o["vt"] or cls in ("valu", "load", "store", "unit"))
        m["assoc"][i] = scheduler.ACCUMULATES.get(o["name"]) or (
            scheduler.SCALAR_ACCUMULATES.get(o["name"]) if not o["vt"] else None)
        m["result"][i] = not (store or (role and role[1] == "push") or o["async"] or region
                              or o["kind"] in ("barrier", "opaque"))
    init = d["init"]
    m.update(n=n, held0={(u, r): v for u, r, v in init["held0"]}, budget={(u, r): v for u, r, v in init["budget"]},
             width=int(core["issue_width"]), valu=iss.get("valu_slots"),
             ports=tuple(iss["spad_ports"]) if iss.get("spad_ports") else None, mem=core.get("lsq_request_entries"),
             mem_issue=iss.get("mem_issue"), store_buffer=iss.get("store_buffer"),
             vset_cycles=iss.get("vset_cycles"), on_demand=set(on_demand), registers=int(d["vector_registers"]))
    return m, True


def restored_registers(m):
    """The registers of every value with the list placement's `far` zeroing undone: a vector result whose dump
    states 0 registers holds its vector configuration's register group (a power of two)."""
    out = list(m["regs"])
    for i in range(m["n"]):
        if not out[i] and m["vt"][i] and m["result"][i] and not m["noinst"][i]:
            g = 1
            while g < m["vt"][i][1]:
                g *= 2
            out[i] = g
    return out


def first_user_distances(m, order):
    """Per class of producer -- a critical unit's pop, an on-demand unit's pop, a vector load -- the distances, in
    instructions of the order (ops that are no instruction not counted), from the op to its first reader (through
    ops that are no instruction). {class: sorted distances}."""
    n = m["n"]
    pos, k = [0] * n, 0
    for x in order:
        pos[x] = k
        k += 0 if m["noinst"][x] else 1
    first = [None] * n

    def note(p, at):
        if first[p] is None or at < first[p]:
            first[p] = at
    carried = {}
    for i in range(n):          # program order: a renamed register's readers are its source's
        srcs = set()
        for p in m["reads"][i]:
            srcs |= carried.get(p, {p})
        if m["noinst"][i]:
            carried[i] = srcs
    for i in range(n):
        if m["noinst"][i]:
            continue
        for p in m["reads"][i]:
            for q in carried.get(p, {p}):
                note(q, pos[i])
    out = {"pop (critical unit)": [], "pop (on-demand unit)": [], "vector load": []}
    for i in range(n):
        if first[i] is None:
            continue
        r = m["role"][i]
        if r and r[1] == "pop":
            out["pop (on-demand unit)" if r[0] in m["on_demand"] else "pop (critical unit)"].append(first[i] - pos[i])
        elif m["load"][i]:
            out["vector load"].append(first[i] - pos[i])
    return {k_: sorted(v) for k_, v in out.items()}


def quantiles(v):
    if not v:
        return None
    return {"n": len(v), "min": v[0], "median": v[len(v) // 2], "p90": v[int(len(v) * 0.9)], "max": v[-1]}


def run_one(path, st, on_demand, detail=False, with_list=True):
    d = json.load(open(path))
    m, old = model_from_dump(d, on_demand)
    names = [o["name"] for o in d["ops"]]
    row = {"file": os.path.basename(path), "n": m["n"], "old_dump": old}
    orders = {"program": list(range(m["n"]))}
    if with_list and d.get("order") and not (d.get("critical") or {}).get("model"):
        orders["list (dumped)"] = d["order"]
    t0 = time.time()
    try:
        s1 = critical.order_block(m, dict(st, stage2=False))
        full = critical.order_block(m, st)
    except critical.Unorderable as why:
        row["unorderable"] = str(why)
        return row
    row["seconds"] = round(time.time() - t0, 2)
    orders["stage 1"] = s1["order"]
    orders["stage 1+2"] = full["order"]
    row.update(nodes=full["graph"]["nodes"], capacity_edges=full["graph"]["capacity_edges"],
               virtual_cycles=full["graph"]["virtual_cycles"], forced=len(full["forced"]),
               fixed=full["stats"].get("fixed", 0), movable=full["stats"].get("movable", 0),
               moved=full["stats"].get("moved", 0), held_to_frontier=full["stats"].get("held_to_frontier", 0),
               segments=[s for s in full["segments"] if s["ops"] > 2], orders={})
    restored = restored_registers(m) if old else None
    for name, order in orders.items():
        bad, held = critical.check_order(m, order)
        live = critical.live_registers(m, order)
        o = {"valid": not bad, "problems": bad, "peak": live["peak"], "median": live["median"], "p90": live["p90"],
             "over": live["over"], "max_held": {"%s.%s" % k: v for k, v in held.items()}}
        if restored is not None:
            lr = critical.live_registers(m, order, restored)
            o.update(peak_restored=lr["peak"], over_restored=lr["over"])
        if detail:
            by = {}
            for i, g in live["held"].items():
                by[names[i]] = by.get(names[i], 0) + g
            o["live_at_peak"] = dict(sorted(by.items(), key=lambda kv: -kv[1]))
            o["first_user"] = {k_: quantiles(v) for k_, v in first_user_distances(m, order).items()}
        row["orders"][name] = o
    return row


def main(argv):
    paths, sets, out, detail, with_list = [], {}, None, False, True
    it = iter(argv)
    for a in it:
        if a == "--set":
            k, v = next(it).split("=", 1)
            sets[k] = {"true": True, "false": False}.get(v.lower(), None)
            if sets[k] is None:
                sets[k] = int(v, 0)
        elif a == "--json":
            out = next(it)
        elif a == "--detail":
            detail = True
        elif a == "--no-list":
            with_list = False
        elif os.path.isdir(a):
            paths += sorted(glob.glob(os.path.join(a, "*.json")))
        else:
            paths.append(a)
    if not paths:
        raise SystemExit(__doc__)
    st = critical.settings(sets)
    on_demand = on_demand_units()
    print("settings:", {k: v for k, v in st.items() if v != critical.SETTINGS[k][0]} or "defaults",
          "| on-demand units:", sorted(on_demand))
    rows = []
    cols = ("program", "list (dumped)", "stage 1", "stage 1+2")
    print("%-34s %6s %6s %5s | %s | %6s %7s %5s" % ("block", "ops", "nodes", "cap", " | ".join(
        "%-21s" % (c + " ok/peak/peak*") for c in cols), "forced", "virtual", "s"))
    for p in paths:
        r = run_one(p, st, on_demand, detail, with_list)
        rows.append(r)
        if "unorderable" in r:
            print("%-34s %6d UNORDERABLE: %s" % (r["file"][:34], r["n"], r["unorderable"]))
            continue
        cells = []
        for c in cols:
            o = r["orders"].get(c)
            cells.append("%-21s" % ("-" if o is None else "%s %4d %4s" % (
                "ok " if o["valid"] else "BAD", o["peak"], o.get("peak_restored", ""))))
        print("%-34s %6d %6d %5d | %s | %6d %7d %5.1f" % (r["file"][:34], r["n"], r["nodes"], r["capacity_edges"],
                                                         " | ".join(cells), r["forced"], r["virtual_cycles"],
                                                         r["seconds"]))
        if detail:
            for c in cols:
                o = r["orders"].get(c)
                if o:
                    print("    %-14s median %d p90 %d over %d; live at peak %s" % (
                        c, o["median"], o["p90"], o["over"], dict(list(o["live_at_peak"].items())[:6])))
                    print("    %-14s first user: %s" % ("", o["first_user"]))
            print("    segments:", r["segments"], "fixed", r["fixed"], "movable", r["movable"], "moved", r["moved"],
                  "held to the frontier", r["held_to_frontier"])
    bad = [(r["file"], c) for r in rows for c, o in r.get("orders", {}).items()
           if not o["valid"] and c in ("stage 1", "stage 1+2")]
    un = [r["file"] for r in rows if "unorderable" in r]
    print("%d block(s); invalid new orders: %s; unorderable: %s" % (len(rows), bad or "none", un or "none"))
    if out:
        with open(out, "w") as f:
            json.dump({"settings": st, "on_demand": sorted(on_demand), "rows": rows}, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
