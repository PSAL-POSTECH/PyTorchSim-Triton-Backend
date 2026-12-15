"""Tables from declcheck output dirs. usage: summarize.py <tabledir> <outdir>...
  gate.tsv      per run (dir): unit, lib, seeds, configs, fewest sequences one config got in one seed, sequences,
                with / without a mutation, gate failures (UNSAFE_HANG, UNSAFE_FAULT, DECL_RAISE, INVALID) of each,
                the sync / pure ops whose declared timing fails (timing_gate.tsv), verdict PASS / FAIL
  classes.tsv   run, unit, mutation, tags, class, declaration verdict, count
  unsafe.tsv    every gate failure: run, seed, ci, si, mutation, tags, keys, decl, cpp
  capacity.tsv  capacity probes: per config and probe shape, the declared budget, the largest outstanding the model
                completed, the smallest it hung / faulted on, probes the declaration accepted and the model did not
  exit.tsv      exit test (declcheck.py exit_test): run, unit, mutation, kind (forgotten / empty / held), whether A
                holds sync / pure ops, class (SAME_* / DIFF_* / BFAIL_* / NO_B / B_ALONE_*), count. DIFF_FORGOTTEN /
                BFAIL_FORGOTTEN are gate failures (class UNSAFE_EXIT in classes.tsv, counted in gate.tsv)
  latency.tsv   declared delay vs the model's first / last pop ready - push issue
  timing.tsv    sync / pure ops (timed.jsonl): per run, op, its fields, element bits, registers and the unit's machine
                keys: the declared delay and interval; the model's ready - issue (count, least, most) and, for two
                such ops next to each other back to back, its ready spacing (count, least, most); least - declared
  timing_gate.tsv  the timing a sync / pure op's Step declares, judged per run and op (its name and its instruction's
                fields) over every configuration and shape timing.tsv has of it. The declared delay is the model's
                ready - issue when nothing ahead of the op holds it back, so it is never more than the model's least
                (DELAY_LONG where it is in some row) and it is the least in some row (DELAY_SHORT where it is in
                none: the model is slower than declared everywhere). Likewise the declared interval against the ready
                spacing of two such ops back to back: never more than the least spacing (INTERVAL_LONG), and equal
                to it in some row (INTERVAL_SHORT), judged where back-to-back pairs were seen (else NO_PAIRS, not a
                failure). Any of the four is a gate failure (gate.tsv timing_fail, verdict FAIL). The exit status is
                1 when a run's verdict is FAIL."""
import collections
import json
import os
import sys

GATE = ("UNSAFE_HANG", "UNSAFE_FAULT", "DECL_RAISE", "INVALID", "UNSAFE_EXIT")
x_rows = collections.Counter()
t = sys.argv[1]
os.makedirs(t, exist_ok=True)
g_rows, c_rows, u_rows, cap_rows, lat_rows = [], collections.Counter(), [], [], []
t_rows = collections.defaultdict(lambda: [[], []])
for o in sys.argv[2:]:
    run = os.path.basename(o.rstrip("/"))
    meta = json.load(open(o + "/meta.json"))
    rows = [json.loads(l) for l in open(o + "/cases.jsonl")]
    per = collections.Counter((r["seed"], r["ci"]) for r in rows)
    expect = [(s, ci) for s in meta["seeds"] for ci in range(meta["configs"])]
    fewest = min(per.get(k, 0) for k in expect) if expect else 0
    nm = [r for r in rows if not r["mut"]]
    m = [r for r in rows if r["mut"]]
    gn = sum(r["cls"] in GATE for r in nm)
    gm = sum(r["cls"] in GATE for r in m)
    g_rows.append([run, meta["unit"], meta["lib"], ",".join(map(str, meta["seeds"])), meta["configs"], fewest, len(rows),
                   len(nm), len(m), gn, gm])
    for r in rows:
        if "exit" in r:
            x_rows[(run, meta["unit"], r["mut"], r["exit"]["kind"], "sync/pure" if r["exit"].get("a_timed") else "",
                    r["exit"]["cls"])] += 1
        c_rows[(run, meta["unit"], r["mut"], "+".join(r["tags"]), r["cls"], r["decl"][0])] += 1
        if r["cls"] in GATE:
            u_rows.append((run, r["seed"], r["ci"], r["si"], r["mut"], "+".join(r["tags"]), json.dumps(r["keys"]),
                           json.dumps(r["decl"]), json.dumps(r["cpp"])))
    if os.path.exists(o + "/probe.jsonl"):
        g = collections.defaultdict(list)
        for l in open(o + "/probe.jsonl"):
            r = json.loads(l)
            g[(json.dumps(r["keys"], sort_keys=True), json.dumps(r["par"]))].append(r)
        for (keys, par), rs in sorted(g.items()):
            if not rs[0]["budget"]:
                continue
            res = sorted(rs[0]["budget"])[0]
            q, line = rs[0]["budget"][res]
            done = [r["held_max"].get(res, 0) for r in rs if r["cpp"] == "done"]
            bad = [r["held_max"].get(res, 0) for r in rs if r["cpp"] != "done"]
            cap_rows.append((run, meta["unit"], keys, par, res, q, line, q + line, max(done) if done else None,
                             min(bad) if bad else None, sum(1 for r in rs if r["cls"] in GATE)))
    if os.path.exists(o + "/timed.jsonl"):
        for l in open(o + "/timed.jsonl"):
            r = json.loads(l)
            # the machine keys of the op's own unit are the ones that differ between configurations: all of them
            key = (run, meta["unit"], r["op"], json.dumps(r["attrs"], sort_keys=True), r["bits"], r["regs"], r["role"],
                   json.dumps(r["keys"], sort_keys=True), r["decl_delay"], r["decl_interval"])
            t_rows[key][0].append(r["cpp_ready_minus_issue"])
            if r["cpp_ready_gap"] is not None:
                t_rows[key][1].append(r["cpp_ready_gap"])
    if os.path.exists(o + "/lat.jsonl"):
        for l in open(o + "/lat.jsonl"):
            r = json.loads(l)
            d, last = r["decl_delay"], r["cpp_last_pop_ready_minus_push_issue"]
            lat_rows.append((run, meta["unit"], json.dumps(r["keys"], sort_keys=True), json.dumps(r["par"]), r["cpp"], d,
                             r["cpp_first_pop_ready_minus_push_issue"], last,
                             (last - d) if (last is not None and d is not None) else None))


def write(name, head, rows):
    with open(os.path.join(t, name), "w") as f:
        f.write("\t".join(head) + "\n")
        for r in rows:
            f.write("\t".join("" if x is None else str(x) for x in r) + "\n")


# the declared timing of each sync / pure op (run, unit, op, its fields) over every row of timing.tsv
tg = collections.defaultdict(lambda: {"rows": 0, "long": 0, "equal": 0, "pairs": 0, "i_long": 0, "i_equal": 0})
for k, (lat, gap) in t_rows.items():
    x = tg[k[:4]]
    x["rows"] += 1
    x["long"] += min(lat) < k[8]
    x["equal"] += min(lat) == k[8]
    if gap:
        x["pairs"] += 1
        x["i_long"] += min(gap) < k[9]
        x["i_equal"] += min(gap) == k[9]
tg_rows, t_fail = [], collections.Counter()
for k, x in sorted(tg.items()):
    why = [w for w, bad in (("DELAY_LONG", x["long"]), ("DELAY_SHORT", not x["equal"]),
                            ("INTERVAL_LONG", x["i_long"]), ("INTERVAL_SHORT", x["pairs"] and not x["i_equal"])) if bad]
    t_fail[k[0]] += bool(why)
    tg_rows.append(k + (x["rows"], x["long"], x["equal"], x["pairs"], x["i_long"], x["i_equal"],
                        "+".join(why) or ("PASS" if x["pairs"] else "PASS (NO_PAIRS)")))
for r in g_rows:
    r += [t_fail[r[0]], "PASS" if r[9] == 0 and r[10] == 0 and r[5] > 0 and not t_fail[r[0]] else "FAIL"]
write("gate.tsv", ["run", "unit", "lib", "seeds", "configs", "fewest_seq_per_config_seed", "sequences",
                   "no_mutation", "mutation", "gate_fail_no_mutation", "gate_fail_mutation", "timing_fail", "verdict"],
      g_rows)
write("timing_gate.tsv", ["run", "unit", "op", "attrs", "rows", "delay_rows_decl_above_least", "delay_rows_decl_least",
                          "rows_with_pairs", "interval_rows_decl_above_least", "interval_rows_decl_least", "verdict"],
      tg_rows)
write("classes.tsv", ["run", "unit", "mutation", "tags", "class", "decl_verdict", "count"],
      [k + (v,) for k, v in sorted(c_rows.items())])
write("unsafe.tsv", ["run", "seed", "ci", "si", "mutation", "tags", "keys", "decl", "cpp"], u_rows)
write("exit.tsv", ["run", "unit", "mutation", "exit_kind", "a_holds", "exit_class", "count"],
      [k + (v,) for k, v in sorted(x_rows.items())])
write("capacity.tsv", ["run", "unit", "keys", "probe", "resource", "budget_queues", "budget_line", "budget",
                       "max_held_cpp_done", "min_held_cpp_fail", "gate_fail_probes"], cap_rows)
write("timing.tsv", ["run", "unit", "op", "attrs", "bits", "regs", "role", "keys", "decl_delay", "decl_interval",
                     "n", "cpp_lat_min", "cpp_lat_max", "lat_min_minus_decl", "n_gap", "cpp_gap_min", "cpp_gap_max"],
      [k + (len(v[0]), min(v[0]), max(v[0]), min(v[0]) - k[8], len(v[1]), min(v[1]) if v[1] else None,
            max(v[1]) if v[1] else None) for k, v in sorted(t_rows.items(), key=lambda kv: str(kv[0]))])
write("latency.tsv", ["run", "unit", "keys", "probe", "cpp", "decl_delay", "cpp_first_pop", "cpp_last_pop",
                      "last_minus_decl"], lat_rows)
for r in g_rows:
    print("\t".join(map(str, r)))
sys.exit(1 if any(r[-1] == "FAIL" for r in g_rows) else 0)
