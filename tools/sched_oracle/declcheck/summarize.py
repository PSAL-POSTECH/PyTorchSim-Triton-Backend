"""Tables from declcheck output dirs. usage: summarize.py <tabledir> <outdir>...
  gate.tsv      per run (dir): unit, lib, seeds, configs, fewest sequences one config got in one seed, sequences,
                with / without a mutation, gate failures (UNSAFE_HANG, UNSAFE_FAULT, DECL_RAISE, INVALID) of each,
                verdict PASS / FAIL
  classes.tsv   run, unit, mutation, tags, class, declaration verdict, count
  unsafe.tsv    every gate failure: run, seed, ci, si, mutation, tags, keys, decl, cpp
  capacity.tsv  capacity probes: per config and probe shape, the declared budget, the largest outstanding the model
                completed, the smallest it hung / faulted on, probes the declaration accepted and the model did not
  exit.tsv      exit test (declcheck.py exit_test): run, unit, mutation, kind (forgotten / empty / held), class
                (SAME_* / DIFF_* / BFAIL_* / NO_B / B_ALONE_*), count. DIFF_FORGOTTEN / BFAIL_FORGOTTEN are gate
                failures (class UNSAFE_EXIT in classes.tsv, counted in gate.tsv)
  latency.tsv   declared delay vs the model's first / last pop ready - push issue"""
import collections
import json
import os
import sys

GATE = ("UNSAFE_HANG", "UNSAFE_FAULT", "DECL_RAISE", "INVALID", "UNSAFE_EXIT")
x_rows = collections.Counter()
t = sys.argv[1]
os.makedirs(t, exist_ok=True)
g_rows, c_rows, u_rows, cap_rows, lat_rows = [], collections.Counter(), [], [], []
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
    g_rows.append((run, meta["unit"], meta["lib"], ",".join(map(str, meta["seeds"])), meta["configs"], fewest, len(rows),
                   len(nm), len(m), gn, gm, "PASS" if gn == 0 and gm == 0 and fewest > 0 else "FAIL"))
    for r in rows:
        if "exit" in r:
            x_rows[(run, meta["unit"], r["mut"], r["exit"]["kind"], r["exit"]["cls"])] += 1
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


write("gate.tsv", ["run", "unit", "lib", "seeds", "configs", "fewest_seq_per_config_seed", "sequences",
                   "no_mutation", "mutation", "gate_fail_no_mutation", "gate_fail_mutation", "verdict"], g_rows)
write("classes.tsv", ["run", "unit", "mutation", "tags", "class", "decl_verdict", "count"],
      [k + (v,) for k, v in sorted(c_rows.items())])
write("unsafe.tsv", ["run", "seed", "ci", "si", "mutation", "tags", "keys", "decl", "cpp"], u_rows)
write("exit.tsv", ["run", "unit", "mutation", "exit_kind", "exit_class", "count"],
      [k + (v,) for k, v in sorted(x_rows.items())])
write("capacity.tsv", ["run", "unit", "keys", "probe", "resource", "budget_queues", "budget_line", "budget",
                       "max_held_cpp_done", "min_held_cpp_fail", "gate_fail_probes"], cap_rows)
write("latency.tsv", ["run", "unit", "keys", "probe", "cpp", "decl_delay", "cpp_first_pop", "cpp_last_pop",
                      "last_minus_decl"], lat_rows)
for r in g_rows:
    print("\t".join(map(str, r)))
