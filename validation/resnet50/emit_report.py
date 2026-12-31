#!/usr/bin/env python3
"""results.json + shapes.csv + the measured v6e ResNet-50 rows -> report.html, summary.md and results.csv: the whole
model's simulated time, its kernels' summed over their launches, against the measured time of the module (of its ops
alone for resnet50_on_chip_*: validation/measured.py), and each kernel's share of it. With --baseline (main's
results.json) each workload is also set against main's time."""
import argparse
import csv
import html
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
#: The measured tables (validation/measured.py): torchvision's model, and what resnet50_on_chip_* is compared with.
MEASURED = [os.path.join(HERE, f"tpu_v6e_resnet50_{of}.csv") for of in ("jax", "on_chip_jax")]


def gemm_report():
    """validation/gemm/emit_report.py under its own module name: the baseline and the machine line are said one way."""
    path = os.path.join(os.path.dirname(HERE), "gemm", "emit_report.py")
    spec = importlib.util.spec_from_file_location("gemm_emit_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def join_rows(shapes_csv, measured, results, keys):
    """One row per workload, named by `keys`: its measured and its simulated time, and what ran it. A row of the tables
    `measured` is of the workload its column of that name holds, else of the one with its `keys`."""
    real = {}
    for table in measured:
        with open(table, newline="") as fh:
            real.update({r.get("workload") or tuple(r[k] for k in keys): r for r in csv.DictReader(fh)})
    sim, rows = {r["kernel"]: r for r in results["shapes"]}, []
    with open(shapes_csv, newline="") as fh:
        for s in csv.DictReader(fh):
            t, got = real.get(s["kernel"]) or real.get(tuple(s[k] for k in keys)), sim.get(s["kernel"], {})
            if not t:
                raise SystemExit(f"no measurement for {s['kernel']}")
            real_us = int(t["latency_ns"]) / 1000
            sim_us = got.get("us") if got.get("rc") == 0 else None
            rows.append({**{k: int(s[k]) if s[k].isdigit() else s[k] for k in keys},
                         "kernel": s["kernel"], "kernels": int(s["kernels"]),
                         "launches": int(s["launches"]), "real_us": real_us, "sim_us": sim_us,
                         "ratio": None if sim_us is None else sim_us / real_us,
                         "total_cycles": got.get("total_cycles"), "wall_s": got.get("wall_s"),
                         "rc": got.get("rc", "not run"), "failed_step": got.get("failed_step"), "log": got.get("log"),
                         "run_id": t["run_id"], "archive_commit": t["archive_commit"]})
    return rows


def tables(rows, results, keys):
    """(title, header, rows of cells) of the workloads, then of each one's kernels by their cycles."""
    def cell(v):
        return "–" if v is None else f"{v:,.3f}"
    yield ("Workloads", ["workload", *keys, "kernels", "launches", "measured µs", "TOGSim µs", "TOGSim ÷ measured",
                         "÷ main"],
           [[r["kernel"], *(r[k] for k in keys), r["kernels"], r["launches"]]
            + [cell(r[c]) for c in ("real_us", "sim_us", "ratio", "vs_main")] for r in rows])
    for r, s in ((r, s) for r in rows for s in results["shapes"] if s["kernel"] == r["kernel"] and r["sim_us"]):
        cost = sorted(((k["total_cycles"] * k["launches"], k) for k in s["kernels"]), key=lambda c: -c[0])
        yield (f"{r['kernel']}, by kernel", ["kernel", "launches", "cycles a launch", "share"],
               [[k["dir"], k["launches"], f"{k['total_cycles']:,}", f"{total / r['total_cycles']:.1%}"]
                for total, k in cost])


def main(name="ResNet-50", keys=("images",), measured=MEASURED, doc=__doc__,
         what="PyTorchSim's for torchvision's model", measured_is="the module's; of resnet50_on_chip_*, that of its "
         "ops without its waits for copies between DRAM and the chip"):
    """Command line: where results.json is, where the page goes, and what this run was. validation/quant, validation/moe
    and validation/llama31_70b are reported by it as well, with a name, workload columns, measured table and kernels of its
    own."""
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True, help="report.html, summary.md and results.csv go here")
    ap.add_argument("--shapes", required=True, help="the shapes.csv simulate_shapes generated (OUT/generated)")
    ap.add_argument("--measured", nargs="+", default=measured)
    ap.add_argument("--baseline", help="main's results.json, to set each workload against")
    for option in ("commit", "commit-url", "ref", "run-url", "artifact", "baseline-commit"):
        ap.add_argument(f"--{option}", default="")
    args = ap.parse_args()
    with open(args.results) as fh:
        results = json.load(fh)
    gemm = gemm_report()
    rows = join_rows(args.shapes, args.measured, results, keys)
    gemm.attach_baseline(rows, args.baseline, ("kernel",))
    head = f"{name} validation: TOGSim vs TPU v6e @ {args.commit[:12]}"
    note = (f"Ran on {gemm.ran_on(results['machine'])}. The kernels are {what}, each timed "
            f"alone; the measured time is {measured_is}.")
    failed = [f"{r['kernel']}: {r['failed_step'] or 'not run'}, rc {r['rc']}, {r['log']}" for r in rows if not r["sim_us"]]
    md, page = [f"### {head}", "", note, ""], [f"<h1>{html.escape(head)}</h1><p>{html.escape(note)}</p>"]
    md += [f"- Failed: {f}" for f in failed] + [""] * bool(failed)
    page += [f"<p>Failed: {html.escape(f)}</p>" for f in failed]
    for n, (title, header, cells) in enumerate(tables(rows, results, keys)):
        page.append(f"<h2>{html.escape(title)}</h2><table><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"
                    + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
                              for row in cells) + "</table>")
        if n == 0:
            md += ["| " + " | ".join(header) + " |", "|" + "---:|" * len(header)]
            md += ["| " + " | ".join(map(str, row)) + " |" for row in cells] + [""]
    md += gemm.baseline_summary(rows, lambda r: r["kernel"], args.baseline and args.baseline_commit)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(args.out, "report.html"), "w") as fh:
        fh.write(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>TOGSim vs TPU v6e {name}</title>'
                 "<style>body{font:15px system-ui;margin:2em}td,th{padding:3px 10px;text-align:right}</style>"
                 + "".join(page) + "</html>")
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} workloads, {len(failed)} failed -> {os.path.join(args.out, 'report.html')}")


if __name__ == "__main__":
    main()
