#!/usr/bin/env python3
"""The validation error loop's objective, per target group: the geomean of TOGSim time / measured time within
`target` of 1. The groups are validation/error_targets.json's: each takes the rows of one suite's results.csv whose
columns hold the listed values (`match`), or the suite's rows no other group took (`rest`); an `exclude`d group is
shown but not judged, and a row no group takes is counted as ungrouped, so a new workload is never dropped
silently. A row whose `incomplete` column says why (calls left to aten, not simulated) is listed and left out of its
group's geomean, as one not timed. The share within `spread` is shown beside the geomean, which a mix of fast and
slow rows can hide.
    python3 validation/error_targets.py --suite gemm=DIR --suite vector=DIR ... [--config JSON] [--previous JSON]
                                        [--json PATH] [--label NAME]
A suite is any name the config's groups take; one given no --suite has no rows, so its groups are "not measured".
--previous adds main's last geomeans, over the workloads this run holds, and the workloads that crossed `spread`; --label
is what this run is called beside them. The chart above the table is a Mermaid block, which GitHub draws in a comment and in the job summary. A group
with no timed workload is "not measured", never off target. Stdlib only: it runs on the CI host."""
import argparse
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LISTED = 10
BASE_COLOR, RUN_COLOR, LINE_COLOR = "#8c959f", "#1f6feb", "#d1242f"
NO_BAR = -1     # left of the axis, so nothing is drawn: a bar of 0 still fills the axis' own margin


def suite_dir(given):
    """--suite NAME=DIR as (NAME, DIR)."""
    name, sep, directory = given.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"{given!r} is not NAME=DIR")
    return name, directory


def rows_of(directory):
    path = os.path.join(directory or "", "results.csv")
    if not directory or not os.path.isfile(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def assign(config, rows_by_suite):
    """{group name: {workload: ratio or None}} in the config's order (None too for an incomplete row), {group name:
    {incomplete workload: why}} and {suite: rows no group took}."""
    out = {g["name"]: {} for g in config["groups"]}
    part = {g["name"]: {} for g in config["groups"]}
    ungrouped = {}
    for suite, rows in rows_by_suite.items():
        mine = [g for g in config["groups"] if g["suite"] == suite]
        for r in rows:
            g = next((g for g in mine if g.get("match") and
                      all(r.get(col) in vals for col, vals in g["match"].items())), None)
            g = g or next((g for g in mine if g.get("rest")), None)
            if g is None:
                ungrouped.setdefault(suite, []).append(r)
                continue
            out[g["name"]][r["kernel"]] = float(r["ratio"]) if r.get("ratio") and not r.get("incomplete") else None
            if r.get("incomplete"):
                part[g["name"]][r["kernel"]] = r["incomplete"]
    return out, part, ungrouped


def geomean(ratios):
    done = [q for q in ratios if q is not None]
    return math.exp(sum(math.log(q) for q in done) / len(done)) if done else None


def over_the_same(previous, ratios):
    """`previous` with each group's geomean over the workloads this run holds of the group, so that a run of a part of
    them is set against main's same part; a group this run holds none of keeps main's own."""
    for name, g in (previous.get("groups") or {}).items():
        if g.get("ratios") and ratios.get(name):
            g["geomean"] = geomean(q for k, q in g["ratios"].items() if k in ratios[name])
    return previous


def summarize(ratios, target, spread, excluded, part=None):
    done = [q for q in ratios.values() if q is not None]
    gm = geomean(done)
    within = sum(1 for q in done if abs(q - 1) <= spread)
    return {"workloads": len(ratios), "timed": len(done), "geomean": gm, "within_spread": within,
            "outside_spread": len(done) - within, "excluded": excluded,
            "on_target": None if gm is None else abs(gm - 1) <= target, "ratios": ratios,
            "incomplete": dict(part or {})}


def crossings(now, then, spread):
    """(workloads now outside spread that were within, workloads now within that were outside)."""
    def inside(q):
        return q is not None and abs(q - 1) <= spread
    left = sorted(k for k, q in now.items() if q is not None and not inside(q) and inside(then.get(k)))
    came = sorted(k for k, q in now.items() if inside(q) and then.get(k) is not None and not inside(then.get(k)))
    return left, came


def listed(names):
    more = f" and {len(names) - LISTED} more" if len(names) > LISTED else ""
    return ", ".join(f"`{n}`" for n in names[:LISTED]) + more


def chart(config, summary, previous, label):
    """The geomeans of main's last run and of this one as a Mermaid bar chart, two bars a group, or [] with nothing
    timed. Mermaid draws two bar series over one another, so each bar has a row of its own and is NO_BAR in the
    other's series; a group neither run timed has no bars."""
    before = (previous or {}).get("groups") or {}
    names, base, run = [], [], []
    for g in config["groups"]:
        was, now = before.get(g["name"], {}).get("geomean"), summary[g["name"]]["geomean"]
        if was is None and now is None:
            continue
        shown = g["name"] + (" (excluded)" if g.get("exclude") else "")
        if before:
            names.append(f"{shown} · main")
            base.append(was or NO_BAR)
            run.append(NO_BAR)
        names.append(f"{shown} · {label}")
        base.append(NO_BAR)
        run.append(now or NO_BAR)
    if not names:
        return []

    def series(values):
        return "[" + ", ".join(f"{v:.3f}" for v in values) + "]"
    top = max([1 + config["target"]] + base + run) * 1.05
    init = {"xyChart": {"width": 900, "height": 90 + 24 * len(names), "xAxis": {"labelFontSize": 12}},
            "themeVariables": {"xyChart": {"plotColorPalette": ", ".join([BASE_COLOR, RUN_COLOR] + [LINE_COLOR] * 2)}}}
    t = config["target"]
    return ["", f"Geomean of TOGSim ÷ measured TPU v6e time per group: gray main, blue {label}; the red lines are "
            f"the target, {1 - t:.2f} and {1 + t:.2f}. A group with no bar was not timed.", "",
            "```mermaid", "%%{init: " + json.dumps(init) + "}%%", "xychart-beta horizontal",
            f'    title "TOGSim time ÷ measured TPU v6e time: main and {label}"',
            "    x-axis [" + ", ".join(json.dumps(n, ensure_ascii=False) for n in names) + "]",
            f'    y-axis "TOGSim ÷ TPU v6e (geomean)" 0 --> {top:.2f}',
            f"    bar {series(base)}", f"    bar {series(run)}",
            f"    line {series([1 - t] * len(names))}", f"    line {series([1 + t] * len(names))}", "```"]


def markdown(config, summary, ungrouped, previous=None, label="this run"):
    t, sp = config["target"], config["spread"]
    judged = [g for g in config["groups"] if not g.get("exclude")]
    met = sum(1 for g in judged if summary[g["name"]]["on_target"])
    unmeasured = [g["name"] for g in judged if summary[g["name"]]["on_target"] is None]
    head = f"**{met} / {len(judged)} groups on target** (geomean of TOGSim ÷ measured within {1 - t:.2f}..{1 + t:.2f})"
    if unmeasured:
        head += f"; not measured: {', '.join(unmeasured)}"
    out = [head] + chart(config, summary, previous, label)
    out += ["", f"| group | {label} | main | target | within ±{sp:.0%} | timed / workloads |",
            "|---|---:|---:|:---:|---:|---:|"]
    before = (previous or {}).get("groups") or {}
    moves = []
    for g in config["groups"]:
        s = summary[g["name"]]
        gm = "–" if s["geomean"] is None else f"{s['geomean']:.3f}"
        mark = "excluded" if g.get("exclude") else {True: "✅", False: "❌", None: "not measured"}[s["on_target"]]
        p = before.get(g["name"], {})
        pm = "–" if p.get("geomean") is None else f"{p['geomean']:.3f}"
        lost = " ⚠" if s["timed"] < s["workloads"] else ""
        out.append(f"| {g['name']} | {gm} | {pm} | {mark} | {s['within_spread']} / {s['timed']} "
                   f"| {s['timed']} / {s['workloads']}{lost} |")
        if p.get("ratios") and not g.get("exclude"):
            left, came = crossings(s["ratios"], p["ratios"], sp)
            parts = []
            if left:
                parts.append(f"{len(left)} left ±{sp:.0%}: {listed(left)}")
            if came:
                parts.append(f"{len(came)} came within: {listed(came)}")
            if parts:
                moves.append(f"- **{g['name']}**: " + "; ".join(parts))
    if moves:
        out += ["", f"Workloads that crossed ±{sp:.0%} since main:"] + moves
    if any(s["timed"] < s["workloads"] for s in summary.values()):
        out.append("\n⚠ some workloads were not timed (failed, timed out, over a CI cap or incomplete): a geomean is of "
                   "the rest.")
    for g in config["groups"]:
        part = summary[g["name"]]["incomplete"]
        for why in sorted(set(part.values())):
            names = sorted(k for k, w in part.items() if w == why)
            out.append(f"\nIncomplete, not judged: **{g['name']}** ({len(names)}), {why}: {listed(names)}")
    for g in config["groups"]:
        if g.get("exclude"):
            out.append(f"\nExcluded: {g['name']}" + (f" ({g['why']})" if g.get("why") else ""))
    for suite, rows in ungrouped.items():
        out.append(f"\n**Ungrouped ({suite}, {len(rows)}):** no group in validation/error_targets.json takes "
                   + listed([r["kernel"] for r in rows]))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", action="append", default=[], metavar="NAME=DIR", type=suite_dir,
                    help="the directory holding suite NAME's results.csv (repeat per suite)")
    ap.add_argument("--config", default=os.path.join(HERE, "error_targets.json"))
    ap.add_argument("--previous", help="the JSON an earlier run wrote, to set each group and workload against")
    ap.add_argument("--json", help="write the per-group summary here as well")
    ap.add_argument("--label", default="this run", help="what the table and the chart call this run")
    args = ap.parse_args()
    with open(args.config) as fh:
        config = json.load(fh)
    dirs = dict(args.suite)
    ratios, part, ungrouped = assign(config, {s: rows_of(dirs.get(s)) for s in
                                              dict.fromkeys([g["suite"] for g in config["groups"]] + list(dirs))})
    summary = {g["name"]: summarize(ratios[g["name"]], config["target"], config["spread"], bool(g.get("exclude")),
                                    part[g["name"]])
               for g in config["groups"]}
    previous = None
    if args.previous and os.path.isfile(args.previous):
        with open(args.previous) as fh:
            previous = over_the_same(json.load(fh), ratios)
    print(markdown(config, summary, ungrouped, previous, args.label), end="")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"target": config["target"], "spread": config["spread"], "groups": summary,
                       "ungrouped": {s: len(r) for s, r in ungrouped.items()}}, fh, indent=1)


if __name__ == "__main__":
    main()
