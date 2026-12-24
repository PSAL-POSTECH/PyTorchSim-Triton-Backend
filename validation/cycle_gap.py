#!/usr/bin/env python3
"""One workload's simulated cycles beside its measured time, in one fixed report: how far apart they are, whether
that is within the target given the measurement's spread, and what the recorded files can and cannot say about where
the cycles are. It names no cause, ranks nothing as one and runs nothing; what is not recorded is listed, not guessed.
docs/cycle_gap.md defines every number and the submission file.

    python3 validation/cycle_gap.py --run SUITE_OUT --workload NAME       a validation run (results.json, results.csv, ir/)
    python3 validation/cycle_gap.py --submission gap.yaml                 a kernel outside the suites (--template prints one)
    python3 validation/cycle_gap.py --workdir DIR --measured 134.7us --measured-scope kernel --measured-source TEXT
Every option is also a key of the submission file; an option given wins. --json keeps the numbers, --against reads
an earlier run's to set the two side by side, and --table sets several workloads' in one table."""
import argparse
import array
import collections
import csv
import gzip
import hashlib
import json
import math
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pytorchsim_triton_compiler.contract import gem5_samples  # noqa: E402

FORMAT = 1
TARGET = 5.0        # percent of the measured total
MOST_TILES = 12
MOST_SAMPLES = 3    # tiles of a gem5 record printed in full
#: How far a gem5 record may be from the compile's own statistics of the tile, in cycles and micro-ops, and still be
#: that tile's: the micro-ops of the two markers fall on either side.
SAME_SAMPLE = 0.01
SCOPES = {"kernel": "the kernels alone, transfers included",
          "module": "the whole program: also what it spends outside the kernels"}
#: The measured time of each suite's results.csv (its emit_report.join_rows): what real_us is.
SUITE_SCOPE = {"gemm": ("kernel", "latency less the launch's lead-in"), "vector": ("kernel", "latency less the launch's lead-in"),
               "attention": ("module", "latency"), "layer": ("module", "latency"), "qwen3_8b": ("module", "latency")}
LOCATION = re.compile(r' loc\((?:"[^"]*"|[^()"]|\([^()]*\))*\)')
#: key -> (what it is, whether a submission needs it)
FIELDS = collections.OrderedDict([
    ("title", ("the symptom in one line, without a cause", True)),
    ("workdir", ("the compile's --workdir, timed with --timing", True)),
    ("measured", ("measured time with its unit: 134.7us, 1200ns or 235860cycles", True)),
    ("measured_scope", ("kernel (the kernel alone, transfers included) or module (also time outside it)", True)),
    ("measured_source", ("where the measurement is recorded: run id, file", True)),
    ("spread", ("the measurement's spread, +- percent over repeats; empty when it was not repeated", False)),
    ("measured_compute", ("measured time of the compute sections alone, summed, with its unit", False)),
    ("trace", ("TOGSim's log of the same timing, run with --log_level trace", False)),
    ("gem5", ("gem5's --debug-flags=Exec record of one or more tiles of the same cycle_bin", False)),
    ("target", (f"accepted error in percent of the measured total; {TARGET:g} when empty", False)),
    ("versions", ("compiler commit and any change on top of it; simulator and machine file if not the defaults", True)),
    ("notes", ("what was already tried; printed as the submitter's, not checked", False))])
PATHS = ("workdir", "trace", "gem5")


class Refused(SystemExit):
    """The inputs do not fit together, so no number is printed."""

    def __init__(self, message):
        super().__init__("cycle_gap: " + message)


# ---- the arithmetic ----

def to_cycles(text, mhz):
    m = re.fullmatch(r"\s*(\d+|\d{1,3}(?:,\d{3})+)(\.\d+)?\s*(us|µs|ns|ms|cycles?)\s*", str(text))
    if not m:
        raise Refused(f"{text!r} is not a time with its unit (134.7us; us, ns, ms or cycles)")
    x, unit = float(m[1].replace(",", "") + (m[2] or "")), m[3]
    if x <= 0:
        raise Refused(f"{text!r} is not above zero")
    return x if unit.startswith("cycle") else x * mhz * {"ns": 1e-3, "ms": 1e3}.get(unit, 1.0)


def percentage(o, key, default):
    """An option in percent, between 0 and 100: 5, 5% or ±5%."""
    text = o.get(key)
    if text in (None, ""):
        return default
    m = re.fullmatch(r"\s*(?:±|\+-)?\s*(\d+(?:\.\d+)?)\s*%?\s*", str(text))
    if not m or not float(m[1]) < 100 or key == "target" and not float(m[1]):
        raise Refused(f"{key} {text!r} is not a percentage {'above 0 and ' if key == 'target' else ''}below 100")
    return float(m[1])


def measurement(total, scope, source, low=None, high=None, spread="not given"):
    """A measured total in cycles and the range its repeats span, low to high; none given is no range."""
    return {"total": total, "low": low or total, "high": high or total, "ranged": low is not None, "spread": spread,
            "scope": scope, "source": source, "compute": None}


def verdict(low, high, target):
    """Where an error known to lie in [low, high] percent stands against +-target."""
    if low > target or high < -target:
        return "outside"
    return "inside" if low >= -target and high <= target else "cannot tell"


def certain_up_to(percent, target):
    """The spread (+- percent) up to which a total `percent` off its measured value keeps its verdict."""
    ratio, t = 1 + percent / 100, target / 100
    if percent > target:
        return 100 * (ratio / (1 + t) - 1)
    if percent < -target:
        return 100 * (1 - ratio / (1 - t))
    return 100 * min(1 - ratio / (1 + t), ratio / (1 - t) - 1)


def error_of(sim, m, compute, target):
    """The error's parts: the total, and compute and rest when both sides have them, else what bounds them. `m` is a
    measurement with its compute in cycles or None. The printed percentage is of the measured total; the interval holds
    the percentage of every total and compute the measurement can stand for, and the verdict is of the interval."""
    total, c = m["total"], m["compute"]
    # A module's time holds the kernels' and more: the kernels' own lies anywhere below it.
    low, high = 0 if m["scope"] == "module" else m["low"], m["high"]
    given = None if c is None else (c * m["low"] / total, c * m["high"] / total)
    if given and given[0] < low < given[1]:
        given += (low,)
    # A kernel is at least as long as its compute. Every percentage is monotone in each, so its ends are at these corners.
    pairs = [(t, x) for x in given or (0,) for t in (max(low, x), max(high, x))]
    out = {}

    def part(name, simulated, measured, percent):
        ends = [percent(t, x) if t else math.inf for t, x in pairs]
        d = simulated - measured
        out[name] = {"simulated": simulated, "measured": measured, "difference": d, "percent": 100 * d / total,
                     "percent_low": min(ends), "percent_high": max(ends), "verdict": verdict(min(ends), max(ends), target)}

    if compute is not None and c is not None:
        part("compute", compute, c, lambda t, x: 100 * (compute - x) / t)
        part("rest", sim - compute, total - c, lambda t, x: 100 * (sim - compute - (t - x)) / t)
    part("total", sim, total, lambda t, x: 100 * (sim - t) / t)
    if compute is not None and c is None:       # the measured parts are not negative and sum to the measured total
        out["bounds"] = {"compute": [compute - high, compute], "rest": [sim - compute - high, sim - compute]}
    return out


# ---- what the files hold ----

def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except ValueError as e:
        raise Refused(f"{path} is not whole JSON: {e}")


def kernel_of(name, launches, directory, total=None, note=None):
    """One kernel's timing from the togsim.json in `directory`: its total and its tiles, or why there are none."""
    path = os.path.join(directory, "togsim.json")
    k = {"kernel": name, "launches": launches, "total": total, "cores": None, "tiles": None, "compute": None, "why": note}
    if not os.path.isfile(path):
        k["why"] = note or f"no togsim.json in {directory}"
        return k
    t = read_json(path)
    if total is not None and t["total_cycles"] != total:
        raise Refused(f"{path} says {t['total_cycles']} cycles, results.json {total}: not one run")
    k["total"] = t["total_cycles"]
    if "segments" not in t or "units" not in t:
        k["why"] = "this togsim.json has no segments: an older compiler wrote it"
        return k
    units = t["units"]
    k["cores"] = cores = max([len(u["cores"]) for u in units.values()] or [1])
    k["tiles"] = [tile_of(s, units) for s in t["segments"] if s["runs"]]
    busy = sum(x["cycles"] * x["runs"] for x in k["tiles"])
    k["why"] = None
    if cores == 1:
        if busy > k["total"]:
            raise Refused(f"{path}: the tiles run {busy} cycles on one core, the kernel {k['total']}")
        k["compute"] = busy
    else:
        k["why"] = f"{cores} cores run tiles beside each other, so the tiles' sum is not a time"
    return k


def tile_of(s, units):
    """A tile's run: its cycles, the cycles its work needs at the busiest unit's capacity, and the unit busy longest."""
    work, busy = {}, {}
    for unit, n in s["admitted"].items():
        if unit not in units or n is None:
            continue
        # A unit counted in cycles says when any of its pipes was occupied: another order can overlap them, so it
        # bounds nothing.
        (busy if units[unit]["unit_of_work"] == "cycles" else work)[unit] = n / units[unit]["capacity"]
    top = max(work, key=work.get) if work else None
    if top and work[top] > s["cycles"] + 1:
        raise Refused(f"tile {s['tile']}: {top} needs {work[top]:.0f} cycles, the tile took {s['cycles']}")
    did = {u: n for u, n in s["admitted"].items() if n and u in work and u != "Issue"}
    return {"tile": s["tile"], "runs": s["runs"], "cycles": s["cycles"], "unit": top, "floor": work.get(top, 0.0), "busy": busy, "did": did}


def arguments_of(text, names):
    """{tile: (the kernel arguments whose loads fill a buffer it reads, those its written buffers are stored to)}, from
    togsim.mlir, whose transfers number the kernel's parameters `names`. A buffer another tile fills has no argument."""
    listed = lambda line, key: re.findall(r"\d+", re.search(key + r" = \[([^\]]*)\]", line)[1])  # noqa: E731
    number = lambda line, key: int(re.search(rf"\b{key} = (-?\d+)", line)[1])  # noqa: E731
    lines = text.splitlines()
    loaded, stored = collections.defaultdict(set), collections.defaultdict(set)
    for line in lines:
        if line.lstrip().startswith('"togsim.dma"'):
            for key, held in (("write_bufs", loaded), ("read_bufs", stored)):
                for b in listed(line, key):
                    held[b].add(number(line, "arg_id"))
    named = lambda held, bufs: [names[i] if 0 <= i < len(names) else "an argument not told" for i in sorted({i for b in bufs for i in held.get(b, ())})]  # noqa: E731
    return {number(line, "tile_id"): (named(loaded, listed(line, "read_bufs")), named(stored, listed(line, "write_bufs")))
            for line in lines if line.lstrip().startswith('"togsim.compute"')}


def source_of(directory):
    """(a digest of the kernel as Triton's frontend hands it over, before a pass of this compiler and without the source
    positions, its parameters' names); (None, None) when the compile did not keep it."""
    path = os.path.join(directory, "passes", "1-frontend", "01-ttir.mlir")
    if not os.path.isfile(path):
        return None, None
    with open(path) as fh:
        kept = "".join(LOCATION.sub("", line) for line in fh if not line.startswith("#loc"))
    signature = re.search(r"tt\.func public @[^(]*\((.*)", kept)
    return hashlib.sha256(kept.encode()).hexdigest()[:12], re.findall(r"%([\w$.]+): ", signature[1]) if signature else None


def opened(path):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")


EVENT = re.compile(r"\]\s\[(\d+)\]\[Core (\d+)\]\[(INST_ISSUED|INST_FINISHED|DRAM_RESP_DONE)\s*\]\[INST_ID=(\d+)\] ?(\w+)?(.*)")


def lines_of(fh, path):
    try:
        yield from fh
    except EOFError:
        raise Refused(f"{path} is cut: its gzip stream has no end") from None


def merged(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def timeline(path, total):
    """TOGSim's trace split by what was in flight: compute, transfers, both or neither, which sum to the total."""
    ops, said = {}, None
    with opened(path) as fh:
        for line in lines_of(fh, path):
            if "Total execution cycles" in line:
                if said is not None:
                    raise Refused(f"{path} holds more than one run")
                said = int(line.split()[-1])
                continue
            m = EVENT.search(line)
            if not m:
                continue
            d = ops.setdefault((m[2], m[4]), {})
            if m[3] == "INST_ISSUED":
                if "op" in d:
                    raise Refused(f"{path} issues instruction {m[4]} of core {m[2]} twice: it holds more than one run")
                d.update(op=m[5], issued=int(m[1]))
                size, bits = re.search(r"size=\[([\d,]+)\]", m[6]), re.search(r"elem_bits=(\d+)", m[6])
                address = re.search(r"dram=(0x[0-9a-f]+)", m[6])
                if size:
                    n = 1
                    for x in size[1].split(","):
                        n *= int(x)
                    d.update(bytes=n * int(bits[1]) // 8 if bits else None, at=(address and address[1], size[1]))
            else:
                d["done" if m[3] == "DRAM_RESP_DONE" else "finished"] = int(m[1])
    if not ops:
        raise Refused(f"{path} has no INST_ISSUED record: run TOGSim with --log_level trace")
    if said is None:
        raise Refused(f"{path} has no 'Total execution cycles' line: the log is cut")
    if total is not None and said != total:
        raise Refused(f"{path} ran {said} cycles, the kernel's togsim.json says {total}: not one run")
    spans = {"COMP": [], "MOVIN": [], "MOVOUT": []}
    size, seen = collections.Counter(), collections.Counter()
    for (_, name), d in ops.items():
        if "op" not in d:
            raise Refused(f"{path}: instruction {name} ends and is never issued: the log's start is cut")
        if d["op"] not in spans:
            continue
        end = d.get("done", d.get("finished"))
        if end is None or end < d["issued"]:
            raise Refused(f"{path}: a {d['op']} issued at {d['issued']} never finishes")
        spans[d["op"]].append((d["issued"], end))
        size[d["op"]] += d.get("bytes") or 0
        if d["op"] == "MOVIN" and "at" in d:
            seen[d["at"]] += 1
    c, x = merged(spans["COMP"]), merged(spans["MOVIN"] + spans["MOVOUT"])
    length = lambda s: sum(b - a for a, b in s)  # noqa: E731
    either = length(merged(c + x))
    both = length(c) + length(x) - either
    return {"total": said, "compute_only": length(c) - both, "both": both, "transfer_only": length(x) - both,
            "neither": said - either, "compute": length(c), "computes": len(spans["COMP"]),
            "reads": len(spans["MOVIN"]), "read_bytes": size["MOVIN"], "writes": len(spans["MOVOUT"]),
            "write_bytes": size["MOVOUT"], "repeated_reads": sum(n - 1 for n in seen.values())}


def spill_area(elf):
    """[(first, last)] address of each `<kernel>.vspill`, llc's save area of vector registers, from the ELF's symbols;
    None when the file has no symbol table."""
    with open(elf, "rb") as fh:
        b = fh.read()
    if b[:6] != b"\x7fELF\x02\x01":
        return None
    at, size, count = struct.unpack_from("<Q", b, 40)[0], *struct.unpack_from("<HH", b, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", b, at + i * size) for i in range(count)]
    for s in sections:
        if s[1] == 2:                                   # SHT_SYMTAB
            names, out = sections[s[6]][4], []
            for o in range(s[4], s[4] + s[5], 24):
                name, _, _, _, value, length = struct.unpack_from("<IBBHQQ", b, o)
                text = b[names + name:b.index(b"\0", names + name)]
                if text.endswith(b".vspill"):
                    out.append((value, value + length))
            return out
    return None


EXEC = re.compile(r"\s*(\d+): \S+: T\d+ : (0x[0-9a-f]+) @\S+?(\. ?\d+)?\s+: (.*)")
WHOLE = re.compile(r"v[ls]\d+r(e\d+)?_v")


def group_of(text):
    """An instruction's group in the record's table, from its text alone. An accelerator's has no name there: its
    group is its opcode (the word's bits 31 to 26) and whether it writes vector registers."""
    name = text.split()[0]
    m = re.match(r"(?:vcix )?(0x[0-9a-f]+)", text)
    if m:
        return f"accelerator opcode {int(m[1], 16) >> 26}, {'to' if '->' in text else 'from'} registers"
    if name.startswith("vset"):
        return "vsetvli"
    if WHOLE.match(name) or re.match(r"v[ls](e|se|ox|ux|ou|m)", name) and name.split("_")[-1] in ("v", "vv"):
        return "vector load" if name[1] == "l" else "vector store"
    return name if name.startswith("v") else "scalar"


def samples_of(path, workdir):
    """[{tile, call, cycles, groups}] of each tile the gem5 record holds whole, and whether spills are known. A tile is
    what runs between its two markers, and the opening one passes its tile and call in a0 and a1; it is this compile's
    when its cycles and micro-ops are the statistics' (SAME_SAMPLE). groups is {group: [instructions, cycles]}, the
    cycles from the event before each to its own last one, which sum to the tile's. The parts of an instruction gem5
    splits count as that instruction's."""
    stats = os.path.join(workdir, "m5out", gem5_samples.STATS)
    if not os.path.isfile(stats):
        raise Refused(f"{stats} is not there: nothing says whether the gem5 record is this compile's")
    with open(stats) as fh:
        windows = gem5_samples.windows(fh.read())
    elf = os.path.join(workdir, "cycle_bin")
    area = spill_area(elf) if os.path.isfile(elf) else None
    found, now, args, one, where, count = [], None, {}, None, None, 0      # `one`: [the group] of the instruction being read
    with opened(path) as fh:
        for line in lines_of(fh, path):
            m = EXEC.match(line)
            if not m:
                continue
            tick, text = int(m[1]), m[4].split(" : ")[0].strip()
            if m[3] is None or where != m[2]:
                where, one, count = m[2], [group_of(text)], count + 1
            if text == "M5Op":
                # The opening marker's arguments are set right before it, the call last; a closing one has none.
                if all(count - args.get(x, (0, -9))[1] <= 8 for x in ("a0", "a1")) and args["a1"][1] == count - 1:
                    now = (args["a0"][0], args["a1"][0], tick, [])
                elif now:
                    found.append((*now, tick))
                    now = None
                continue
            wrote = re.search(r" D=(0x[0-9a-f]+)", line)
            to = re.match(r"\S+ (a[01]),", text)
            if wrote and to:
                args[to[1]] = int(wrote[1], 16), count
            address = re.search(r" A=(0x[0-9a-f]+)", line)
            if address and area and one[0].startswith("vector ") and any(a <= int(address[1], 16) < b for a, b in area):
                one[0] = one[0].replace("vector", "spill")
            if now:
                now[3].append((tick, one, m[3]))
    if now and now[3]:       # the record may end with the tile's last instruction, before the closing marker
        found.append((*now, max(t for t, _, _ in now[3])))
    out, other = [], []
    for tile, call, start, ev, end in found:
        if not ev:
            continue
        if (tile, call) not in windows:
            other.append(f"tile {tile} call {call} is not in the statistics")
            continue
        a, b, n, ops = windows[tile, call]
        period = (b - a) / n
        # An instruction gem5 splits prints a line of its own before its parts', which is no micro-op.
        ran = sum(part is None or part.strip(". ") != "0" for _, _, part in ev)
        took = (end - start) / period
        if abs(ran - ops) > max(4, SAME_SAMPLE * ops) or abs(took - n) > max(8, SAME_SAMPLE * n):
            said = f"tile {tile} call {call} is {took:,.0f} cycles and {ran:,} micro-ops there, {n:,} and {ops:,} in the statistics"
            if (tile, call, start, ev, end) != found[-1] or not now:
                raise Refused(f"{path} is another compile's record: {said}")
            other.append(said + ": it is another compile's, or it is cut")
            continue
        rows, before = collections.defaultdict(lambda: [0, 0.0]), start
        for t, g, part in sorted(ev, key=lambda e: e[0]):
            rows[g[0]][0] += part is None
            rows[g[0]][1] += max(0, t - before) / period
            before = max(t, before)
        out.append({"tile": tile, "call": call, "cycles": n, "groups": {g: [c, round(x, 1)] for g, (c, x) in rows.items()}})
    if not out:
        raise Refused(f"{path} holds no tile of {workdir}: " + ("; ".join(other[:3]) if other else "no tile has both its markers there"))
    return out, area is not None, other


# ---- one workload ----

def from_run(directory, workload):
    """A validation run's workload: (name, kernels, its measured rows, MHz, what it ran on). The measured time is
    results.csv's real_us, joined and defined by the suite's emit_report."""
    path = os.path.join(directory, "results.json")
    if not os.path.isfile(path):
        raise Refused(f"no results.json in {directory}")
    res = read_json(path)
    mine = [s for s in res["shapes"] if s["kernel"] == workload]
    if len(mine) != 1:
        raise Refused(f"{path} has {len(mine)} workloads named {workload}; e.g. "
                      + ", ".join(s["kernel"] for s in res["shapes"][:5]))
    shape = mine[0]
    if shape["rc"] != 0:
        raise Refused(f"{workload} did not finish: {shape['failed_step']} ({shape['rc']})")
    kernels = [kernel_of(k["dir"], k["launches"], os.path.join(directory, "ir", workload, k["dir"]), k["total_cycles"],
                         "timed in an earlier run (reused); that run's artifact has its tiles" if k.get("reused") else None)
               for k in shape["kernels"]]
    mhz, measured = res["machine"]["core_freq_mhz"], []
    table = os.path.join(directory, "results.csv")
    if os.path.isfile(table):
        with open(table, newline="") as fh:
            row = next((r for r in csv.DictReader(fh) if r["kernel"] == workload), None)
        if row is None:
            raise Refused(f"{table} has no row for {workload}")
        if row.get("incomplete"):
            raise Refused(f"{workload} is incomplete ({row['incomplete']}): its simulated time leaves calls out")
        real, low, high, spread = float(row["real_us"]), None, None, "not given"
        if row.get("p10_us") and row.get("p90_us"):
            p10, p90 = float(row["p10_us"]), float(row["p90_us"])
            low, high, spread = min(real, p10) * mhz, max(real, p90) * mhz, f"p10 to p90, {p10:.3f} to {p90:.3f} µs"
        suite = next((s for s in SUITE_SCOPE if workload.startswith(s + "_")), None)
        if suite is None and row.get("basis") not in SCOPES:
            raise Refused(f"{workload} is of no suite this tool knows and its row has no basis (kernel or module): give --measured with its --measured-scope")
        scope, what = SUITE_SCOPE.get(suite) or (row["basis"], "real_us, the scope from the row's basis")
        status = f"measurement status {row.get('status', 'not recorded')}" + (f": {row['status_reason']}" if row.get("status_reason") else "")
        measured.append(measurement(real * mhz, scope, f"{what}; run {row.get('run_id', '?')}, {status}", low, high, spread))
        if row.get("real_kernel_us") and float(row["real_kernel_us"]) == real:      # the row's time is the kernel's own
            measured[0].update(scope="kernel", source=measured[0]["source"].replace(what, "the kernel's own time", 1))
        elif row.get("real_kernel_us"):
            measured.append(measurement(float(row["real_kernel_us"]) * mhz, "kernel", f"the kernel's own time in the same run {row.get('run_id', '?')}"))
    return workload, kernels, measured, mhz, res["machine"]


def values_of(directory, args):
    """{argument: its values} of the integer arguments the kernel only reads (lengths, page tables), which its
    buffers' shapes do not tell: the few of a short one, the first ones and a digest of a long one."""
    out = {}
    for a in args:
        code, path = {"int32": "i", "int64": "q"}.get(a.get("dtype")), os.path.join(directory, "runtime", f"{a.get('name')}.raw")
        if a.get("role") == "in" and code and os.path.isfile(path):
            with open(path, "rb") as fh:
                raw = fh.read()
            size = math.prod(a["shape"]) * array.array(code).itemsize
            if len(raw) != size:
                raise Refused(f"{path} is {len(raw)} bytes, {a['name']} {a['dtype']}{a['shape']} is {size}: it is not this argument's")
            v = array.array(code, raw).tolist()
            out[a["name"]] = str(v) if len(v) <= 8 else f"[{', '.join(map(str, v[:4]))}, ... {len(v)} values, sha256 {hashlib.sha256(raw).hexdigest()[:12]}]"
    return out


def from_workdir(directory):
    """A lone compile: (kernel name, [kernel], MHz, what it ran on)."""
    if not os.path.isdir(directory):
        raise Refused(f"{directory} is not a directory")
    kernel = kernel_of(os.path.basename(os.path.normpath(directory)), 1, directory)
    if kernel["total"] is None:
        raise Refused(f"{kernel['why']}: compile with --timing")
    machine = {}
    for name in ("machine.yml",):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise Refused(f"no {name} in {directory}: nothing says the core's clock")
        with open(path) as fh:
            m = re.search(r"^core_freq_mhz:\s*(\d+)", fh.read(), re.M)
        if not m:
            raise Refused(f"{path} has no core_freq_mhz")
        machine["core_freq_mhz"] = int(m[1])
    kernel["source"], names = source_of(directory)
    manifest = os.path.join(directory, "kernel.json")
    if os.path.isfile(manifest):
        said = read_json(manifest)
        kernel["kernel"] = said["name"]
        kernel["values"] = values_of(directory, said.get("args") or ())
        program = os.path.join(directory, "togsim.mlir")
        if kernel["tiles"] and names and os.path.isfile(program):
            with open(program) as fh:
                uses = arguments_of(fh.read(), names)
            for t in kernel["tiles"]:
                t["reads"], t["writes"] = uses[t["tile"]]
        kernel["inputs"] = ", ".join(f"{a.get('name')} {a.get('dtype')}{a.get('shape')}" for a in said.get("args") or ()) or None
    failed = os.path.join(directory, "failure.json")
    if os.path.isfile(failed):
        f = read_json(failed)
        kernel["failure"] = f"stage {f.get('stage')}: {f.get('message')}"
    togsim = read_json(os.path.join(directory, "togsim.json"))
    stats, kernel["checked"] = os.path.join(directory, "m5out", gem5_samples.STATS), False
    if os.path.isfile(stats) and "tile_cycles" in togsim:
        with open(stats) as fh:
            ran = gem5_samples.windows(fh.read())
        tiles = 1 + max(t for t, _ in ran)
        if sorted(togsim["tile_cycles"][t + tiles * c] if t + tiles * c < len(togsim["tile_cycles"]) else -1 for t, c in ran) \
                != sorted(n for _, _, n, _ in ran.values()):
            raise Refused(f"{directory}: togsim.json's tile cycles are not those of m5out: the two are of different compiles")
        kernel["checked"] = True
    machine.update(togsim_config=togsim.get("config"), model=togsim.get("model"))
    return kernel["kernel"], [kernel], machine["core_freq_mhz"], machine


def gap(o):
    """Everything the report prints, as numbers."""
    target = percentage(o, "target", TARGET)
    if o.get("run"):
        name, kernels, measured, mhz, machine = from_run(o["run"], o["workload"])
    else:
        name, kernels, mhz, machine = from_workdir(o["workdir"])
        measured = []
    if o.get("measured"):
        if o.get("measured_scope") not in SCOPES or not o.get("measured_source"):
            raise Refused("a measured time needs its measured_scope (kernel or module) and its measured_source")
        total, w = to_cycles(o["measured"], mhz), percentage(o, "spread", None)
        measured = [measurement(total, o["measured_scope"], o["measured_source"])] if w is None else \
            [measurement(total, o["measured_scope"], o["measured_source"], total * (1 - w / 100), total * (1 + w / 100), f"±{w:g}%")]
    else:
        alone = [k for k in ("measured_scope", "measured_source", "spread") if o.get(k)]
        if alone:
            raise Refused(f"{', '.join(alone)} describes a measured time given with it; the run's own keeps its own")
    if not measured:
        raise Refused("no measured time: there is no error to report")
    if o.get("measured_compute"):
        c = to_cycles(o["measured_compute"], mhz)
        if c > min(m["total"] for m in measured):
            raise Refused("the measured compute is longer than the measured total: check their units and scopes")
        for m in measured:
            m["compute"] = c
    sim = sum(k["total"] * k["launches"] for k in kernels)
    trace = None
    if o.get("trace"):
        if len(kernels) != 1:
            raise Refused("a trace is one kernel's; this workload launches several")
        trace = timeline(o["trace"], kernels[0]["total"])
        kernels[0]["compute"] = trace["compute"]
    compute = None if any(k["compute"] is None for k in kernels) else sum(k["compute"] * k["launches"] for k in kernels)
    out = {"format": FORMAT, "workload": name, "title": o.get("title"), "from": o.get("run") or o["workdir"], "inputs": kernels[0].get("inputs"), "values": kernels[0].get("values") or {}, "source": kernels[0].get("source"), "versions": o.get("versions"), "notes": o.get("notes"),
           "machine": machine, "mhz": mhz, "target": target, "simulated": sim, "compute": compute,
           "measured": [dict(m, error=error_of(sim, m, compute, target)) for m in measured], "kernels": kernels, "timeline": trace}
    if all(k["tiles"] is not None and k["cores"] == 1 for k in kernels):
        out["floor"] = sum(t["floor"] * t["runs"] * k["launches"] for k in kernels for t in k["tiles"])
    if o.get("gem5"):
        if not o.get("workdir"):
            raise Refused("a gem5 record needs the workdir of its compile")
        out["samples"], out["spill_known"], out["not_whole"] = samples_of(o["gem5"], o["workdir"])
    out["given"] = sorted(k for k in ("run", "workdir", "trace", "gem5", "measured_compute") if o.get(k))
    return out


# ---- the report ----

def num(x):
    return f"{x:,.0f}"


def signed(x, percent=False):
    if x in (float("inf"), float("-inf")):
        return "no limit"
    return f"{x:+,.1f}%" if percent else f"{x:+,.0f}"


def table(head, rows):
    """A Markdown table; every column but the first is right-aligned when it holds numbers."""
    cell = lambda x: str(x).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"] \
        + ["| " + " | ".join(cell(x) for x in r) + " |" for r in rows] + [""]


def error_lines(r, m):
    e, target, total = m["error"], r["target"], m["total"]
    out = [f"Measured {num(total)} cycles ({total / r['mhz']:.3f} µs): {m['source']}. Scope: {SCOPES[m['scope']]}. "
           f"Spread: {m['spread']}. Target: ±{target:g}%.", ""]
    rows = []
    for k in ("compute", "rest", "total"):
        if k in e:
            d = e[k]
            low, high = d["percent_low"], d["percent_high"]
            known = "one value" if low == high else f"{signed(low, True)} to {signed(high, True)}"
            rows.append([k, num(d["simulated"]), num(d["measured"]), signed(d["difference"]), signed(d["percent"], True), known, d["verdict"]])
    out += table(["part", "simulated", "measured", "difference", "% of measured total", "can be, given spread and scope", f"±{target:g}%"], rows)
    d = e["total"]
    if m["scope"] == "module":
        out += ["The measured time also holds time outside the kernels. Against the kernels' own time, which is shorter, the signed "
                "percentage lies further towards plus: a negative one may be smaller, zero or positive.", ""]
    if not m["ranged"] and d["verdict"] != "cannot tell":
        most = math.floor(10 * certain_up_to(d["percent"], target)) / 10
        out += ["No spread was given, so the measured value is taken as exact; the total's verdict holds for "
                + (f"a spread up to ±{most:.1f}%." if most < 100 else "any spread below 100%."), ""]
    if "compute" in e:
        c, x = e["compute"], e["rest"]
        if c["percent_low"] > 0 > x["percent_high"] or x["percent_low"] > 0 > c["percent_high"]:
            hidden = min(abs(c["difference"]), abs(x["difference"]))
            out += [f"The two parts differ in opposite directions: {num(hidden)} cycles ({100 * hidden / total:.1f}%) cancel in the total.", ""]
        out += table(["if only this part equalled its measurement", "total's difference left", "% of measured total"],
                     [["compute", signed(x["difference"]), signed(x["percent"], True)], ["rest", signed(c["difference"]), signed(c["percent"], True)]])
        out += ["Arithmetic on the measured values as given, not a prediction: changing one part can move the other.", ""]
    elif "bounds" in e:
        out += ["Measured compute was not given. As measured compute and rest are not negative and sum to the measured total:", ""]
        known = lambda a, b: f"{signed(a)} to {signed(b)}" if a > 0 or b < 0 else "either sign"  # noqa: E731
        parts = {"compute": r["compute"], "rest": r["simulated"] - r["compute"]}
        out += table(["part", "simulated", "simulated, % of measured total", "simulated − measured"],
                     [[k, num(parts[k]), f"{100 * parts[k] / total:.1f}%", known(*e["bounds"][k])] for k in parts])
    return out


def floors(r):
    """What the simulated time cannot go below while the program and the machine stay as they are."""
    rows = []
    if r["compute"] is not None:
        rows.append(["compute alone, everything else free", r["compute"]])
    if "floor" in r:
        rows.append(["each tile's work at its most loaded unit's capacity, no waiting", r["floor"]])
    if not rows:
        return []
    out = ["## Lower limits of the simulated time", "",
           f"For this program on this machine description. A limit more than {r['target']:g}% above the measured time says the error cannot come within "
           "the target by removing only what the limit leaves out. Any other limit rules nothing out.", ""]
    return out + table(["limit", "cycles"] + [f"above measured by at least ({m['scope']})" for m in r["measured"]],
                       [[n, num(x)] + [signed(100 * (x / m["high"] - 1), True) for m in r["measured"]] for n, x in rows])


def tile_lines(r):
    every = [(k, t) for k in r["kernels"] if k["tiles"] is not None for t in k["tiles"]]
    if not every:
        return []
    cycles = lambda kt: kt[1]["cycles"] * kt[1]["runs"] * kt[0]["launches"]  # noqa: E731
    every.sort(key=cycles, reverse=True)
    whole, total = sum(map(cycles, every)), r["measured"][0]["total"]
    units = "Issue is every instruction's micro-ops over the core's issue width. " if any(t["unit"] == "Issue" for _, t in every) else ""
    rows, work, shown = [], [], 0
    for k, t in every:
        if len(rows) == MOST_TILES or whole - shown < total * r["target"] / 100:
            break
        n = cycles((k, t))
        shown += n
        busy = ", ".join(f"{u} {num(x)}" for u, x in t["busy"].items()) or "not recorded"
        name = f"{k['kernel']} {t['tile']}" if len(r["kernels"]) > 1 else t["tile"]
        work.append([name, ", ".join(f"{u} {num(x)}" for u, x in t["did"].items()) or "none",
                     *(", ".join(t[x]) or "none" if x in t else "not recorded" for x in ("reads", "writes"))])
        rows.append([name, t["runs"] * k["launches"], num(t["cycles"]), num(n),
                     f"{100 * n / total:.1f}%", f"{t['unit']} {num(t['floor'])}" if t["unit"] else "not recorded", busy])
    if len(every) > len(rows):
        rows.append([f"{len(every) - len(rows)} other tiles", "", "", num(whole - shown), f"{100 * (whole - shown) / total:.1f}%", "", ""])
    rows.append(["all tiles", "", "", num(whole), f"{100 * whole / total:.1f}%", "", ""])
    return ["## Tiles", "", "Simulated cycles, longest first; not an error, as tiles have no measured time here. The last two columns are of one run.", "",
            f"Work at capacity is a unit's work over its capacity, for the unit where that is longest. {units}Vpu occupied: cycles in which any vector pipe held an instruction.", ""] \
        + table(["tile", "runs", "cycles of one run", "runs × cycles", f"% of measured total ({r['measured'][0]['scope']})", "work at capacity, most loaded unit", "cycles a pipe was occupied"], rows) \
        + ["What tells these tiles apart: the work one run gave the accelerator's units, and the kernel arguments behind its buffers. "
           "A buffer another tile filled or reads next is not listed.", ""] \
        + table(["tile", "work of one run", "reads what was loaded from", "writes what is stored to"], work)


def other_lines(r):
    out = []
    if len(r["kernels"]) > 1:
        out += ["## Kernels", ""] + table(["kernel", "launches", "cycles of one", "launches × cycles", "% of simulated", "compute of one"],
            [[k["kernel"], k["launches"], num(k["total"]), num(k["total"] * k["launches"]), f"{100 * k['total'] * k['launches'] / r['simulated']:.1f}%",
              num(k["compute"]) if k["compute"] is not None else "not recorded"] for k in sorted(r["kernels"], key=lambda k: -k["total"] * k["launches"])])
    t = r["timeline"]
    if t:
        out += ["## Timeline", "", "Simulated cycles by what was in flight; a transfer is in flight from its issue to its last response.", ""]
        out += table(["in flight", "cycles", "% of simulated"], [[n, num(t[k]), f"{100 * t[k] / t['total']:.1f}%"] for n, k in
                     (("compute only", "compute_only"), ("compute and transfers", "both"), ("transfers only", "transfer_only"), ("neither", "neither"), ("total", "total"))])
        out += [f"{num(t['computes'])} computes; {num(t['reads'])} reads of {num(t['read_bytes'])} bytes, {num(t['repeated_reads'])} of them of a range read before; "
                f"{num(t['writes'])} writes of {num(t['write_bytes'])} bytes.", ""]
    if r.get("samples"):
        runs = {t["tile"]: t for t in r["kernels"][0]["tiles"] or ()}
        order = sorted(r["samples"], key=lambda s: -s["cycles"] * runs.get(s["tile"], {"runs": 0})["runs"])
        out += ["## Instructions of a tile", "", "gem5's record. An instruction has the cycles from the event before it to its own last one: a wait for an earlier "
                "result counts where the wait ends, not at what it waited for. No measured counterpart.", ""]
        for s in order[:MOST_SAMPLES]:
            whole = sum(x for _, x in s["groups"].values())
            t = runs.get(s["tile"])
            said = f"; the timing used {num(t['cycles'])}, {t['runs']} runs" if t else ""
            top = sorted(s["groups"].items(), key=lambda kv: -kv[1][1])
            keep = [g for g in top if g[1][1] >= 0.01 * whole]
            rows = [[g, num(n), num(x), f"{100 * x / whole:.1f}%"] for g, (n, x) in keep]
            if len(top) > len(keep):
                rows.append([f"{len(top) - len(keep)} others", num(sum(g[1][0] for g in top if g not in keep)), num(sum(g[1][1] for g in top if g not in keep)),
                             f"{100 * sum(g[1][1] for g in top if g not in keep) / whole:.1f}%"])
            rows.append(["all", num(sum(n for n, _ in s["groups"].values())), num(whole), "100%"])
            out += [f"Tile {s['tile']}, call {s['call']}: {num(s['cycles'])} cycles in gem5's statistics{said}.", ""] + table(["instruction", "count", "cycles", "share"], rows)
        if len(order) > MOST_SAMPLES:
            out += [f"{len(order) - MOST_SAMPLES} more tiles are in the record.", ""]
    return out


def missing(r, o):
    out = [f"Tiles of {k['kernel']}: {k['why']}." for k in r["kernels"] if k["why"]]
    if any(k["tiles"] for k in r["kernels"]):
        out.append("Which source lines a tile is: the compile keeps no source position that late.")
    if not r["versions"]:
        out.append("The compiler's version" + ("; the artifact's name and summary.md hold the commit." if o.get("run") else "."))
    if r["measured"][0]["compute"] is None:
        out.append("Measured compute: the error is not split into compute and rest.")
    if not all(m["ranged"] for m in r["measured"]):
        out.append("The measurement's spread" + (" (" + ", ".join(m["scope"] for m in r["measured"] if not m["ranged"]) + ")." if len(r["measured"]) > 1 else "."))
    if o.get("workdir") and not r["kernels"][0].get("checked"):
        out.append("Whether togsim.json is of this compile: there is no m5out to check it against.")
    alone = "" if o.get("workdir") else " (read with one kernel's --workdir)"
    if r["timeline"] is None:
        log = os.path.isfile(os.path.join(o.get("workdir") or "", "togsim.log"))
        out.append(f"What was in flight when: TOGSim's log at --log_level trace{alone}" + ("; togsim.log's first lines hold the command." if log else "."))
    if not r.get("samples"):
        out.append(f"Which instructions a tile's cycles went to: a gem5 --debug-flags=Exec record{alone}." + exec_window(r, o))
    else:
        out += [f"In the gem5 record and not used: {x}." for x in r["not_whole"]]
        out += [] if r["spill_known"] else ["Which loads and stores are register spills: cycle_bin has no symbols."]
    return out + ["The TPU's own instructions and transfers: this report does not read them."]


def exec_window(r, o):
    """The ticks of the longest tile in the run gem5 already made, for a record of that tile alone."""
    tiles, stats = r["kernels"][0]["tiles"], os.path.join(o.get("workdir") or "", "m5out", gem5_samples.STATS)
    if not o.get("workdir") or not tiles or not os.path.isfile(stats):
        return ""
    top = max(tiles, key=lambda t: t["cycles"] * t["runs"])
    with open(stats) as fh:
        w = gem5_samples.windows(fh.read())
    call = max(c for t, c in w if t == top["tile"])
    a, b, n, _ = w[(top["tile"], call)]
    return (f" Tile {top['tile']} (the most cycles) ran in ticks {a} to {b}; another run of the same cycle_bin can be some tens of cycles off, so with "
            f"200 to spare: --debug-start={max(0, a - 200 * (b - a) // n)} --debug-end={b + 200 * (b - a) // n}.")


def against_lines(r, old):
    """This report's numbers beside an earlier one's: what the two differ in, then only what both have."""
    if old.get("format") != FORMAT:
        raise Refused(f"--against is format {old.get('format')}, this tool writes {FORMAT}")
    if old["workload"] != r["workload"]:
        raise Refused(f"--against is {old['workload']}, this is {r['workload']}")
    if old["inputs"] != r["inputs"]:
        raise Refused(f"--against is another workload of the same kernel: its arguments are {old['inputs']}, these are {r['inputs']}")
    held = old.get("values") or {}
    both = [k for k in r["values"] if k in held]
    other = [f"{k} {held[k]}, now {r['values'][k]}" for k in both if held[k] != r["values"][k]]
    if other:
        raise Refused("--against is another workload of the same kernel: its arguments hold other values: " + "; ".join(other))
    out = ["## Against the earlier report", "",
           (f"The values of {', '.join(both)} are the same; those of any other argument" if both else "The values the arguments hold")
           + " are not compared, so they can still be two workloads.", ""]
    a, b = old.get("source"), r["source"]
    out += ["Whether both are the same kernel is not recorded: its form before this compiler's passes is missing on a side." if not (a and b) else
            "Both compile the same kernel: its form before this compiler's passes is equal." if a == b else
            f"**Another kernel**: its form before this compiler's passes differs ({a}, now {b}). The two may not compute the same, so the differences below are not the compiler's or the simulator's alone.", ""]
    said = lambda x, k: x[k] if x[k] not in (None, [], "") else "not recorded"  # noqa: E731
    changed = [[k, said(old, k), said(r, k)] for k in ("from", "versions", "mhz", "target", "given") if old[k] != r[k]]
    changed += [[k, old["machine"].get(k), r["machine"].get(k)] for k in sorted({*old["machine"], *r["machine"]}) if old["machine"].get(k) != r["machine"].get(k)]
    was, now = ({m["scope"]: m for m in x["measured"]} for x in (old, r))
    changed += [[f"measured ({s})", *(f"{num(x[s]['total'])} cycles, spread {x[s]['spread']}, {x[s]['source']}" if s in x else "none" for x in (was, now))]
                for s in SCOPES if any((was.get(s) or {}).get(k) != (now.get(s) or {}).get(k) for k in ("total", "low", "high", "source"))]
    moved = [s for s in SCOPES if s in was and s in now and was[s]["total"] != now[s]["total"]]
    if moved:
        out += [f"Not confirmed to be the same workload: the measured time ({', '.join(moved)}) differs. "
                "Unless it was measured again, these are two workloads and the differences below are not a change's.", ""]
    out += table(["input that differs", "earlier", "now"], changed) if changed else ["No recorded input differs.", ""]
    if not (old["versions"] and r["versions"]):
        out += ["The compiler's version is not recorded on both sides, so this does not say what changed.", ""]
    rows = [["simulated total", old["simulated"], r["simulated"]], ["compute", old["compute"], r["compute"]], ["work at capacity", old.get("floor"), r.get("floor")]]
    out += table(["cycles", "earlier", "now", "now − earlier"], [[n, *(num(x) if x is not None else "not recorded" for x in (a, b)),
                                                                signed(b - a) if None not in (a, b) else "not compared"] for n, a, b in rows])
    for s in SCOPES:
        if s in was and s in now and s not in moved:
            a, b = was[s]["error"]["total"], now[s]["error"]["total"]
            out += [f"Error of the total ({s}): {signed(a['percent'], True)} ({a['verdict']}) → {signed(b['percent'], True)} ({b['verdict']}).", ""]
    return out


def markdown(r, o, old=None):
    out = [f"# Cycle gap: {r['workload']}", ""]
    out += [f"{r['title']}", ""] if r["title"] else []
    where = ", ".join(f"{k} {r['machine'][k]}" for k in ("target", "togsim_config", "model") if r["machine"].get(k))
    out += [f"Files: {r['from']}." + (f" Arguments: {r['inputs']}." if r["inputs"] else "")
            + (" Integer inputs: " + ", ".join(f"{k} {v}" for k, v in r["values"].items()) + "." if r["values"] else ""), ""]
    out += [f"The compile of {k['kernel']} left a failure.json: {k['failure']}. Its cycles are of a kernel that did not pass that stage." for k in r["kernels"] if k.get("failure")]
    out += [""]
    out += [f"All times in cycles at {r['mhz']} MHz. Simulated on {where or 'an unrecorded machine'}." + (f" Versions: {r['versions']}." if r["versions"] else ""),
            "This report states differences and limits. It does not say why they are there.", "", "## Error", ""]
    for m in r["measured"]:
        out += error_lines(r, m)
    out += floors(r) + tile_lines(r) + other_lines(r)
    out += against_lines(r, old) if old else []
    out += ["## Not recorded", ""] + [f"- {x}" for x in missing(r, o)] + [""]
    out += ["## Submitter's notes (not checked)", "", str(r["notes"]).strip(), ""] if r["notes"] else []
    return "\n".join(out)


def summary(paths):
    """Several reports' --json, a row for each measured time."""
    rows = []
    for path in paths:
        r = read_json(path)
        if not isinstance(r, dict) or r.get("format") != FORMAT:
            raise Refused(f"{path} is not a --json of this tool's format {FORMAT}")
        part = lambda x, m: f"{100 * x / m['total']:.1f}%"  # noqa: E731
        for m in r["measured"]:
            d = m["error"]["total"]
            rows.append([r["title"] or (r["workload"] if r["inputs"] is None else os.path.basename(os.path.normpath(r["from"]))), m["scope"], num(r["simulated"]), num(m["total"]), signed(d["percent"], True), f"{d['verdict']} ±{r['target']:g}%",
                         *((part(r["compute"], m), part(r["simulated"] - r["compute"], m)) if r["compute"] is not None else ("not recorded",) * 2)])
    return "\n".join(table(["report", "measured scope", "simulated", "measured", "difference, % of measured", "verdict", "simulated compute, % of measured", "simulated rest, % of measured"], rows))


def options():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", action="store_true", help="print an empty submission file")
    ap.add_argument("--table", metavar="JSON", nargs="+", help="set several reports' --json in one table, and nothing else")
    ap.add_argument("--submission", metavar="YAML", help="read the options below from this file; its paths are relative to it")
    ap.add_argument("--run", help="a validation suite's output directory")
    ap.add_argument("--workload", help="the workload of --run")
    for k, (what, _) in FIELDS.items():
        ap.add_argument("--" + k.replace("_", "-"), help=what.replace("%", "%%"))
    ap.add_argument("--against", metavar="JSON", help="an earlier --json of this tool")
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--out", metavar="PATH", help="write the report here instead of printing it")
    return ap


def submission(path):
    import yaml
    with open(path) as fh:
        try:
            said = yaml.load(fh, Loader=yaml.BaseLoader)       # every value stays the text that was written
        except yaml.YAMLError as e:
            raise Refused(f"{path}: {e}")
    if not isinstance(said, dict):
        raise Refused(f"{path} is not a list of 'key: value'")
    wrong = [f"{k} is not one value" for k, v in said.items() if not isinstance(v, str)] + [f"unknown key {k}" for k in said if k not in FIELDS] + [f"{k} is empty" for k, (_, need) in FIELDS.items() if need and said.get(k) in (None, "")]
    if wrong:
        raise Refused(f"{path}: " + "; ".join(wrong))
    base = os.path.dirname(os.path.abspath(path))
    return {k: os.path.join(base, v) if k in PATHS else v for k, v in said.items() if v not in (None, "")}


def main():
    ap = options()
    a = ap.parse_args()
    if a.template:
        print("# python3 validation/cycle_gap.py --submission THIS_FILE; docs/cycle_gap.md. Leave unknown optional keys empty.")
        for k, (what, need) in FIELDS.items():
            print(f"{k}:   # {'' if need else '(optional) '}{what}")
        return
    if a.table:
        print(summary(a.table))
        return
    o = submission(a.submission) if a.submission else {}
    o.update({k: v for k, v in vars(a).items() if v is not None})
    if bool(o.get("run")) == bool(o.get("workdir")) or bool(o.get("run")) != bool(o.get("workload")):
        ap.error("give --run with --workload, or --workdir, or --submission")
    r = gap(o)
    text = markdown(r, o, read_json(a.against) if a.against else None)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(r, fh, indent=1)
            fh.write("\n")
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
