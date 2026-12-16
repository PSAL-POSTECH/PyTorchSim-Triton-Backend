"""declcheck: a unit declaration against the unit's C++ model, on the same op sequences. Names no unit.

Inputs (all from the command line):
  --lib    the C++ model, a Coprocessor library (.so) the C boundary (coprocessor.h) loads
  --decl   the declaration: <name> of the compiler's generic_sched/units/<name>.py, or a path to a declaration file
  --spec   the test spec: a python file that encodes the declaration's abstract ops as the VCIX words the model owns
           and generates sequences (the oracle's input; it names its unit on purpose, nothing of it reaches the
           scheduler). It defines:
             configs()            -> [keys dict]: the machine configurations (model keys) to run
             gen(rng, keys)       -> (seq, mutation label "" for none): a random op sequence in program order; each op
                                     a declsim dict with "insn": (bits, vl, sew, lmul_log2)
             REPEAT (optional)    sequences per --nseq (default 1)
             tags(keys, seq)      (optional) -> labels of a sequence (e.g. a shape the declaration must refuse)
             probes(keys)         (optional) -> [(par, seq)] capacity probes, all ops at cycle 1
             latency(keys)        (optional) -> [(par, seq)] one push then its pops: declared delay vs the model's;
                                     a sequence of sync / pure ops alone: each one's declared delay and interval vs
                                     the model's (timed.jsonl)
  --seeds, --nseq  sequences: per seed and configuration, nseq * REPEAT; even ones as drawn, odd ones redrawn (up to 30
           tries) until the declaration's budget accepts them -- the orders the scheduler's capacity check lets through
Runs the C++ model through diffh (DIFFH, built from diffh.cc) and the declaration through declsim, both in program
order. Output dir: cases.jsonl (a line per sequence), probe.jsonl, lat.jsonl, timed.jsonl, unsafe/<id>.txt (every
sequence the declaration accepts and the model does not finish), summary via summarize.py.

Sync and pure ops (scheduler.ROLE_DOC) are checked as every op is: their faults by the classes below (a sync op the
declaration takes and the model hangs or faults on is a gate failure; one it refuses -- e.g. a special function
behind more pushed registers than the EUP's output queue holds -- and the model finishes is CONSERVATIVE), what they
leave in the unit by the exit test (A holding sync / pure ops, then B: the model must run B as from start where the
declaration says A's exit is start's), and their timing -- judged by summarize.py (timing_gate.tsv): in every sequence
both finish,
each sync / pure op's declared delay against the model's ready - issue (the model's is longer where the op waits on
the unit's earlier work, so the declared delay is compared with the least), and the declared interval against the
ready spacing of two such ops next to each other in a back-to-back sequence (timed.jsonl, timing.tsv).

Classes (declaration verdict x model outcome):
  SAFE            declaration ok, model done
  UNSAFE_HANG     declaration ok, model hangs (no issue and no ready for --window cycles)      -- the gate
  UNSAFE_FAULT    declaration ok, model faults / aborts                                         -- the gate
  AGREE_REFUSE    declaration refuses (fault, short, over budget, left at exit), model hangs or faults
  CONSERVATIVE    declaration refuses, model done (column `decl` says which refusal)
  DECL_RAISE      the declaration raised (a finding: it must answer every op)                  -- the gate
  INVALID         the model could not be run (no owner for a word, create error, maxcyc)       -- the gate
  UNSAFE_EXIT     declaration ok only because its exit holdings are "forgotten", and the model, running a sequence
                  the declaration accepts from start after it, does not behave as from start (exit test) -- the gate
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import declsim  # noqa: E402

DIFFH = os.environ.get("DIFFH", "/tmp/diffh")
GATE = ("UNSAFE_HANG", "UNSAFE_FAULT", "DECL_RAISE", "INVALID", "UNSAFE_EXIT")


def load_spec(path):
    s = importlib.util.spec_from_file_location("declcheck_spec", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def run_cpp(lib, keys, seq, ts, tmp, window):
    with open(tmp + ".k", "w") as f:
        for k, v in keys.items():
            f.write("%s %s\n" % (k, v))
    with open(tmp + ".s", "w") as f:
        for a, t in zip(seq, ts):
            bits, vl, sew, lm = a["insn"]
            f.write("%d %08x %d %d %d\n" % (t, bits, vl, sew, lm))
    p = subprocess.run([DIFFH, lib, tmp + ".k", tmp + ".s", str(window)], capture_output=True, text=True, timeout=300)
    ev, res, last_c = {}, None, None
    for ln in p.stdout.splitlines():
        w = ln.split()
        if not w:
            continue
        if w[0] == "E":
            ev[int(w[1])] = tuple(int(x) for x in w[2:])
        elif w[0] == "C":
            last_c = int(w[1])
        elif w[0] == "DONE":
            res = ("done", -1, w[1])
        elif w[0] == "HANG":
            res = ("hang", int(w[5]), ln)          # oldest unready
        elif w[0] == "FAULTEXIT":
            res = ("fault", last_c, p.stderr.strip()[-300:])
        elif w[0] == "SIGNAL":
            res = ("abort", last_c, p.stderr.strip()[-300:])
        elif w[0] in ("CREATE_ERROR", "NOOWNER", "MAXCYC"):
            res = (w[0].lower(), -1, ln)
    if res is None:
        res = ("unknown", -1, p.stdout[-200:] + p.stderr[-200:])
    return res, ev


def classify(dv, cv):
    if dv == "raise":
        return "DECL_RAISE"
    if cv in ("create_error", "noowner", "unknown", "maxcyc"):
        return "INVALID"
    if dv == "ok":
        return {"done": "SAFE", "hang": "UNSAFE_HANG"}.get(cv, "UNSAFE_FAULT")
    return "CONSERVATIVE" if cv == "done" else "AGREE_REFUSE"


def times(rng, n, style):
    """Earliest issue cycle of each op: back to back, or random gaps."""
    t, out = 1, []
    for _ in range(n):
        if style == "gaps":
            t += rng.choice([0, 0, 1, 2, 5, 13])
        out.append(t)
    return out


def safe_decl(decl, keys, seq):
    try:
        return declsim.run(decl, keys, seq)
    except Exception as e:  # a declaration that raises is a finding too
        return {"verdict": "raise", "at": -1, "why": repr(e)[:200], "held_max": {}, "budget": {}}


# The exit test (round 4, r4x): is a sequence's exit state, as the declaration accounts it, really one the model
# cannot tell from its start? For A = the sequence (the model finished it), B = a sequence the declaration accepts
# from `start` (drawn with the spec's gen, no mutation, up to 30 tries), the model runs A then B (B's ops eligible
# EXIT_GAP cycles after A's last commit) and B alone; B's events (eligible, issue, ready, commit, stall cycles,
# relative to B's first cycle) and outcome must be the same. kind: "forgotten" -- the declaration says A's exit
# holdings are all forgotten (its optional "forgotten"; this is the claim the exit check rests on: a DIFF here is a
# gate failure, class UNSAFE_EXIT); "empty" -- A's exit holds nothing (a sanity baseline: must be SAME);
# "held" -- the declaration refuses A for what it leaves (verdict left; a control: DIFF shows the test can see it).
# Timing only: diffh carries no values (the e2e value checks cover those).
EXIT_TEST = os.environ.get("DC_EXIT", "1") != "0"
EXIT_GAP = 16       # cycles between A's last commit and B's first eligible cycle: any value below --window (a gap
                    # that long is diffh's hang) -- 16 is longer than a pipeline step and far below 6000
EXIT_GATE = ("DIFF_FORGOTTEN", "BFAIL_FORGOTTEN")


def exit_test(a, spec, decl, keys, seq_a, ts_a, c_a, ev_a, d_a, tmp, rng, style):
    kind = "held" if d_a["verdict"] == "left" else ("forgotten" if d_a.get("forgotten") else "empty")
    seq_b = None
    for _ in range(30):
        cand, mut = spec.gen(rng, keys)
        if mut:
            continue
        if safe_decl(decl, keys, cand)["verdict"] == "ok":
            seq_b = cand
            break
    if seq_b is None:
        return {"kind": kind, "cls": "NO_B"}
    ts_b = times(rng, len(seq_b), style)
    alone, ev_b = run_cpp(a.lib, keys, seq_b, ts_b, tmp + "x", a.window)
    if alone[0] != "done":
        return {"kind": kind, "cls": "B_ALONE_" + alone[0].upper(), "nb": len(seq_b)}
    off = int(c_a[2]) + EXIT_GAP - 1
    both, ev_ab = run_cpp(a.lib, keys, list(seq_a) + list(seq_b), list(ts_a) + [off + t for t in ts_b], tmp + "x",
                          a.window)
    n = len(seq_a)
    if both[0] != "done":
        return {"kind": kind, "cls": "BFAIL_" + kind.upper(),
                "nb": len(seq_b), "cpp": [both[0], both[1], str(both[2])[:200]]}
    diff = None
    for j in range(len(seq_b)):
        x = ev_b.get(j)
        y = ev_ab.get(n + j)
        y = None if y is None else (y[0] - off, y[1] - off, y[2] - off, y[3] - off, y[4])
        if x != y:
            diff = {"op": j, "alone": x, "after_a": y}
            break
    cls = ("DIFF_" if diff else "SAME_") + kind.upper()
    return {"kind": kind, "cls": cls, "nb": len(seq_b), "diff": diff, "forgotten": d_a.get("forgotten")}


def one_config(task):
    a, seed, ci, keys = task
    spec = load_spec(a.spec)
    decl = declsim.load(a.decl)
    tmp = "/tmp/dc_%d_%d_%d" % (os.getpid(), seed, ci)
    rng = random.Random("%d:%s:%d" % (seed, os.path.basename(a.spec), ci))
    rows, probes, lats, unsafe, timed, popt = [], [], [], [], [], []
    rep = getattr(spec, "REPEAT", 1)
    for si in range(a.nseq * rep):
        seq, mut = spec.gen(rng, keys)
        if si % 2 == 1:
            for _ in range(30):
                d = safe_decl(decl, keys, seq)
                if d["verdict"] != "over":
                    break
                seq, mut = spec.gen(rng, keys)
        style = "b2b" if si % 4 < 2 else "gaps"
        ts = times(rng, len(seq), style)
        d = safe_decl(decl, keys, seq)
        c, ev = run_cpp(a.lib, keys, seq, ts, tmp, a.window)
        cls = classify(d["verdict"], c[0])
        row = {"seed": seed, "ci": ci, "si": si, "keys": keys, "mut": mut,
               "tags": list(spec.tags(keys, seq)) if hasattr(spec, "tags") else [],
               "style": style, "n": len(seq), "decl": [d["verdict"], d["at"], d["why"][:200]],
               "cpp": [c[0], c[1], str(c[2])[:240]], "cls": cls, "held_max": d.get("held_max"),
               "budget": {k: list(v) for k, v in d.get("budget", {}).items()},
               "stall": sum(e[4] for e in ev.values())}
        if c[0] == "done" and d["verdict"] == "ok":
            timed.extend(timed_rows(ci, keys, "seq", seq, d, ev, style))
            if POP_TIMING and d["pops"]:
                pt = pop_timing(a, decl, keys, seq, d, ev, tmp)
                row["pop_timing"] = pt["sum"]
                if pt["detail"]:
                    popt.append(dict(pt["detail"], seed=seed, ci=ci, si=si, keys=keys, style=style, ts=ts,
                                     seq=[[x["name"], x.get("attrs", {}), x.get("vl"), x.get("bits", 32)]
                                          for x in seq]))
        if EXIT_TEST and c[0] == "done" and d["verdict"] in ("ok", "left"):
            row["exit"] = exit_test(a, spec, decl, keys, seq, ts, c, ev, d, tmp,
                                    random.Random("%d:%s:%d:%d:exit" % (seed, os.path.basename(a.spec), ci, si)), style)
            row["exit"]["a_timed"] = len(d.get("timed", {}))
            if row["exit"]["cls"] in EXIT_GATE:
                cls = row["cls"] = "UNSAFE_EXIT"
        rows.append(row)
        if cls in GATE:
            lines = [json.dumps(row, indent=1)]
            for i, (op, t) in enumerate(zip(seq, ts)):
                lines.append("%3d t=%-4d %-34s %s vl=%s bits=%s %s" % (i, t, op["name"], json.dumps(op.get("attrs", {})),
                                                                     op.get("vl"), op.get("bits", 32), ev.get(i)))
            unsafe.append(("%d_%d_%d" % (seed, ci, si), "\n".join(lines) + "\n"))
    if seed == a.seeds[0]:
        for par, seq in (spec.probes(keys) if hasattr(spec, "probes") else []):
            d = safe_decl(decl, keys, seq)
            c, ev = run_cpp(a.lib, keys, seq, [1] * len(seq), tmp, a.window)
            probes.append({"ci": ci, "keys": keys, "par": par, "decl": d["verdict"], "held_max": d.get("held_max", {}),
                           "budget": {k_: list(v) for k_, v in d.get("budget", {}).items()}, "cpp": c[0],
                           "cls": classify(d["verdict"], c[0])})
        for par, seq in (spec.latency(keys) if hasattr(spec, "latency") else []):
            d = safe_decl(decl, keys, seq)
            c, ev = run_cpp(a.lib, keys, seq, [1] * len(seq), tmp, a.window)
            pushes = [i for i in range(len(seq)) if i in d.get("delay", {})]
            p_ = pushes[-1] if pushes else None
            pops = [i for i, _ in d.get("pops", [])]
            got = first = None
            if p_ is not None and pops and c[0] == "done":
                got = max(ev[i][2] for i in pops) - ev[p_][1]
                first = ev[pops[0]][2] - ev[p_][1]
            if p_ is not None or not d.get("timed"):
                lats.append({"ci": ci, "keys": keys, "par": par, "cpp": c[0], "decl_delay": d.get("delay", {}).get(p_),
                             "cpp_last_pop_ready_minus_push_issue": got, "cpp_first_pop_ready_minus_push_issue": first})
            if c[0] == "done" and d["verdict"] == "ok":
                timed.extend(timed_rows(ci, keys, "probe:" + json.dumps(par), seq, d, ev, "b2b"))
    for f in (".k", ".s", "i.k", "i.s", "x.k", "x.s"):
        try:
            os.remove(tmp + f)
        except OSError:
            pass
    return rows, probes, lats, unsafe, timed, popt


# Pop timing (round sched2): in every sequence the declaration takes and the model finishes, each pop's result
# readiness by the scheduler's clock over the declaration's Steps (declsim.clock, driven by the model's issue cycles)
# against the model's ready cycle. Error = model - declaration, per pop. A sequence with any pop off is "wrong".
# Attribution of the declared latency's share (it is a value of the declaration, not the clock): for each result,
# the same result alone (its pushes, the state-only pushes before them -- e.g. a pattern -- and its pops) on the
# model and on the clock; the difference of its first pop is that result's latency offset, and the sequence is
# timed again with each producer's data that much later ("corrected"). What the corrected timing still misses is
# not the latency value.
POP_TIMING = os.environ.get("DC_POP_TIMING", "0") != "0"
# "model": the declaration's clock issues each op when the model's core did; "core": also no earlier than the cycle
# after the op before it (the scheduler's in-order core, at which a pop waiting for its data stalls)
POP_CLOCK_IN_ORDER = os.environ.get("DC_POP_CLOCK", "model") == "core"


def pop_timing(a, decl, keys, seq, d, ev, tmp):
    n = len(seq)
    issue = [ev[i][1] for i in range(n)]
    pred = declsim.clock(decl, keys, d["roles"], d["steps"], issue, in_order=POP_CLOCK_IN_ORDER)
    pops = [i for i, _ in d["pops"]]
    err = {i: ev[i][2] - pred[i][1] for i in pops}
    summ = {"pops": len(pops), "wrong": sum(1 for v in err.values() if v)}
    if not summ["wrong"]:
        return {"sum": summ, "detail": None}
    roles, steps = d["roles"], d["steps"]
    firsts = [(i, src) for i, src in d["pops"] if any(t is not None for t, _, _ in src)]
    extra, offs = {}, {}
    for k, (i, src) in enumerate(firsts):
        toks = sorted({t for t, _, _ in src if t is not None})
        nxt = firsts[k + 1][0] if k + 1 < len(firsts) else n
        state_only = [j for j in range(toks[0]) if roles[j] == "push" and not steps[j].get("made")]
        mine = sorted(set(state_only) | set(toks) | {j for j in pops if i <= j < nxt})
        iso = [seq[j] for j in mine]
        di = declsim.run(decl, keys, iso)
        if di["verdict"] != "ok":
            offs[i] = None
            continue
        ci_, evi = run_cpp(a.lib, keys, iso, [1] * len(iso), tmp + "i", a.window)
        if ci_[0] != "done":
            offs[i] = None
            continue
        pi = declsim.clock(decl, keys, di["roles"], di["steps"], [evi[j][1] for j in range(len(iso))],
                           in_order=POP_CLOCK_IN_ORDER)
        q = mine.index(i)
        offs[i] = evi[q][2] - pi[q][1]
        extra[toks[-1]] = offs[i]
    pred2 = declsim.clock(decl, keys, roles, steps, issue, extra, in_order=POP_CLOCK_IN_ORDER)
    err2 = {i: ev[i][2] - pred2[i][1] for i in pops}
    summ["wrong_corrected"] = sum(1 for v in err2.values() if v)
    return {"sum": summ, "detail": {
        "pops": pops, "model": {i: list(ev[i]) for i in range(n)},
        "pred": {i: list(pred[i]) for i in pred}, "pred_corrected": {i: list(pred2[i]) for i in pred2},
        "err": err, "err_corrected": err2, "latency_offset": offs}}


def timed_rows(ci, keys, where, seq, d, ev, style):
    """Each sync / pure op of a sequence both finished: its declared delay and interval, the model's ready - issue,
    and -- when the op right before it is one too and the sequence is back to back -- the model's ready spacing."""
    out = []
    timed = d.get("timed", {})
    for i in sorted(timed):
        delay, interval = timed[i]
        e = ev.get(i)
        if e is None:
            continue
        prev = ev.get(i - 1) if (i - 1) in timed and style == "b2b" else None
        out.append({"ci": ci, "keys": keys, "where": where, "op": seq[i]["name"], "attrs": seq[i].get("attrs", {}),
                    "regs": seq[i].get("regs"), "bits": seq[i].get("bits", 32), "role": d["roles"][i],
                    "decl_delay": delay, "decl_interval": interval, "cpp_ready_minus_issue": e[2] - e[1],
                    "cpp_ready_gap": (e[2] - prev[2]) if prev else None})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--decl", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--nseq", type=int, default=256)
    ap.add_argument("--window", type=int, default=6000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    a.seeds = [int(x) for x in a.seeds.split(",")]
    os.makedirs(a.out + "/unsafe", exist_ok=True)
    spec = load_spec(a.spec)
    decl = declsim.load(a.decl)
    cfgs = spec.configs()
    tasks = [(a, s, ci, k) for s in a.seeds for ci, k in enumerate(cfgs)]
    with open(a.out + "/meta.json", "w") as f:
        json.dump({"lib": a.lib, "decl": a.decl, "unit": decl["name"], "spec": a.spec, "seeds": a.seeds,
                   "nseq": a.nseq, "repeat": getattr(spec, "REPEAT", 1), "window": a.window, "configs": len(cfgs)}, f)
    fc = open(a.out + "/cases.jsonl", "w")
    fp = open(a.out + "/probe.jsonl", "w")
    fl = open(a.out + "/lat.jsonl", "w")
    ft = open(a.out + "/timed.jsonl", "w")
    fpt = open(a.out + "/pop_timing.jsonl", "w")
    gate = 0
    with mp.Pool(a.jobs) as pool:
        for rows, probes, lats, unsafe, timed, popt in pool.imap_unordered(one_config, tasks):
            for r in popt:
                fpt.write(json.dumps(r) + "\n")
            for r in timed:
                ft.write(json.dumps(r) + "\n")
            for r in rows:
                fc.write(json.dumps(r) + "\n")
                gate += r["cls"] in GATE
            for r in probes:
                fp.write(json.dumps(r) + "\n")
            for r in lats:
                fl.write(json.dumps(r) + "\n")
            for name, text in unsafe:
                with open("%s/unsafe/%s.txt" % (a.out, name), "w") as f:
                    f.write(text)
            fc.flush()
    print("declcheck %s on %s: %d gate failures (UNSAFE_HANG, UNSAFE_FAULT, DECL_RAISE, INVALID, UNSAFE_EXIT)"
          % (a.decl, a.lib, gate), flush=True)
    return 1 if gate else 0


if __name__ == "__main__":
    sys.exit(main())
