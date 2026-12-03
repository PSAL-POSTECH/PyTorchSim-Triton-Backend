"""The generic scheduler's spill feedback: its register cap lowered after a build llc spilled in, each step judged on
gem5's tile cycles. Called by the stage loop (driver.compiler) after every kernel build under the generic unit
scheduler; names no unit and no kernel.

The scheduler counts each live value by the register group it occupies and caps the live groups at the machine's
vector registers (vpu_vector_registers). It reports, for every block, the peak of the order it placed (`peak`) and of
the order the block came in (`prog_peak`). After llc built the kernel, its regalloc remarks (codegen.build.read_places)
say how many vector registers were spilled and reloaded; gem5's tile cycles (togsim.measure.tile_rows, what the
compiler's own retry judges by) time the build.

After every kernel build (after_build) the build is recorded (measure() times each recorded build once). While the
compiler's retry budget is not spent:
  1. A step is judged first. The cap of the last step stays only when the build at it is better than the build
     before the step (better()); otherwise the cap goes back, the kernel is lowered and built again at it, and the
     cap is not lowered again in this compile.
  2. The build spilled and the placement holds more live groups somewhere than a lower cap would let it: the cap is
     lowered and the kernel lowered and built again. From base = min(cap, the highest placed peak): when some block's
     placement raised the pressure above the order the code came in, the highest program-order peak of those blocks
     if it is below base (the pressure the code had before the placement); otherwise base scaled by R / (R + u) --
     R the machine's vector registers, u the vector spills and reloads llc reported (read_places reports no register
     units). At most halved, at least one group lower, never below the machine's widest group; at most
     R.bit_length() steps.
  3. Otherwise the spill is the code's, not the order's: the compiler's own reaction (narrower widths in the places
     llc names), whose judgement compares its builds by better() too (driver.compiler._judge_spills).
A build that cannot be timed (gem5 refused: a Refusal) is judged on its spills and reloads instead (fewer: better).
gem5 failing (a StageError: a crash, the watchdog's hang) fails the compile, as the compiler's own retry does.

better(). gem5 counts whole cycles in every sample, so a sum of n samples is resolved to n cycles and two such sums
differ by more than their resolution only when |a - b| > n_a + n_b. Within that band the two builds tie, and the one
with fewer spills and reloads wins; with as many, the build before stands. Outside it, fewer tile cycles wins. (The
band assumes one cycle a sample; it is a resolution, not a measured noise.)

A step or a revert rebuilds from lower; it is not one of the compiler's narrowings (ctx.retries is not counted).
Every build, step and judgement is recorded in ctx.unit_schedule["pressure"] and the stage log."""
import os


def _state(ctx):
    us = ctx.unit_schedule
    if "pressure" not in us:
        us["pressure"] = {"steps": 0, "stopped": False, "pending": None, "builds": [], "moves": []}
    return us["pressure"]


def _raised(blocks):
    """(blocks whose placed peak is above their program-order peak, their highest program-order peak)."""
    up = [b for b in blocks if b.get("prog_peak") is not None and (b.get("peak") or [0])[0] > b["prog_peak"]]
    return len(up), max([b["prog_peak"] for b in up] + [0])


def _spills(ctx):
    """(spills, reloads) llc reported for the build the compiler judged (codegen.build: the build without runtime
    attribute records when the kernel has some, else the ELF's)."""
    from ....codegen.build import read_places
    from ....passes.lower import NO_RECORDS
    asm = ctx.path("11-no-records.s" if os.path.exists(ctx.path(NO_RECORDS)) else "11-kernel.s")
    got = read_places(asm + ".regalloc.yaml")
    return got.spills, got.reloads


def measure(ctx):
    """(tile cycles or None, spills + reloads, gem5 samples summed or None) of the current build, timed once a build
    (the feedback and the compiler's retry share it: driver.compiler._judge_spills)."""
    from ....contract.stop import Refusal
    from ....togsim.measure import tile_rows
    st = _state(ctx)
    build = len(st["builds"])
    if st.get("timed_build") != build:
        spills, reloads = _spills(ctx)
        try:
            rows = tile_rows(ctx)
            got = (sum(rows), spills + reloads, len(rows))
            ctx.log(f"[unit pressure] gem5 tile cycles {rows}, {got[0]} in all")
            if st["builds"]:
                st["builds"][-1]["tile_cycles"] = got[0]
        except Refusal as why:
            ctx.log("[unit pressure] the build cannot be timed (%s: %s): judged on its spills"
                    % (type(why).__name__, str(why)[:200]))
            got = (None, spills + reloads, None)
        st["timed_build"], st["timed"] = build, got
    return st["timed"]


def band(now, before):
    """The resolution of the difference of two sums of samples: one cycle a sample (None: not known)."""
    a, b = now[2], before[2]
    if a is None and b is None:
        return None
    return (a if a is not None else b) + (b if b is not None else a)


def better(now, before, why=None):
    """Whether the build `now` is better than `before`, both (tile cycles or None, spills + reloads, samples or None):
    fewer tile cycles; within the resolution of the two sums (a tie) fewer spills and reloads, and with as many the
    build before stands."""
    if now[0] is not None and before[0] is not None:
        eps = band(now, before)
        if eps is not None and abs(now[0] - before[0]) <= eps:
            if why is not None:
                why["tie"] = {"band": eps, "diff": now[0] - before[0]}
            return now[1] < before[1]
        return now[0] < before[0]
    return now[1] < before[1]


def after_build(ctx, may_step=True):
    """The feedback's step after a kernel build: the reason to lower and build again (the cap set anew in
    ctx.unit_schedule["cap"]), or None. Every build is recorded (it is what measure() keys its timing on);
    `may_step` False (the compiler's retry budget spent) judges a pending step but takes no new one."""
    us = ctx.unit_schedule
    st = _state(ctx)
    R, floor = us.get("registers"), us.get("max_group")
    st["builds"].append({})
    if not R:
        return None
    cap = us["cap"] if us["cap"] is not None else R
    model = (us.get("models") or [{}])[-1]
    blocks = model.get("blocks") or []
    spills, reloads = _spills(ctx)
    nup, prog = _raised(blocks)
    top = max([(b.get("peak") or [0])[0] for b in blocks] + [0])
    row = {"cap": cap, "spills": spills, "reloads": reloads, "peak": top, "raised_blocks": nup,
           "raised_prog_peak": prog}
    st["builds"][-1] = row
    pend, st["pending"] = st["pending"], None
    if pend is not None:
        before_cap, before = pend
        now = measure(ctx)
        row["judged"] = {"before_cap": before_cap, "before": before, "now": now}
        if not better(now, before, row["judged"]):
            st["stopped"] = True
            us["cap"] = before_cap
            why = ("cap %s: %s tile cycles, %d spills and reloads, not better than cap %s (%s, %d): the cap goes back "
                   "to %s" % (cap, now[0], now[1], before_cap, before[0], before[1], before_cap))
            st["moves"].append({"from": cap, "to": before_cap, "why": why, "revert": True})
            return why
    n = spills + reloads
    if may_step and n and min(cap, top) > floor and not st["stopped"] and st["steps"] < R.bit_length():
        base = min(cap, top)
        target = prog if (nup and prog < base) else base * R // (R + n)
        new = min(base - 1, max(floor, base // 2, min(base - 1, target)))
        if new < cap:
            here = measure(ctx)
            st["steps"] += 1
            st["pending"] = (cap, here)
            us["cap"] = new
            why = ("llc spilled %d and reloaded %d at %s tile cycles; placed peak %d (%d block(s) raised above "
                   "program order, their program order %d): cap %s -> %d" % (spills, reloads, here[0], top, nup, prog,
                                                                             cap, new))
            st["moves"].append({"from": cap, "to": new, "why": why})
            return why
    return None


def remember(ctx):
    """The build the compiler's retry keeps as its best (driver.compiler._judge_spills): its tile cycles, spills and
    samples, for better() when a narrowing is judged against it."""
    _state(ctx)["best"] = measure(ctx)


def narrowing_kept(ctx):
    """Whether the narrowing just built is kept against the retry's best (driver.compiler._judge_spills), by better()
    on both builds' tile cycles, spills and samples; recorded."""
    st = _state(ctx)
    now, before = measure(ctx), st.get("best")
    entry = {"before": before, "narrowed": now}
    kept = better(now, before, entry)
    entry["kept"] = kept
    st.setdefault("narrowing", []).append(entry)
    return kept
