"""The spill retry of the RISC-V build: after a build whose llc spilled, which widths (LMUL) to build again at,
judged by the tile cycles gem5 times each at. RiscvCodegen.judge and .retry_failed are its two entries; the
widths themselves are the ctx's (lmul, loop_lmul, dot_lmul), the retry's own memory is state(ctx)."""


class Retry:
    """What the retry remembers between builds: the spills a narrower width may relieve, the (place, number)
    whose narrowing relieved none, the last step's (place, width, spills), the best widths with their tile
    cycles, and the builds the retry added so far."""

    def __init__(self):
        self.spills = None
        self.spill_kept = set()
        self.spill_last = None
        self.retry_best = None
        self.retries = 0


def state(ctx):
    """The ctx's Retry, made at first ask."""
    if getattr(ctx, "retry", None) is None:
        ctx.retry = Retry()
    return ctx.retry


def retry_failed(ctx, e):
    """A build llc spilled where no spill is allowed: (the stage to build again from, what was narrowed)
    while retries remain and a place can be narrowed, else None (the failure stands)."""
    from ...driver.stage import SpillNotAllowed
    if not isinstance(e, SpillNotAllowed) or state(ctx).retries >= max_retries():
        return None
    narrowed = _narrow_for(ctx, e)
    if narrowed:
        state(ctx).retries += 1
    return narrowed


def settled(ctx):
    """Whether 10-lowered.mlir was built with the one-trip loops promoted, so a run resumed past lower does
    not judge again a build the retry kept."""
    import os
    from ...passes.lower import module_states
    from .pytorchsim_to_llvm import LOOPS_PROMOTED
    lowered = ctx.path("10-lowered.mlir")
    return os.path.exists(lowered) and module_states(lowered, LOOPS_PROMOTED)


def judge(ctx):
    """The retry's step after a build: (the stage to build again from, why). A first build that spills
    nothing a narrower width relieves settles its widths. Any other is timed by gem5 (its tile cycles,
    the one-trip loops promoted as they will run): a narrowing, spilling or not, that is not fewer than
    the widths before took brings those back, settled -- spills cost less than the narrower stream can;
    one that spills nothing and is fewer settles; one that spills has the places llc names narrowed
    (_narrow_for) and built again, at most max_retries() times. Settled, lower promotes the one-trip
    loops and builds once more. A kernel no TOG replays (a stop the tog stage declares) is narrowed on
    its spills alone."""
    from ...togsim.measure import tile_cycles
    from ...contract.stop import Refusal
    st = state(ctx)
    e, st.spills = st.spills, None
    best = st.retry_best
    narrowed_from = best is not None and best[1] is not None
    if e is None and not narrowed_from:
        ctx.loops_settled = True
        return "lower", "the widths stand: lower promotes the one-trip loops"
    try:
        cycles = tile_cycles(ctx)
    except Refusal as why:
        cycles = None
        ctx.log(f"[retry] the build cannot be timed ({type(why).__name__}: {why}); "
                + ("narrowed on its spills alone" if e is not None else "its widths stand"))
    if cycles is not None and narrowed_from and cycles >= best[1]:
        (ctx.lmul, loops, dots), ctx.loops_settled = best[0], True
        ctx.loop_lmul, ctx.dot_lmul = dict(loops), dict(dots)
        return "transform", (f"narrower took {cycles} cycles, not fewer than {best[1]}: the widths "
                             f"before stand")
    if e is None:
        ctx.loops_settled = True
        took = "" if cycles is None else f"narrower took {cycles} cycles, fewer than {best[1]}, spilling nothing: "
        return "lower", f"{took}the widths stand: lower promotes the one-trip loops"
    st.retry_best = ((ctx.lmul, dict(ctx.loop_lmul), dict(ctx.dot_lmul)), cycles)
    timed = cycles if cycles is not None else "untimed"
    if st.retries >= max_retries():
        ctx.loops_settled = True
        return "lower", f"{st.retries} retries spent: the widths at {timed} cycles stand"
    st.retries += 1
    st.spill_last = None
    narrowed = _narrow_for(ctx, e)
    if narrowed is None:
        ctx.loops_settled = True
        return "lower", f"{timed} cycles and nothing narrower to try: the widths stand"
    return narrowed[0], f"{timed} cycles with spills: {narrowed[1]}"


def max_retries():
    """The builds a retry may add: one per halving from the ISA's widest LMUL to 1, as each retry
    halves at least the places it narrows (machine.ISA_MAX_LMUL)."""
    from ...driver.machine import ISA_MAX_LMUL
    return ISA_MAX_LMUL.bit_length() - 1


def _width_of(ctx, place):
    kind, n = place
    return ctx.loop_lmul.get(n, ctx.lmul) if kind == "loop" else ctx.dot_widths.get(n, 1)


def _set_width(ctx, place, width):
    kind, n = place
    (ctx.loop_lmul if kind == "loop" else ctx.dot_lmul)[n] = width


def _narrow_for(ctx, e):
    """One step of the retry, on the places llc named for a spill: (the stage to build again from,
    what was done), or None when nothing can be. The places the last step narrowed are judged
    first, each on its own: one whose own spills did not drop gets its width back and is kept
    (spill_kept). Then every place a narrower width may relieve is narrowed, together, to half its
    width: each width is timed, so none between is skipped. With none, a kernel the stack refuses (no
    window, no room) narrows its widest streams, then the kernel's LMUL. A loop's width is legalize's
    (transform), a stream's the matmul lowering's (lower)."""
    from .build import narrowable
    st = state(ctx)
    said, stages = [], set()
    places = {("loop", n): k for n, k in e.loop_spills.items()}
    places.update({("dot", n): k for n, k in e.dot_spills.items()})
    for place, width, before in st.spill_last or ():
        if places.get(place, 0) >= before:
            _set_width(ctx, place, width)
            st.spill_kept.add(place)
            stages.add("transform" if place[0] == "loop" else "lower")
            said.append(f"LMUL {width} again in {place[0]} {place[1]} (narrower relieved none of its "
                        f"{before})")
    st.spill_last = None
    relieve = narrowable(ctx, e.loop_spills, e.dot_spills)
    if relieve:
        st.spill_last = []
        for place in sorted(relieve):
            width = _width_of(ctx, place)
            new = max(1, width // 2)
            _set_width(ctx, place, new)
            st.spill_last.append((place, width, relieve[place]))
            stages.add("transform" if place[0] == "loop" else "lower")
            said.append(f"LMUL {new} in {place[0]} {place[1]} ({relieve[place]})")
    if said:
        return ("transform" if "transform" in stages else "lower"), ", ".join(said)
    widest = max(ctx.dot_widths.values(), default=1)
    if widest > 1:
        dots = [n for n, w in ctx.dot_widths.items() if w == widest]
        for n in dots:
            ctx.dot_lmul[n] = widest // 2
        return "lower", f"the stack refuses them: LMUL {widest // 2} in the widest streams {dots}"
    if ctx.lmul > 1:
        ctx.lmul //= 2
        return "transform", f"LMUL {ctx.lmul}"
    return None


