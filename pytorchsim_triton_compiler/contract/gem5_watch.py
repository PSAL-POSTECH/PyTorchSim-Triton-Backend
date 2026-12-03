"""gem5 script wrapper: the run-time no-progress watchdog of a build the generic unit scheduler placed
(vcix_model.gem5_script hands it out when the machine's compiler.unit_scheduler is set). Names no unit, no kernel.

Rule: the run is HUNG when no CPU commits an instruction for WINDOW consecutive cycles of the CPU clock. In gem5
every instruction, a unit's push or pop included, commits in order; a push that waits for room nobody frees, or a
pop that waits for a result nobody makes, stops commit for ever while gem5 keeps ticking (a scheduler's order a unit
cannot serve). The scheduler's compile-time walk refuses every such order its declarations know of; this catches
what a declaration got wrong.

How: gem5 runs this file as its script; the model's own script is named by the environment (INNER_ENV, set by
vcix_model.gem5_script). m5.simulate is wrapped before that script runs: the simulation advances WINDOW/SLICES
cycles at a time and reads every CPU's committed-instruction count (BaseCPU.totalInsts, exported to python); SLICES
slices in a row without a commit mean no commit for at least WINDOW cycles. Then it prints WATCHDOG_HANG (stdout =
sto.log, and stderr) and exits with WATCH_RC. Otherwise the run is the model script's own (same objects, same stats
dumps; only the event loop is entered in slices). It prints WATCHDOG_OK with the longest commit-free stretch seen
(a lower bound, in whole slices) when the program exits.

WINDOW (6000 cycles) is a detection bound, not a timing value: no run of a correct program may stand that long
without a commit. The proof of concept saw no false alarm with it over 101 kernels (one run each), and its
declaration harness used the same window. It can prove a hang, not the absence of one beyond the run it watched."""
import os
import sys

import m5

INNER_ENV = "PYTORCHSIM_GEM5_WATCHED_SCRIPT"
INNER = os.environ[INNER_ENV]
WINDOW = 6000
SLICES = 8
WATCH_RC = 86
LIMIT = "simulate() limit reached"

_real_simulate = m5.simulate


def _cpus():
    root = m5.objects.Root.getInstance()
    out = []
    for o in root.descendants():
        try:
            o.totalInsts
        except AttributeError:
            continue
        out.append(o)
    return out


def _period(cpu):
    """Ticks of one cycle of the CPU's clock."""
    return int(cpu.clk_domain.clock[0].getValue())


def _committed(cpus):
    return sum(int(c.totalInsts()) for c in cpus)


def _say(msg):
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


def simulate(*args, **kw):
    if args or kw:
        # a bounded call (m5.simulate(ticks)) is the model script's own stepping: run as asked, and say so
        _say("WATCHDOG_OFF simulate called with %r %r: this call is not watched" % (args, kw))
        return _real_simulate(*args, **kw)
    cpus = _cpus()
    if not cpus:
        _say("WATCHDOG_OFF no CPU with a committed-instruction count: the run is not watched")
        return _real_simulate()
    period = _period(cpus[0])
    step = max(1, (WINDOW * period) // SLICES)
    last, quiet, longest = _committed(cpus), 0, 0
    while True:
        ev = _real_simulate(step)
        if ev.getCause() != LIMIT:
            _say("WATCHDOG_OK window %d cycles; longest commit-free stretch >= %d cycles (%d slices of %d); "
                 "cause %r" % (WINDOW, longest * step // period, longest, step // period, ev.getCause()))
            return ev
        now = _committed(cpus)
        if now == last:
            quiet += 1
            longest = max(longest, quiet)
        else:
            quiet, last = 0, now
        if quiet >= SLICES:
            _say("WATCHDOG_HANG no instruction committed for %d cycles (window %d; cycle %d, %d instructions "
                 "committed)" % (quiet * step // period, WINDOW, m5.curTick() // period, now))
            sys.stdout.flush()
            os._exit(WATCH_RC)


m5.simulate = simulate
sys.path.insert(0, os.path.dirname(os.path.realpath(INNER)))
sys.argv[0] = INNER
_g = {"__name__": "__m5_main__", "__file__": INNER}
with open(INNER) as _f:
    exec(compile(_f.read(), INNER, "exec"), _g)
