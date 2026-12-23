"""declsim: runs ONE unit declaration (a generic_sched/units/<name>.py module: declare(g) registers it) on an abstract
op sequence in the given order, as the generic scheduler's body accounts it: every Step's
fault, the held amount per resource against the budget (queues + line), shorts, and what is left at exit. No
scheduler code and no unit name: the declaration is loaded through a fake `g` that only records declare_unit, and a
fake Ctx answers its questions from the abstract op (no MLIR).

An abstract op is a dict: {"name": op name as declared, "attrs": {...}, "vl": int|None, "regs": registers of the
value it reads/writes, "bits": element bits}; an instruction of the generic call is named by its VCIX dialect op
('vcix.<form>') with its opcode and fields in "attrs", and found among the declared ops as the scheduler finds it
(encoding.find). The test spec encodes the same dict to a VCIX word for the C++ side.

Roles (scheduler.ROLE_DOC): a push / pop / sync op is stepped in the state program order gives it; a pure op in the
unit's starting state (the scheduler asks no other), and it must leave that state as it was."""

import importlib
import importlib.util
import os
import sys

EPS = 1e-9


class V:
    def __init__(self, regs=1, bits=32, const=None):
        self.regs, self.bits, self.c = regs, bits, const


class Op:
    def __init__(self, a):
        self.name = a["name"]
        self.attributes = dict(a.get("attrs", {}))
        v = V(a.get("regs", 1), a.get("bits", 32))
        vl = V(const=a.get("vl"))
        self.operands = [v, vl]
        self.results = [v]


class Ctx:
    def __init__(self, keys):
        self._keys = {k: int(v) for k, v in keys.items()}

    @property
    def lanes(self):
        return self.key("vpu_num_lanes")

    def has_attr(self, op, n):
        return n in op.attributes

    def key(self, name, default=None):
        v = self._keys.get(name)
        if v is None:
            if default is None:
                raise KeyError(name)
            return default
        return int(v)

    def registers(self, v):
        return v.regs

    def register_group(self, v):
        g = 1
        while g < v.regs:
            g *= 2
        return g

    def elem_bits(self, v):
        if v.bits is None:
            raise TypeError("not a vector")
        return v.bits

    def const(self, v):
        return v.c

    def need_const(self, v, what):
        if v.c is None:
            raise ValueError(what)
        return v.c

    def int_attr(self, op, n):
        return int(op.attributes[n])

    def bool_attr(self, op, n):
        return bool(op.attributes[n])

    def str_attr(self, op, n):
        return str(op.attributes[n])

    def field(self, op, n):
        return _encoding().decoded(n, op.attributes[n])


class G:
    def __init__(self):
        self.units = {}

    def declare_unit(self, u):
        self.units[u["name"]] = u


UNITS = "pytorchsim_triton_compiler.targets.tpu.generic_sched.units"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _encoding():
    """The declarations' encoding module (data only: encoding.py), the one the scheduler reads them with."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module(UNITS.rsplit(".", 1)[0] + ".encoding")


def role_of(decl, op):
    """The role `decl` gives the abstract op `op` (Op): by name, or by its instruction (encoding.find)."""
    e = _encoding()
    values = e.values_of(op.attributes) if op.name.startswith("vcix.") else None
    r = e.find(decl["ops"], op.name, values)
    if r is None:
        raise KeyError("%s is none of the declaration's ops" % e.name_of(op.name, values))
    return r


def load(decl):
    """The declaration registered by `decl`: <name> of the compiler's generic_sched/units/<name>.py, or a path to a
    declaration file (loaded as a module of that package, so it imports unitkit as the package's do). Returns the
    one unit it declares."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    if decl.endswith(".py"):
        importlib.import_module(UNITS)
        name = UNITS + "._declcheck_" + os.path.basename(decl)[:-3]
        spec = importlib.util.spec_from_file_location(name, decl)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(UNITS + "." + decl)
    g = G()
    mod.declare(g)
    if len(g.units) != 1:
        raise ValueError("%s declares %d units (one expected)" % (decl, len(g.units)))
    return next(iter(g.units.values()))


def run(decl, keys, seq, stages=True):
    """Program-order account of `seq` (abstract ops). Returns a dict:
    verdict: "ok" | "fault" | "over" | "short" | "left"; at: index; why; held_max {res: max}; budget {res: (q, line)};
    pops: [(index, [(tok, part, share)])]; delay: {push index: delay}; timed: {index of a sync / pure op: (delay,
    interval)}; roles: [role of each op]."""
    c = Ctx(keys)
    ops = [Op(a) for a in seq]
    st = decl["start"](c)
    sizes = {}
    s_ = st
    steps = []
    roles = [role_of(decl, op) for op in ops]
    for i, op in enumerate(ops):
        r = roles[i]
        if r == "pure":
            stp = decl["step"](op, r, st, None, c)
            if stp["state"] != st and not stp.get("fault"):
                raise ValueError("the pure op %s changes the unit's state" % op.name)
            steps.append(stp)
            if stp.get("fault"):
                break
            continue
        stp = decl["step"](op, r, s_, i if r == "push" else None, c)
        steps.append(stp)
        if stp.get("fault"):
            break
        for res, d in stp.get("delta", {}).items():
            if d:
                sizes.setdefault(res, set()).add(abs(d))
        s_ = stp["state"]
    sizes = {k: sorted(v) for k, v in sizes.items()}
    res_ = decl["resources"](c, sizes)
    budget = {}
    for k, v in res_.items():
        if isinstance(v, tuple):
            budget[k] = (v[0], v[1])
        else:
            budget[k] = (v, 0)
    held, hmax = {}, {}
    out = {"budget": budget, "pops": [], "delay": {}, "made": {}, "timed": {}, "roles": roles}
    verdict = None
    for i, stp in enumerate(steps):
        if stp.get("fault"):
            verdict = ("fault", i, stp["fault"])
            break
        for res, d in stp.get("delta", {}).items():
            held[res] = held.get(res, 0) + d
            hmax[res] = max(hmax.get(res, 0), held[res])
            q, line = budget.get(res, (float("inf"), 0))
            cap = q + (line if stages else 0)
            if held[res] > cap + EPS and verdict is None:
                verdict = ("over", i, "%s holds %g > budget %g" % (res, held[res], cap))
        if stp.get("short", 0) > EPS and verdict is None:
            verdict = ("short", i, "asks %g not held" % stp["short"])
        if roles[i] == "pop":
            out["pops"].append((i, list(stp.get("src", ()))))
        elif roles[i] in ("sync", "pure"):
            out["timed"][i] = (stp.get("delay", 0), stp.get("interval", 0))
        elif stp.get("made"):
            out["delay"][i] = stp.get("delay", 0)
            out["made"][i] = stp.get("made")
    out["forgotten"] = {}
    if verdict is None and len(steps) == len(ops):
        # the declaration's optional "forgotten": what of the exit state's holdings no later op can read; the exit
        # check (scheduler.left_at_exit) asks each resource to be back to that, not to nothing
        fg = decl.get("forgotten")
        dead = {k: v for k, v in ((fg(s_, c) or {}) if fg else {}).items() if abs(v) > EPS}
        out["forgotten"] = dead
        left = {k: held.get(k, 0) - dead.get(k, 0) for k in set(held) | set(dead)}
        left = {k: v for k, v in left.items() if abs(v) > EPS}
        if left and not decl.get("results_may_stay"):
            verdict = ("left", len(ops) - 1, "left %r" % left)
    if verdict is None:
        verdict = ("ok", -1, "")
    out["verdict"], out["at"], out["why"] = verdict
    out["held_max"] = hmax
    out["steps"] = steps
    return out


def _capacity():
    """The scheduler's capacity arithmetic (generic_sched/capacity.py: rates; pure, names no unit)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module(UNITS.rsplit(".", 1)[0] + ".capacity")


def clock(decl, keys, roles, steps, issue, extra=None, in_order=False):
    """The scheduler's clock (Sched.advance, unpaired: a pop waits for its Step's `takes` entries; the in-order issue
    clock of width one: time in whole cycles, an op's issue cost one cycle) over the Steps of a sequence run in
    program order, each op issued no earlier than the cycle `issue` gives it (the model's own issue: the core's
    side is the model's, the unit's timing the declaration's); in_order: also, as the scheduler's in-order core, no
    earlier than the cycle after the op before it issued by this clock (a pop waiting for its data then holds back
    what follows it, where the model's core hands it to the unit's queue and goes on). An op waits for its rates
    (Step `use`, its interval's port, the unit's own port), a pop for its data (the pushes' entries) -- as
    Sched.advance. extra {push index: cycles}: added to that push's data readiness (the checker's attribution
    only). Returns {op index: (issue the declaration gives it, ready: a pop's result
    register, a push's data, a sync / pure op's result)}."""
    cap = _capacity()
    c = Ctx(keys)
    rates = dict(decl["rates"](c)) if decl.get("rates") else {}
    front, fifo, out = {}, [], {}

    def held(stp):
        r = [(k, rates[k], a) for k, a in (stp.get("use") or {}).items() if a]
        if stp.get("interval"):
            r.append((("port", stp.get("port")), 1.0, stp["interval"]))
        return r

    def room(stp, t):
        for k, cp_, _ in held(stp) + [(("port", None), 1.0, 0)]:
            t = max(t, cap.rate_room(front.get(k), cp_, t, True))
        return t

    def take(stp, at):
        end = at
        for k, cp_, a in held(stp):
            front[k], _, e = cap.rate_take(front.get(k), cp_, a, at, True)
            if (stp.get("use") or {}).get(k):
                end = max(end, e)
        return end

    prev = None
    for i, stp in enumerate(steps):
        r = roles[i]
        t = room(stp, issue[i] if prev is None or not in_order else max(issue[i], prev + 1))
        if r == "push":
            at = t
            end = take(stp, at)
            ready = max(at + 1 + stp.get("delay", 0), end) + (extra or {}).get(i, 0)
            n = stp.get("made", 0)
            if n:
                fifo.extend([ready] * n)
            out[i] = (at, ready)
            prev = at
        elif r == "pop":
            ready = t
            for _ in range(stp.get("takes", 0)):
                if fifo:
                    ready = max(ready, fifo.pop(0))
            at = room(stp, ready)
            end = take(stp, at)
            out[i] = (at, max(at + stp.get("delay", 0), end))
            prev = at
        else:
            at = t
            end = take(stp, at)
            out[i] = (at, max(at + stp.get("delay", 0), end))
            prev = at
    return out
