"""The generic scheduler's body: a block scheduler for push/pop units, all of whose knowledge of the hardware is
declared (units/<name>.py), never coded here. See the package's docstring (generic_sched/__init__.py) for the design,
the scope and the limits; this module is the interpreter of the declarations and the placement loop.

What it knows about the hardware:
  UNITS   one entry per unit, written by a file units/<name>.py (declare_unit states the form): its ops and their
          roles (push / pop / sync / pure: ROLE_DOC), and the unit as a STATE MACHINE -- its starting state, the
          Step of an op in a state (the next state, what it holds more or less, the results the op makes and when,
          whose data a pop takes, what the op does with the data that an order could change, a fault, its result's
          delay and the interval it holds the unit), and what it is guaranteed to hold.
          The body interprets these entries (start_state / step / resources: capacity, pairing, clock, verify)
          and names no unit. Which units a run has: the machine's (machine_units: every declaration whose
          "machines" names the machine description's accelerator extension, its isa entry pytorchsim_<model>).
  CORE    the core's clock (the cost of an op, of a push / pop, of a vtype change, the load-to-use distance, VLEN,
          the vector registers): one table, read from the machine description where it has the key.
  VIEWS, READS, WRITES, EFFECTS, ALSO, LOADS   what ops do to memory. Which unit ops have no state (PURE) is the
          declarations' (role "pure"): the body names none.
  OPAQUE  a unit op no declaration of the run names is not refused: it is opaque (Sched.opaque, OPAQUE_DOC) --
          its unit state and memory effects unknown, so it keeps program order against every unit op with state,
          every op that touches memory and every other opaque op. Refused instead: an op that clashes with a
          declaration -- its instruction (its own, or the one convert-to-vcix writes a dialect op as:
          to_vcix.INSTRUCTIONS) within what a loaded unit occupies, with no role there (scheduler.clash).

The placement loop (schedule) works on the dependency graph (the compiler's own `_depends` of
schedule_mxu_stream, read with three more facts the unrolled code makes available and a kept loop read through its
body: Sched.depends), a clock, each unit's FIFO of
result-ready times, the live vector registers and the current vtype.

The code it takes is lowered mechanically (each push popped right behind it: lower_matmul's lag 1,
schedule_vpu_stream and lower_xlu_moves told so by the machine's compiler.unit_scheduler). Loops of constant trip
count that drive a unit are pipelined (kept, retimed) or unrolled, and the unit ops' order is the push/pop rule
alone: pushes keep their order, pops keep theirs, a pop follows the pushes whose results it takes (the unit is a FIFO
of the declared amounts: Sched.pair), and a unit is never asked to hold more than its declared budget.

Policy (goal driven): the side-effecting ops ("sinks": unit ops, stores, barriers) are taken in program order; an
ordinary op is issued only when the current sink needs it. When the current sink is a pop whose result is not
ready, later sinks' work -- later pushes first of all -- is pulled forward to fill the wait, within the register
cap and the unit's capacity; only when nothing fits does the pop wait. A push its unit has no room for yields to the
pop that frees the room. A loop body is placed once, for the fullest and the emptiest its unit can be over all its
trips (Sched.entry_states); verify() checks the result -- capacity, faults, binds and what is left at each
function's exit -- and a problem is a compile error.
"""

import os

from ....contract.stop import Reason, Refusal
from .encoding import FIELDS, Encoding, decoded, encoding, find, name_of, values_of

DUMP_ENV = "PYTORCHSIM_UNIT_SCHED_DUMP"
# Set (to anything): a placed order that fails the final check stops the compile (tests), instead of program order
# being put back (Sched.run).
STRICT_ENV = "PYTORCHSIM_UNIT_SCHED_STRICT"
"""A directory: every block the scheduler places is written there as JSON (its dependency graph, op costs, unit
amounts, registers and the order placed), for the offline oracle and bounds of tools/sched_oracle. Diagnostic
only: it decides nothing."""

# ---- the core's timing model ---------------------------------------------------------------------------------
# One table for every constant of the clock the scheduler keeps. "value": the literal the scheduler uses. These
# literals are NOT measured: the clock only ranks orders, it times nothing the simulator reports. "machine": the
# attribute of the machine description that states the value (no literal: the machine always states it).
CORE = {
    "vector_op":        {"value": 1.0,  "doc": "clock steps of an op with a vector result, or a vector store"},
    "scalar_op":        {"value": 0.25, "doc": "clock steps of any other ordinary op"},
    "constant":         {"value": 0.0,  "doc": "clock steps of a constant"},
    "push":             {"value": 1.0,  "doc": "clock steps of issuing a push"},
    "pop":              {"value": 1.0,  "doc": "clock steps of issuing a pop (beside its wait)"},
    "sync":             {"value": 1.0,  "doc": "clock steps of issuing a sync op: one instruction, as a push or a "
                                               "pop (its result's readiness is its Step's delay, which the "
                                               "placement reads as a load's: load_to_use)"},
    "vtype_change":     {"value": 1.0,  "doc": "clock steps a change of vector configuration costs"},
    "vtype_change_loop": {"value": 1.0, "doc": "clock steps a change of vector configuration costs inside a loop "
                                               "that runs more than one trip"},
    "load_to_use":      {"value": 3.0,  "doc": "clock steps from a vector load's issue to the earliest issue of its "
                                               "value's use (not measured)"},
    "vlen_bits":        {"machine": "vlen_bits", "doc": "bits of a vector register"},
    "issue_width":      {"machine": "issue_width", "optional": True,
                         "doc": "instructions the core issues a cycle, in order (gem5.vpu_issue_width): stated, the "
                                "clock is an in-order issue of that width -- every instruction one slot of its "
                                "cycle, an op that reads a value not yet ready waits for it and holds back all "
                                "behind it, and the fixed costs above (vector_op, scalar_op, push, pop, sync, "
                                "vtype_change) are not used"},
    "lsq_request_entries": {"machine": "lsq_request_entries", "optional": True,
                            "doc": "of them, vector loads and stores a cycle: the entries of the core's LSQ request "
                                   "queue (gem5.vpu_lsq_request_entries, gem5's executeLSQRequestsQueueSize), read "
                                   "as the loads and stores one cycle issues -- a queue size taken as a rate"},
    "vector_registers": {"machine": "vector_registers", "doc": "vector registers of the core"},
}


def core_model(machine):
    """CORE resolved for one run: name -> value, and name -> where the value came from."""
    values, source = {}, {}
    for name, e in CORE.items():
        m = e.get("machine")
        if m is None:
            values[name], source[name] = e["value"], "table"
            continue
        if getattr(machine, m, None) is None and e.get("optional"):
            values[name], source[name] = None, "unsaid"
            continue
        if getattr(machine, m, None) is None:
            raise ValueError("generic_sched: the clock reads %s from the machine description, which states none" % m)
        values[name], source[name] = int(getattr(machine, m)), "machine." + m
    return values, source


# ---- the units -----------------------------------------------------------------------------------------------
# unit name -> its declaration (declare_unit). Filled by load_units from the files units/<name>.py.
UNITS = {}
# op -> (unit, role, producing) for the roles that have state (push, pop, sync): the index declare_unit builds from
# the units' "ops". A key is an op name, or an Encoding (encoding.py) for the instructions a kernel states through the
# generic call (matched by form, opcode and the fields the unit tells them apart by: role_of). A unit op with no
# entry here or in PURE is opaque (OPAQUE_DOC), unless it clashes with a declaration (Sched.check_declared).
ROLES = {}
# op -> unit, for the ops a unit declares "pure" (no state: a function of its operands). Filled by declare_unit.
PURE = {}
_LOADED = []

ROLE_DOC = {
    "push": "gives the unit something (data, or state the next ops read) and returns nothing: its result is taken "
            "by a pop",
    "pop":  "takes something out of the unit (a push's result) into a register",
    "sync": "one instruction that hands the unit its operands and gets its result back in a register (no pop), and "
            "whose Step reads or changes the unit's state: whether the unit can take it there (fault), what it "
            "does that another order could change (bind), what it leaves (state). Its result is ready the Step's "
            "`delay` after its issue: the placement keeps its users from right behind it while other work can go, "
            "as a load's (the clock ranks orders; it does not stall a user); the unit takes no other op for the "
            "Step's `interval` (the clock waits for that). "
            "Sync ops of a unit keep their order among themselves, and the unit's pushes that follow one stay "
            "behind it (a push moved ahead could fill the unit past what the sync op can take, with no pop of the "
            "block to free it); otherwise they keep nothing against the unit's pushes and pops but their Step: one "
            "whose Step faults, or binds otherwise than in program order, in the state the placement reaches waits "
            "for the unit's next pop (one of program order's before it, which the placement put later)",
    "pure": "one instruction whose result is a function of its operands alone: the unit holds nothing between its "
            "instructions, so it has no order of its own (it moves wherever its operands are defined, may be "
            "cloned or run twice) and no state. Its Step is asked in the unit's starting state, for its faults "
            "(refused in every state: a compile error) and its timing (delay, interval) only; it must leave the "
            "state as it found it",
}
ROLE_NAMES = tuple(ROLE_DOC)

UNIT_FIELDS = {
    "name":      "the unit's name",
    "doc":       "what the unit is and which model the entry was read from",
    "machines":  "the accelerator extensions (the machine's isa entry pytorchsim_<model>) that have this unit: an op "
                 "of the unit on any other machine is a compile error (the machine says which unit an encoding is, "
                 "not the encoding)",
    "encodings": "the instructions it occupies, each an Encoding (encoding.encoding: the VCIX dialect op of its "
                 "form, its opcode, and the values of the fields the unit's model tells its instructions apart by, "
                 "as the model's encoding mask reads them): two units of one run may not share an instruction",
    "ops":       "op -> its role (ROLE_DOC: 'push' | 'pop' | 'sync' | 'pure'), the op as it stands at the scheduling "
                 "point (install): its op name, or an Encoding for an instruction the kernel states through the "
                 "generic call (within one of the unit's encodings)",
    # the unit as a state machine: every fact the body uses about a unit comes from these three
    "start":     "f(c) -> the unit's state when the kernel starts: any hashable value; two equal states behave alike",
    "step":      "f(op, role, state, tok, c) -> a Step (dict, keys in STEP_KEYS): what issuing the op in `state` "
                 "does. `tok`: the name the scheduler gives a push it follows (None: one it does not), so that a "
                 "pop's Step can say whose data it takes",
    "resources": "f(c, sizes) -> {resource: budget}: what the unit is GUARANTEED to hold whatever the timing, in the "
                 "measures the Steps' deltas count (rows, registers, results, elements). A budget is a number, or "
                 "a pair (queues, line): `line` is what a stalled pipeline between the queues holds on top of them "
                 "by an argument that rests on the amounts the ops move (unitkit.stalling_line); the body always "
                 "counts it, for every unit alike. `sizes`: {resource: the sorted amounts "
                 "this function's ops move of it, pushes' additions and pops' takings alike} -- what a guarantee "
                 "may depend on. A schedule that holds more than the queues is valid only on the machine keys the "
                 "function read (by name, c.key(name)): Sched.relies_on reports them",
}
_REQUIRED = tuple(UNIT_FIELDS)
# Fields a declaration MAY state (absent: the default here).
UNIT_OPTIONAL = {
    "results_may_stay": "True: the unit may be left holding something when the function exits (results no pop "
                        "takes). Absent or False: every function must leave every resource of the unit at what it "
                        "started with (nothing): the walk of verify() ends each function by checking it, in program "
                        "order (entry_states) and in the placed code, and a function that leaves the unit holding "
                        "anything is a compile error -- a push whose results are never popped",
}
UNIT_OPTIONAL["state_faults"] = (
    "True: a Step's fault may depend on the state (a push the starting state refuses can be taken once other ops "
    "came before it -- an operand staged, a setting made). Absent or False: a push the starting state refuses is "
    "refused in every state, and check_declared reports it as such before any scheduling. Either way verify() "
    "walks every op from the state the code gives it")
UNIT_OPTIONAL["forgotten"] = (
    "f(state, c) -> {resource: amount}: of what the unit holds in `state`, the part its model throws away before "
    "any later op can read it (results that the next op of the unit discards unread). The exit check asks each "
    "resource to be back to that amount instead of nothing: a function may end holding only what is forgotten. "
    "It rests on two facts, both the declaration's and both checked against the C++ model by declcheck's exit "
    "test (a state whose holdings are all forgotten behaves as `start` for every op sequence the declaration "
    "accepts from `start`): every function's walk starts from `start`, and the forgotten part is unobservable "
    "from there on. Absent: nothing is forgotten (every holding must be taken by a pop). Unlike results_may_stay "
    "it excuses only what the state says is forgotten, not any holding")
UNIT_OPTIONAL["rates"] = (
    "f(c) -> {name: capacity a cycle}: the unit's RATES (capacity.py) -- a port, a bus, an issue width, the bytes "
    "an output gives a cycle -- in whatever measure the Steps' `use` counts. The ops of one cycle share a rate's "
    "capacity; an op's amount beyond what its cycle has left continues into the next cycles. Names are the unit's "
    "own (hashable). Absent: none")
_OPTIONAL_DEFAULT = {"results_may_stay": False, "state_faults": False, "forgotten": None, "rates": None}

# What a Step (the value of a unit's "step") may state; a key it leaves out takes the default here.
STEP_KEYS = {
    "state": "the unit's state after the op (required)",
    "delta": "{resource: change}: what the unit holds after the op less before; the body bounds every resource by "
             "its budget (an op whose increase would pass it waits; one that would in program order is an error)",
    "made":  "results the op completes: for a clock that has not paired pushes and pops, each is one entry of the "
             "unit's ready FIFO, ready `delay` after the op issues",
    "delay": "cycles from issuing the op to the readiness of what it gives the unit (a push: its pops wait for it), "
             "or of its result register (a sync, pure or pop op: read by the placement as a load's load-to-use; a "
             "pop's, the time its result takes to come out of the unit once it is there)",
    "interval": "cycles from issuing the op before the unit takes its next op, of any role (the unit's initiation "
                "interval: what the op holds of the unit's issue); 0 when the op holds nothing the next one waits "
                "for. With a `port`, only the unit's next op of that port waits",
    "port":  "None, or the part of the unit the op's interval holds (a hashable, e.g. one of several identical units "
             "behind one declaration, and its input or its output): the unit's other ports take ops meanwhile",
    "use":   "{rate: amount}: what the op takes of the unit's rates (UNIT_OPTIONAL rates), from its issue: it issues "
             "once each has capacity left in the cycle, and what it gives (a push's data, its result register) is "
             "ready no earlier than the end of the cycle in which it takes the last of its amount. `interval` with "
             "`port` is the case of a rate of capacity one: the op holds the port that many cycles",
    "parts": "a push: the parts of its data a pop's src names (the share of each is counted apart)",
    "src":   "a pop: [(tok, part, share)] -- the pushes whose data it takes and the share of each; [] when what it "
             "takes is out of the unit already (it waits for no push). Its producer is the latest such push",
    "takes": "a pop: entries of the unpaired clock's ready FIFO it waits for",
    "short": "a pop: how much it asks that the state does not hold (pairing: an error where the account is exact)",
    "bind":  "None, or what the op does with the unit's data that another order of the unit ops could change. The "
             "body keeps every op's bind the one program order gives it: an op whose bind would differ waits",
    "fault": "None, or why the unit cannot take the op in this state: a fault, an abort, or a wait that never ends. "
             "In program order it is a compile error; an order the body chooses avoids it",
}
_STEP_DEFAULT = {"delta": {}, "made": 0, "delay": 0, "interval": 0, "port": None, "use": {}, "parts": (), "src": (),
                 "takes": 0,
                 "short": 0,
                 "bind": None, "fault": None}


def declare_unit(unit):
    """Register one unit's declaration (called by units/<name>.py declare()). The entry is data and small pure
    functions of (op, c) / (c), c being the Ctx of the run; see UNIT_FIELDS for every field."""
    unknown = sorted(k for k in unit if k not in UNIT_FIELDS and k not in UNIT_OPTIONAL)
    missing = sorted(k for k in _REQUIRED if k not in unit)
    if unknown or missing:
        raise ValueError("generic_sched: declare_unit(%r): unknown field(s) %s, missing field(s) %s"
                         % (unit.get("name"), unknown, missing))
    name = unit["name"]
    if name in UNITS:
        raise ValueError("generic_sched: unit %r is declared twice" % name)
    bad = [e for e in unit["encodings"] if not isinstance(e, Encoding)]
    if bad:
        raise ValueError("generic_sched: unit %r: an encoding is an Encoding (encoding.encoding), not %r"
                         % (name, bad[0]))
    for other in UNITS.values():
        both = sorted(str(a) for a in unit["encodings"] for b in other["encodings"] if a.overlaps(b))
        if both:
            raise ValueError("generic_sched: units %r and %r both occupy %s: one machine has one of them, and a run "
                             "declares the units of one machine" % (other["name"], name, ", ".join(both)))
    for key, role in unit["ops"].items():
        if role not in ROLE_NAMES:
            raise ValueError("generic_sched: unit %r: op %s has role %r (%s)"
                             % (name, key, role, ", ".join(ROLE_NAMES)))
        if key in ROLES or key in PURE:
            raise ValueError("generic_sched: op %s is declared by unit %r and by unit %r"
                             % (key, (ROLES.get(key) or (PURE.get(key),))[0], name))
        if isinstance(key, Encoding):
            if not any(key.within(e) for e in unit["encodings"]):
                raise ValueError("generic_sched: unit %r declares the op %s, which is not within its encodings"
                                 % (name, key))
        elif not isinstance(key, str) or key.startswith("vcix."):
            raise ValueError("generic_sched: unit %r: op %r: an op is its dialect name, or an Encoding for an "
                             "instruction (not a 'vcix.' name)" % (name, key))
        else:
            # the instruction convert-to-vcix writes the op as is the unit's: what clash reads of it
            inst = _dialect_instruction(key)
            if inst is None or not any(inst.within(e) for e in unit["encodings"]):
                raise ValueError("generic_sched: unit %r declares the op %s, which convert-to-vcix writes as %s: not "
                                 "within its encodings (to_vcix.INSTRUCTIONS)" % (name, key, inst or "no instruction"))
    unit = dict(_OPTIONAL_DEFAULT, **unit)
    UNITS[name] = unit
    for key, role in unit["ops"].items():
        if role == "pure":
            PURE[key] = name
        else:
            # (unit, role, producing): producing is not declared -- a push produces what its Step says it makes
            ROLES[key] = (name, role, None)


UNITS_PACKAGE = __name__.rsplit(".", 1)[0] + ".units"


def unit_module(name):
    import importlib
    return importlib.import_module(UNITS_PACKAGE + "." + name)


def unit_files():
    """The units that can be declared: every module of the units/ package."""
    import os
    import re
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "units")
    return sorted(m.group(1) for m in (re.match(r"^([a-z][a-z0-9]*)\.py$", f) for f in os.listdir(here)) if m)


def _declaration(name):
    """The entry units/<name>.py declare() would register, read without registering it (nothing else of the module's
    state changes: a declare() only calls declare_unit)."""
    import sys

    class _Probe:
        def __init__(self):
            self.got = []

        def declare_unit(self, unit):
            self.got.append(unit)

        def __getattr__(self, key):
            return getattr(sys.modules[__name__], key)
    probe = _Probe()
    unit_module(name).declare(probe)
    if [u.get("name") for u in probe.got] != [name]:
        raise ValueError("units/%s.py declare() declares %s, not the one unit %r" % (name, [u.get("name") for u in probe.got], name))
    return probe.got[0]


def machine_units(accel):
    """The units of the machine: every unit file whose declaration's "machines" names `accel` (the machine
    description's accelerator extension, Subtarget.accel: its isa entry pytorchsim_<model>). No list of units here:
    a unit is the machine's because its declaration says so."""
    if not accel:
        raise ValueError("generic_sched: machine_units: the machine names no accelerator extension (isa pytorchsim_<model>)")
    return [n for n in unit_files() if accel in _declaration(n)["machines"]]


def load_units(names):
    """The registry: declare the units of this run -- `names`, a list (machine_units) -- by calling
    units/<name>.py's declare(this module). The ops of a unit file that is NOT loaded are opaque in this run unless
    they clash with a loaded unit (Sched.check_declared). The registry is rebuilt when the names differ from the
    loaded ones. Returns the loaded names."""
    import sys
    g = sys.modules[__name__]
    names = list(names)
    if _LOADED == names:
        return list(names)
    UNITS.clear()
    ROLES.clear()
    PURE.clear()
    del _LOADED[:]
    known = unit_files()
    bad = sorted(n for n in names if n not in known)
    if bad:
        raise ValueError("units %s: no units/<name>.py for %s (there are: %s)" % ("+".join(names), ", ".join(bad), ", ".join(known)))
    if len(set(names)) != len(names):
        raise ValueError("units %s: a unit is listed twice" % "+".join(names))
    for n in names:
        unit_module(n).declare(g)
        if n not in UNITS:
            raise ValueError("units/%s.py declare() did not declare a unit named %r" % (n, n))
    _LOADED.extend(names)
    check_tables()
    return list(names)


class Ctx:
    """What a unit declaration's functions may ask: the machine's keys and a few facts of an op. Nothing here
    names a unit."""

    def __init__(self, ir, const_int, vlen, subtarget):
        self._ir, self._const, self._vlen = ir, const_int, vlen     # vlen: a call, the run's CORE vlen_bits
        self._subtarget = subtarget

    @property
    def vlen_bits(self):
        return self._vlen()

    @property
    def lanes(self):
        """The machine's vector lanes (vpu_num_lanes)."""
        return int(self._subtarget.vector_lanes)

    def keys(self):
        return self._subtarget.cp

    def key(self, name, default=None):
        """The machine's coprocessor-block key `name` as an int. A key the machine does not state is an error unless
        the declaration gives a default (an example unit's model's own; Coprocessor's models default none)."""
        v = self.keys().get(name)
        if v is None:
            if default is None:
                raise KeyError("the machine description states no %s, which a unit declaration reads" % name)
            return default
        return int(v)

    def registers(self, value):
        """The vector registers a value spans."""
        v = _vec(value.type, self._ir, self.vlen_bits)
        if v is None:
            raise TypeError("%s is not a vector: a unit declaration asked its registers" % value.type)
        return v[1]

    def register_group(self, value):
        """The registers an instruction on `value` occupies: its register group, the smallest LMUL that holds the
        value -- RVV's LMUL is 1, 2, 4 or 8 (a fraction counts one register), so a value of 3 registers is a group
        of 4 (a unit that counts cp::group_size counts 4). A value wider than the machine's widest group
        (vpu_max_lmul) is in no one group: a compile error, not a guess."""
        regs = self.registers(value)
        g = 1
        while g < regs:
            g *= 2
        most = int(getattr(self._subtarget, "max_lmul", 8) or 8)
        if g > most:
            raise ValueError("%s spans %d registers: no register group of at most %d (vpu_max_lmul) holds it"
                             % (value.type, regs, most))
        return g

    def elem_bits(self, value):
        """The bits of an element of a vector value."""
        v = _vec(value.type, self._ir, self.vlen_bits)
        if v is None:
            raise TypeError("%s is not a vector: a unit declaration asked its element bits" % value.type)
        return v[0]

    def const(self, value):
        """The integer a value is known to be, None when it is not a constant."""
        return self._const(value)

    def need_const(self, value, what):
        n = self.const(value)
        if n is None:
            raise ValueError("%s is not a constant: what the op holds is not known" % what)
        return n

    def has_attr(self, op, name):
        return name in op.attributes

    def int_attr(self, op, name):
        return self._ir.IntegerAttr(op.attributes[name]).value

    def bool_attr(self, op, name):
        return self._ir.BoolAttr(op.attributes[name]).value

    def str_attr(self, op, name):
        return self._ir.StringAttr(op.attributes[name]).value

    def field(self, op, name):
        """The bits of the VCIX field `name` (encoding.FIELDS) the instruction `op` holds: its attribute as the
        instruction word has it (an imm of -16..15 is its low 5 bits), what the unit's model decodes."""
        return decoded(name, self.int_attr(op, name))


def _values(op):
    """encoding.values_of of an instruction of the VCIX dialect (an op 'vcix.<form>' with an opcode), else None."""
    if not op.name.startswith("vcix.") or "opcode" not in op.attributes:
        return None
    import mlir.ir as ir
    return values_of({k: ir.IntegerAttr(op.attributes[k]).value
                      for k in ("opcode",) + tuple(FIELDS) if k in op.attributes})


def op_key(op):
    """An op's name in reports: its op name, and for an instruction its opcode and fields (encoding.name_of)."""
    return name_of(op.name, _values(op))


def _find(table, op):
    return find(table, op.name, _values(op))


def role_of(op):
    """(unit, 'push' | 'pop' | 'sync', None) of a declared unit op with state, else None."""
    return _find(ROLES, op)


def pure_of(op):
    """The unit whose "pure" op `op` is, else None."""
    return _find(PURE, op)


def pure_role(op):
    """(unit, 'pure', None) of a pure op -- the form Sched.step takes -- else None."""
    u_ = pure_of(op)
    return (u_, "pure", None) if u_ else None


def instruction_of(op):
    """The instruction a unit op is, as an Encoding: an instruction of the VCIX dialect, its own (form, opcode and
    every field it carries); a unit op of the target's dialect, the one convert-to-vcix writes it as
    (to_vcix.INSTRUCTIONS: the fields its attributes set are any value). None: no unit op."""
    values = _values(op)
    if values is not None:
        return encoding(op.name, values["opcode"], **{f: v for f, v in values.items() if f != "opcode"})
    return _dialect_instruction(op.name)


def _dialect_instruction(name):
    """to_vcix.INSTRUCTIONS[name] as an Encoding, else None."""
    from ..to_vcix import INSTRUCTIONS
    got = INSTRUCTIONS.get(name)
    if got is None:
        return None
    form, opcode, fields = got
    return encoding(form, opcode, **fields)


def check_tables():
    """A unit op is declared once: with state (a push / pop / sync) or pure -- by name, and by Encoding (no two of
    the tables' Encodings may take one instruction)."""
    keys = [(k, t) for t, tab in (("ROLES", ROLES), ("PURE", PURE)) for k in tab]
    twice = sorted("%s (%s, %s)" % (a, ta, tb) for i, (a, ta) in enumerate(keys) for b, tb in keys[i + 1:]
                   if a == b or (isinstance(a, Encoding) and isinstance(b, Encoding) and a.overlaps(b)))
    if twice:
        raise ValueError("generic_sched: declared in more than one place: %s" % ", ".join(twice))


def clash(op):
    """Why an undeclared unit op `op` may not be opaque -- it clashes with a declaration of this run -- else
    None. Opaque means the op may do anything to state the scheduler does not model; it cannot mean that a
    modelled unit takes it unseen, or its declaration's walk (capacity, faults, binds, the exit) would be of
    another program. So: its instruction (instruction_of: its own, or the one convert-to-vcix writes a dialect op
    as) within the encodings a loaded unit occupies, for which that unit declares no role -- the machine runs it
    as that unit's, and the unit's state machine does not know what it does there. That covers a dialect op its
    own unit's declaration leaves out and one of a unit the machine lacks whose instruction a loaded unit
    occupies alike."""
    inst = instruction_of(op)
    if inst is None:
        return None
    for u_, unit in sorted(UNITS.items()):
        hit = [str(e) for e in unit["encodings"] if e.overlaps(inst)]
        if hit:
            what = op_key(op) if _values(op) is not None else "%s (convert-to-vcix writes it as %s)" % (op.name, inst)
            return ("%s is within the encodings unit %r occupies on this machine (%s), and the unit declares no "
                    "role for it: the machine runs it as that unit's, which the unit's declaration does not "
                    "model" % (what, u_, ", ".join(hit)))
    return None


OPAQUE_DOC = (
    "A unit op (Sched.sms._is_vcix: an instruction of the VCIX dialect, or a unit op of the target's dialect) that no "
    "unit of this run declares, and that clashes with no declaration (Sched.check_declared): the scheduler does not "
    "know which unit's state or which memory it touches, so it guesses neither. "
    "Order: it keeps its program order against every unit op with state (push, pop, sync), every op that touches "
    "memory or whose effects are unknown (loads, stores, transfers, barriers) and every other opaque op: the block "
    "scheduler's `_depends` puts it as a barrier (every access since the last barrier before it, every later op "
    "behind it), and schedule() also puts it behind the last push / pop / sync of every unit -- as it puts any "
    "barrier, and a loop that holds an opaque op is one. A unit's pure op is ordered against it only as against "
    "any barrier (one after it stays after it): its declaration says it has no state, so no op can change what "
    "it computes but through its operands, and the clash check keeps an opaque op off every loaded unit's "
    "instructions. Its registers are an ordinary op's: its users read its results, it reads its operands; an "
    "ordinary op with no memory effect and no unit role (a value op) moves across it as its operands allow. "
    "Cost: unknown. No latency is made up for it: the clock, which only ranks orders, charges it what it charges "
    "any ordinary op (Sched.cost: CORE vector_op with a vector result, else scalar_op -- the same convention, no "
    "constant of its own), and waits for no result of it; the dump marks it, and a region op that holds one "
    "(\"opaque\"), the block report counts them (blocks[].opaque_ops) and a block that holds one has no lower bound "
    "(tools/sched_oracle bounds.py / cpsolve.py). "
    "Loops: one that holds it is neither pipelined nor carried (Sched.transform, before any plan: retiming moves "
    "pops and pushes across trips, which an op of unknown unit state forbids); unrolling keeps program order and is "
    "allowed. "
    "Reported: each run's model lists the opaque ops by instruction and count (\"opaque\"), and the compile log "
    "names them. It is taken in the order the kernel wrote it: a kernel whose own order cannot finish (a unit "
    "waiting for ever) is not refused at compile time, it hangs as written.")
# Ops that only name a part of a buffer: values, ordered by nothing but their operands.
VIEWS = {"pytorchsim_tpu.vpu.packed_view"}
# Ordinary ops that read / write memory, and nothing else: op name -> the operand that is the buffer. Any op that
# is in none of the tables and is not a value op (no buffer operand or result, no region) has UNKNOWN effects:
# a barrier in a block (the compiler's `_depends`) and a reason not to transform a loop (Sched.effects).
READS = {"vector.transfer_read": 0, "affine.vector_load": 0, "affine.load": 0, "memref.load": 0}
WRITES = {"vector.transfer_write": 1, "affine.vector_store": 1, "affine.store": 1, "memref.store": 1}
# Ops whose effect is on one buffer operand (its position), its ALSO accesses and its other buffer operands (each
# whole, as the op states it touches them: Sched.also): they order only those buffers' accesses.
EFFECTS = {"pytorchsim.transfer": 2}
# Every other buffer such an op touches. An op orders against any op that touches a buffer that may be the same
# memory (Sched.may_alias) when one of the two writes it, unless both are of one buffer, state a range, and the
# ranges are apart. Per op name, a list of accesses:
#   buffer / offset: operand positions; like: the operand whose shape is what moves; strides: the attribute
#   with the buffer's stride per dimension of that shape; plain: the operand count at which the range is the
#   whole story.
# Whether an access (this one, and the EFFECTS operand) reads or writes is NOT declared here: it is what the op
# itself states of that operand through the compiler's memory-effects interface (Sched.writes).
ALSO = {"pytorchsim.transfer": [{"buffer": 0, "offset": 1, "like": 2, "strides": "dram_stride", "plain": 5}]}
LOADS = {"vector.transfer_read", "affine.vector_load"}   # ordinary ops whose result takes the load-to-use distance

class Transformed(RuntimeError):
    """A failure after a loop transformation started to change the IR: never a skip, the compile must stop."""


class Refused(RuntimeError, Refusal):
    """The scheduler refuses the kernel: its code, in program order, asks a declared unit for what it cannot do or
    leaves it holding results; it drives a unit no declaration of this machine names; or one placement cannot serve
    every state a block is entered in. A RuntimeError first, as before, for every handler that caught one."""
    reason = Reason.UNIT_SCHEDULE


class Problem(str):
    """One problem verify() found: its words (for the report), and its kind, which the callers decide by."""
    FAULT, OVER_BUDGET, LEFT_AT_EXIT, BIND = "fault", "over budget", "left at exit", "bind"

    def __new__(cls, kind, text):
        p = super().__new__(cls, text)
        p.kind = kind
        return p


class Outcome(str):
    """What a loop transformation did (Sched.transform): its note, and whether it changed the loop (applied)."""

    def __new__(cls, applied, text):
        o = super().__new__(cls, text)
        o.applied = applied
        return o


class State:
    def __init__(self):
        self.t = 0.0
        self.wait = 0.0
        self.loop = 0       # > 0: the clock is inside a loop of more than one trip (vtype_change_loop)
        self.last = 0.0     # issue time of the last ordinary op
        self.vt = None
        self.nvset = 0
        self.fifo = {}
        self.part = {}      # unit -> the fraction of a result its pushes have made so far (Sched.advance)
        self.rate = {}      # (unit, rate) -> its frontier (capacity.py); a Step's interval holds the rate (unit, port)
        self.cyc, self.used, self.cls = 0, 0, {}    # in-order issue: the cycle, its slots used, per class
        self.peak = 0


def _elem_bits(t, ir):
    """The bits of an element type, as MLIR states its width (index: the 64-bit target's)."""
    if isinstance(t, (ir.IntegerType, ir.FloatType)):
        return t.width
    if isinstance(t, ir.IndexType):
        return 64
    raise TypeError("generic_sched: a vector of %s: an element type whose width the scheduler does not know" % t)


def _vec(t, ir, vlen):
    """(element bits, registers of `vlen` bits) of a vector type, None for anything else."""
    if not isinstance(t, ir.VectorType):
        return None
    v = ir.VectorType(t)
    n = 1
    for d in v.shape:
        n *= d
    bits = _elem_bits(v.element_type, ir)
    return bits, max(1, -(-n * bits // vlen))


class Sched:
    # Fixed limits of the search (implementation limits, not timing values): the most ops a loop's unrolled body
    # may hold, the most a pop-first loop's lag is of its trips (trips // KEEP_DIV), the most ordinary ops a
    # register-freeing group pulls forward together (closure).
    UNROLL_MAX = 6000
    KEEP_DIV = 4
    GROUP = 12

    def __init__(self, subtarget, report):
        import mlir.ir as ir
        from ....passes.utils import ir_utils
        # the block scheduler this one stands in for: its reading of the IR (_is_vcix, _is_value, _root, _access,
        # _linear, _uses_in) is the one both use, so the dependences are the same
        from .. import schedule_mxu_stream as sms
        self.ir, self.sms, self.u = ir, sms, ir_utils
        self.subtarget = subtarget
        if not _LOADED:
            raise RuntimeError("generic_sched: no unit is declared: load_units(names) comes first")
        check_tables()
        self.core = self.core_source = self.vlen = self.vset = self.vset_loop = self.lul = None
        self.width = self.vmem = None
        self.static_vtype_changes = None
        self.ctx = Ctx(ir, ir_utils.const_int, lambda: self.vlen, subtarget)
        # Register pressure: a value occupies its register group (the LMUL group that holds it, RVV: a power of two
        # up to the machine's widest group, beyond that whole widest groups); the live groups are capped at the
        # machine's vector registers (vpu_vector_registers), lowered only by the spill feedback (pressure.py, the
        # cap in `report`), and no op the scheduler chooses to place early takes the live groups over the cap.
        self.limit = None
        self.max_group = None
        self.op_sizes = {}                              # (unit, resource) -> every amount the function's ops move (run)
        self.push_sizes = {}                            # (unit, resource) -> the amounts the function's pushes add (run)
        self._resources, self._start, self._alone = {}, {}, {}
        self._rates = {}                                # unit -> its declared rates (capacity a cycle)
        self._queues, self._res_keys = {}, {}           # unit -> {resource: queues alone} / the machine keys "resources" read (relies_on)
        self.ustate = {}                                # unit -> its state where the issued code has brought it (advance)
        self.bind_seen = None                           # op -> the binds program order gives it (entry_states; verify)
        self.entry_sm = {}                              # block -> the distinct unit states it is entered with
        self.unit_now = {}
        self.piped = []
        self.report = report
        self.done_blocks = set()
        self.blocks = []
        self._fresh, self._argument = {}, {}            # buffer root -> is_fresh / is_argument (memo)
        self.entries = {}                               # block -> (least, most) the units hold when it is entered (entry_states)
        self.times = {}                                 # phase -> seconds of this pass (reported; decides nothing)
        self.dump_dir = os.environ.get(DUMP_ENV) or None  # each placed block's model as JSON (decides nothing)
        self._dumping = None
        self.opaque_met = {}                            # the opaque ops check_declared met (reported)
        self.noalias = frozenset()                      # tensor arguments the kernel declares apart (run's noalias_args)
        self._region_acc = {}                           # region op -> its leaves' accesses [(root, None, None, writes)]

    def clock(self, phase, since):
        """Add the wall time since `since` to `phase` of the report's "seconds"; returns now."""
        import time
        now = time.perf_counter()
        self.times[phase] = self.times.get(phase, 0.0) + now - since
        return now

    # ---- per-op facts -------------------------------------------------------------------------
    def regs(self, op):
        if op.name == "arith.constant":
            return 0        # rematerialized where used; holds no register across the block
        return sum(self.group_regs((self.vec(r.type) or (0, 0))[1]) for r in op.results)

    def group_regs(self, regs):
        """The registers a value of `regs` registers holds in the allocator: its register group (the smallest
        power of two that holds it, at most the machine's widest group); wider than that, whole widest groups."""
        if regs <= 0:
            return 0
        m = self.max_group
        if regs > m:
            return -(-regs // m) * m
        g = 1
        while g < regs:
            g *= 2
        return g

    def vec(self, t):
        return _vec(t, self.ir, self.vlen)

    def resolve_core(self):
        """CORE as this run reads it: the table, and the machine description where it states a value."""
        if self.core is None:
            self.core, self.core_source = core_model(self.subtarget)
            self.vlen = self.core["vlen_bits"]
            self.vset = self.core["vtype_change"]
            self.vset_loop = self.core["vtype_change_loop"]
            # A loaded value is usable `lul` clock steps after its load is issued (the core's load-to-use
            # distance): its consumer is not issued right behind it while anything else can go.
            self.lul = self.core["load_to_use"]
            # in-order issue of that width (None: the fixed costs)
            self.width = self.core["issue_width"]
            self.vmem = self.core["lsq_request_entries"]

    def vtype(self, op):
        vals = [r.type for r in op.results]
        if op.name == "vector.transfer_write":
            vals.append(op.operands[0].type)
        for t in vals:
            v = self.vec(t)
            if v and v[0] > 1:
                # the vector configuration is the element width AND the element count (vl): a 4-element
                # op between 8-element ones costs two changes even at the same register group
                n = 1
                for d in self.ir.VectorType(t).shape:
                    n *= d
                return (v[0], v[1], n)
        return None

    VMEM = LOADS | {"vector.transfer_write", "vector.store", "affine.vector_store"}

    def take_slot(self, st, cls):
        """In-order issue (issue_width stated): one instruction of class `cls` ("vmem", or any other) issued at the
        clock's cycle, or at the first later cycle with a slot of the width (and, for a vector load or store, of
        lsq_request_entries) left. Returns the cycle it issues in; the clock is then that cycle plus the share
        of the width used so far."""
        import math
        c = math.floor(st.t + 1e-9)
        if c > st.cyc:
            st.cyc, st.used, st.cls = c, 0, {}
        frac = st.t - st.cyc
        if frac > st.used / self.width + 1e-9:
            # the clock was moved into this cycle by a wait: the slots before it are gone
            st.used, st.cls = math.ceil(frac * self.width - 1e-9), {}
        while st.used >= self.width or (cls == "vmem" and self.vmem and st.cls.get(cls, 0) >= self.vmem):
            st.cyc, st.used, st.cls = st.cyc + 1, 0, {}
        st.used += 1
        st.cls[cls] = st.cls.get(cls, 0) + 1
        st.t = st.cyc + st.used / self.width
        return st.cyc

    def slot_class(self, op):
        return "vmem" if op.name in self.VMEM else "op"

    def cost(self, op):
        if self.width:
            return 0.0 if op.name == "arith.constant" else 1.0 / self.width
        if op.name == "arith.constant":
            return self.core["constant"]
        if any(self.vec(r.type) for r in op.results) or op.name == "vector.transfer_write":
            return self.core["vector_op"]
        return self.core["scalar_op"]

    def count_vtype_changes(self, module):
        """Static number of vector-configuration changes of the functions in program order (each loop body once):
        about the vsetvli instructions the code will hold."""
        n, vt = 0, None
        for o in self.u.walk(module.operation):
            if len(o.regions):
                continue
            v = self.vtype(o)
            if v and v != vt:
                n += vt is not None
                vt = v
        return n

    def span(self, ops):
        """Clock steps a straight run of `ops` takes on the core, unit waits left out: the pipelining lag's time
        of one trip: the sum of the costs."""
        return sum(self.cost(o) for o in ops)

    # ---- the interpreter of the unit declarations (UNITS): the only place the body reads them ----------------
    def start_state(self, unit):
        """The unit's state when the kernel starts (declared "start")."""
        if unit not in self._start:
            self._start[unit] = UNITS[unit]["start"](self.ctx)
        return self._start[unit]

    def step(self, op, r, state, tok=None):
        """The unit's Step for issuing `op` (role r) in `state` (declared "step"), with every STEP_KEYS default."""
        got = UNITS[r[0]]["step"](op, r[1], state, tok, self.ctx)
        if "state" not in got or any(k not in STEP_KEYS for k in got):
            raise ValueError("generic_sched: unit %r: the step of %s states %s (keys: %s, 'state' required)"
                             % (r[0], op_key(op), sorted(got), sorted(STEP_KEYS)))
        out = dict(_STEP_DEFAULT)
        out.update(got)
        known = self._resources.get(r[0])
        if known is not None:
            for res in out["delta"]:
                if res not in known:
                    raise ValueError("generic_sched: unit %r: the step of %s changes the resource %r, which the unit "
                                     "does not declare on this machine (%s)" % (r[0], op.name, res, sorted(known)))
        have = self.rates(r[0])
        bad = [k for k in out["use"] if k not in have]
        if bad:
            raise ValueError("generic_sched: unit %r: the step of %s states use %r, which the unit does not declare "
                             "(%s)" % (r[0], op.name, bad[0], sorted(have, key=repr)))
        return out

    def rates(self, unit):
        """{rate: capacity a cycle} of the unit (declared "rates"), once."""
        if unit not in self._rates:
            f = UNITS[unit]["rates"]
            self._rates[unit] = dict(f(self.ctx)) if f else {}
        return self._rates[unit]

    def held_rates(self, unit, stp):
        """[(key in State.rate, capacity a cycle, amount)] an op's Step takes: its `use`, and its interval as the
        rate of capacity one of its port (the unit's, with no port)."""
        out = [((unit, k), self.rates(unit)[k], a) for k, a in stp["use"].items() if a]
        if stp["interval"]:
            out.append(((unit, ("port", stp["port"])), 1.0, stp["interval"]))
        return out

    def room(self, unit, stp, st, t):
        """The earliest time >= t at which the op whose Step is `stp` can issue on its unit's rates: each it takes
        has capacity left in its cycle, and the unit's own port (an interval with no port, which holds the whole
        unit) too."""
        from .capacity import rate_room
        keys = [(k, c) for k, c, _ in self.held_rates(unit, stp)]
        keys.append(((unit, ("port", None)), 1.0))
        for k, c in keys:
            t = max(t, rate_room(st.rate.get(k), c, t, bool(self.width)))
        return t

    def take_rates(self, unit, stp, st, at):
        """The op issued at `at` takes its rates: returns the end of the cycle it takes the last of them in (`at`
        when it takes none)."""
        from .capacity import rate_take
        end = at
        for k, c, a in self.held_rates(unit, stp):
            st.rate[k], _, e = rate_take(st.rate.get(k), c, a, at, bool(self.width))
            if stp["use"].get(k[1]):
                end = max(end, e)
        return end

    def alone(self, op, r):
        """The op's Step in the unit's starting state, with no token: what a push gives the unit whatever came
        before it (its amounts, its delay) for the questions that are not asked in a state (sizes, capacity in
        pushes, a loop's lag). (Not kept: ops are cloned and erased while the pass runs.)"""
        return self.step(op, r, self.start_state(r[0]))

    def deltas(self, r, stp):
        """[(unit, resource, change)] of a Step."""
        return [(r[0], res, d) for res, d in stp["delta"].items() if d]

    def amount(self, op, r):
        """What a PUSH adds to its unit's resources, alone (see alone): [(unit, resource, delta)]."""
        return self.deltas(r, self.alone(op, r))

    def resources(self, unit):
        """{resource: what the unit is guaranteed to hold of it}, from the machine and this function's push
        sizes, once (after scan_pushes)."""
        if unit not in self._resources:
            sizes = {res: list(v) for (u_, res), v in self.op_sizes.items() if u_ == unit}
            got, queues_of, keys = {}, {}, []
            ctx = self.ctx

            class _Reads(object):
                # the machine context, recording every string argument given to its methods (the keys read by
                # name): what relies_on reports must be kept for a binary that holds more than the queues
                def __getattr__(s, name):
                    v = getattr(ctx, name)
                    if not callable(v):
                        return v

                    def call(*a, **k):
                        keys.extend(x for x in a if isinstance(x, str))
                        return v(*a, **k)
                    return call
            for res, b in dict(UNITS[unit]["resources"](_Reads(), sizes)).items():
                if isinstance(b, tuple):
                    queues, line = b
                    b = queues + line
                else:
                    queues = b
                got[res], queues_of[res] = b, queues
            if not got:
                raise ValueError("generic_sched: unit %r declares no resource" % unit)
            self._resources[unit], self._queues[unit] = got, queues_of
            self._res_keys[unit] = sorted(set(keys))
        return self._resources[unit]

    def label(self, unit, res):
        """A resource's name in reports: the unit's when it has one resource."""
        return unit if len(self.resources(unit)) == 1 else "%s.%s" % (unit, res)

    def relies_on(self, unit, res, peak):
        """What a schedule whose most held of `res` is `peak` needs of the unit beyond its queues to be deadlock free:
        the units of `res` it holds beyond the queues of the unit's "resources" pair (0: none, any timing is safe --
        a plain budget is all queues), and the machine keys the unit's "resources" function read (by name, through
        any method of the machine context): the binary must not be run with fewer pipeline stages, nor another
        queue size, than those keys had when it was compiled. Which of the keys is the stage count is not told
        apart (the function reads them together): all are reported, a superset. An empty list means the function
        read the machine some other way, and then nothing tells which keys must be kept (a run on a changed machine
        must not be taken as safe)."""
        self.resources(unit)
        need = peak - self._queues[unit][res]
        if need <= 1e-9:
            return None
        keys = list(self._res_keys.get(unit, []))
        return {"beyond_declared": need, "stages_at_least": need, "stage_keys": keys, "granule_keys": keys}

    def budget(self, unit, res):
        """The most of `res` the unit may be asked to hold: what it is guaranteed to hold."""
        return self.resources(unit)[res]

    def cap(self, unit, op):
        """How many pushes like `op` the unit holds: over the resources the op adds to, the budget over what the
        op adds."""
        r = role_of(op)
        adds = [(res, d) for _, res, d in self.amount(op, r) if d > 0]
        if not adds:
            raise ValueError("generic_sched: unit %r: %s adds to no resource, so 'how many of it the unit holds' "
                             "has no answer (a producing push must add to a resource)" % (unit, op_key(op)))
        return max(1, int(min(self.budget(unit, res) // d for res, d in adds)))

    def trips_held(self, unit, pushes, ahead):
        """How many trips' pushes (`pushes`: the unit's push ops of one trip) the unit holds at once: over the
        resources they add to, the budget -- less `ahead` of the trip's largest single push, already in the unit
        when a trip starts -- over what one trip adds."""
        total, single = {}, {}
        for o in pushes:
            for _, res, d in self.amount(o, role_of(o)):
                if d > 0:
                    total[res] = total.get(res, 0) + d
                    single[res] = max(single.get(res, 0), d)
        if not total:
            raise ValueError("generic_sched: unit %r: the trip's pushes add to no resource" % unit)
        return int(min((self.budget(unit, res) - ahead * single[res]) // a for res, a in total.items()))

    def scan_pushes(self, module):
        """(unit, resource) -> the sorted amounts the function's pushes add to it, alone (reported); and, in
        op_sizes, every amount any op of the function moves of it, a push's addition or a pop's taking (what a
        unit's "resources" may read). One walk, for every declared unit alike."""
        sizes, moved = {}, {}
        self.units_met = set()
        for o in self.u.walk(module.operation):
            r = role_of(o)
            if r:
                self.units_met.add(r[0])
            if not r:
                continue
            for _, res, d in self.amount(o, r):
                if d:
                    moved.setdefault((r[0], res), set()).add(abs(d))
                if r[1] == "push" and d > 0:
                    sizes.setdefault((r[0], res), set()).add(d)
        self.op_sizes = {k: sorted(v) for k, v in moved.items()}
        return {k: sorted(v) for k, v in sizes.items()}

    def producing(self, op, r):
        """Whether a push gives its unit data a pop takes (a Step with parts), alone."""
        return r[1] == "push" and bool(self.alone(op, r)["parts"])

    def run_unit_ops(self, ops, states, held=None, tok=None, on_step=None):
        """Issue `ops` (a block's ops, regions walked by their trips) in order on `states` ({unit: state}, changed in
        place); `held` ({(unit, resource): amount}) follows the deltas. A loop's trips stop being walked once a trip
        leaves states and held as it found them (the rest repeat it). tok(i, op) names the block's own pushes;
        on_step(i, op, r, stp) sees each of them (regions' ops get tok None and are not shown)."""
        for i, o in enumerate(ops):
            if len(o.regions):
                trips = (self.u.trip_count(o) or 1) if o.name == "affine.for" else 1
                for _ in range(trips):
                    before = (dict(states), dict(held) if held is not None else None)
                    for region in o.regions:
                        for b in region.blocks:
                            self.run_unit_ops([x.operation for x in b.operations], states, held)
                    if before == (states, held):
                        break
                continue
            r = role_of(o)
            if not r:
                continue
            u_ = r[0]
            stp = self.step(o, r, states[u_] if u_ in states else self.start_state(u_), tok(i, o) if tok else None)
            states[u_] = stp["state"]
            if held is not None:
                for _, h_, d_ in self.deltas(r, stp):
                    held[(u_, h_)] = held.get((u_, h_), 0) + d_
            if on_step:
                on_step(i, o, r, stp)

    # ---- the clock ----------------------------------------------------------------------------
    def advance(self, op, st, pops=None, paired=False):
        """The clock (and the units' running state) over one op issued now. A push: `pops` None -- code whose
        pushes and pops this pass has not paired (a kept loop, a later trip, an order it only times) -- its Step's
        `made` results enter the unit's ready FIFO; else the `pops` schedule() paired with it. A pop waits for
        the head of that FIFO: unpaired, for its Step's `takes` entries; paired (schedule), for one when its Step
        takes any. A sync op (and, below, a pure op) issues once its unit's interval since the unit's last op is
        over, and states when its result register is ready (result_ready: issue + its Step's delay).
        A unit op takes the rates its Step uses (an interval: its port, a rate of capacity one: capacity.py,
        State.rate)."""
        role = role_of(op)
        if role:
            unit, kind, _ = role
            stp = self.step(op, role, self.ustate[unit] if unit in self.ustate else self.start_state(unit))
            self.ustate[unit] = stp["state"]
            # what the units hold is one running state over the whole function, in the order it will run
            for u_, h_, d_ in self.deltas(role, stp):
                self.unit_now[(u_, h_)] = self.unit_now.get((u_, h_), 0) + d_
            self.unit_free(unit, st, stp)
            if kind == "push":
                at = st.t
                if self.width:
                    at = self.take_slot(st, "unit")
                else:
                    st.t += self.core["push"]
                base = st.t
                end = self.take_rates(unit, stp, st, at)
                ready = max(base + stp["delay"], end)
                n = stp["made"] if pops is None else pops
                if n:
                    st.fifo.setdefault(unit, []).extend([ready] * n)
                if self._dumping is not None:
                    self._dumping["push"] = (n, stp["delay"])
            elif kind == "sync":
                at = st.t
                if self.width:
                    at = self.take_slot(st, "unit")
                else:
                    st.t += self.core["sync"]
                end = self.take_rates(unit, stp, st, at)
                self.result_ready = max(at + stp["delay"], end)
                if self._dumping is not None:
                    self._dumping["sync"] = (stp["delay"], stp["interval"])
            else:
                k = (1 if stp["takes"] else 0) if paired else stp["takes"]
                if self._dumping is not None:
                    self._dumping["pop"] = k
                q = st.fifo.get(unit)
                ready = st.t
                for _ in range(k):
                    if q:
                        ready = max(ready, q.pop(0))
                if ready > st.t:
                    st.wait += ready - st.t
                    st.t = ready
                self.unit_free(unit, st, stp)
                at = st.t
                if self.width:
                    at = self.take_slot(st, "unit")
                else:
                    st.t += self.core["pop"]
                end = self.take_rates(unit, stp, st, at)
                if stp["delay"] or end > at:
                    # the pop's register fills its Step's delay after it starts taking the result, and no earlier
                    # than it has taken all of it of its rates
                    self.result_ready = max(at + stp["delay"], end)
            return
        if len(op.regions):
            trips = (self.u.trip_count(op) or 1) if op.name == "affine.for" else 1
            kept = self.is_kept(op)
            st.loop += trips > 1
            for region in op.regions:
                for block in region.blocks:
                    for _ in range(trips):
                        if kept:
                            # a pipelined loop's body stays as retimed: only its time is counted
                            for o in [x.operation for x in block.operations]:
                                self.advance(o, st)
                        else:
                            self.block(block, st)
            st.loop -= trips > 1
            return
        vt = self.vtype(op)
        if vt and vt != st.vt:
            if st.vt is not None:
                if self.width:
                    self.take_slot(st, "op")        # the vsetvli: one instruction
                else:
                    st.t += self.vset_loop if st.loop else self.vset
                st.nvset += 1
            st.vt = vt
        pr = pure_role(op)
        stp = self.alone(op, pr) if pr else None
        if pr:
            self.unit_free(pr[0], st, stp)
        if self.width:
            st.last = st.t if op.name == "arith.constant" else self.take_slot(st, self.slot_class(op))
        else:
            st.last = st.t
            st.t += self.cost(op)
        if pr:
            # a pure op: an ordinary op of the core's clock, its result ready its Step's delay after its issue (and
            # no earlier than it has taken its rates)
            end = self.take_rates(pr[0], stp, st, st.last)
            self.result_ready = max(st.last + stp["delay"], end)

    def unit_free(self, unit, st, stp):
        """Wait until `unit` can take the op whose Step is `stp`: each rate it takes (its `use`, its interval's port)
        and the unit's own port have capacity left (Sched.room)."""
        free = self.room(unit, stp, st, st.t)
        if free > st.t:
            st.wait += free - st.t
            st.t = free

    def block(self, block, st):
        ops = [o.operation for o in block.operations]
        if block not in self.done_blocks and any(self.sms._is_vcix(o) for o in ops):
            self.done_blocks.add(block)
            self.text_orders.append((block, list(ops)))
            self.schedule(block, st)
            return
        for o in ops:
            self.advance(o, st)

    # ---- unrolling ----------------------------------------------------------------------------
    def unroll_all(self, module):
        """Every constant-trip affine.for that drives a unit, innermost first, replaced by its trips."""
        ir, u = self.ir, self.u
        n = 0
        while True:
            loops = [o for o in u.walk(module.operation) if o.name == "affine.for" and not self.is_kept(o)
                     and any(role_of(x) for x in u.walk(o))
                     and not any(x.name == "affine.for" and any(role_of(y) for y in u.walk(x))
                                 for x in u.walk(o) if x is not o and x != o)]
            loops = [o for o in loops if (u.trip_count(o) or 0) > 0
                     and u.trip_count(o) * len(u.walk(o)) <= self.UNROLL_MAX]
            if not loops:
                return n
            for loop in loops:
                self.unroll(loop)
                n += 1

    # ---- software pipelining that keeps the loop -----------------------------------------------
    KEPT = "pytorchsim.unit_pipelined"
    # memory the ancestor bit sets of one block's goals may take before schedule() answers is_anc by search instead
    # (an implementation limit: both give the same answers)
    ANC_BITS_BYTES = 1 << 30

    def is_kept(self, o):
        return o.name == "affine.for" and self.KEPT in o.attributes

    def pipeline_all(self, module):
        """Innermost constant-trip loops that drive one unit and change vtype in their body:
        retimed in place -- the pop side of iteration i runs in iteration i + L -- and kept as loops."""
        u = self.u
        done = 0
        for o in list(u.walk(module.operation)):
            if o.name != "affine.for" or self.is_kept(o):
                continue
            if any(x.name == "affine.for" for x in u.walk(o) if x != o):
                continue
            if not any(role_of(x) for x in u.walk(o)):
                continue
            why = self.transform(o, self.pipeline_plan, self.pipeline_apply, "skip", "pipelining")
            self.piped.append(why)
            done += why.applied
        return done

    def transform(self, loop, plan_of, apply, skip, what):
        """analyse -> decide -> mutate. `plan_of` only reads the IR: whatever it refuses, and whatever goes wrong
        in it, is a skip with its reason (the loop is as it was). `apply` changes the IR and checks nothing:
        a failure there leaves the loop half changed, so it stops the compile. A loop that holds an opaque op
        (OPAQUE_DOC) is left alone before any plan: retiming moves pops and pushes across trips, which an op of
        unknown unit state forbids."""
        opaque = sorted({op_key(o) for o in self.u.walk(loop) if self.opaque(o)})
        if opaque:
            return Outcome(False, "%s: the body holds opaque op(s) (no unit of this run declares them): %s"
                           % (skip, ", ".join(opaque[:6])))
        try:
            plan = plan_of(loop)
        except Exception:
            import traceback
            return Outcome(False, "%s: the analysis failed, nothing was changed: %s"
                           % (skip, traceback.format_exc()[-400:]))
        if isinstance(plan, str):
            return Outcome(False, plan)
        try:
            return Outcome(True, apply(plan))
        except Exception as e:
            raise Transformed("generic_sched: %s failed after it started to change the loop (%s: %s)"
                              % (what, type(e).__name__, e)) from e

    # ---- what a loop transformation may assume of an op: the declarations, nothing else ---------------------
    def effects(self, op):
        """What `op` does besides computing its results, read from the declared tables:
          ("value", [], [])       nothing: it may move anywhere its operands are defined, and run twice
          ("mem", reads, writes)  the buffers (by root) it reads and writes, and nothing else
          ("unit", [], [])        a declared push / pop / sync op: unit state only
        None: not known. The polarity is the block scheduler's (`_depends`): an op in no table that is not a
        value op is a barrier. That includes a unit op that is opaque (OPAQUE_DOC). An EFFECTS op is
        an access to the one buffer it declares (and its ALSO operands). A unit's pure op and a VIEWS op are
        values."""
        name, root = op.name, self.sms._root
        if len(op.regions):
            return None
        if name in EFFECTS:
            b = [root(op.operands[EFFECTS[name]])] + [a[0] for a in self.also(op)]
            return ("mem", b, b)
        if name in READS:
            return ("mem", [root(op.operands[READS[name]])], [])
        if name in WRITES:
            return ("mem", [], [root(op.operands[WRITES[name]])])
        if role_of(op):
            return ("unit", [], [])
        if self.sms._is_vcix(op):
            return ("value", [], []) if pure_of(op) else None
        if name in VIEWS or self.sms._is_value(op):
            return ("value", [], [])
        return None

    def body_effects(self, ops):
        """(effects of every op of a loop body, None) or (None, the reason the loop cannot be transformed)."""
        eff = [self.effects(o) for o in ops]
        unknown = sorted({op_key(o) for o, e in zip(ops, eff) if e is None})
        if unknown:
            return None, "the body holds op(s) whose effects are not declared: %s" % ", ".join(unknown[:6])
        return eff, None

    def is_fresh(self, root):
        if root not in self._fresh:
            self._fresh[root] = bool(_is_fresh(root))
        return self._fresh[root]

    def is_allocation(self, root):
        """Whether `root` is memory an op of this function allocates: a fresh root that is an IR value (the op
        making it states 'allocate'). The other fresh kind, a global (the block scheduler names it by a
        ("global", symbol) key, not a value), is NOT one: its memory exists before the function runs, so a caller
        may have passed a pointer into it."""
        return not isinstance(root, tuple) and self.is_fresh(root)

    def is_argument(self, root):
        """Whether `root` is memory the function was handed: an argument of the function itself. (A buffer root
        is the value under all view ops, so this is a structural fact of the IR, not a name.)"""
        if root not in self._argument:
            got = False
            if isinstance(root, self.ir.BlockArgument):
                parent = root.owner.owner           # the op whose region the argument's block is in
                got = getattr(parent, "operation", parent).name == "func.func"
            self._argument[root] = got
        return self._argument[root]

    def may_alias(self, a, b):
        """Whether two buffer roots may name the same memory. Two different roots are APART only when that is
        proven:
          both fresh (a global, or an allocation the op making it states): the block scheduler's own rule
            (`_depends`: "accesses of two roots are apart when both roots are fresh");
          one allocation made by this function (`is_allocation`, never a global) and one argument of the
            function: the argument's memory existed before the allocation was made, and a root is never a view
            of another root;
          two arguments of the function, one of which the kernel declares noalias (KernelSpec.noalias, handed to
            this run as noalias_args): its memory is touched through no other argument (LLVM's noalias argument,
            C's restrict). The declaration is the kernel's; the launch checks it (codegen/wrapper.py).
        Anything else may alias -- two undeclared arguments (two pointers the caller passed) above all, and a
        global against an argument (nothing here proves the caller did not pass a pointer into the global)."""
        if a == b:
            return True
        fa, fb = self.is_fresh(a), self.is_fresh(b)
        if fa and fb:
            return False
        if (self.is_allocation(a) and self.is_argument(b)) or (self.is_allocation(b) and self.is_argument(a)):
            return False
        if self.is_argument(a) and self.is_argument(b) and (
                self.tensor_index(a) in self.noalias or self.tensor_index(b) in self.noalias):
            return False
        return True

    def tensor_index(self, root):
        """An argument root's number among the function's tensor arguments (its memref arguments, in order): the
        numbering of KernelSpec.args, `dram_arg` and TOGSim's layout (a scalar parameter is no tensor)."""
        from ....passes.utils.tts_access import is_buffer
        args = list(root.owner.arguments)
        return [a for a in args if is_buffer(a.type)].index(root)

    def writes(self, op, at):
        """Whether `op` writes the buffer that is its operand `at`: what the op states through the compiler's
        memory-effects interface (dialect effects_on), read structurally. An op that states no effects is taken
        to write."""
        e = _effects_on(op, op.operands[at])
        return "write" in e or "unknown" in e or not e

    def retime_refusal(self, ops, eff, late, needed, dep=None):
        """Why a loop body split into an early (push) side and a late (pop) side may not be retimed; None when it
        may. The one buffer-level check of pipelining and carrying, on the declared effects (`eff`).
        `needed`: the early ops the late side reads, which run AGAIN (as copies) when the late side runs.
        dep None (pipelining): the late side of a trip runs after the early side of LATER trips. How accesses
          of different trips lie is not analysed, so buffers are compared whole (by root).
        dep (kind, preds) of self.depends(ops) (carrying): the late side only moves behind the rest of its own
          trip's early side. That order is the dependency graph's (the late side is closed under it); what is
          left to check is a copy: it reads again after the early ops that followed the original in the trip,
          so none of those may write what it reads. Whether a write can reach the read is the graph's answer
          (an edge unless the two are known to be apart), never weaker than a block's own scheduling."""
        def nm(x):
            return str(x)[:60].replace("\n", " ")

        def hit(xs, ys):
            return any(self.may_alias(x, y) for x in xs for y in ys)
        n = len(ops)
        early = [i for i in range(n) if i not in late]
        ar = [x for i in early for x in eff[i][1]]
        aw = [x for i in early for x in eff[i][2]]
        br = [x for i in sorted(late) for x in eff[i][1]]
        bw = [x for i in sorted(late) for x in eff[i][2]]
        if dep is None and (hit(aw, br + bw) or hit(bw, ar)):
            return "the push side and the pop side share a buffer one of them writes [push reads %s | pop writes %s | pop reads %s]" % (
                sorted({nm(x) for x in ar})[:3], sorted({nm(x) for x in bw})[:3], sorted({nm(x) for x in br})[:3])
        if dep is not None:
            kind, preds = dep
            barriers = [0]
            for i in range(n):
                barriers.append(barriers[-1] + (kind[i] == "barrier"))
        for i in sorted(needed):
            cls, r_, w_ = eff[i]
            if cls == "unit" or w_:
                return "the pop side reads %s of the push side, which cannot run twice (unit state or a write)" % op_key(ops[i])
            if not r_:
                continue
            if dep is None:
                if hit(r_, aw):
                    return "the pop side reads %s of the push side again in a later trip, from a buffer the push side writes (%s)" % (
                        op_key(ops[i]), sorted({nm(x) for x in r_})[:2])
                continue
            for j in early:
                if j <= i or not hit(r_, eff[j][2]):
                    continue
                known = isinstance(kind[i], tuple) and isinstance(kind[j], tuple) and barriers[j] == barriers[i + 1]
                if not known or i in preds[j]:
                    return ("the pop side reads %s (op %d) of the push side again at the next trip's start, after %s (op %d) "
                            "of its own trip, which may write what it reads (%s)" % (
                                op_key(ops[i]), i, op_key(ops[j]), j, sorted({nm(x) for x in r_})[:2]))
        return None

    def op_after(self, loop):
        """The op right behind `loop` in its block (None at the block's end)."""
        nxt, seen = None, False
        for x in loop.block.operations:
            if seen:
                nxt = x.operation
                break
            if x.operation == loop:
                seen = True
        return nxt

    def trip_steps(self, ops, unit):
        """The Steps of one trip of a loop body's unit ops in program order, from the unit's starting state:
        what a push makes (results, delay) as the loop itself issues it."""
        states = {unit: self.start_state(unit)}
        steps = {}

        def seen(i, o, r, stp):
            steps[i] = stp
        self.run_unit_ops(ops, states, on_step=seen)
        return steps

    def retime_breaks(self, ops, unit, trips, order):
        """Why a retimed order of a loop's unit ops changes what they do with the unit's data, or None. `order`:
        [(trip, op index)] of the unit ops as the retimed code issues them; the program order is trip after trip.
        Both are issued on the unit's state machine from its starting state, and every op's bind (and the absence
        of a fault) must be the same in both."""
        idx = [i for i, o in enumerate(ops) if role_of(o) and not len(o.regions)]

        def run(seq):
            # a fault is recorded like a bind: the starting state is not the loop's entry state (a pop-first body
            # takes, in its first trip, what came before the loop), so what counts is that both orders agree
            state, out = self.start_state(unit), {}
            for t_, i in seq:
                stp = self.step(ops[i], role_of(ops[i]), state)
                out[(t_, i)] = (stp["bind"], bool(stp["fault"]))
                state = stp["state"]
            return out
        prog = run([(t_, i) for t_ in range(trips) for i in idx])
        got = run([x for x in order if x[1] in idx])
        for k_, b_ in prog.items():
            if got.get(k_, b_) != b_:
                return "%s of trip %d does %r (bind, fault) with the unit's data where program order does %r" % (
                    op_key(ops[k_[1]]), k_[0], got[k_], b_)
        return None

    def pipeline_plan(self, loop):
        """Reads only. A string: why this loop is left alone. A dict: everything pipeline_apply needs."""
        ir, u = self.ir, self.u
        first, last, step = u.loop_bounds(loop)
        trips = u.trip_count(loop)
        if not trips or trips < 3:
            return "skip: fewer than 3 trips"
        body = loop.regions[0].blocks[0]
        ops = [o.operation for o in body.operations]
        term, ops = ops[-1], ops[:-1]
        if any(len(o.regions) for o in ops):
            return "skip: nested regions"
        iv, carried = body.arguments[0], list(body.arguments[1:])
        roles = [(i, role_of(o)) for i, o in enumerate(ops) if role_of(o)]
        units = {r[0] for _, r in roles}
        if len(units) != 1:
            return "skip: not exactly one unit"
        unit = units.pop()
        if any(r[1] == "sync" for _, r in roles):
            return "skip: a sync op in the body (retiming moves pops past it; not done)"
        pushes = [i for i, r in roles if r[1] == "push"]
        pops = [i for i, r in roles if r[1] == "pop"]
        if not pushes or not pops:
            return "skip: no push or no pop"
        # Two shapes from mechanical lowering: push then its pop in one iteration, or (already one behind) the
        # pop of the push before, then the next push. Either way every pop moves back by the same number of
        # iterations, so pushes keep their order and pops keep theirs.
        push_first = max(pushes) < min(pops)
        vts = {self.vtype(o) for o in ops} - {None}
        too_big = trips * len(u.walk(loop)) > self.UNROLL_MAX
        if len(vts) < 2 and not too_big:
            return "skip: one vtype (unrolled instead)"
        # a small loop already one behind: worth keeping only if its body changes vtype (unrolled, every change is
        # paid in full) and it runs long enough for the steady trips to outweigh the unrolled head and tail
        if not push_first and not too_big:
            return "skip: pop-first and small (unrolled instead)"
        eff, why = self.body_effects(ops)
        if why:
            return "skip: " + why
        # B: the pops and all that follows from them or from the carried values. A: the rest.
        defs = {}
        for i, o in enumerate(ops):
            for r in o.results:
                defs[r] = i
        inb = [False] * len(ops)
        while True:
            for i, o in enumerate(ops):
                if i in pops or any((v in carried) or (v in defs and inb[defs[v]]) for v in o.operands):
                    inb[i] = True
            # a read of a buffer the pop side writes (the running sum it adds to) belongs to the pop side:
            # it must see the write of the trip before
            written = [w for i in range(len(ops)) if inb[i] for w in eff[i][2]]
            more = [i for i in range(len(ops)) if not inb[i] and eff[i][0] == "mem" and not eff[i][2]
                    and any(x == w for x in eff[i][1] for w in written)]
            if not more:
                break
            for i in more:
                inb[i] = True
        if any(inb[i] for i in pushes):
            return "skip: a push depends on a pop of the same iteration"
        late = {i for i in range(len(ops)) if inb[i]}
        # what the pop side takes from the push side: it gets its own copies, run again `lag` trips later
        needed = set()
        stack = [v for i, o in enumerate(ops) if inb[i] for v in o.operands]
        while stack:
            v = stack.pop()
            if v in defs and not inb[defs[v]] and defs[v] not in needed:
                needed.add(defs[v])
                stack.extend(ops[defs[v]].operands)
        # The pop side of iteration i will run after the push side of i+1 .. i+lag: neither may write a
        # buffer the other touches, and nothing the pop side re-reads may have changed meanwhile.
        why = self.retime_refusal(ops, eff, late, needed)
        if why:
            return "skip: " + why
        # The lag, from the declarations: enough iterations to cover the unit's latency, within its capacity.
        steps = self.trip_steps(ops, unit)
        need = steps[max(pushes)]["delay"]
        t_it = max(1.0, self.span(ops))
        # the trip's pushes that make results (their Steps say so), else its pops
        groups = max(1, sum(1 for i in pushes if steps[i]["made"]) or len(pops))
        # the trips the unit holds at once, in its own resources: push-first, one of them is the trip running;
        # pop-first, one push is already in the unit when a trip starts
        held = self.trips_held(unit, [ops[i] for i in pushes], 0 if push_first else 1)
        room = held - 1 if push_first else held
        lag = min(trips - 1, room, -(-int(need) // int(t_it)))
        if not push_first and not too_big:
            lag = min(lag, trips // self.KEEP_DIV)
        if lag < 1:
            return "skip: the unit cannot hold another iteration (room for %d more, %d group(s) a trip)" % (room, groups)
        nxt = self.op_after(loop)
        if nxt is None:
            return "skip: nothing follows the loop in its block (no place for the epilogue)"
        # the unit ops as the pipelined code issues them: prologue, steady trips (the pop side lag behind), epilogue
        sim = min(trips, lag + 4)
        order = [(t_, i) for t_ in range(lag) for i in range(len(ops)) if not inb[i]]
        order += [(t_ - lag if inb[i] else t_, i) for t_ in range(lag, sim) for i in range(len(ops))]
        order += [(t_, i) for t_ in range(sim - lag, sim) for i in range(len(ops)) if inb[i]]
        why = self.retime_breaks(ops, unit, sim, order)
        if why:
            return "skip: retiming changes what the unit does: " + why
        return {"loop": loop, "body": body, "ops": ops, "term": term, "iv": iv, "carried": carried, "inb": inb,
                "needed": sorted(needed), "lag": lag, "first": first, "step": step, "trips": trips, "nxt": nxt,
                "note": "ok: unit %s lag %d trips %d need %d t_it %.1f %s" % (
                    unit, lag, trips, need, t_it, "push-first" if push_first else "pop-first")}

    def pipeline_apply(self, p):
        """Changes the IR as planned. Decides nothing and refuses nothing (see transform)."""
        ir, u = self.ir, self.u
        loop, body, ops, term, iv, carried, inb = (p[k] for k in ("loop", "body", "ops", "term", "iv", "carried", "inb"))
        lag, first, step, trips, nxt = (p[k] for k in ("lag", "first", "step", "trips", "nxt"))
        shift = lag * step
        # 1. prologue: the push side of the first `lag` iterations.
        a_ops = [o for i, o in enumerate(ops) if not inb[i]]
        with ir.InsertionPoint(loop) as ip, loop.location:
            for k in range(lag):
                u.clone_ops(a_ops, {iv: u.const_index(first + k * step)}, ip)
        # 2. the loop starts `lag` iterations in.
        loop.attributes["lowerBoundMap"] = ir.AffineMapAttr.get(ir.AffineMap.get_constant(first + shift))
        # 3. the pop side reads iteration i - lag: its index, and its own copies of what it takes from the push side.
        with ir.InsertionPoint.at_block_begin(body), loop.location:
            d0 = ir.AffineDimExpr.get(0)
            apply = ir.Operation.create("affine.apply", results=[ir.IndexType.get()], operands=[iv], attributes={
                "map": ir.AffineMapAttr.get(ir.AffineMap.get(1, 0, [d0 - shift]))})
            iv_b = apply.results[0]
        m = {iv: iv_b}
        copies = []
        with ir.InsertionPoint(ops[0]) as ip, loop.location:
            for i in p["needed"]:
                new = ops[i].clone(ip).operation
                for k, v in enumerate(list(new.operands)):
                    if v in m:
                        new.operands[k] = m[v]
                m.update(zip(ops[i].results, new.results))
                copies.append(new)
        b_ops = [o for i, o in enumerate(ops) if inb[i]]
        for o in b_ops:
            for k, v in enumerate(list(o.operands)):
                if v in m:
                    o.operands[k] = m[v]
        # 4. epilogue: the pop side of the last `lag` iterations, after the loop.
        values = list(loop.results)
        slots = []
        yielded = list(term.operands)
        with ir.InsertionPoint(nxt) as ip, loop.location:
            for k in range(lag):
                mm = {iv_b: u.const_index(first + (trips - lag + k) * step)}
                mm.update(zip(carried, values))
                for o in copies + b_ops:
                    new = o.clone(ip).operation
                    for q, v in enumerate(list(new.operands)):
                        if v in mm:
                            new.operands[q] = mm[v]
                            if mm[v] in list(loop.results):
                                slots.append((new, q, mm[v]))
                    mm.update(zip(o.results, new.results))
                values = [mm.get(v, v) for v in yielded]
        for r, f in zip(loop.results, values):
            r.replace_all_uses_with(f)
        for new, q, v in slots:
            new.operands[q] = v
        loop.attributes[self.KEPT] = ir.StringAttr.get("lag %d" % lag)
        return p["note"]

    # ---- carrying the last pops of a big loop's trip into the next trip ---------------------------
    def carry_all(self, module):
        """Loops left after unrolling (too big to unroll) whose body is straight-line and drives one unit:
        the pops of the trip's last groups, and all that follows from them, run at the start of the next
        trip, so the next trip's pushes fill their wait."""
        u = self.u
        for o in list(u.walk(module.operation)):
            if o.name != "affine.for" or self.is_kept(o) or "pytorchsim.unit_carried" in o.attributes:
                continue
            body = o.regions[0].blocks[0]
            if any(len(x.operation.regions) for x in body.operations):
                continue
            if not any(role_of(x.operation) for x in body.operations):
                continue
            self.piped.append(self.transform(o, self.carry_plan, self.carry_apply, "carry skip", "carrying"))

    def carry_plan(self, loop):
        """Reads only. A string: why this loop is left alone. A dict: everything carry_apply needs."""
        ir, u = self.ir, self.u
        first, last, step = u.loop_bounds(loop)
        trips = u.trip_count(loop)
        if not trips or trips < 2:
            return "carry skip: fewer than 2 trips"
        if len(loop.results):
            return "carry skip: the loop carries values"
        body = loop.regions[0].blocks[0]
        ops = [o.operation for o in body.operations]
        term, ops = ops[-1], ops[:-1]
        iv = body.arguments[0]
        roles = {i: role_of(o) for i, o in enumerate(ops) if role_of(o)}
        units = {r[0] for r in roles.values()}
        if len(units) != 1:
            return "carry skip: not exactly one unit"
        unit = units.pop()
        if any(r[1] == "sync" for r in roles.values()):
            return "carry skip: a sync op in the body (carrying moves pops past it; not done)"
        steps = self.trip_steps(ops, unit)
        prod = [i for i, r in sorted(roles.items()) if r[1] == "push" and steps[i]["made"]]
        pops = [i for i, r in roles.items() if r[1] == "pop"]
        if len(prod) < 2 or not pops or len(pops) % len(prod):
            return "carry skip: pushes and pops do not pair up in a trip"
        q = len(pops) // len(prod)                       # pops a producing push
        already = sum(1 for i in pops if i < prod[0]) // q   # groups the lowering already pops a trip late
        need = steps[prod[-1]]["delay"]
        t_group = max(1.0, self.span(ops) / len(prod))
        want = -(-int(need) // int(t_group)) + 1
        cap = self.cap(unit, ops[prod[-1]])
        k = min(want, cap - 1, len(prod) - 1) - already
        if k < 1:
            return "carry skip: nothing to gain (want %d cap %d groups %d already %d)" % (want, cap, len(prod), already)
        eff, why = self.body_effects(ops)
        if why:
            return "carry skip: " + why
        # B_late: the last k groups' pops and every op that must stay after one of them.
        kind, preds, reads = self.depends(ops)
        n = len(ops)
        # as the scheduler reads it: unit ops are ordered by the push/pop rule, not by their place in the text
        # (every unit op here has a role or is pure: body_effects refused anything else)
        uo = [i for i in range(n) if kind[i] == "vcix"]
        for a_, b_ in zip(uo, uo[1:]):
            if a_ not in reads[b_] and (roles.get(a_) or pure_of(ops[a_])) and (roles.get(b_) or pure_of(ops[b_])):
                preds[b_].discard(a_)
        succs = [[] for _ in range(n)]
        for i in range(n):
            for p_ in preds[i]:
                succs[p_].append(i)
        late, stack = set(), list(pops[-k * q:])
        while stack:
            x = stack.pop()
            if x not in late:
                late.add(x)
                stack.extend(succs[x])
        if any(roles.get(i) and roles[i][1] == "push" for i in late):
            return "carry skip: a push follows from the late pops"
        defs = {}
        for i, o in enumerate(ops):
            for r in o.results:
                defs[r] = i
        if any(v in defs and defs[v] in late for i, o in enumerate(ops) if i not in late for v in o.operands):
            return "carry skip: an early op reads a late one"
        late_ops = [ops[i] for i in sorted(late)]
        # what the late part takes from the early part: it gets its own copies, run again at the next trip's start
        needed, stack = set(), [v for o in late_ops for v in o.operands]
        while stack:
            v = stack.pop()
            if v in defs and defs[v] not in late and defs[v] not in needed:
                needed.add(defs[v])
                stack.extend(ops[defs[v]].operands)
        why = self.retime_refusal(ops, eff, late, needed, dep=(kind, preds))
        if why:
            return "carry skip: " + why
        nxt = self.op_after(loop)
        if nxt is None:
            return "carry skip: nothing follows the loop in its block (no place for the last trip's late part)"
        # the unit ops as the carried code issues them: the first trip's early part, then per trip the late part of
        # the trip before and its own early part, then the last trip's late part
        sim = min(trips, 4)
        order = [(0, i) for i in range(n) if i not in late]
        for t_ in range(1, sim):
            order += [(t_ - 1, i) for i in sorted(late)] + [(t_, i) for i in range(n) if i not in late]
        order += [(sim - 1, i) for i in sorted(late)]
        why = self.retime_breaks(ops, unit, sim, order)
        if why:
            return "carry skip: retiming changes what the unit does: " + why
        return {"loop": loop, "body": body, "ops": ops, "iv": iv, "late": late, "needed": sorted(needed), "k": k,
                "first": first, "step": step, "trips": trips, "nxt": nxt,
                "note": "carry ok: unit %s %d groups late (want %d cap %d of %d, %d already) %d ops" % (
                    unit, k, want, cap, len(prod), already, len(late_ops))}

    def carry_apply(self, p):
        """Changes the IR as planned. Decides nothing and refuses nothing (see transform)."""
        ir, u = self.ir, self.u
        loop, body, ops, iv, late = (p[k] for k in ("loop", "body", "ops", "iv", "late"))
        first, step, trips, nxt = (p[k] for k in ("first", "step", "trips", "nxt"))
        late_ops = [ops[i] for i in sorted(late)]
        early_ops = [ops[i] for i in range(len(ops)) if i not in late]
        # 1. the first trip, without the late part, ahead of the loop
        with ir.InsertionPoint(loop) as ip, loop.location:
            u.clone_ops(early_ops, {iv: u.const_index(first)}, ip)
        loop.attributes["lowerBoundMap"] = ir.AffineMapAttr.get(ir.AffineMap.get_constant(first + step))
        # 2. in the loop: the late part of the trip before, first; it reads that trip's index and its own
        #    copies of what it takes from the early part
        with ir.InsertionPoint.at_block_begin(body), loop.location:
            d0 = ir.AffineDimExpr.get(0)
            iv_b = ir.Operation.create("affine.apply", results=[ir.IndexType.get()], operands=[iv], attributes={
                "map": ir.AffineMapAttr.get(ir.AffineMap.get(1, 0, [d0 - step]))}).results[0]
        m = {iv: iv_b}
        copies = []
        anchor = ops[0]
        with ir.InsertionPoint(anchor) as ip, loop.location:
            for i in p["needed"]:
                new = ops[i].clone(ip).operation
                for kk, v in enumerate(list(new.operands)):
                    if v in m:
                        new.operands[kk] = m[v]
                m.update(zip(ops[i].results, new.results))
                copies.append(new)
        for o in late_ops:
            for kk, v in enumerate(list(o.operands)):
                if v in m:
                    o.operands[kk] = m[v]
            o.move_before(anchor)
        # 3. the last trip's late part, after the loop
        with ir.InsertionPoint(nxt) as ip, loop.location:
            u.clone_ops(copies + late_ops, {iv_b: u.const_index(first + (trips - 1) * step)}, ip)
        loop.attributes["pytorchsim.unit_carried"] = ir.StringAttr.get("%d groups" % p["k"])
        return p["note"]

    # ---- the static check: no order this pass leaves may ask a unit to hold more than it can ----------
    def entry_states(self, module):
        """block -> (least, most) of what the units hold when the block is entered, over EVERY time it is entered.
        The same walk as verify(): each loop's trips are run from the state the trip before left,
        until a trip leaves the units as it found them (the fixed point; a loop that never reaches one is walked
        through all its trips). A block is placed once for all its entries: its pushes must fit at the most.
        Also kept: the distinct unit states each block is entered with (entry_sm, for the pairing) and the binds
        program order gives every unit op (bind_seen, which the final verify holds the schedule to). What a block
        is entered with does not depend on the order of the ops of any block (a loop keeps its place among the unit
        ops of its block), so this is read before the blocks are placed."""
        entries, self.entry_sm, self.bind_seen = {}, {}, {}
        _, bad = self.verify(module, entries, record=self.bind_seen)
        faults = [b_ for b_ in bad if b_.kind in (Problem.FAULT, Problem.LEFT_AT_EXIT)]
        if faults:
            raise Refused("generic_sched: in PROGRAM order the code already asks a unit for what it cannot do "
                               "(the declarations, or the code, are wrong): " + faults[0])
        return entries

    BINDS_RUNS = 1 << 16    # runs of one op's bind sequence a walk may keep; more is a compile error, never a skip

    def _runs_add(self, runs, b, n):
        """Append n executions of bind b to a run-length list [[bind, count], ...]."""
        if runs and runs[-1][0] == b:
            runs[-1][1] += n
        else:
            runs.append([b, n])
            if len(runs) > self.BINDS_RUNS:
                raise RuntimeError("generic_sched: verify: an op's bind changes more than %d times over the walk; "
                                   "the walk cannot hold it to program order (no op is left unchecked)" % self.BINDS_RUNS)

    def _runs_extend(self, runs, seg, times):
        """Append `times` repetitions of the run-length segment `seg`."""
        if not times or not seg:
            return
        if len(seg) == 1:
            self._runs_add(runs, seg[0][0], seg[0][1] * times)
            return
        for _ in range(times):
            for b, n in seg:
                self._runs_add(runs, b, n)

    def verify(self, module, entries=None, record=None):
        """Walks the function as it will run (loops by their trips) issuing every unit op on its unit's state
        machine. Returns (the most each unit ever holds, [the first problem]): an op that would take a resource
        past its budget, an op the unit cannot take in that state (its Step's fault), or -- when entry_states
        recorded program order's binds -- an op whose bind the order changed.
        `entries` (a dict): filled with what each block is entered with (see entry_states); `record` (a dict):
        filled with each op's binds over EVERY execution, as runs [[bind, count], ...]: a loop's trips after its
        fixed point repeat the fixed-point trip exactly (the state machines are functions of the state), so that
        trip's binds are repeated for the trips not walked. The final verify builds the same sequences for the
        placed code and compares them whole with program order's: every execution of every op."""
        u = self.u
        held, peak, bad = {}, {}, []
        states = {}
        path = []
        binds = {} if (record is not None or self.bind_seen is not None) else None
        frames = []             # per trip being walked (innermost last): op -> its runs of binds in that trip

        def walk_block(block):
            ops = [o.operation for o in block.operations]
            if entries is not None:
                e = entries.get(block)
                if e is None:
                    entries[block] = (dict(held), dict(held))
                else:
                    for k in set(held) | set(e[0]) | set(e[1]):
                        v = held.get(k, 0)
                        e[0][k], e[1][k] = min(e[0].get(k, 0), v), max(e[1].get(k, 0), v)
                sm = self.entry_sm.setdefault(block, [])
                now = dict(states)
                if now not in sm:
                    sm.append(now)
            for i, o in enumerate(ops):
                if len(o.regions):
                    trips = (u.trip_count(o) or 1) if o.name == "affine.for" else 1
                    last_state = None
                    for t_ in range(trips):
                        path.append("%s#%d%s trip %d of %d entered holding %s" % (o.name, i, " carried" if "pytorchsim.unit_carried" in o.attributes else " kept" if self.KEPT in o.attributes else "", t_, trips, {self.label(*k_): v_ for k_, v_ in held.items()}))
                        if binds is not None:
                            frames.append({})
                        for region in o.regions:
                            for b in region.blocks:
                                walk_block(b)
                        path.pop()
                        trip = frames.pop() if binds is not None else None
                        if trip and frames:
                            for o_, seg in trip.items():
                                self._runs_extend(frames[-1].setdefault(o_, []), seg, 1)
                        state = (dict(held), dict(states))
                        if state == last_state:
                            # a trip that leaves the units as it found them: the rest repeat it -- and the binds of
                            # its ops too (the same Steps from the same states): counted, not skipped
                            if trip:
                                rest = trips - t_ - 1
                                for o_, seg in trip.items():
                                    self._runs_extend(binds.setdefault(o_, []), seg, rest)
                                    if frames:
                                        self._runs_extend(frames[-1].setdefault(o_, []), seg, rest)
                            break
                        last_state = state
                    continue
                r = role_of(o)
                if not r:
                    continue
                u_ = r[0]
                stp = self.step(o, r, states[u_] if u_ in states else self.start_state(u_))
                where = "%s (op %d of %d in %s)" % (op_key(o), i, len(ops), " > ".join(path) or "the function body")
                if stp["fault"] and not any(b_.kind == Problem.FAULT for b_ in bad):
                    bad.append(Problem(Problem.FAULT, "unit %s cannot take %s: %s" % (u_, where, stp["fault"])))
                states[u_] = stp["state"]
                if binds is not None:
                    self._runs_add(binds.setdefault(o, []), stp["bind"], 1)
                    if frames:
                        self._runs_add(frames[-1].setdefault(o, []), stp["bind"], 1)
                for _, h_, d_ in self.deltas(r, stp):
                    k = (u_, h_)
                    held[k] = held.get(k, 0) + d_
                    if held[k] > peak.get(k, 0):
                        peak[k] = held[k]
                    if d_ > 0 and held[k] > self.budget(u_, h_) + 1e-9 and not bad:
                        bad.append(Problem(Problem.OVER_BUDGET, "%s would hold %s of %s at %s; held before this "
                                           "block's first op: see path" % (self.label(u_, h_), held[k],
                                                                           self.budget(u_, h_), where)))

        for f in [o for o in u.walk(module.operation) if o.name == "func.func"]:
            for block in f.regions[0].blocks:
                walk_block(block)
            left = self.left_at_exit(held, f, states)
            if left:
                bad.append(left)
        if record is not None:
            record.update(binds)
        elif binds is not None and not bad:
            why = self.binds_differ(self.bind_seen, binds)
            if why:
                bad.append(Problem(Problem.BIND, why))
        return {self.label(*k): v for k, v in peak.items()}, bad

    def left_at_exit(self, held, f, states=None):
        """Why the walk leaves a unit holding something at the exit of function `f`, or None: what each unit holds
        (`held`, the sum of every Step's delta over the walk) must be back to nothing, unless the unit's declaration
        says its results may stay (results_may_stay). A push whose results no pop ever takes leaves them in the unit
        (and on the next kernel's way); the rule reads only the declarations, the same for every unit.
        `states` (unit -> its state at the exit): a unit that declares "forgotten" must be back to exactly the
        part its exit state forgets (what no later op can read), not to nothing."""
        states = states or {}
        dead = {}
        for u_, st_ in states.items():
            fg = UNITS[u_].get("forgotten")
            if fg:
                for h_, v_ in (fg(st_, self.ctx) or {}).items():
                    dead[(u_, h_)] = v_
        over = ((k, held.get(k, 0) - dead.get(k, 0)) for k in set(held) | set(dead))
        left = sorted((k, v) for k, v in over if abs(v) > 1e-9 and not UNITS[k[0]]["results_may_stay"])
        if not left:
            return None
        name = f.attributes["sym_name"] if "sym_name" in f.attributes else "?"
        return Problem(Problem.LEFT_AT_EXIT,
                       "unit %s is left holding %s at the exit of function %s (it started with nothing): a push whose "
                       "results no pop takes, or a pop of what no push gave (the unit's declaration does not say "
                       "results_may_stay, and its exit state does not forget it)"
                       % (left[0][0][0], ", ".join("%s of %s" % (v, self.label(*k)) for k, v in left), name))

    def binds_differ(self, want, got):
        """Why the placed code's bind sequences (`got`) are not program order's (`want`), or None. Both are op ->
        runs over every execution (verify). An op one walk executes and the other does not is a difference too
        (the pass erases no unit op after entry_states and clones none: such an op has no program order)."""
        def expand_at(runs, k):
            for b, n in runs:
                if k < n:
                    return b
                k -= n
            return "(not executed)"
        for o in list(got) + [o for o in want if o not in got]:
            w, g = want.get(o), got.get(o)
            if w == g:
                continue
            r = role_of(o)
            if w is None or g is None:
                return ("unit %s: %s is executed %s by the placed code and %s by program order: the bind check "
                        "has nothing to hold it to" % (r[0] if r else "?", op_key(o),
                                                       sum(n for _, n in g or []), sum(n for _, n in w or [])))
            k, a, b = 0, list(map(list, w)), list(map(list, g))
            while a and b and a[0][0] == b[0][0]:
                m = min(a[0][1], b[0][1])
                k += m
                for x in (a, b):
                    x[0][1] -= m
                    if not x[0][1]:
                        x.pop(0)
            return ("unit %s: %s, execution %d of %d, does %r with the unit's data where program order does %r"
                    % (r[0] if r else "?", op_key(o), k, sum(n for _, n in g), expand_at(g, k), expand_at(w, k)))
        return None

    def opaque(self, op):
        """Whether `op` is opaque (OPAQUE_DOC): a unit op no unit of this run declares. check_declared has refused
        every one that clashes with a declaration before any placement, so the rest are opaque."""
        return self.sms._is_vcix(op) and not role_of(op) and not pure_of(op)

    def holds_opaque(self, op):
        """Whether `op` is opaque or a region op that holds one."""
        return self.opaque(op) or (len(op.regions) > 0 and any(self.opaque(x) for x in self.u.walk(op)))

    def check_declared(self, module):
        """Every unit op is declared -- with state (ROLES: a push / pop / sync) or pure (PURE) -- or opaque
        (OPAQUE_DOC), unless it clashes with a declaration (clash: refused, Reason.UNIT_SCHEDULE). A pure op's Step
        (in the unit's starting state) must not fault, nor change the state. Returns the opaque ops met, by name
        (op_key) -> {"encoding": its instruction (instruction_of),
        "count": how many in the module as it stands (before unrolling)}."""
        accel = self.subtarget.accel
        opaque = {}
        for o in self.u.walk(module.operation):
            if not self.sms._is_vcix(o):
                continue
            r = role_of(o) or pure_role(o)
            if not r:
                why = clash(o)
                if why:
                    raise Refused("generic_sched: a declaration clash, not an opaque op: " + why)
                k = op_key(o)
                if k not in opaque:
                    opaque[k] = {"encoding": str(instruction_of(o)), "count": 0}
                opaque[k]["count"] += 1
                continue
            # which unit an op drives is the machine's word, not the encoding's
            if accel not in UNITS[r[0]]["machines"]:
                raise RuntimeError(
                    "generic_sched: %s is declared an op of unit %r, which the machine's %s does not have (the "
                    "unit is declared for %s): the unit's declaration names the wrong machines"
                    % (op_key(o), r[0], accel, ", ".join(UNITS[r[0]]["machines"])))
            # a push or sync op the unit cannot take even as it starts (nothing held) it can never take, in any
            # order; a pure op has no state to wait for
            why = None
            if r[1] == "pure" or (r[1] in ("push", "sync") and not UNITS[r[0]]["state_faults"]):
                stp = self.alone(o, r)
                why = stp["fault"]
                if r[1] == "pure" and not why and stp["state"] != self.start_state(r[0]):
                    raise RuntimeError("generic_sched: unit %r declares %s pure, and its Step changes the unit's "
                                       "state: the declaration is wrong" % (r[0], op_key(o)))
            if why:
                raise Refused("generic_sched: unit %r can never take %s: %s" % (r[0], op_key(o), why))
        return opaque

    def unroll(self, loop):
        ir, u = self.ir, self.u
        first, _, step = u.loop_bounds(loop)
        trips = u.trip_count(loop)
        body = loop.regions[0].blocks[0]
        ops = [o.operation for o in body.operations]
        term, ops = ops[-1], ops[:-1]
        iv, carried = body.arguments[0], list(body.arguments[1:])
        values = list(loop.operands)[len(list(loop.operands)) - len(carried):] if carried else []
        yielded = list(term.operands)
        ip = ir.InsertionPoint(loop)
        with ip, loop.location:
            for k in range(trips):
                m = {iv: u.const_index(first + k * step)}
                m.update(zip(carried, values))
                u.clone_ops(ops, m, ip)
                values = [m.get(v, v) for v in yielded]
        for r, f in zip(loop.results, values):
            r.replace_all_uses_with(f)
        loop.erase()

    # ---- dependencies -------------------------------------------------------------------------
    def affine_eval(self, e, dims, syms):
        ir = self.ir
        if isinstance(e, ir.AffineConstantExpr):
            return ir.AffineConstantExpr(e).value
        if isinstance(e, ir.AffineDimExpr):
            return dims[ir.AffineDimExpr(e).position]
        if isinstance(e, ir.AffineSymbolExpr):
            return syms[ir.AffineSymbolExpr(e).position]
        for cls, f in ((ir.AffineAddExpr, lambda a, b: a + b), (ir.AffineMulExpr, lambda a, b: a * b),
                       (ir.AffineModExpr, lambda a, b: a % b), (ir.AffineFloorDivExpr, lambda a, b: a // b),
                       (ir.AffineCeilDivExpr, lambda a, b: -(-a // b))):
            if isinstance(e, cls):
                x = cls(e)
                a, b = self.affine_eval(x.lhs, dims, syms), self.affine_eval(x.rhs, dims, syms)
                return None if a is None or b is None else f(a, b)
        return None

    def affine_access(self, op):
        """(buffer, constant indices, length, writes) of an affine.vector_load/store whose indices are all
        constants (as they are once its loops are unrolled); None otherwise."""
        ir = self.ir
        if op.name == "affine.vector_load":
            base, rest, vec, writes = op.operands[0], list(op.operands)[1:], op.results[0].type, False
        elif op.name == "affine.vector_store":
            base, rest, vec, writes = op.operands[1], list(op.operands)[2:], op.operands[0].type, True
        else:
            return None
        try:
            amap = ir.AffineMapAttr(op.attributes["map"]).value
            vals = [self.u.const_int(v) for v in rest]
            if any(v is None for v in vals):
                return None
            dims, syms = vals[:amap.n_dims], vals[amap.n_dims:]
            idx = [self.affine_eval(e, dims, syms) for e in amap.results]
            shape = ir.VectorType(vec).shape
        except (KeyError, IndexError, ValueError, TypeError):
            return None         # not an access this reads: the op stays what `_depends` makes of it (a barrier)
        if any(i is None for i in idx) or len(shape) != 1:
            return None
        return base, idx, shape[0], writes

    def depends(self, ops):
        """The compiler's dependency graph, read with three more facts the unrolled code
        makes available: an affine vector access at constant indices is an access (not a barrier), a
        constant index is itself, and a view of a buffer is a value; and a region op whose leaves' effects are all
        declared is the access of what they touch (region_access), not a barrier."""
        sms = self.sms
        access, linear, is_value = sms._access, sms._linear, sms._is_value

        def access_(op):
            if len(op.regions):
                return self.region_access(op)
            if op.name in EFFECTS:
                # A declared effect: the op touches one buffer (all of it) and nothing else.
                at = EFFECTS[op.name]
                return op.operands[at], [], None, self.writes(op, at)
            return access(op) or self.affine_access(op)

        def linear_(v, memo):
            return ({}, v) if isinstance(v, int) else linear(v, memo)

        def is_value_(op):
            return op.name in VIEWS or is_value(op)
        kind, preds, reads = self.fast_depends(ops, access_, linear_, is_value_)
        self.also_edges(ops, kind, preds)
        return kind, preds, reads

    def region_access(self, op):
        """A region op kept in a block (a loop the unrolling left: one that drives no unit) read through its body, as
        MLIR's recursive memory effects read it: when every leaf op of its regions has declared effects (Sched.effects:
        a value op, or an access of the buffers it names) and none is a unit instruction, the op is one access --
        (a buffer it touches, [], None, whether it writes that buffer), the whole buffer -- and every buffer its leaves
        touch is recorded as a declared access of it (also), the whole buffer, written when a leaf writes it.
        None otherwise (a leaf of unknown effects, a unit op, a pure unit op or an opaque one): the op stays a barrier,
        as `_depends` makes every region op. What the op reads of values defined before it is `_uses_in`'s (its
        regions' operands); a loop that runs no trip touches less than this says, never more."""
        ir, sms = self.ir, self.sms
        acc, first = {}, None
        for x in self.u.walk(op):
            if len(x.regions) or x.has_trait(ir.IsTerminatorTrait):
                continue
            if sms._is_vcix(x) or role_of(x):
                return None
            e = self.effects(x)
            if e is None or e[0] != "value" and e[0] != "mem":
                return None
            if e[0] == "value":
                continue
            vals = []
            if x.name in EFFECTS:
                vals = [x.operands[EFFECTS[x.name]]]
            elif x.name in READS:
                vals = [x.operands[READS[x.name]]]
            elif x.name in WRITES:
                vals = [x.operands[WRITES[x.name]]]
            for r in e[1]:
                acc.setdefault(r, [None, False])
            for r in e[2]:
                acc.setdefault(r, [None, False])[1] = True
            for v in vals:
                r = sms._root(v)
                if acc[r][0] is None:
                    acc[r][0] = v
                if first is None:
                    first = r
        if first is None:
            return None
        self._region_acc[op] = [(r, None, None, w) for r, (_, w) in acc.items()]
        v, w = acc[first]
        return (v, [], None, w)

    def fast_depends(self, ops, access, linear, is_value):
        """The compiler's block scheduler's `_depends` (self.sms), edge for edge, without its comparison of every pair of
        accesses of a buffer (compile time only).

        `_apart(a, b)` is true only when both accesses are runs of known length, name the buffer by the same
        value, have the same variable terms in every index, the same constants in every index but the last, and
        runs that do not meet. So the accesses with one such signature are intervals on one line, and an access
        depends on (1) every earlier access of its root with another signature, and (2) the earlier ones of its
        own signature whose interval meets its own -- found by position, not by trying each."""
        import bisect
        sms = self.sms
        index = {o: i for i, o in enumerate(ops)}
        kind = []
        for o in ops:
            acc = access(o)
            # an opaque op (OPAQUE_DOC) is a barrier here: no access may cross it either way
            kind.append(("opaque" if self.opaque(o) else "vcix") if sms._is_vcix(o)
                        else acc if acc else "value" if is_value(o) else "barrier")
        reads = [sms._uses_in(o, index) - {i} for i, o in enumerate(ops)]
        preds = [set(r) for r in reads]
        memo, last_vcix, last_barrier, since = {}, None, None, []
        root_of, fresh_of = {}, {}

        def root(v):
            if v not in root_of:
                root_of[v] = sms._root(v)
            return root_of[v]

        def fresh(r):
            if r not in fresh_of:
                fresh_of[r] = _is_fresh(r)
            return fresh_of[r]

        def signature(k):
            """(signature, start) of an access `_apart` can tell from another; (None, None) of one it cannot."""
            if k[2] is None or not k[1]:
                return None, None
            forms = [linear(x, memo) for x in k[1]]
            sig = (k[0], len(forms), tuple(frozenset(t.items()) for t, _ in forms), tuple(c for _, c in forms[:-1]))
            return sig, forms[-1][1]

        # by root: [reads, writes] as lists of positions, and per signature per kind the sorted (start, position,
        # length) triples with the longest length seen.  all_[w]: every access since the barrier, for the
        # not-fresh rule; shared[w]: those of roots that are not fresh.
        by_root, shared, all_ = {}, ([], []), ([], [])
        for i, k in enumerate(kind):
            if k == "value":
                continue
            if last_barrier is not None:
                preds[i].add(last_barrier)
            if k in ("barrier", "opaque"):
                preds[i].update(since)
                if last_vcix is not None:
                    preds[i].add(last_vcix)
                last_barrier, since = i, []
                by_root, shared, all_ = {}, ([], []), ([], [])
                continue
            if k == "vcix":
                if last_vcix is not None:
                    preds[i].add(last_vcix)
                last_vcix = i
                continue
            r, w = root(k[0]), k[3]
            entry = by_root.get(r)
            if entry is None:
                entry = by_root[r] = {"all": ([], []), "sig": {}, "nosig": ([], [])}
            sig, start = signature(k)
            mine = preds[i]
            for other in ((0, 1) if w else (1,)):
                if sig is None:
                    mine.update(entry["all"][other])
                    continue
                mine.update(entry["nosig"][other])
                for s2, per in entry["sig"].items():
                    if s2 != sig:
                        mine.update(per[other][1])
                per = entry["sig"].get(sig)
                if per is not None:
                    line, _, longest = per[other]
                    # earlier runs [c, c+n) that meet [start, start+k[2]): c < start + k[2] and c + n > start
                    lo = bisect.bisect_right(line, (start - longest[0], float("inf"), 0))
                    hi = bisect.bisect_left(line, (start + k[2], -1, 0))
                    for c, j, n in line[lo:hi]:
                        if c + n > start:
                            mine.add(j)
            if fresh(r):
                mine.update(shared[1])
                if w:
                    mine.update(shared[0])
            else:
                for other in ((0, 1) if w else (1,)):
                    if len(all_[other]) != len(entry["all"][other]):
                        there = set(all_[other])
                        there.difference_update(entry["all"][other])
                        mine.update(there)
            entry["all"][w].append(i)
            if sig is None:
                entry["nosig"][w].append(i)
            else:
                per = entry["sig"].get(sig)
                if per is None:
                    per = entry["sig"][sig] = (([], [], [0]), ([], [], [0]))
                line, members, longest = per[w]
                bisect.insort(line, (start, i, k[2]))
                members.append(i)
                longest[0] = max(longest[0], k[2])
            if not fresh(r):
                shared[w].append(i)
            all_[w].append(i)
            since.append(i)
        return kind, preds, reads

    def also(self, op):
        """The accesses ALSO declares for `op`: (buffer root, low, high or None when unknown, writes); and, for an
        EFFECTS op, every other buffer operand it has (a gather's offset buffer, say), the whole buffer, read or
        written as the op states it of that operand (Sched.writes; an operand it states nothing of: written)."""
        if op in self._region_acc:
            return list(self._region_acc[op])
        out = []
        if op.name in EFFECTS:
            from ....passes.utils.tts_access import is_buffer
            named = {EFFECTS[op.name]} | {a["buffer"] for a in ALSO.get(op.name, ())}
            for k, v in enumerate(op.operands):
                if k not in named and is_buffer(v.type):
                    out.append((self.sms._root(v), None, None, self.writes(op, k)))
        for a in ALSO.get(op.name, ()):
            root = self.sms._root(op.operands[a["buffer"]])
            writes = self.writes(op, a["buffer"])
            lo = hi = None
            try:
                terms, c = self.sms._linear(op.operands[a["offset"]], {})
                shape = list(self.ir.ShapedType(op.operands[a["like"]].type).shape)
                strides = [int(x) for x in self.ir.ArrayAttr(op.attributes[a["strides"]])]
                if not terms and len(op.operands) == a["plain"] and len(strides) == len(shape) and all(s > 0 for s in shape):
                    lo, hi = c, c + 1 + sum((n - 1) * abs(s) for n, s in zip(shape, strides))
            except (KeyError, IndexError, ValueError, TypeError):
                lo = hi = None      # the range is not known: the access is the whole buffer
            out.append((root, lo, hi, writes))
        return out

    def also_edges(self, ops, kind, preds):
        """Order every declared extra access (ALSO) against the earlier accesses of memory it may share, and every
        ordinary access against the earlier declared ones, when one of the two writes -- unless both are of ONE
        buffer, state their ranges, and the ranges are apart. Which buffers may share memory is may_alias: the
        same root, or two roots not proven apart.
        (Ordinary against ordinary is `_depends`' own work and is not repeated here.)
        Cost: accesses are kept per root, declared and ordinary apart, and a root's list of the roots it may
        alias is built once when the root is first met -- an access is compared only with accesses it can
        depend on, never with a buffer's whole history of ordinary accesses (the old quadratic walk)."""
        declared, plain_of, alias, roots = {}, {}, {}, []
        root_of = {}
        n = 0

        def meet(root):
            if root not in alias:
                alias[root] = [root]
                for other in roots:
                    if self.may_alias(root, other):
                        alias[root].append(other)
                        alias[other].append(root)
                roots.append(root)
                declared[root], plain_of[root] = [], []

        for i, op in enumerate(ops):
            mine = self.also(op) if (op.name in ALSO or op.name in EFFECTS or op in self._region_acc) else []
            k = kind[i]
            for root, lo, hi, w in mine:
                meet(root)
                for other in alias[root]:
                    for j, lo2, hi2, w2 in declared[other]:
                        if not (w or w2):
                            continue
                        if other == root and lo is not None and lo2 is not None and (hi <= lo2 or hi2 <= lo):
                            continue
                        if j not in preds[i]:
                            preds[i].add(j)
                            n += 1
                    for j, w2 in plain_of[other]:
                        if (w or w2) and j not in preds[i]:
                            preds[i].add(j)
                            n += 1
            # the op's own access as `_depends` reads it (for an EFFECTS op: its declared operand)
            plain = None
            if isinstance(k, tuple):
                v = k[0]
                if v not in root_of:
                    root_of[v] = self.sms._root(v)
                plain = (root_of[v], bool(k[3]))
                meet(plain[0])
                for other in alias[plain[0]]:
                    for j, lo2, hi2, w2 in declared[other]:
                        if (plain[1] or w2) and j not in preds[i]:
                            preds[i].add(j)
                            n += 1
            for root, lo, hi, w in mine:
                declared[root].append((i, lo, hi, w))
            if plain is not None:
                plain_of[plain[0]].append((i, plain[1]))
        self.also_added = getattr(self, "also_added", 0) + n

    def program_order(self, ops, start):
        """The block's unit ops issued in program order on the unit states `start` ({unit: state}; loops of the
        block walked by their trips): per op of the block with a role, its Step (with the block's pushes named by
        their index), and the states it leaves."""
        steps = {}
        states = dict(start)

        def seen(i, o, r, stp):
            steps[i] = stp
        self.run_unit_ops(ops, states, tok=lambda i, o: i, on_step=seen)
        return steps, states

    def pair(self, ops, role, starts, exact):
        """Push/pop pairing of one block from the units' state machines: the block's unit ops issued in
        program order, from each state the block is entered with (`starts`, a list of {unit: state}); the Steps of
        the pops say whose data they take (src). Loops of the block are walked by their trips: what their pops
        take of the block's pushes is no pop of the block's. Returns
          producer_of  pop -> the LAST of the block's pushes it takes from (over every entry state): with the
                       pushes kept in order, the pop is behind every push it takes from once it is behind this one
          pops_of      push -> how many pops it is the producer of (they can go once its result is ready)
          unpopped     push -> the share of its data no pop of the block takes (over its parts, the largest; over
                       the entry states, the least): results a loop of the block, a later block or trip pops.
        The pairing is the same for every order the body allows (pushes keep their order, pops theirs, a loop its
        place among them, every op its bind). `exact`: the starts are the whole account, so a pop that finds
        less than it asks is an error of the declarations (or of the code), not something to guess around."""
        eps = 1e-9
        producer_of, unpopped = {}, None
        for start in starts:
            steps, _ = self.program_order(ops, start)
            taken, parts = {}, {}
            for i in sorted(steps):
                stp = steps[i]
                kind_ = (role.get(i) or role_of(ops[i]))[1]
                if kind_ == "push":
                    parts[i] = list(stp["parts"])
                    continue
                if kind_ != "pop":
                    continue        # a sync op takes no push's data
                if stp["short"] > eps and exact:
                    raise RuntimeError("generic_sched: pairing: %s (op %d of its block) asks %s more of its unit than "
                                       "the pushes ahead of it gave" % (op_key(ops[i]), i, stp["short"]))
                last = None
                for t_, part, share in stp["src"]:
                    if t_ is not None:
                        taken[(t_, part)] = taken.get((t_, part), 0) + share
                        last = t_ if last is None or t_ > last else last
                if last is not None and (i not in producer_of or last > producer_of[i]):
                    producer_of[i] = last
            here = {}
            for j, ps in parts.items():
                left_ = max([1.0 - taken.get((j, p_), 0.0) for p_ in ps] or [0.0])
                if left_ > eps:
                    here[j] = left_
            unpopped = here if unpopped is None else {j: min(v_, here[j]) for j, v_ in unpopped.items() if j in here}
        pops_of = {}
        for i, j in producer_of.items():
            pops_of[j] = pops_of.get(j, 0) + 1
        return producer_of, pops_of, unpopped or {}

    # ---- the scheduler ------------------------------------------------------------------------
    # How far a wait looks for work to pull forward: the whole block, up to LOOK_GOALS_MAX later goals. The bound is
    # a compile-time bound, not a tuned schedule parameter: the scan costs (goals looked at) x (their undone
    # ancestors) per wait, and with no bound two of the 91 sweep kernels (#52, #63: blocks of 77765 and 54215 ops)
    # did not compile in 900 s and the scheduler's time over the 91 rose from 83 s to 589 s; the schedules it changed
    # moved by about 1% either way (proof of concept, one run each). 200 is the window its measurements used.
    LOOK_GOALS_MAX = 200

    def look_window(self, goals):
        """How many later goals a wait looks through for work to pull forward: all of the block's, up to
        LOOK_GOALS_MAX."""
        return min(len(goals), self.LOOK_GOALS_MAX)

    def schedule(self, block, st):
        ir, sms = self.ir, self.sms
        ops = [o.operation for o in block.operations]
        term = ops.pop() if ops and ops[-1].has_trait(ir.IsTerminatorTrait) else None
        import time
        tick = time.perf_counter()
        kind, preds, reads = self.depends(ops)
        tick = self.clock("block: dependencies", tick)
        n = len(ops)
        unit_ops = [i for i in range(n) if kind[i] == "vcix"]
        role = {i: role_of(ops[i]) for i in unit_ops}
        # Program order from the state the units are in now (the live state the ops are placed from): each unit
        # op's Step -- what it adds / takes (amt), the results it makes, its bind (kept by every order below).
        live = dict(self.ustate)
        ref, _ = self.program_order(ops, live)
        amt = {i: self.deltas(role[i], ref[i]) for i in ref}
        made = {i: ref[i]["made"] for i in ref}
        bind = {i: ref[i]["bind"] for i in ref if ref[i]["bind"] is not None}
        for i in unit_ops:
            if role[i] and role[i][1] == "push":
                role[i] = (role[i][0], "push", bool(ref[i]["parts"]))
        entry_min, entry_max = self.entries.get(block, (None, None))
        starts = self.entry_sm.get(block) if entry_min is not None else None
        if starts:
            for st_ in starts:
                if st_ != live and bind:
                    other, _ = self.program_order(ops, st_)
                    diff = [i for i in bind if other[i]["bind"] != bind[i]]
                    if diff:
                        raise Refused("generic_sched: the block is entered in unit states that give %s (op %d) "
                                           "different binds (%r / %r): one placement cannot serve them all"
                                           % (op_key(ops[diff[0]]), diff[0], bind[diff[0]], other[diff[0]]["bind"]))
        else:
            # not known (no walk of the function): the block needs the units to hold at least what its own pops take
            # beyond its pushes -- the running levels are raised to it -- and pairs from the live state, not exactly
            run_, low = {}, {}
            for i in sorted(amt):
                for u_, h_, d_ in amt[i]:
                    run_[(u_, h_)] = run_.get((u_, h_), 0) + d_
                    low[(u_, h_)] = min(low.get((u_, h_), 0), run_[(u_, h_)])
            for k_, v_ in low.items():
                self.unit_now[k_] = max(self.unit_now.get(k_, 0), -v_)
            starts = [live]
        # Which push a pop's results come from, from the state machines over EVERY state the block is
        # entered with (entry_states walked the function), not from where ops stand.
        producer_of, pops_of, unpopped = self.pair(ops, role, starts, exact=entry_min is not None)
        pops_by = {}              # (unit, resource) -> its pops in order: what frees room for a blocked push
        for i in unit_ops:
            if role[i] and role[i][1] == "pop":
                for u_, h_, d_ in amt[i]:
                    if d_ < 0:
                        pops_by.setdefault((u_, h_), []).append(i)
                pops_by.setdefault((role[i][0], None), []).append(i)
        # The unit ops' order is the push/pop rule alone.
        pure = {i for i in unit_ops if pure_of(ops[i])}
        for a, b in zip(unit_ops, unit_ops[1:]):
            if a not in reads[b] and (role[a] or a in pure) and (role[b] or b in pure):
                preds[b].discard(a)
        for i in pure:
            kind[i] = "value"
        # An op of unknown effects (a "barrier": a loop region_access cannot read, an op in no table) and an opaque op (OPAQUE_DOC) keep their
        # program order against every unit op that has state -- they may drive a unit themselves. `_depends` puts
        # every later op behind them, and them behind the unit op right before them; with the unit ops' text order
        # gone that one edge no longer stands for all of them, so each is put behind the last push, pop and sync of
        # every unit so far. A pure op has no state (its declaration): it is held by nothing more.
        chains = {}
        for i in range(n):
            if kind[i] in ("barrier", "opaque"):
                preds[i].update(chains.values())
                continue
            if kind[i] != "vcix" or i in pure:
                continue
            r = role[i]
            key = (r[0], r[1])
            if key in chains:
                preds[i].add(chains[key])
            chains[key] = i
            if r[1] == "push" and (r[0], "sync") in chains:
                # a push stays behind the unit's sync ops before it (ROLE_DOC): one moved ahead of a sync op could
                # make the unit refuse it with no pop of this block to free it
                preds[i].add(chains[(r[0], "sync")])
            if i in producer_of:
                preds[i].add(producer_of[i])
        dropped = 0
        self.dropped = dropped
        succs, users = [[] for _ in range(n)], [[] for _ in range(n)]
        for i in range(n):
            for p in preds[i]:
                succs[p].append(i)
            for p in reads[i]:
                users[p].append(i)
        term_vals = set(term.operands) if term is not None else set()
        escapes = [any(r in term_vals for r in ops[i].results) for i in range(n)]
        regs = [self.regs(o) for o in ops]
        uses_left = [len(users[i]) for i in range(n)]
        # the live registers of the block in the order it came in (program order): the pressure the code had
        # before this placement (reported; the spill feedback asks whether the placement raised it)
        prog_peak, lv_, ul_ = 0, 0, list(uses_left)
        for i in range(n):
            if users[i] or escapes[i]:
                lv_ += regs[i]
            for p in reads[i]:
                ul_[p] -= 1
                if ul_[p] == 0 and not escapes[p]:
                    lv_ -= regs[p]
            prog_peak = max(prog_peak, lv_)

        def is_sink(i):
            k = kind[i]
            return k in ("vcix", "barrier", "opaque") or (isinstance(k, tuple) and k[3]) or ops[i].name in EFFECTS
        sinks = [i for i in range(n) if is_sink(i)]
        tail = [i for i in range(n) if not is_sink(i) and (escapes[i] or not users[i])]
        goals = sinks + tail
        # A value whose uses are all farther apart than the window a wait looks through (look_window, in this block's
        # ops) holds no register in the budget: no choice this pass makes moves its uses closer, so between them it
        # is the register allocator's to keep or park (one store, a reload a use). (In the proof of concept, without
        # it the 26973-op block of a validation GEMM was estimated 3.4 times longer and simulated 3.5 times slower.)
        far = self.look_window(goals) * n / max(1, len(goals))
        for i in range(n):
            if regs[i] and users[i] and not escapes[i]:
                us = sorted(set(users[i]))
                gaps = [b - a for a, b in zip(us, us[1:])] if len(us) > 1 else [us[0] - i]
                if min(gaps) > far:
                    regs[i] = 0
        # ---- ancestors (what an op waits for, through every dependency) -----------------------------------
        # Two questions are asked of them, and neither needs a list of all ancestors per goal (which this used
        # to build by a search from every goal: time and memory quadratic in the block):
        #   is_anc(p, g)   is op p an ancestor of the goal g?  One bit of g's ancestor set, kept as an integer
        #                  (bit p). The sets are made in one pass over the block -- every dependency points back
        #                  in the text -- and an op's set is dropped once the last op that depends on it is past,
        #                  unless it is a goal.
        #   undone_anc(i)  the ancestors of i not issued yet, sorted. An issued op's ancestors are all issued,
        #                  so the search stops at issued ops; and the answer only shrinks, so it is kept and
        #                  filtered at the next asking.
        # The answers are those of the full lists. (IMPLEMENTATION limit, no result depends on it: when the
        # goals' bit sets would take more than ANC_BITS_BYTES, is_anc searches from the goal instead, as before.)
        goal_at = set(goals)
        by_search = n * n // 48 > self.ANC_BITS_BYTES
        anc_bits = {}
        if not by_search:
            bits = [0] * n
            for i in range(n):
                b_ = 1 << i
                for p in preds[i]:
                    if p >= i:
                        raise RuntimeError("generic_sched: a dependency of op %d on a later op (%d)" % (i, p))
                    b_ |= bits[p]
                bits[i] = b_
                if i in goal_at:
                    anc_bits[i] = b_
                for p in preds[i]:
                    if succs[p][-1] == i:       # succs are in rising order: i is the last op that depends on p
                        bits[p] = 0
            del bits
        searched = {}

        def is_anc(p, g):
            """Whether op p is an ancestor of the goal g."""
            if p >= g:
                return False
            if not by_search:
                return (anc_bits[g] >> p) & 1 == 1
            if g not in searched:
                searched.clear()
                seen, stack = set(), [g]
                while stack:
                    for q_ in preds[stack.pop()]:
                        if q_ not in seen:
                            seen.add(q_)
                            stack.append(q_)
                searched[g] = seen
            return p in searched[g]

        und_memo = {}

        def undone_anc(i):
            """The ancestors of op i that are not issued yet, in program order."""
            got = und_memo.get(i)
            if got is None:
                seen, stack = set(), [i]
                while stack:
                    for q_ in preds[stack.pop()]:
                        if not done[q_] and q_ not in seen:
                            seen.add(q_)
                            stack.append(q_)
                got = sorted(seen)
            else:
                got = [a_ for a_ in got if not done[a_]]
            und_memo[i] = got
            return got

        left = [len(p) for p in preds]
        done = [False] * n
        order = []
        live = [0]
        peak_here = [0, None]
        # What the units hold while the block is placed: the running state of the function (unit_now, which
        # advance() keeps) plus `lift`, what the block may be entered with BEYOND what this first entry has
        # (a loop body is placed once, for every trip; entry_states iterated the trips' states to
        # their fixed point, and a push must fit at the fullest of them). A balanced body has no lift.
        lift = {}
        if entry_max is not None:
            for k_, v_ in entry_max.items():
                if v_ > self.unit_now.get(k_, 0) + 1e-9:
                    lift[k_] = v_ - self.unit_now.get(k_, 0)

        def holds(k_):
            return self.unit_now.get(k_, 0) + lift.get(k_, 0)
        start_held = {self.label(*k_): holds(k_) for k_ in set(self.unit_now) | set(lift) if holds(k_)}
        t0, w0, v0 = st.t, st.wait, st.nvset
        max_out = dict(start_held)

        ready_at = {}
        from_pop = set()          # ops whose ready_at is a pop's register (a pop Step's delay)

        def stall(i):
            # ready_at: a load's value (load_to_use) and a sync or pure op's result (its Step's delay)
            return max([ready_at.get(p, 0.0) - st.t for p in reads[i]] + [0.0])

        def misbound(i):
            """Whether issuing unit op i now would give it another bind than program order (its Step in the live
            state of its unit)."""
            if i not in bind:
                return False
            u_ = role[i][0]
            now_ = self.ustate[u_] if u_ in self.ustate else self.start_state(u_)
            return self.step(ops[i], role[i], now_)["bind"] != bind[i]

        def refused_now(i):
            """Whether the sync op i faults in the live state of its unit. Program order's state is fault free
            (entry_states); the placement's differs from it only by pushes of program order before i that it puts
            later, pops after i that it puts earlier (both hold less), and pops before i that it puts later: the
            last is what may make i fault, and yield_to issues such a pop (frees_room). The unit's pushes after i
            stay behind it (the sync chain's edge), so none of them can. Pushes and pops keep their order among
            themselves (their chains): their faults are program order's, verify() checks them."""
            r = role.get(i)
            if not r or r[1] != "sync":
                return False
            u_ = r[0]
            now_ = self.ustate[u_] if u_ in self.ustate else self.start_state(u_)
            return bool(self.step(ops[i], r, now_)["fault"])

        def blocked(i):
            r = role.get(i)
            if not r:
                return False
            if misbound(i) or refused_now(i):
                return True
            return any(d_ > 0 and holds((u_, h_)) + d_ > self.budget(u_, h_) + 1e-9 for u_, h_, d_ in amt.get(i, []))

        def delta(i):
            d = regs[i] if (users[i] or escapes[i]) else 0
            for p in reads[i]:
                if uses_left[p] == 1 and not escapes[p]:
                    d -= regs[p]
            return d

        def frees(i):
            """An ordinary op that is ready, ends a register's life and does not raise the count: issuing
            it now can only lower the pressure."""
            if done[i] or left[i] or kind[i] != "value" or delta(i) > 0:
                return False
            return any(uses_left[p] == 1 and not escapes[p] and regs[p] for p in reads[i])

        def sim(group):
            """(registers live after - before, the most above before on the way) of issuing `group`
            (sorted) now."""
            members, left_ = set(group), {}
            d, top = 0, 0
            self._ended = 0
            for j in group:
                # a value is live from its issue to its last use, inside the group or not (a use inside the
                # group ends it below): `top` is the most on the way, so the group's own temporaries count
                if users[j] or escapes[j]:
                    d += regs[j]
                for p in reads[j]:
                    left_[p] = left_.get(p, uses_left[p]) - 1
                    if left_[p] == 0 and not escapes[p]:
                        d -= regs[p]
                        if p not in members:
                            self._ended += regs[p]
                top = max(top, d)
            return d, top

        def closure(u_):
            """u_ with everything ordinary it still waits for, when issuing the whole group now leaves
            fewer registers live than before (a consumer that ends lives, held back only by something
            cheap it also needs -- a constant, an index). None when it does not pay or is not all ordinary."""
            group, stack = {u_}, [u_]
            while stack:
                for p in preds[stack.pop()]:
                    if done[p] or p in group:
                        continue
                    if kind[p] != "value" or len(group) >= self.GROUP:
                        return None
                    group.add(p)
                    stack.append(p)
            if kind[u_] != "value":
                return None
            group = sorted(group)
            d, top = sim(group)
            if (d < 0 or (d == 0 and self._ended)) and live[0] + top <= max(self.limit, live[0]):
                return group
            return None

        def after(j):
            out = list(users[j])
            for p in reads[j]:
                if uses_left[p] == 1 and regs[p]:
                    out.extend(x for x in users[p] if not done[x])
            return out

        def issue(i):
            issue1(i)
            release(after(i))

        def release(stack):
            while stack:
                u_ = stack.pop()
                if done[u_]:
                    continue
                # Not right behind its load -- unless there is no room to hold the value meanwhile.
                if stall(u_) > 0 and live[0] + max([regs[p] for p in reads[u_]] + [0]) <= self.limit:
                    continue
                if frees(u_):
                    issue1(u_)
                    stack.extend(after(u_))
                    continue
                group = closure(u_)
                if group:
                    for j in group:
                        issue1(j)
                    for j in group:
                        stack.extend(after(j))

        def results_made(i):
            """How many pops the push `i` makes ready, for the clock: those the pairing gave it in this block,
            and -- for what no pop of this block takes -- that share of the results its Step makes (as the clock
            reads code it has not paired: shares add up over pushes)."""
            n_ = pops_of.get(i, 0)
            part = unpopped.get(i)
            if part and made.get(i):
                u_ = role[i][0]
                m_ = st.part.get(u_, 0) + made[i] * part
                k_ = int(m_ + 1e-9)
                st.part[u_] = m_ - k_
                n_ += k_
            return n_

        def issue1(i):
            done[i] = True
            order.append(i)
            if users[i] or escapes[i]:
                live[0] += regs[i]
            for p in reads[i]:
                uses_left[p] -= 1
                if uses_left[p] == 0 and not escapes[p]:
                    live[0] -= regs[p]
            if live[0] > peak_here[0]:
                peak_here[0] = live[0]
                held = {}
                for j in order:
                    if regs[j] and (uses_left[j] > 0 or escapes[j]) and (users[j] or escapes[j]):
                        key = ops[j].name + ("(escapes)" if escapes[j] else "") + " x%d" % regs[j]
                        held[key] = held.get(key, 0) + regs[j]
                peak_here[1] = (len(order), sorted(held.items(), key=lambda kv: -kv[1])[:8])
            st.peak = max(st.peak, live[0])
            for u_ in succs[i]:
                left[u_] -= 1
            r = role.get(i)
            if r and i not in amt:
                raise RuntimeError("generic_sched: unit op %d (%s) has no Step in program order" % (i, op_key(ops[i])))
            self.result_ready = None
            if self.width:
                # in-order issue: an op whose operand is not ready waits for it, and everything behind it with it
                w_ = stall(i)
                if w_ > 0:
                    st.wait += w_
                    st.t += w_
            if r:
                # a push states its pops (none when it produces nothing): it is paired here, not by the declaration
                self.advance(ops[i], st, pops=results_made(i) if r[1] == "push" else None, paired=True)
                for u_, h_, d_ in amt[i]:
                    k_ = self.label(u_, h_)
                    max_out[k_] = max(max_out.get(k_, 0), holds((u_, h_)))
            else:
                self.advance(ops[i], st, pops=None, paired=True)
            if self.lul and regs[i] and ops[i].name in LOADS:
                ready_at[i] = st.last + self.lul
            elif regs[i] and self.result_ready is not None:
                # a sync, pure or pop op: its result register is ready its Step's delay after its issue (advance)
                ready_at[i] = self.result_ready
                if r and r[1] == "pop":
                    from_pop.add(i)

        def rank(i):
            vt = self.vtype(ops[i])
            d = delta(i)
            over = d > 0 and live[0] + d > self.limit
            sw = 1 if (vt and st.vt and vt != st.vt) else 0
            stl = 1 if stall(i) > 0 else 0
            return (2 if over else stl, sw, 1 if d > 0 else 0, d, i)

        def ready_of(goal):
            out = [i for i in undone_anc(goal) if left[i] == 0 and not blocked(i)]
            if not done[goal] and left[goal] == 0 and not blocked(goal):
                out.append(goal)
            return out

        def frees_room(i):
            """The next pop that frees what the blocked push `i` lacks: the oldest pop still to come of each
            resource the push would overfill."""
            keys = [(u_, h_) for u_, h_, d_ in amt.get(i, []) if d_ > 0 and holds((u_, h_)) + d_ > self.budget(u_, h_) + 1e-9]
            if misbound(i) or refused_now(i):
                # what the op would do with the unit's data (or whether the unit can take it) differs from program
                # order until the unit's next pop
                keys.append((role[i][0], None))
            out = []
            for k_ in keys:
                p_ = next((x for x in pops_by.get(k_, ()) if not done[x]), None)
                if p_ is not None:
                    out.append(p_)
            return out

        def yield_to(goal):
            """The op to issue so that a goal stopped by a full unit can go on: something ready of the pop that
            frees the room (the pop itself, or what it still needs). None when the goal is not stopped by
            capacity, or no pop that frees room can run before the blocked push."""
            seen, targets = set(), [goal]
            while targets:
                g_ = targets.pop(0)
                stopped = [a_ for a_ in undone_anc(g_) + [g_] if not done[a_] and left[a_] == 0 and blocked(a_)]
                for b_ in stopped:
                    for p_ in frees_room(b_):
                        if p_ in seen:
                            continue
                        seen.add(p_)
                        c_ = ready_of(p_)
                        if c_:
                            others_ = [x for x in c_ if x != p_]
                            return min(others_, key=rank) if others_ else p_
                        targets.append(p_)
            return None

        def port_wait(i):
            """How long unit op i would wait now for the port its Step names (the unit's output still giving the
            last pop its result, its input still taking the last push's elements); 0 with no port."""
            u_ = role[i][0]
            stp_ = self.step(ops[i], role[i], self.ustate[u_] if u_ in self.ustate else self.start_state(u_))
            return max(0.0, self.room(u_, stp_, st, st.t) - st.t)

        def pop_wait(i):
            q = st.fifo.get(role[i][0])
            return max(max(0.0, q[0] - st.t) if q else 0.0, port_wait(i))

        # pop_above[i]: of each unit, the LAST pop among i's ancestors. "i is behind a pop still to come" is then a
        # look at these few ops: a unit's pops are a chain, so one of them is still to come exactly when the last
        # one is. (This was a walk over all of i's ancestors for every goal looked at, at every op issued -- the
        # quadratic part of a large block's compile time. Every dependency points back in the text, so one pass.)
        pop_above = [()] * n
        for i in range(n):
            best_ = {}
            for p in preds[i]:
                if p >= i:
                    raise RuntimeError("generic_sched: a dependency of op %d on a later op (%d)" % (i, p))
                for q_ in pop_above[p]:
                    if best_.get(role[q_][0], -1) < q_:
                        best_[role[q_][0]] = q_
                rp = role.get(p)
                if rp and rp[1] == "pop" and best_.get(rp[0], -1) < p:
                    best_[rp[0]] = p
            if best_:
                pop_above[i] = tuple(best_.values())
        tick = self.clock("block: setup", tick)
        # Program order on the same clock from the same entry state: the baseline the placement is kept against
        # (None when the block holds a loop whose own block is still to be placed: replaying it would place it).
        prog = None
        if not any(len(o.regions) and not self.is_kept(o) and any(self.sms._is_vcix(x) for x in self.u.walk(o))
                   for o in ops):
            import copy
            real_st, real_u, real_now, real_rr = st, dict(self.ustate), dict(self.unit_now), getattr(self, "result_ready", None)
            st = copy.deepcopy(real_st)
            rd_ = {}
            for i in range(n):
                if self.width:
                    w_ = max([rd_.get(p, 0.0) - st.t for p in reads[i]] + [0.0])
                    st.wait += w_
                    st.t += w_
                self.result_ready = None
                r_ = role.get(i)
                self.advance(ops[i], st, pops=results_made(i) if r_ and r_[1] == "push" else None, paired=True)
                if any(holds((u_, h_)) > self.budget(u_, h_) + 1e-9 for u_, h_, d_ in amt.get(i, ()) if d_ > 0):
                    # program order overfills a unit here (a block the placement must reorder): no baseline
                    over_ = True
                    break
                if self.lul and regs[i] and ops[i].name in LOADS:
                    rd_[i] = st.last + self.lul
                elif regs[i] and self.result_ready is not None:
                    rd_[i] = self.result_ready
            else:
                over_ = False
            if not over_:
                prog = (st, dict(self.ustate), dict(self.unit_now))
            st = real_st
            self.ustate, self.unit_now, self.result_ready = real_u, real_now, real_rr
        look = self.look_window(goals)
        yields = [0]              # ops issued because a full unit's push yielded to the pop that frees room
        gi = 0
        if self.dump_dir:
            # the block's model for the offline oracle (tools/sched_oracle): what each op cost, made and took
            dump_unit, dump_region = {}, {}
            dump_init = {"t0": st.t, "wait0": st.wait, "vt0": list(st.vt) if st.vt else None, "loop": st.loop,
                         "fifo0": {k_: list(v_) for k_, v_ in st.fifo.items()}, "part0": dict(st.part),
                         "held0": [[u_, h_, holds((u_, h_))] for (u_, h_) in sorted({(a[0], a[1]) for i in amt for a in amt[i]})],
                         "budget": [[u_, h_, self.budget(u_, h_)] for (u_, h_) in sorted({(a[0], a[1]) for i in amt for a in amt[i]})]}
            placed_issue1 = issue1

            def issue1(i):
                self._dumping = {}
                b_ = (st.t, st.vt, st.nvset, st.wait)
                placed_issue1(i)
                if self._dumping:
                    dump_unit[i] = dict(self._dumping)
                self._dumping = None
                if len(ops[i].regions):
                    # a region op (a kept loop): its clock as one piece -- the first vtype inside, the time beyond the
                    # vset its entry may cost, the vtype it leaves
                    fv_ = None
                    for x_ in self.u.walk(ops[i]):
                        if not len(x_.regions) and not role_of(x_):
                            fv_ = self.vtype(x_)
                            if fv_:
                                break
                    ent_ = (self.vset_loop if st.loop else self.vset) if (fv_ and b_[1] is not None and fv_ != b_[1]) else 0.0
                    dump_region[i] = {"first_vt": list(fv_) if fv_ else None, "inner": st.t - b_[0] - ent_,
                                      "exit_vt": list(st.vt) if st.vt else None, "wait": st.wait - b_[3],
                                      "nvset": st.nvset - b_[2] - (1 if ent_ else 0)}
        while gi < len(goals):
            goal = goals[gi]
            if done[goal]:
                gi += 1
                continue
            cand = ready_of(goal)
            r = role.get(goal)
            waiting_pop = (cand == [goal] and r and r[1] == "pop" and pop_wait(goal) > 0)
            eager = bool(r and r[1] == "pop")
            waiting_val = bool(cand) and all(stall(c) > 0 for c in cand)
            # A wait on a pop's register (its result still coming out of the unit) may be covered by a later pop
            # that starts now: the unit's pops keep their order (the chain), and each takes its own result.
            on_pop = waiting_val and all(any(p in from_pop and ready_at[p] > st.t for p in reads[c]) for c in cand)
            stalled_for = min(stall(c) for c in cand) if waiting_val else 0.0
            if waiting_pop or waiting_val or not cand or eager:
                best, seen, fallback = None, 0, None
                for gj in range(gi + 1, len(goals)):
                    later = goals[gj]
                    if done[later]:
                        continue
                    seen += 1
                    if seen > look:
                        break
                    rl = role.get(later)
                    # Only work that can run to its end now: nothing behind a pop still to come -- but for a pop
                    # that covers a wait on another pop's register, its own wait no longer than that one
                    if rl and rl[1] == "pop" and on_pop and not any(not done[a] for a in pop_above[later]):
                        if pop_wait(later) > stalled_for:
                            continue
                    elif (rl and rl[1] == "pop") or any(not done[a] for a in pop_above[later]):
                        continue
                    if eager and not (waiting_pop or waiting_val) and not (rl and rl[1] == "push"):
                        continue
                    # what the goal waits for anyway: work pulled ahead may wait no longer than that
                    slack = pop_wait(goal) if waiting_pop else (stalled_for if waiting_val else 0.0)
                    for i in ready_of(later):
                        d_ = delta(i)
                        if i == goal or (d_ > 0 and live[0] + d_ > self.limit):
                            continue
                        ri = role.get(i)
                        if ri and ri[1] == "push" and port_wait(i) > slack:
                            # a push whose port is still busy would hold the core past what the goal waits
                            continue
                        rk = rank(i)
                        if best is None or rk < best[0]:
                            best = (rk, i)
                    if best is not None:
                        bad = best[0][:1]
                        if not any(bad):
                            break
                        # Only work that would change vtype, stall or crowd the registers here: remember the
                        # least bad (the earliest among equals), look further for something that can run now.
                        if fallback is None or bad < fallback[0][:1]:
                            fallback = best
                        best = None
                if best is None:
                    best = fallback
                if best is not None:
                    issue(best[1])
                    continue
            if not cand:
                # Nothing of the goal's is ready and nothing later could be pulled. If what stops it is a push its
                # unit has no room for, the push yields to the pop that makes the room: the unit's next
                # pop -- the oldest one still to come that takes from what is full -- and all it needs go first,
                # when the dependencies allow. (A pop that itself waits behind another full unit's push: the same
                # rule again. A pop that waits behind the blocked push: no order exists, the error below.)
                nxt_pop = yield_to(goal)
                if nxt_pop is not None:
                    yields[0] += 1
                    issue(nxt_pop)
                    continue
                und = undone_anc(goal)
                raise RuntimeError("generic_sched: a goal with nothing ready: goal %d %s left %d blocked %s; undone anc %s"
                                   % (goal, ops[goal].name, left[goal], blocked(goal),
                                      [(a_, ops[a_].name, left[a_], blocked(a_), [q for q in preds[a_] if not done[q]][:4]) for a_ in und[:8]]))
            others = [i for i in cand if i != goal]
            issue(min(others, key=rank) if others else goal)
        if not all(done):
            raise RuntimeError("generic_sched: an op was left out")
        tick = self.clock("block: placement", tick)
        placed_est = st.t - t0
        kept_program = False
        if prog is not None and order != list(range(n)) and prog[0].t - t0 <= placed_est + 1e-9:
            # the placement is no faster than program order on the clock, and program order fits every unit:
            # program order stays
            st.__dict__.update(prog[0].__dict__)
            self.ustate, self.unit_now = prog[1], prog[2]
            order[:] = range(n)
            peak_here[0] = prog_peak
            kept_program = True
        if self.dump_dir:
            self.dump_block(ops, n, kind, role, amt, regs, escapes, preds, reads, order, dump_init, dump_unit,
                            dump_region, st.t - t0, st.wait - w0, st.nvset - v0, peak_here[0])
        if term is not None:
            for i in order:
                ops[i].move_before(term)
        self.clock("block: moving the ops", tick)
        self.blocks.append({"ops": n, "unit_ops": len(unit_ops),
                            "constants": sum(1 for o in ops if o.name == "arith.constant"),   # reported; decides nothing
                            "moved": sum(1 for a, b in zip(order, range(n)) if a != b),
                            "est": round(st.t - t0, 1), "wait": round(st.wait - w0, 1),
                            # program order's est on the same clock (None: not replayed, or it overfills a unit),
                            # the placement's, and
                            # whether program order was kept because the placement was not faster
                            "prog_est": None if prog is None else round(prog[0].t - t0, 1),
                            "placed_est": round(placed_est, 1), "kept_program": kept_program,
                            "vset": st.nvset - v0, "max_outstanding": max_out, "alias_edges_dropped": dropped, "peak": peak_here,
                            "prog_peak": prog_peak, "cap": self.limit,
                            # the ops, or region ops, that hold an opaque op (OPAQUE_DOC): "est" counts them at an
                            # ordinary op's cost, not a cost known of them
                            "opaque_ops": sum(1 for o in ops if self.holds_opaque(o)),
                            "yielded_to_pops": yields[0], "lift": {self.label(*k_): v_ for k_, v_ in lift.items()},
                            "start": dict(start_held)})

    # ---- entry --------------------------------------------------------------------------------
    def dump_block(self, ops, n, kind, role, amt, regs, escapes, preds, reads, order, init, unit, region, est, wait,
                   nvset, peak):
        """One placed block's model as JSON in dump_dir (DUMP_ENV), for the offline oracle and bounds
        (tools/sched_oracle: cpsolve.py, bounds.py, clock.py). Decides nothing."""
        import hashlib
        import json
        os.makedirs(self.dump_dir, exist_ok=True)
        sig = "b%d_n%d_%s" % (len(self.blocks), n, hashlib.md5(("|".join(o.name for o in ops)).encode()).hexdigest()[:10])

        def vt(i):
            v_ = self.vtype(ops[i])
            return list(v_) if v_ else None
        dump = {"sig": sig, "n": n, "init": init, "core": dict(self.core),
                "vset": self.vset, "vset_loop": self.vset_loop, "limit": self.limit,
                "vector_registers": self.core["vector_registers"],
                "ops": [{"name": ops[i].name, "kind": kind[i] if isinstance(kind[i], str) else "access",
                         "cost": self.cost(ops[i]),
                         "vt": vt(i), "role": list(role[i][:2]) if role.get(i) else None,
                         "amt": [list(a) for a in amt.get(i, [])], "regs": regs[i], "escapes": escapes[i],
                         "load": ops[i].name in LOADS, "preds": sorted(preds[i]), "reads": list(reads[i]),
                         "unit": unit.get(i), "region": region.get(i),
                         # an opaque op, or a region holding one (OPAQUE_DOC): "cost" is the ordinary op's
                         # convention the clock ranks with, not a cost known of the op
                         "opaque": self.holds_opaque(ops[i])} for i in range(n)],
                "order": order, "est": est, "wait": wait, "nvset": nvset, "peak": peak}
        path = os.path.join(self.dump_dir, sig + ".json")
        k_ = 1
        while os.path.exists(path):
            path = os.path.join(self.dump_dir, "%s.%d.json" % (sig, k_))
            k_ += 1
        with open(path, "w") as f:
            json.dump(dump, f)

    def resolve_pressure(self):
        """The widest register group and the cap for this run: the machine's vector registers, or the lower cap the
        spill feedback set (pressure.py, report["cap"]). Read at every run: a rebuild after a spill runs again."""
        t = self.subtarget
        regs, most = getattr(t, "vector_registers", None), getattr(t, "max_lmul", None)
        if not regs or not most:
            raise ValueError("generic_sched: the register cap reads vector_registers and max_lmul from the machine "
                             "description; it states %s / %s" % (regs, most))
        self.max_group = int(most)
        self.report["registers"], self.report["max_group"] = int(regs), int(most)
        cap = self.report.get("cap")
        self.limit = int(regs) if cap is None else int(cap)

    def run(self, module):
        import time
        self.resolve_core()
        self.resolve_pressure()
        self.blocks, self.done_blocks, self.text_orders = [], set(), []
        tick = time.perf_counter()
        self.opaque_met = self.check_declared(module)
        self._resources, self._queues, self._res_keys = {}, {}, {}
        self.push_sizes = self.scan_pushes(module)
        tick = self.clock("declarations checked", tick)
        self.pipeline_all(module)
        tick = self.clock("pipelining", tick)
        unrolled = self.unroll_all(module)
        tick = self.clock("unrolling", tick)
        self.carry_all(module)
        tick = self.clock("carrying", tick)
        self.static_vtype_changes = self.count_vtype_changes(module)     # reported; decides nothing
        st = State()
        self.unit_now, self.ustate, self.bind_seen, self.entry_sm = {}, {}, None, {}
        tick = time.perf_counter()
        self.entries = self.entry_states(module)
        tick = self.clock("entry states", tick)
        for f in [o for o in self.u.walk(module.operation) if o.name == "func.func"]:
            for block in f.regions[0].blocks:
                self.block(block, st)
        tick = self.clock("blocks (all)", tick)
        peak, bad = self.verify(module)
        tick = self.clock("capacity check", tick)
        check = {"peak": peak, "over": bad}
        fell_back = None
        if bad and not os.environ.get(STRICT_ENV):
            # the placed order is this scheduler's error, not the kernel's: program order (which entry_states
            # verified) is put back in every placed block and the code generator schedules as it would without us
            fell_back = bad[0]
            for block, ops_ in self.text_orders:
                term = [o.operation for o in block.operations][-1]
                for o in ops_:
                    if o != term:
                        o.move_before(term)
            peak, bad = self.verify(module)
            check = {"peak": peak, "over": bad}
        if bad:
            raise RuntimeError("generic_sched: the schedule would ask a unit for what it cannot do (overfill it: a "
                               "push would wait for a pop that comes after it; a fault; or another bind than "
                               "program order's; or leave it holding results at the function's exit): " + bad[0])
        self.report.setdefault("models", []).append({
            "capacity_check": check, "also_edges": getattr(self, "also_added", 0),
            # the placed order failed the check and program order was put back (why), or None
            "fell_back": fell_back,
            "est_cycles": round(st.t, 1), "est_wait": round(st.wait, 1), "est_vset": st.nvset,
            "peak_live_regs": st.peak, "unrolled": unrolled, "pipelined": list(self.piped),
            # the declarations as this run read them: the units it met an op of, and the core's timing model
            "units": {u_: {"budget": {res: self.budget(u_, res) for res in self.resources(u_)},
                           "push_sizes": {k[1]: v for k, v in self.push_sizes.items() if k[0] == u_},
                           # every amount the function's ops move (pushes' additions and pops' takings: unitkit.stalling_line's g)
                           "op_sizes": {k[1]: v for k, v in self.op_sizes.items() if k[0] == u_},
                           "queues": dict(self._queues.get(u_, {})),
                           # what the schedule needs of the unit's pipeline beyond its queues (None: nothing); with
                           # no capacity check the whole budget is taken as relied on
                           "relies_on": {res: self.relies_on(u_, res, (check["peak"].get(self.label(u_, res), 0)
                                                                       if check else self.budget(u_, res)))
                                         for res in self.resources(u_)}}
                      for u_ in sorted(self.units_met)},
            "units_loaded": list(_LOADED),
            # the unit ops no unit of this run declares, taken as opaque (OPAQUE_DOC): by name, their instruction
            # and how many the module held before unrolling
            "opaque": [dict(op=k, **v) for k, v in sorted(self.opaque_met.items())],
            "seconds": {k: round(v, 2) for k, v in sorted(self.times.items())},
            "core": {k: [v, self.core_source[k]] for k, v in sorted(self.core.items())},
            "static_vtype_changes": self.static_vtype_changes,
            "blocks": self.blocks})


def run(module, subtarget, report, **kw):
    """The generic scheduler over `module`, right behind the target's block-scheduling pass (schedule_mxu_stream,
    whose block placement it replaces): the machine's units declared (machine_units), the kernel's generic unit calls
    written as instructions first (lower_generic_calls), then one Sched.run over every unit op of the module. `report`: the
    compile's dict (the cap the spill feedback set, and each run's model appended under "models")."""
    load_units(machine_units(subtarget.accel))
    s = Sched(subtarget, report)
    s.noalias = frozenset(kw.get("noalias_args") or ())
    from ....passes.conversion import pytorchsim_extern_to_vcix as ext
    calls = [o for o in s.u.walk(module.operation) if o.name == ext.VcixOp.OPERATION_NAME]
    if calls:
        lower_generic_calls(ext, module, dict(kw, subtarget=subtarget))
    s.run(module)
    model = report["models"][-1]
    # the order is this scheduler's choice whether it kept program order in a block or not; after a fall back it
    # is not (program order put back as an error's way out): the code generator then schedules as it would
    if not model.get("fell_back") and (model.get("blocks") or any(p.applied for p in model.get("pipelined", []))):
        # the order is this scheduler's: the code generator builds it with its own schedulers off
        import mlir.ir as ir
        from ....codegen.build import FIXED_ORDER
        module.operation.attributes[FIXED_ORDER] = ir.StringAttr.get("generic_sched")
    return module


def lower_generic_calls(ext, module, kw):
    """The kernel's generic unit calls written as instructions, by the compiler's own pass, at the scheduling
    point. A call names its instruction by form, opcode and imm (the fields it leaves free are 0); what the
    instruction is to this run -- a declared unit's op, opaque, or a clash -- is check_declared's word, on the
    instructions as written."""
    ext.run(module, **kw)
    left = [o for o in ir_walk(module) if o.name == ext.VcixOp.OPERATION_NAME]
    if left:
        raise Refused("generic_sched: %d generic unit call(s) are not instructions after %s (not on tiles): "
                           "they cannot be scheduled with the other units: %s" % (len(left), ext.NAME, left[0]))


def ir_walk(module):
    from ....passes.utils.ir_utils import walk
    return walk(module.operation)


def _effects_on(op, value):
    """What `op` states it does to `value` through the compiler's memory-effects interface (the dialect's)."""
    from ....dialect.pytorchsim import effects_on
    return effects_on(op, value)


def _is_fresh(root):
    """Whether `root` (a buffer root) is a buffer no other root can name: a global (a key, not a value), or one the
    op making it states it allocates (its effects, not its name). The compiler's own rule, read here from the
    dialect's effects."""
    if isinstance(root, tuple):
        return True
    from ....passes.utils.ir_utils import producer
    p = producer(root)
    return p is not None and "allocate" in _effects_on(p, root)
