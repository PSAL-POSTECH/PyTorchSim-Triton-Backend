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
  LOADS, NO_INSTRUCTION, ACCUMULATES   what an ordinary op costs, by its name. What an op touches is read from its
          stated effects and its unit's declaration alone (order.py), never from its name.
  OPAQUE  a unit op no declaration of the run names is not refused. By the effects it states it is an ordinary op
          that touches what it says, or, its effects unknown, opaque (Sched.opaque, OPAQUE_DOC): it keeps program
          order against every op that touches anything (order.py). Refused instead: an op that clashes with a
          declaration -- its instruction (its own, or the one to_vcix writes a dialect op as:
          to_vcix.INSTRUCTIONS) within what a loaded unit occupies, with no role there (scheduler.clash).

The placement (schedule) works on the block's order graph (order.graph: the values each op reads, and the resources
it touches -- buffers, units' cells, semaphores, runtime records), a clock, each unit's FIFO of result-ready times, the
live vector registers and the current vtype.

The code it takes is lowered mechanically (each push popped right behind it: lower_dot's lag 1,
schedule_vpu_stream and lower_xlu_moves told so by the machine's compiler.unit_scheduler). Loops of constant trip
count that drive a unit are pipelined (kept, retimed) or unrolled, and the unit ops' order is their unit's declared
cells (of a FIFO unit: pushes keep their order, pops keep theirs) and pairing (a pop follows the pushes whose results it
takes: Sched.pair), and a unit is never asked to hold more than its declared budget.

Policy: critical.py's two stages (Sched.place_critical) order each block that drives a unit. A loop body is placed
once, for the fullest and the emptiest its unit can be over all its trips (Sched.entry_states); verify() checks the
result -- capacity, faults, binds and what is left at each function's exit -- and a problem is a compile error.
"""

import functools
import logging
import os

from .....contract.stop import Reason, Refusal
from .....dialect.pytorchsim import native
from .encoding import FIELDS, Encoding, decoded, encoding, find, name_of, values_of
from . import fuse_products, pack_conversions, split_groups
from .order import STATE_CELL, UNIT, Effects, graph, in_flight_conflicts, merged

LOG = logging.getLogger(__name__)

DUMP_ENV = "PYTORCHSIM_UNIT_SCHED_DUMP"
# Set (to anything): a placed order that fails the final check stops the compile (tests), instead of program order
# being put back (Sched.run).
STRICT_ENV = "PYTORCHSIM_UNIT_SCHED_STRICT"
# Set (to anything): a measurement baseline -- no block is placed and no loop retimed (pipelining, carrying), so every
# unit op stays in the order the mechanical lowering wrote (each pop right behind its push); unrolling, the clock,
# verify and the spill feedback run as usual. Decides nothing otherwise.
PROGRAM_ENV = "PYTORCHSIM_UNIT_SCHED_PROGRAM_ORDER"
"""A directory: every block the scheduler places is written there as JSON (its dependency graph, op costs, unit
amounts, registers and the order placed), to be read offline. Diagnostic only: it decides nothing."""

# ---- the core's timing model ---------------------------------------------------------------------------------
# One table for every constant of the clock the scheduler keeps. "value": the literal the scheduler uses. These
# literals are NOT measured: the clock only ranks orders, it times nothing the simulator reports. "machine": the
# attribute of the machine description that states the value (no literal: the machine always states it). "gem5": the
# key of its gem5 block, or the keys whose sum the value is.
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
    "load_to_use":      {"gem5": "vpu_vector_load_latency_cycles", "value": 3.0,
                         "doc": "clock steps from a vector load's issue to the earliest issue of its value's use, as the "
                                "machine states it, else the value here (not measured)"},
    "vlen_bits":        {"machine": "vlen_bits", "doc": "bits of a vector register"},
    "issue_width":      {"gem5": "vpu_issue_width", "optional": True,
                         "doc": "instructions the core issues a cycle, in order (gem5.vpu_issue_width): stated, the "
                                "clock is an in-order issue of that width -- every instruction one slot of its "
                                "cycle, an op that reads a value not yet ready waits for it and holds back all "
                                "behind it, and the fixed costs above (vector_op, scalar_op, push, pop, sync, "
                                "vtype_change) are not used; an ordinary op's result is then ready its class's "
                                "latency after its issue (LATENCY_KEYS, the gem5 block's functional unit latencies)"},
    "lsq_request_entries": {"gem5": "vpu_lsq_request_entries", "optional": True,
                            "doc": "of them, vector loads and stores a cycle: the entries of the core's LSQ request "
                                   "queue (gem5.vpu_lsq_request_entries, gem5's executeLSQRequestsQueueSize), read "
                                   "as the loads and stores one cycle issues -- a queue size taken as a rate"},
    "vector_registers": {"machine": "vector_registers", "doc": "vector registers of the core"},
}


# ---- an ordinary op's result latency on the in-order issue clock ---------------------------------------------
# The clock times an ordinary op's result as gem5 does: ready the latency (opLat) of the functional unit that runs
# the op's class after the op issues; an op that reads it issues no earlier (Sched.result_latency). The latencies
# are the gem5 block's keys of the machine description, the ones gem5's functional unit pool reads (Coprocessor
# examples/tpu/gem5/vpu_config.py: split_pool's adder, multiplier, divider, reduce and misc units, or vliw_pool's
# VALU slots, every vector ALU op class on one unit, a select, move or compare of its own latency where the machine
# states vpu_valu_arith_latency_cycles for the others; the scalar unit's FP, Int, IntMul and IntDiv units). No value
# here: a class names the keys of the units that may run it, in this order, and the first the machine states is its
# latency; a class of which the machine states no key has none (its result is ready at once, as before).
# Op classes follow gem5's op classes (SimdAdd/SimdAlu/SimdCmp/SimdShift, SimdMult/SimdMultAcc/SimdSqrt, SimdDiv,
# SimdReduce*, SimdCvt/SimdExt/SimdMisc), named from the op: a vector result or a scalar one, and the operation.
VALU_LATENCY_KEY, VALU_ARITH_KEY = "vpu_valu_latency_cycles", "vpu_valu_arith_latency_cycles"
LATENCY_KEYS = {
    "vector_add":    ("vpu_vector_add_latency_cycles", VALU_ARITH_KEY, VALU_LATENCY_KEY),
    "vector_mul":    ("vpu_vector_mul_latency_cycles", VALU_ARITH_KEY, VALU_LATENCY_KEY),
    "vector_div":    ("vpu_vector_div_latency_cycles", VALU_ARITH_KEY, VALU_LATENCY_KEY),
    "vector_reduce": ("vpu_vector_reduce_latency_cycles", VALU_ARITH_KEY, VALU_LATENCY_KEY),
    "vector_misc":   ("vpu_vector_misc_latency_cycles", VALU_ARITH_KEY, VALU_LATENCY_KEY),
    "vector_compare": ("vpu_vector_add_latency_cycles", VALU_LATENCY_KEY),
    "vector_move":   ("vpu_vector_misc_latency_cycles", VALU_LATENCY_KEY),
    "scalar_int":    ("vpu_scalar_int_latency_cycles",),
    "scalar_mul":    ("vpu_scalar_int_mul_latency_cycles",),
    "scalar_div":    ("vpu_scalar_int_div_latency_cycles",),
    "scalar_fp":     ("vpu_scalar_fp_latency_cycles",),
}
# operation -> its class's stem ("add", "mul", "div", "reduce", "misc", "compare", "move"); the vector or
# scalar half from the result
_OP_STEM = {}
for _stem, _names in {
        "add": ("arith.addf", "arith.subf", "arith.addi", "arith.subi", "arith.negf", "arith.maximumf",
                "arith.minimumf", "arith.maxnumf", "arith.minnumf", "arith.maxsi", "arith.minsi", "arith.maxui",
                "arith.minui", "arith.andi", "arith.ori", "arith.xori",
                "arith.shli", "arith.shrsi", "arith.shrui", "math.absf", "math.absi", "math.copysign"),
        "compare": ("arith.cmpf", "arith.cmpi", "arith.select"),
        "move": ("vector.broadcast", "vector.splat"),
        "mul": ("arith.mulf", "arith.muli", "math.fma", "vector.fma", "math.sqrt", fuse_products.MACC),
        "div": ("arith.divf", "arith.divsi", "arith.divui", "arith.remf", "arith.remsi", "arith.remui",
                "arith.ceildivsi", "arith.floordivsi"),
        "reduce": ("vector.reduction", "vector.multi_reduction"),
        "misc": ("arith.extf", "arith.truncf", "arith.extsi", "arith.extui", "arith.trunci", "arith.sitofp",
                 "arith.uitofp", "arith.fptosi", "arith.fptoui", "arith.index_cast", "vector.shuffle",
                 "vector.extract", "vector.insert", "vector.extract_strided_slice", "vector.insert_strided_slice",
                 "vector.transpose")}.items():
    for _n in _names:
        _OP_STEM[_n] = _stem
# ops that move no data (a register reinterpreted, a shape renamed): no instruction, so no latency, no issue slot and
# no vector configuration of their own
UNDEFINED = {"llvm.mlir.poison", "llvm.mlir.undef", "ub.poison"}     # a value of no content: it holds no register
NO_INSTRUCTION = {"arith.bitcast", "vector.bitcast", "vector.shape_cast", "arith.constant"} | UNDEFINED


# ---- the in-order issue clock beyond the width: gem5's micro-ops and the vsetvli's stall -----------------------
# Micro-ops: gem5's RVV cracks a vector instruction into one micro-op per register of its register group; each is an
# instruction of the core's issue (a slot of the width), a vector ALU one also one of the VALU slots of its cycle
# (gem5.vpu_valu_slots, vliw_pool's MinorVALUs), a vector load or store one also one of the LSQ's requests
# (lsq_request_entries). A unit's (VCIX) instruction is one instruction; the one that gives the core's vector ALU work
# beside its unit (UNIT_OPTIONAL "slots") takes the VALU slots of as many micro-ops, its unit gets it with the last. A
# widening multiply-accumulate (bf16.macc) is one micro-op per register of its f32 result, under the vector
# configuration of its bf16 factors.
# A vtype change: gem5 applies a vset whose new vtype and vl decode resolves (vsetivli; vsetvli with rs1 = x0) at
# decode, and a vector instruction after it issues no earlier than the next cycle plus MinorCPU's vsetStallCycles
# (execute.cc: vectorIssueFrom = the vset's issue cycle + 1 + vsetStallCycles). The clock takes the vsetvli as one
# slot and the next vector op no earlier than that. No value here: vsetStallCycles is the gem5 block's VSET_STALL_KEY,
# the one its machine (Coprocessor examples/tpu/gem5/machine.py) sets MinorCPU from; -1 there (every vset predicted
# as a branch) is a cost this clock does not model. A machine that states VSET_SAME_KEY 1 has none of it: the vector
# instruction may issue in the vset's own cycle, and the vsetvli is one slot.
VALU_KEY = "vpu_valu_slots"
VSET_STALL_KEY = "vpu_vset_stall_cycles"
VSET_SAME_KEY = "vpu_vset_same_cycle"
# The scratchpad's ports (Coprocessor examples/tpu/gem5/machine.py, MultiPortScratchpad): vector loads, stores and
# both together it serves a cycle. The core issues a load or store micro-op on a slot of the width alone and the
# scratchpad serves it at the first cycle from its issue with a port left: a load's value counts from that cycle.
SPAD_PORT_KEYS = ("vpu_spad_load_ports", "vpu_spad_store_ports", "vpu_spad_access_ports")
# What the core does with a vector load or store micro-op before the scratchpad serves it (the same machine.py,
# vpu_config.py): it issues one into a unit that takes memory micro-ops -- the two vector groups' two load/store
# units each (vliw_pool) and each scalar unit's memory unit -- and no more of them a cycle than the memory issue
# width; a store's leaves the core into the store buffer, which the scratchpad's store ports empty. No key of the
# machine file states the vector groups' load/store units: vpu_config.py builds two a group (vliw_pool's group())
# in two groups (_pool: vector_group() + vector_group()), which is the 4 here.
VECTOR_LOAD_STORE_UNITS = 4
MEM_ISSUE_KEYS = ("vpu_scalar_units", "vpu_memory_issue_width")
STORE_BUFFER_KEY = "vpu_store_buffer_entries"
# The integer units of the core's pool: two a scalar unit (vpu_config.py, _scalar_unit) and the extra ones.
SCALAR_INT_KEYS = ("vpu_scalar_units", "vpu_extra_int_units")
# A vector load commits, and what is done behind it with it, once its unit and the scratchpad are through with it.
LOAD_COMMIT_KEYS = ("vpu_vector_load_store_latency_cycles", "vpu_spad_latency_cycles")


def issue_model(machine):
    """What the in-order issue clock reads of the gem5 block beyond the width: {"valu_slots": VALU micro-ops a
    cycle or None (unsaid: the width alone), "vset_cycles": cycles from a vsetvli's issue to the next vector
    instruction's, 0 its own cycle, or None (unsaid: the vsetvli is one slot), "valu_stages": cycles a VALU
    micro-op is in its unit, which takes another each, "source": the keys}."""
    g = getattr(machine, "gem5", None)
    g = g if isinstance(g, dict) else {}
    valu = g.get(VALU_KEY)
    out = {"valu_slots": int(valu) if valu else None, "vset_cycles": None, "spad_ports": None, "mem_issue": None,
           "store_buffer": None, "scalar_ints": None, "load_commit": None, "source": {},
           "valu_stages": int(g.get(VALU_ARITH_KEY) or g.get(VALU_LATENCY_KEY) or 1)}
    if all(g.get(k) is not None for k in SCALAR_INT_KEYS):
        out["scalar_ints"] = 2 * int(g[SCALAR_INT_KEYS[0]]) + int(g[SCALAR_INT_KEYS[1]])
        out["source"]["scalar_ints"] = "2 * machine.gem5.%s + machine.gem5.%s" % SCALAR_INT_KEYS
    if all(g.get(k) is not None for k in LOAD_COMMIT_KEYS):
        out["load_commit"] = sum(int(g[k]) for k in LOAD_COMMIT_KEYS)
        out["source"]["load_commit"] = " + ".join("machine.gem5." + k for k in LOAD_COMMIT_KEYS)
    if all(g.get(k) for k in MEM_ISSUE_KEYS):
        out["mem_issue"] = min(VECTOR_LOAD_STORE_UNITS + int(g[MEM_ISSUE_KEYS[0]]), int(g[MEM_ISSUE_KEYS[1]]))
        out["source"]["mem_issue"] = "min(%d + machine.gem5.%s, machine.gem5.%s)" % (
            (VECTOR_LOAD_STORE_UNITS,) + MEM_ISSUE_KEYS)
    if g.get(STORE_BUFFER_KEY):
        out["store_buffer"] = int(g[STORE_BUFFER_KEY])
        out["source"]["store_buffer"] = "machine.gem5." + STORE_BUFFER_KEY
    if all(g.get(k) for k in SPAD_PORT_KEYS):
        out["spad_ports"] = tuple(int(g[k]) for k in SPAD_PORT_KEYS)
        out["source"]["spad_ports"] = ", ".join("machine.gem5." + k for k in SPAD_PORT_KEYS)
    if valu:
        out["source"]["valu_slots"] = "machine.gem5." + VALU_KEY
    stall = g.get(VSET_STALL_KEY)
    if stall is not None:
        if int(stall) < 0:
            raise ValueError("machine.gem5.%s=%r: a vset predicted as a branch, which the in-order issue clock does "
                             "not model" % (VSET_STALL_KEY, stall))
        out["vset_cycles"] = 1 + int(stall)
        out["source"]["vset_cycles"] = "1 + machine.gem5." + VSET_STALL_KEY
        if int(g.get(VSET_SAME_KEY) or 0):
            out["vset_cycles"], out["source"]["vset_cycles"] = 0, "machine.gem5." + VSET_SAME_KEY
    return out


def op_class(name, vector):
    """The latency class (LATENCY_KEYS) of an ordinary op `name` with a vector result or not; None when it moves no
    data. An operation of no known stem is a vector misc op (a move, gem5's SimdMisc) or a scalar int op."""
    if name in NO_INSTRUCTION:
        return None
    stem = _OP_STEM.get(name, "misc" if vector else "int")
    if vector:
        return "vector_" + stem
    if name.endswith("f") or "fp" in name:
        return "scalar_fp"          # gem5's FloatAdd/FloatMult/FloatDiv/FloatCvt: the FP unit
    return {"mul": "scalar_mul", "div": "scalar_div"}.get(stem, "scalar_int")


def latency_model(machine):
    """class -> (latency, the gem5 key it is read from) of this machine; (None, None) for a class it states none of."""
    g = getattr(machine, "gem5", None)
    g = g if isinstance(g, dict) else {}
    out = {}
    for cls, keys in LATENCY_KEYS.items():
        k = next((k for k in keys if g.get(k) is not None), None)
        out[cls] = (int(g[k]), "machine.gem5." + k) if k else (None, None)
    return out


def core_model(machine):
    """CORE resolved for one run: name -> value, and name -> where the value came from."""
    values, source = {}, {}
    g = getattr(machine, "gem5", None)
    g = g if isinstance(g, dict) else {}
    for name, e in CORE.items():
        m, k = e.get("machine"), e.get("gem5")
        if m is None and k is None:
            values[name], source[name] = e["value"], "table"
            continue
        got, where = (getattr(machine, m, None), "machine." + m) if m else (g.get(k), "machine.gem5." + k)
        if got is None and "value" in e:
            values[name], source[name] = e["value"], "table"
            continue
        if got is None and e.get("optional"):
            values[name], source[name] = None, "unsaid"
            continue
        if got is None:
            raise ValueError("generic_sched: the clock reads %s from the machine description, which states none"
                             % where)
        values[name], source[name] = int(got), where
    return values, source


# ---- the units -----------------------------------------------------------------------------------------------
# unit name -> its declaration (declare_unit). Filled by load_units from the files units/<name>.py.
UNITS = {}
# op -> (unit, role, producing) for the roles that have state (push, pop, sync): the index declare_unit builds from
# the units' "ops". A key is an op name, or an Encoding (encoding.py) for the instructions a kernel states through the
# generic call (matched by form, opcode and the fields the unit tells them apart by: role_of). A unit op with no
# entry here or in PURE is undeclared: refused when it clashes with a declaration (Sched.check_declared), else ordered
# by the effects it states, or opaque (OPAQUE_DOC) when they are not known.
ROLES = {}
# op -> unit, for the ops a unit declares "pure" (no state: a function of its operands). Filled by declare_unit.
PURE = {}
# op -> unit, for the ops a unit declares "async". Filled by declare_unit.
ASYNC = {}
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
            "Against the unit's other ops it keeps the order of its cells (UNIT_OPTIONAL cells) and of its Step's "
            "`limit`; otherwise only its Step: one whose Step faults, or binds otherwise than in program order, in the "
            "state the placement reaches waits for the unit's next pop (one of program order's before it, which the "
            "placement put later)",
    "pure": "one instruction whose result is a function of its operands alone: the unit holds nothing between its "
            "instructions, so it has no order of its own (it moves wherever its operands are defined, may be "
            "cloned or run twice) and no state. Its Step is asked in the unit's starting state, for its faults "
            "(refused in every state: a compile error) and its timing (delay, interval) only; it must leave the "
            "state as it found it",
    "async": "an op the core issues and goes on from, whose work the unit does on its own (a DMA): no instruction of "
             "the coprocessor, its order is its dependences' alone. Its Step's `use` is what it holds of the unit's "
             "rates from its issue -- a later one queues behind it, the core does not wait -- and the ops that "
             "depend on it issue no earlier than its Step's `delay` after the unit is done with it",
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
    "It rests on two facts, both the declaration's and both checked offline against the C++ model "
    "(a state whose holdings are all forgotten behaves as `start` for every op sequence the declaration "
    "accepts from `start`): every function's walk starts from `start`, and the forgotten part is unobservable "
    "from there on. Absent: nothing is forgotten (every holding must be taken by a pop). Unlike results_may_stay "
    "it excuses only what the state says is forgotten, not any holding")
UNIT_OPTIONAL["rates"] = (
    "f(c) -> {name: capacity a cycle}: the unit's RATES (capacity.py) -- a port, a bus, an issue width, the bytes "
    "an output gives a cycle -- in whatever measure the Steps' `use` counts. The ops of one cycle share a rate's "
    "capacity; an op's amount beyond what its cycle has left continues into the next cycles. Names are the unit's "
    "own (hashable). Absent: none")
UNIT_OPTIONAL["ordering"] = (
    "'on_demand': under the placement generic-critical (critical.py) the unit's pushes, pops and sync ops are no "
    "seeds of the critical order -- they are emitted when a critical op needs them, as an ordinary op is -- and its "
    "pops may be moved toward their users as other register producers. Absent: its ops are critical. COPIED FROM "
    "THE REFERENCE, REASON UNKNOWN: the scheduler this placement follows leaves the pushes and result pops of one "
    "of its units out of its critical set by a test on their opcodes (llo_scheduler.md section 3, IsCriticalNode), "
    "and no property of that unit that would explain it is known; so it cannot be derived from a declaration's "
    "other fields and is stated by the declaration of the unit that corresponds. The other placements do not read "
    "it")
ORDERINGS = (None, "on_demand")
UNIT_OPTIONAL["cells"] = (
    "{role: (cell, ...)} for push, pop and sync: the parts of the unit's state an op of the role uses, each by one op "
    "at a time (order.py): two ops of the unit that share a cell keep their order, two that share none do not. That "
    "a pop stays behind the push whose data it takes is its Step's `src`, whatever the cells. A split is a claim of "
    "the declaration: any order that keeps the cells' orders, the pairs, the limits and every op's bind, with no "
    "fault, gives every pop the same data. Absent: one cell for every role, so the unit's ops keep program order")
UNIT_OPTIONAL["slots"] = (
    "{Encoding: key}: the unit's instructions that take slots of the core's vector ALU (VALU_KEY) beside the unit, and "
    "the coprocessor-block key that states how many for each register the instruction writes, or reads when it writes "
    "none. One with no entry, or whose key the machine does not state, takes a slot of the issue width alone")
UNIT_OPTIONAL["starts"] = (
    "f(op, role, c) -> {part: (cycles, ahead)}: the parts of the unit (hashables) the op takes to start, beside what "
    "its Step holds: each starts nothing else for `cycles` (0: nor before the op), and the op may be issued `ahead` "
    "cycles before it is free. Read by the order behind llc (allocated_units), whose clock knows what the core issues "
    "in each cycle, and by no placement. Absent: none")
_OPTIONAL_DEFAULT = {"results_may_stay": False, "state_faults": False, "forgotten": None, "rates": None,
                     "ordering": None, "cells": None, "slots": {}, "starts": None}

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
    "ahead": "cycles the op may be issued before its `port` is free: the unit takes it into a queue in front of the "
             "port and it holds the port from the time the port is free (its `delay` counts from there). 0: the op "
             "is issued when its port is free. Read by the placement generic-critical; the other placements and "
             "the clock issue the op when its port is free",
    "port":  "None, or the part of the unit the op's interval holds (a hashable, e.g. one of several identical units "
             "behind one declaration, and its input or its output): the unit's other ports take ops meanwhile",
    "beside": "{port: cycles}: further ports of the unit the op waits for, each held as `port` for that many cycles (0: "
              "it waits for the port and leaves it free)",
    "use":   "{rate: amount}: what the op takes of the unit's rates (UNIT_OPTIONAL rates), from its issue: it issues "
             "once each has capacity left in the cycle, and what it gives (a push's data, its result register) is "
             "ready no earlier than the end of the cycle in which it takes the last of its amount. `interval` with "
             "`port` is the case of a rate of capacity one: the op holds the port that many cycles",
    "parts": "a push: the parts of its data a pop's src names (the share of each is counted apart)",
    "src":   "a pop: [(tok, part, share)] -- the pushes whose data it takes and the share of each; [] when what it "
             "takes is out of the unit already (it waits for no push). Its producer is the latest such push",
    "takes": "a pop: entries of the unpaired clock's ready FIFO it waits for",
    "limit": "{resource: the most the unit may hold of it when the op is issued}: an op behind it that adds to the "
             "resource stays behind it (one moved ahead could take the unit past the limit, with no pop of the block "
             "to free it)",
    "short": "a pop: how much it asks that the state does not hold (pairing: an error where the account is exact)",
    "bind":  "None, or what the op does with the unit's data that another order of the unit ops could change. The "
             "body keeps every op's bind the one program order gives it: an op whose bind would differ waits",
    "fault": "None, or why the unit cannot take the op in this state: a fault, an abort, or a wait that never ends. "
             "In program order it is a compile error; an order the body chooses avoids it",
}
_STEP_DEFAULT = {"delta": {}, "made": 0, "delay": 0, "interval": 0, "ahead": 0, "port": None, "beside": {},
                 "use": {}, "parts": (), "src": (),
                 "takes": 0, "limit": {},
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
    if unit.get("ordering") not in ORDERINGS:
        raise ValueError("generic_sched: unit %r: ordering %r is none of %s" % (name, unit.get("ordering"), ORDERINGS))
    cells = unit.get("cells")
    stateful = {x for x in unit["ops"].values() if x not in ("pure", "async")}
    if cells is not None and not (stateful <= set(cells) and all(isinstance(c_, tuple) for c_ in cells.values())):
        raise ValueError("generic_sched: unit %r: cells %r: a tuple of cells for each role of %s"
                         % (name, cells, sorted(stateful)))
    bad = [e for e in unit["encodings"] if not isinstance(e, Encoding)]
    if bad:
        raise ValueError("generic_sched: unit %r: an encoding is an Encoding (encoding.encoding), not %r"
                         % (name, bad[0]))
    stray = [e for e in unit.get("slots", ()) if not any(e.within(x) for x in unit["encodings"])]
    if stray:
        raise ValueError("generic_sched: unit %r: slots of %s, which is not within its encodings" % (name, stray[0]))
    for other in UNITS.values():
        both = sorted(str(a) for a in unit["encodings"] for b in other["encodings"] if a.overlaps(b))
        if both:
            raise ValueError("generic_sched: units %r and %r both occupy %s: one machine has one of them, and a run "
                             "declares the units of one machine" % (other["name"], name, ", ".join(both)))
    for key, role in unit["ops"].items():
        if role not in ROLE_NAMES:
            raise ValueError("generic_sched: unit %r: op %s has role %r (%s)"
                             % (name, key, role, ", ".join(ROLE_NAMES)))
        if key in ROLES or key in PURE or key in ASYNC:
            raise ValueError("generic_sched: op %s is declared by unit %r and by unit %r"
                             % (key, (ROLES.get(key) or (PURE.get(key) or ASYNC.get(key),))[0], name))
        if isinstance(key, Encoding):
            if not any(key.within(e) for e in unit["encodings"]):
                raise ValueError("generic_sched: unit %r declares the op %s, which is not within its encodings"
                                 % (name, key))
        elif not isinstance(key, str) or key.startswith("vcix."):
            raise ValueError("generic_sched: unit %r: op %r: an op is its dialect name, or an Encoding for an "
                             "instruction (not a 'vcix.' name)" % (name, key))
        elif role == "async":
            if _dialect_instructions(key):
                raise ValueError("generic_sched: unit %r: the async op %s is an instruction of the coprocessor"
                                 % (name, key))
        else:
            # the instruction to_vcix writes the op as is the unit's: what clash reads of it. A unit that occupies no
            # instruction has ops that are none
            insts = _dialect_instructions(key)
            if (not insts and unit["encodings"]) or not all(any(i_.within(e) for e in unit["encodings"])
                                                            for i_ in insts):
                raise ValueError("generic_sched: unit %r declares the op %s, which to_vcix writes as %s: not "
                                 "within its encodings (to_vcix.INSTRUCTIONS)"
                                 % (name, key, ", ".join(str(i_) for i_ in insts) or "no instruction"))
    unit = dict(_OPTIONAL_DEFAULT, **unit)
    UNITS[name] = unit
    for key, role in unit["ops"].items():
        if role == "pure":
            PURE[key] = name
        elif role == "async":
            ASYNC[key] = name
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
    units/<name>.py's declare(this module). The ops of a unit file that is NOT loaded are undeclared in this run
    (Sched.undeclared). The registry is rebuilt when the names differ from the
    loaded ones. Returns the loaded names."""
    import sys
    g = sys.modules[__name__]
    names = list(names)
    if _LOADED == names:
        return list(names)
    UNITS.clear()
    ROLES.clear()
    PURE.clear()
    ASYNC.clear()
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
        self._once, self._read = {}, None

    @property
    def vlen_bits(self):
        return self._vlen()

    @property
    def lanes(self):
        """The machine's vector lanes (vpu_num_lanes)."""
        return int(self._subtarget.vector_lanes)

    def keys(self):
        return self._subtarget.cp

    def keep_reads(self, kept):
        """Whether what a declaration reads of an op (read) is kept: only while no op is changed, made or erased."""
        self._read = {} if kept else None

    def read(self, f, op):
        """f(op, self): what a declaration reads of an op."""
        if self._read is None:
            return f(op, self)
        got = self._read.get((f, op))
        if got is None:
            got = self._read[(f, op)] = f(op, self)
        return got

    def once(self, f, *args):
        """f(*args, self), of a function of hashable values and the machine alone: computed once for the same values.
        The result is shared: it is read, not changed."""
        got = self._once.get((f, args))
        if got is None:
            got = self._once[(f, args)] = f(*args, self)
        return got

    def key(self, name, default=None):
        """The machine's coprocessor-block key `name` as an int. A key the machine does not state is an error unless
        the declaration gives a default (an example unit's model's own; Coprocessor's models default none)."""
        v = self.keys().get(name)
        if v is None:
            if default is None:
                raise KeyError("the machine description states no %s, which a unit declaration reads" % name)
            return default
        return int(v)

    def machine_key(self, name):
        """The machine file's top-level key `name` (a Subtarget field: contract/target.KEYS) as an int; 0 unsaid, as
        TOGSim reads its own keys."""
        return int(getattr(self._subtarget, name, None) or 0)

    @functools.cached_property
    def dram_bytes_per_cycle(self):
        """The DRAM's bytes a core cycle (Subtarget.dram_bytes_per_cycle), None when the machine does not say."""
        return self._subtarget.dram_bytes_per_cycle()

    def is_load(self, op):
        from .....dialect.pytorchsim import is_load
        return is_load(op)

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
    name = op.name
    # only an instruction of the VCIX dialect is told by more than its name
    return find(table, name, _values(op)) if name.startswith("vcix.") else table.get(name)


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


def async_role(op):
    """(unit, 'async', None) of an async op, else None."""
    u_ = _find(ASYNC, op)
    return (u_, "async", None) if u_ else None


def instructions_of(op):
    """The instructions a unit op may be, as Encodings: an instruction of the VCIX dialect, its own (form, opcode
    and every field it carries); a unit op of the target's dialect, those to_vcix writes it as (to_vcix.INSTRUCTIONS:
    the fields its attributes set are any value; one per opcode where its format chooses the opcode). (): no unit
    op."""
    values = _values(op)
    if values is not None:
        return (encoding(op.name, values["opcode"], **{f: v for f, v in values.items() if f != "opcode"}),)
    return _dialect_instructions(op.name)


def _dialect_instructions(name):
    """to_vcix.INSTRUCTIONS[name] as Encodings, one per opcode; () when it has none."""
    from ..to_vcix import INSTRUCTIONS
    got = INSTRUCTIONS.get(name)
    if got is None:
        return ()
    form, opcodes, fields = got
    return tuple(encoding(form, o, **fields) for o in (opcodes if isinstance(opcodes, tuple) else (opcodes,)))


def check_tables():
    """A unit op is declared once: with state (a push / pop / sync) or pure -- by name, and by Encoding (no two of
    the tables' Encodings may take one instruction)."""
    keys = [(k, t) for t, tab in (("ROLES", ROLES), ("PURE", PURE), ("ASYNC", ASYNC)) for k in tab]
    twice = sorted("%s (%s, %s)" % (a, ta, tb) for i, (a, ta) in enumerate(keys) for b, tb in keys[i + 1:]
                   if a == b or (isinstance(a, Encoding) and isinstance(b, Encoding) and a.overlaps(b)))
    if twice:
        raise ValueError("generic_sched: declared in more than one place: %s" % ", ".join(twice))


def clash(op):
    """Why an undeclared unit op `op` may not be taken -- it clashes with a declaration of this run -- else
    None. Undeclared means the op may do anything to state the scheduler does not model; it cannot mean that a
    modelled unit takes it unseen, or its declaration's walk (capacity, faults, binds, the exit) would be of
    another program. So: its instruction (instructions_of: its own, or those to_vcix writes a dialect op
    as) within the encodings a loaded unit occupies, for which that unit declares no role -- the machine runs it
    as that unit's, and the unit's state machine does not know what it does there. That covers a dialect op its
    own unit's declaration leaves out and one of a unit the machine lacks whose instruction a loaded unit
    occupies alike."""
    insts = instructions_of(op)
    for u_, unit in sorted(UNITS.items()):
        hit = [str(e) for e in unit["encodings"] if any(e.overlaps(i_) for i_ in insts)]
        if hit:
            what = (op_key(op) if _values(op) is not None
                    else "%s (to_vcix writes it as %s)" % (op.name, ", ".join(str(i_) for i_ in insts)))
            return ("%s is within the encodings unit %r occupies on this machine (%s), and the unit declares no "
                    "role for it: the machine runs it as that unit's, which the unit's declaration does not "
                    "model" % (what, u_, ", ".join(hit)))
    return None


OPAQUE_DOC = (
    "A unit op (Sched.sms._is_vcix: an instruction of the VCIX dialect, or a unit op of the target's dialect) that no "
    "unit of this run declares, that clashes with no declaration (Sched.check_declared) and whose effects are not "
    "known (order.py): the scheduler does not know which unit's state or which memory it touches, so it guesses "
    "neither. An undeclared one that states it touches nothing is not opaque: it is an ordinary value. "
    "Order: it keeps its program order against every op that touches anything -- a unit's state, memory, a "
    "semaphore, a runtime record -- and nothing crosses it in the placement (order.py: unknown effects). A unit's pure "
    "op touches nothing, so no op can change what it computes but through its operands, and the clash check keeps an "
    "opaque op off every loaded unit's instructions. Its registers are an ordinary op's: its users read its results, "
    "it reads its operands. "
    "Cost: unknown. No latency is made up for it: the clock, which only ranks orders, charges it what it charges "
    "any ordinary op (Sched.cost: CORE vector_op with a vector result, else scalar_op -- the same convention, no "
    "constant of its own), and waits for no result of it; the dump marks it, and a region op that holds one "
    "(\"opaque\"), the block report counts them (blocks[].opaque_ops) and a block that holds one has no lower bound. "
    "Loops: one that holds it is neither pipelined nor carried (Sched.transform, before any plan: retiming moves "
    "pops and pushes across trips, which an op of unknown unit state forbids); unrolling keeps program order and is "
    "allowed. "
    "Reported: each run's model lists the opaque ops by instruction and count (\"opaque\"), and the compile log "
    "names them. It is taken in the order the kernel wrote it: a kernel whose own order cannot finish (a unit "
    "waiting for ever) is not refused at compile time, it hangs as written.")
# The ops of the reference scheduler's accumulation classes (OrderBlock.cpp accumulationWeights; its
# IsAccumulationNode's opcode set, copied: integer add, float and scalar-integer multiply, and / or / xor, float
# maximum and minimum -- float add, vector integer multiply and integer maximum are NOT in it). name -> class;
# SCALAR_ACCUMULATES: only with a scalar result.
ACCUMULATES = {"arith.addi": "addi", "arith.mulf": "mulf", "arith.andi": "and", "arith.ori": "or",
               "arith.xori": "xor", "arith.maximumf": "maxf", "arith.maxnumf": "maxf", "arith.minimumf": "minf",
               "arith.minnumf": "minf"}
SCALAR_ACCUMULATES = {"arith.muli": "muli"}
LOADS = {"vector.transfer_read", "affine.vector_load", "vector.load"}   # ordinary ops whose result takes the load-to-use distance

class Transformed(RuntimeError):
    """A failure after a loop transformation started to change the IR: never a skip, the compile must stop."""


class Refused(RuntimeError, Refusal):
    """The scheduler refuses the kernel: its code, in program order, asks a declared unit for what it cannot do or
    leaves it holding results; it drives a unit no declaration of this machine names; or one placement cannot serve
    every state a block is entered in. A RuntimeError first, as before, for every handler that caught one."""
    reason = Reason.UNIT_SCHEDULE


class Problem(str):
    """One problem verify() found: its words (for the report), and its kind, which the callers decide by."""
    FAULT, OVER_BUDGET, LEFT_AT_EXIT, BIND, ORDER = "fault", "over budget", "left at exit", "bind", "order"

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
        self.port = {}      # cycle -> (loads, stores) the scratchpad serves in it (Sched.take_port)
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


def _fact(f):
    """A method f(self, op) that reads what an op's form alone says of it: read once a form (Sched.forms)."""
    name = f.__name__

    @functools.wraps(f)
    def fact(self, op):
        form = self.forms.get(op)
        if form is None:
            return f(self, op)
        kept = self.facts.setdefault(name, {})
        if form not in kept:
            kept[form] = f(self, op)
        return kept[form]
    return fact


class Sched:
    # Fixed limits of the search (implementation limits, not timing values): the most ops a loop's unrolled body
    # may hold (a longer loop is unrolled in part), the most a pop-first loop's lag is of its trips (trips // KEEP_DIV).
    UNROLL_MAX = 6000
    KEEP_DIV = 4

    def __init__(self, subtarget, report):
        import mlir.ir as ir
        from .....support import ir_utils
        # how schedule_unit_instructions reads the IR (_root, _access, _linear): the one reading both use
        from . import ir_view as sms
        self.ir, self.sms, self.u = ir, sms, ir_utils
        self.subtarget = subtarget
        if not _LOADED:
            raise RuntimeError("generic_sched: no unit is declared: load_units(names) comes first")
        check_tables()
        self.core = self.core_source = self.vlen = self.vset = self.vset_loop = self.lul = None
        self.width = self.vmem = self.valu = self.vset_cycles = self.ports = None
        self.issue = {}                                 # issue_model: micro-op slots, the vsetvli's cost
        self.latency = {}                             # op class -> (result latency, its machine key) (LATENCY_KEYS)
        self.static_vtype_changes = None
        self.ctx = Ctx(ir, ir_utils.const_int, lambda: self.vlen, subtarget)
        # Register pressure: a value occupies its register group (the LMUL group that holds it, RVV: a power of two
        # up to the machine's widest group, beyond that whole widest groups); the live groups are capped at the
        # machine's vector registers (vpu_vector_registers), lowered only by the spill feedback (the
        # cap in `report`), and no op the scheduler chooses to place early takes the live groups over the cap.
        self.limit = None
        self.max_group = None
        self.stack_bytes = 0                            # of a lane, for what the core's registers do not hold (run)
        self.op_sizes = {}                              # (unit, resource) -> every amount the function's ops move (run)
        self.push_sizes = {}                            # (unit, resource) -> the amounts the function's pushes add (run)
        self._resources, self._start, self._alone = {}, {}, {}
        self._rates = {}                                # unit -> its declared rates (capacity a cycle)
        self._queues, self._res_keys = {}, {}           # unit -> {resource: queues alone} / the machine keys "resources" read (relies_on)
        self.ustate = {}                                # unit -> its state where the issued code has brought it (advance)
        self.push_ready = None                          # when the results of the push advance() issued last are ready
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
        self.serial = frozenset()                       # the units of the block being ordered that keep program order
        self.noalias = frozenset()                      # tensor arguments the kernel declares apart (run's noalias_args)
        self.effects = Effects(self)                    # what an op touches (order.py)
        self.forms = {}                                 # op -> the number of its form (native op_forms: ops alike share it)
                                                        # while no op is made or erased, else empty
        self.facts, self._vecs = {}, {}                 # fact -> {form: it} (_fact); type -> vec(type)
        self.graphs = []                                # per block placed: (block, its ops in program order, its Graph)
        # the placement: "critical" (critical.py, place_critical), or "program" (PROGRAM_ENV: the order as written)
        self.policy = "program" if os.environ.get(PROGRAM_ENV) else "critical"

    def clock(self, phase, since):
        """Add the wall time since `since` to `phase` of the report's "seconds"; returns now."""
        import time
        now = time.perf_counter()
        self.times[phase] = self.times.get(phase, 0.0) + now - since
        return now

    # ---- per-op facts -------------------------------------------------------------------------
    @_fact
    def role(self, op):
        return role_of(op)

    @_fact
    def pure(self, op):
        return pure_role(op)

    @_fact
    def scalar(self, op):
        """Whether `op` gives values, every one a scalar."""
        return len(op.results) > 0 and self.sms._scalar(op)

    @_fact
    def declared(self, op):
        """(unit, role) of an op a declaration of the run names, with state, pure or async; else None."""
        r = role_of(op) or pure_role(op) or async_role(op)
        return r[:2] if r else None

    @_fact
    def drives_unit(self, op):
        """Whether `op` is an instruction of a unit: a declared one (not an async op, which the core only issues), or
        an opaque one."""
        return bool(role_of(op) or pure_of(op)) or self.opaque(op)

    def cells(self, unit, role):
        """The cells of `unit` an op of `role` uses (declared "cells")."""
        if role in ("pure", "async"):
            return ()
        cells = UNITS[unit]["cells"]
        return (STATE_CELL,) if cells is None or unit in self.serial else cells[role]

    @_fact
    def no_instruction(self, op):
        """Whether `op` is no instruction of the core: it moves no data (NO_INSTRUCTION, split_groups.same_registers), or
        all it does is begin or end buffers' lives, name a buffer, or act on semaphores, transfers in flight and
        runtime records."""
        if op.name in NO_INSTRUCTION or split_groups.same_registers(op):
            return True
        return not len(op.regions) and self.effects.whole(op).quiet

    def function_of(self, op):
        """The func.func `op` is in."""
        while op.name != "func.func":
            op = getattr(op.parent, "operation", op.parent)
        return op

    @_fact
    def regs(self, op):
        if op.name == "arith.constant" or op.name in UNDEFINED or self.made_of_constants(op):
            return 0        # rematerialized where used; holds no register across the block
        return sum(self.group_regs((self.vec(r.type) or (0, 0))[1]) for r in op.results)

    def made_of_constants(self, op):
        """Whether `op` is one instruction that touches nothing and reads constants alone: the register allocator
        makes its value again at a reader instead of keeping it."""
        from .....support.ir_utils import producer
        return (len(op.operands) > 0 and not len(op.regions) and not role_of(op) and not pure_role(op)
                and self.effects.whole(op).nothing
                and all(p is not None and (p.name == "arith.constant" or p.name in UNDEFINED)
                        for p in (producer(v) for v in op.operands)))

    def constant_readers(self, op, users, ops):
        """Of the ops `users` that read `op`, those whose instruction takes it from registers, when it is a vector
        constant: all of them, but for one value in every element only those that choose between two values -- the
        arithmetic has forms that take a scalar."""
        if op.name != "arith.constant" or not self.vec(op.results[0].type):
            return []
        one = getattr(op.attributes["value"], "is_splat", False)
        return [u for u in users if not one or ops[u].name == "arith.select"]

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
        if t not in self._vecs:
            self._vecs[t] = _vec(t, self.ir, self.vlen)
        return self._vecs[t]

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
            # an ordinary op's result latency by its class (LATENCY_KEYS), on the in-order issue clock only
            self.latency = latency_model(self.subtarget) if self.width else {}
            # micro-ops and the vsetvli's stall (issue_model), on the in-order issue clock only
            self.issue = issue_model(self.subtarget) if self.width else {}
            self.ports = self.issue.get("spad_ports")
            self.valu = self.issue.get("valu_slots")
            self.vset_cycles = self.issue.get("vset_cycles")

    @_fact
    def vtype(self, op):
        if op.name in NO_INSTRUCTION or split_groups.same_registers(op):
            return None         # it moves no data: it asks no vector configuration
        vals = [r.type for r in op.results]
        if op.name == "vector.transfer_write":
            vals.append(op.operands[0].type)
        elif op.name == fuse_products.MACC:
            vals = [op.operands[1].type]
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

    def take_slot(self, st, cls, k=1):
        """In-order issue (issue_width stated): `k` micro-ops of class `cls` ("vmem", "valu", or any other) issued
        in turn, each at the clock's cycle or at the first later cycle with a slot of the width left (and, for a
        vector load or store, one of lsq_request_entries; for a vector ALU one, one of the VALU slots: issue_model).
        Returns the cycle the last issues in, st.cyc: a unit gets its instruction then, and a result counts from it. The
        clock is then that cycle plus the share of the width used so far."""
        import math
        lim = self.vmem if cls == "vmem" else self.valu if cls == "valu" else None
        for _ in range(k):
            c = math.floor(st.t + 1e-9)
            if c > st.cyc:
                st.cyc, st.used, st.cls = c, 0, {}
            frac = st.t - st.cyc
            if frac > st.used / self.width + 1e-9:
                # the clock was moved into this cycle by a wait: the slots before it are gone
                st.used, st.cls = math.ceil(frac * self.width - 1e-9), {}
            while st.used >= self.width or (lim and st.cls.get(cls, 0) >= lim):
                st.cyc, st.used, st.cls = st.cyc + 1, 0, {}
            st.used += 1
            st.cls[cls] = st.cls.get(cls, 0) + 1
            st.t = st.cyc + st.used / self.width
        return st.cyc

    def take_port(self, st, load, k):
        """In-order issue with the scratchpad's ports stated (issue_model "spad_ports"): the `k` micro-ops of a
        vector load (`load`) or store issued in turn, each on a slot of the width alone, and served by the
        scratchpad at the first cycle from its issue with a port of its kind and one of both left. Returns the cycle
        the last is served in: a load's value counts from it."""
        loads, stores, both = self.ports
        done = st.cyc
        for _ in range(k):
            c = self.take_slot(st, "op")
            while True:
                n = st.port.get(c, (0, 0))
                if n[0] + n[1] < both and (n[0] < loads if load else n[1] < stores):
                    break
                c += 1
            st.port[c] = (n[0] + 1, n[1]) if load else (n[0], n[1] + 1)
            done = max(done, c)
        if len(st.port) > 256:
            st.port = {c: n for c, n in st.port.items() if c >= st.cyc}
        return done

    def mem_rate(self, load):
        """Vector load (`load`) or store micro-ops a cycle: the scratchpad's ports of that kind where the machine
        states them, else lsq_request_entries."""
        return (self.ports[0] if load else self.ports[1]) if self.ports else self.vmem

    @_fact
    def micro_ops(self, op):
        """The micro-ops an ordinary vector op issues as (gem5's cracking): the registers of its value, or of the
        value a store writes (vtype's); 1 for any other op."""
        vt = self.vec(op.results[0].type) if op.name == fuse_products.MACC else self.vtype(op)
        return vt[1] if vt else 1

    def vset_before(self, op, st):
        """In-order issue: the vsetvli an ordinary op needs (its vtype differs from the clock's), issued before the
        op: one instruction, and its stall (issue_model) -- the op issues vset_cycles after it at the earliest, the op's
        own operand wait counted from there on (the vsetvli waits for none of them)."""
        if self.role(op) or len(op.regions):
            return
        vt = self.vtype(op)
        if vt and not self.vt_holds(op, vt, st.vt):
            if st.vt is not None:
                c_ = self.take_slot(st, "op")
                if self.vset_cycles:
                    self.wait_until(st, c_ + self.vset_cycles)
                st.nvset += 1
            st.vt = vt

    def vt_holds(self, op, vt, cur):
        """Whether the vector configuration `cur` serves op (of configuration vt) with no vsetvli: the same, or -- for
        a vector load or store, whose instruction states its own element width -- the same vl (vt[2]): LLVM's
        RISCVInsertVSETVLI demands of a unit-stride load or store only vl and the SEW/LMUL ratio, which at one vl
        is one (LMUL = vl x SEW / VLEN)."""
        return vt == cur or (cur is not None and op.name in self.VMEM and vt[2] == cur[2])

    def wait_until(self, st, t):
        """The clock waits until `t` (an issue no earlier than it)."""
        if t > st.t + 1e-9:
            st.wait += t - st.t
            st.t = t

    @_fact
    def result_latency(self, op):
        """On the in-order issue clock: the cycles after an ordinary op's issue at which its result is ready (its
        class's latency, LATENCY_KEYS), else None -- a unit op, a pure op or a load (their own delays), an op with no
        result, a class the machine states no latency of (an op that moves no data has none), and the fixed-cost
        clock."""
        if not self.width or not len(op.results) or len(op.regions) or op.name in LOADS:
            return None
        if role_of(op) or pure_role(op):
            return None
        c_ = op_class(op.name, any(self.vec(r.type) for r in op.results))
        return self.latency.get(c_, (None, None))[0] if c_ else None

    @_fact
    def slot_class(self, op):
        """An ordinary op's issue class: a vector load or store, a vector ALU op (a vector result), or another."""
        if op.name in self.VMEM:
            return "vmem"
        return "valu" if any(self.vec(r.type) for r in op.results) else "op"

    @_fact
    def issued_as(self, op):
        """The issue class and the micro-ops of an op's instruction: a unit's takes the vector ALU slots its unit
        states (UNIT_OPTIONAL "slots"), else one slot of the width."""
        unit = role_of(op) or pure_role(op)
        if not unit:
            return self.slot_class(op), self.micro_ops(op)
        slots = UNITS[unit[0]]["slots"]
        key = next((slots[e] for e in slots if any(i.within(e) for i in instructions_of(op))), None)
        k = self.ctx.key(key, 0) * self.ctx.register_group([*op.results, *op.operands][0]) if key else 0
        return ("valu", k) if k else ("unit", 1)

    def cost(self, op):
        if self.width:
            # its issue alone: its micro-ops at the rate its class issues them (take_slot)
            if self.no_instruction(op):
                return 0.0
            if len(op.regions):
                return 1.0 / self.width
            cls, k = self.issued_as(op)
            lim = self.mem_rate(op.name in LOADS) if cls == "vmem" else self.valu if cls == "valu" else None
            return k / min(self.width, lim or self.width)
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
            for res in (*out["delta"], *out["limit"]):
                if res not in known:
                    raise ValueError("generic_sched: unit %r: the step of %s names the resource %r, which the unit "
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
        return out + [((unit, ("port", p)), 1.0, a) for p, a in stp["beside"].items() if a]

    def asked_rates(self, unit, stp):
        """[(key in State.rate, capacity a cycle)] that must have capacity left for the op to issue: what it takes, the
        ports it only waits for, and the unit's own port (an interval with no port, which holds the whole unit)."""
        return ([(k, c) for k, c, _ in self.held_rates(unit, stp)]
                + [((unit, ("port", p)), 1.0) for p, a in stp["beside"].items() if not a] + [((unit, ("port", None)), 1.0)])

    def room(self, unit, stp, st, t):
        """The earliest time >= t at which the op whose Step is `stp` can issue on its unit's rates: each it takes
        has capacity left in its cycle, and the unit's own port (an interval with no port, which holds the whole
        unit) too."""
        from .capacity import rate_room
        for k, c in self.asked_rates(unit, stp):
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
                for _ in range(self.u.trip_count(o) or 1):
                    before = (dict(states), dict(held) if held is not None else None)
                    for region in o.regions:
                        for b in region.blocks:
                            self.run_unit_ops([x.operation for x in b.operations], states, held)
                    if before == (states, held):
                        break
                continue
            r = self.role(o)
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
    def advance(self, op, st, pops=None, paired=False, after=None):
        """The clock (and the units' running state) over one op issued now. A push: `pops` None -- code whose
        pushes and pops this pass has not paired (a kept loop, a later trip, an order it only times) -- its Step's
        `made` results enter the unit's ready FIFO; else the `pops` schedule() states: the results no pop of its
        block takes. When its results are ready is stated (push_ready). A pop waits for
        the head of that FIFO: unpaired, for its Step's `takes` entries; paired (schedule), for one when its Step
        takes any -- unless schedule() names the push it takes from: `after`, that push's push_ready, is then what
        it waits for (a unit of several queues gives each pop its own push's result, whichever push came first:
        the FIFO's head is the oldest result of the unit, not of the pop's queue). A sync op (and, below, a pure
        op) issues once its unit's interval since the unit's last op is
        over, and states when its result register is ready (result_ready: issue + its Step's delay).
        A unit op takes the rates its Step uses (an interval: its port, a rate of capacity one: capacity.py,
        State.rate)."""
        role = self.role(op)
        if role:
            unit, kind, _ = role
            stp = self.step(op, role, self.ustate[unit] if unit in self.ustate else self.start_state(unit))
            self.ustate[unit] = stp["state"]
            if self._dumping is not None:
                self._dumping["clk"] = self.clk_facts(unit, stp)
            # what the units hold is one running state over the whole function, in the order it will run
            for u_, h_, d_ in self.deltas(role, stp):
                self.unit_now[(u_, h_)] = self.unit_now.get((u_, h_), 0) + d_
            self.unit_free(unit, st, stp)
            if kind == "push":
                at = st.t
                if self.width:
                    at = self.take_slot(st, *self.issued_as(op))
                else:
                    st.t += self.core["push"]
                base = st.t
                end = self.take_rates(unit, stp, st, at)
                ready = max(base + stp["delay"], end)
                self.push_ready = ready
                n = stp["made"] if pops is None else pops
                if n:
                    st.fifo.setdefault(unit, []).extend([ready] * n)
                if self._dumping is not None:
                    self._dumping["push"] = (n, stp["delay"])
            elif kind == "sync":
                at = st.t
                if self.width:
                    at = self.take_slot(st, *self.issued_as(op))
                else:
                    st.t += self.core["sync"]
                end = self.take_rates(unit, stp, st, at)
                self.result_ready = max(at + stp["delay"], end)
                if self._dumping is not None:
                    self._dumping["sync"] = (stp["delay"], stp["interval"])
            else:
                k = (1 if stp["takes"] else 0) if paired else stp["takes"]
                ready = st.t
                if k and after is not None:
                    # the push it takes from is known: its result, no entry of the FIFO
                    k, ready = 0, max(ready, after)
                    if self._dumping is not None:
                        self._dumping["from"] = True    # schedule() states which push (dump_block)
                if self._dumping is not None:
                    self._dumping["pop"] = k
                q = st.fifo.get(unit)
                for _ in range(k):
                    if q:
                        ready = max(ready, q.pop(0))
                if ready > st.t:
                    st.wait += ready - st.t
                    st.t = ready
                self.unit_free(unit, st, stp)
                at = st.t
                if self.width:
                    at = self.take_slot(st, *self.issued_as(op))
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
        if self.width:
            self.vset_before(op, st)        # (none left when the placement issued it before the op's wait)
        elif vt and vt != st.vt:
            if st.vt is not None:
                st.t += self.vset_loop if st.loop else self.vset
                st.nvset += 1
            st.vt = vt
        pr = self.pure(op)
        stp = self.alone(op, pr) if pr else None
        if pr:
            if self._dumping is not None:
                self._dumping["clk"] = self.clk_facts(pr[0], stp)
            self.unit_free(pr[0], st, stp)
        if self.width:
            if self.no_instruction(op):
                st.last = st.t
            else:
                # its micro-ops in turn; its result (a load's value, its class's or its unit's delay) counts from
                # the last
                cls, k = self.issued_as(op)
                if cls == "vmem" and self.ports:
                    served = self.take_port(st, op.name in LOADS, k)
                    st.last = served if op.name in LOADS else st.cyc
                else:
                    st.last = self.take_slot(st, cls, k)
        else:
            st.last = st.t
            st.t += self.cost(op)
        if pr:
            # a pure op: an ordinary op of the core's clock, its result ready its Step's delay after its issue (and
            # no earlier than it has taken its rates)
            end = self.take_rates(pr[0], stp, st, st.last)
            self.result_ready = max(st.last + stp["delay"], end)
        ar = async_role(op)
        if ar:
            stp = self.alone(op, ar)
            if self._dumping is not None:
                self._dumping["clk"] = self.clk_facts(ar[0], stp, waits=False)
            self.result_ready = self.take_rates(ar[0], stp, st, st.last) + stp["delay"]

    def clk_facts(self, unit, stp, waits=True):
        """What the in-order issue clock reads of a unit, pure or async op's Step (dumped): its delay, the rates it waits for (room: none for an async op) and those it takes
        (held: key, capacity, amount, a `use` or not)."""
        held = self.held_rates(unit, stp)
        room = self.asked_rates(unit, stp) if waits else []
        out = {"delay": stp["delay"], "room": [[repr(k), c] for k, c in room],
               "held": [[repr(k), c, a, bool(stp["use"].get(k[1]))] for k, c, a in held]}
        if not waits:
            out["async"] = True
        return out

    def async_times(self, op):
        """(an async op's unit, the cycles it takes of the unit's rates, its delay from their end to its dependents)."""
        r = async_role(op)
        stp = self.alone(op, r)
        return r[0], max([a / c for _, c, a in self.held_rates(r[0], stp)] + [0.0]), stp["delay"]

    def unit_free(self, unit, st, stp):
        """Wait until `unit` can take the op whose Step is `stp`: each rate it takes (its `use`, its interval's port)
        and the unit's own port have capacity left (Sched.room)."""
        free = self.room(unit, stp, st, st.t)
        if free > st.t:
            st.wait += free - st.t
            st.t = free

    def block(self, block, st):
        ops = [o.operation for o in block.operations]
        if self.policy != "program" and block not in self.done_blocks and any(self.drives_unit(o) for o in ops):
            self.done_blocks.add(block)
            self.text_orders.append((block, list(ops)))
            self.schedule(block, st)
            return
        for o in ops:
            self.advance(o, st)

    # ---- unrolling ----------------------------------------------------------------------------
    def unrolled_ops(self, loop):
        """The ops `loop` holds unrolled whole (UNROLL_MAX), 0 when its trips are not known. One that carries a sum
        through a unit counts at the widest group: lower_math.carried_lmul gives it more trips for the same elements,
        each on what the vector ALU takes in a cycle."""
        ops, widest = self.u.walk(loop), self.max_group
        carried = max((self.group_regs((self.vec(r.type) or (0, 0))[1]) for r in loop.results), default=0)
        narrowed = carried == split_groups.arithmetic_group(self.issue) and any(role_of(o) for o in ops)
        return (self.u.trip_count(loop) or 0) * len(ops) * (carried if narrowed else widest) // widest

    def unroll_all(self, module):
        """Every constant-trip affine.for of a function that drives a unit, whose ops are the block's then, placed
        with the rest instead of standing as one region in it -- innermost first, replaced by its trips: one that
        holds a unit's instruction (a conversion pack_conversions gives a unit is one), and one that holds none when
        all its ops touch is buffers they name (order.py): one that signals or waits on a semaphore or records a
        runtime attribute stays, as the loops of the kernel's transfers do
        (schedule_unit_instructions._open_single_trips). An innermost one too long for that is unrolled in part."""
        u = self.u
        n = 0

        def unit(x):
            return role_of(x) or pure_of(x) or pack_conversions.is_converted(x, PURE)

        def plain(o):
            t = self.effects.touches(o)
            return t.unknown is None and not t.keyed

        def fits(o):
            return 0 < self.unrolled_ops(o) <= self.UNROLL_MAX

        def opens(o):
            return not self.is_kept(o) and (any(unit(x) for x in u.walk(o)) or plain(o))

        def loops():
            return [o for f in driven for o in u.walk(f) if o.name == "affine.for"]
        driven = [f for f in u.walk(module.operation) if f.name == "func.func" and any(unit(x) for x in u.walk(f))]
        while True:
            inner, around = [], set()       # around: the ops a loop of `inner` is under
            for o in reversed(loops()):
                if o in around or not fits(o) or not opens(o):
                    continue
                inner.append(o)
                up = o.parent
                while up.name != "func.func":
                    around.add(getattr(up, "operation", up))
                    up = up.parent
            if not inner:
                innermost = [o for o in loops() if not any(x.name == "affine.for" for x in u.walk(o) if x != o)]
                return n + sum(self.unroll_in_part(o) for o in innermost if opens(o))
            for loop in reversed(inner):
                self.unroll(loop)
                n += 1

    # ---- software pipelining that keeps the loop -----------------------------------------------
    KEPT = "pytorchsim.unit_pipelined"

    def is_kept(self, o):
        return o.name == "affine.for" and self.KEPT in o.attributes

    def pipeline_all(self, module):
        """Innermost constant-trip loops that drive one unit and change vtype in their body:
        retimed in place -- the pop side of iteration i runs in iteration i + L -- and kept as loops."""
        u = self.u
        done = 0
        self._retimed, self._entered = module, None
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

    # ---- what a loop transformation may assume of an op: what it touches (order.py), nothing else ------------
    def body_touches(self, ops):
        """(the Touch of every op of a loop body, None) or (None, the reason the loop cannot be transformed)."""
        touch = self.effects.settled(ops)
        unknown = sorted({"%s (%s)" % (op_key(o), t.unknown) for o, t in zip(ops, touch) if t.unknown is not None})
        if unknown:
            return None, "the body holds op(s) whose effects are not known: %s" % ", ".join(unknown[:6])
        return touch, None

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
          both fresh (a global, or an allocation the op making it states);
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
        from .....support.tts_access import is_buffer
        args = list(root.owner.arguments)
        return [a for a in args if is_buffer(a.type)].index(root)

    def retime_refusal(self, ops, touch, late, needed, carried=False):
        """Why a loop body split into an early (push) side and a late (pop) side may not be retimed; None when it
        may. The one check of pipelining and carrying of what the ops touch besides their units (`touch`: the units'
        part is retime_breaks').
        `needed`: the early ops the late side reads, which run AGAIN (as copies) when the late side runs.
        Pipelining: the late side of a trip runs after the early side of LATER trips. How accesses
          of different trips lie is not analysed, so buffers are compared whole (by root).
        Carrying (`carried`): the late side only moves behind the rest of its own trip's early side. That order is
          the block's graph's (the late side is closed under it); what is left to check is a copy: it reads again
          after the early ops that followed the original in the trip, so none of those may conflict with it, asked of
          the two ops themselves (order.Effects.conflict) -- a write the graph orders behind the read through a third
          op has no edge of its own."""
        def names(t, writes):
            return sorted({str(a.root)[:60].replace("\n", " ") for a in t.mem if a.writes == writes})
        early = [i for i in range(len(ops)) if i not in late]
        conflict = self.effects.conflict
        first, second = merged([touch[i] for i in early]), merged([touch[i] for i in sorted(late)])
        if not carried and conflict(first, second, ranges=False):
            return ("the push side and the pop side share a buffer one of them writes, or a semaphore or record "
                    "[push reads %s | pop writes %s | pop reads %s]" % (
                        names(first, False)[:3], names(second, True)[:3], names(second, False)[:3]))
        for i in sorted(needed):
            t = touch[i]
            if t.keyed or any(a.writes for a in t.mem):
                return ("the pop side reads %s of the push side, which cannot run twice (it writes, or changes a "
                        "unit's state, a semaphore or a record)" % op_key(ops[i]))
            if not t.mem:
                continue
            if not carried:
                if conflict(t, first, ranges=False):
                    return ("the pop side reads %s of the push side again in a later trip, from a buffer the push side "
                            "writes (%s)" % (op_key(ops[i]), names(t, False)[:2]))
                continue
            for j in early:
                if j > i and conflict(t, touch[j]):
                    return ("the pop side reads %s (op %d) of the push side again at the next trip's start, after %s (op %d) "
                            "of its own trip, which may write what it reads (%s)" % (
                                op_key(ops[i]), i, op_key(ops[j]), j, names(t, False)[:2]))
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

    def entered_with(self, body):
        """({(unit, resource): the most held}, the units' states) as the loop of `body` is entered, from the walk of the
        module's program order. Read once a stage, when a plan first asks: a retimed loop leaves the units as it did,
        so what the other loops are entered with stays."""
        if self._entered is None:
            entries, self.entry_sm, self.bind_seen = {}, {}, None
            self.verify(self._retimed, entries)
            self._entered = {b: (most, self.entry_sm[b][0]) for b, (_, most) in entries.items()}
        return self._entered[body]

    def fits(self, body, ops, order):
        """Whether the units hold what `order` ([(trip, op index)], as retime_breaks takes it) puts in them, from what
        they hold as the loop is entered: the code ahead of a loop may have filled them already (a matrix product's
        first inputs go in before its loop)."""
        most, states = self.entered_with(body)
        held, states = dict(most), dict(states)
        for _, i in order:
            r = role_of(ops[i])
            if not r:
                continue
            u_ = r[0]
            stp = self.step(ops[i], r, states[u_] if u_ in states else self.start_state(u_))
            states[u_] = stp["state"]
            for _, h_, d_ in self.deltas(r, stp):
                held[(u_, h_)] = held.get((u_, h_), 0) + d_
                if d_ > 0 and held[(u_, h_)] > self.budget(u_, h_) + 1e-9:
                    return False
        return True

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
        too_big = self.unrolled_ops(loop) > self.UNROLL_MAX
        from . import critical
        if (not too_big and self.policy == "critical"
                and critical.settings(self.subtarget.critical_scheduler)["unit_loops_unrolled"]):
            return "skip: unit_loops_unrolled (unrolled instead)"
        if len(vts) < 2 and not too_big:
            return "skip: one vtype (unrolled instead)"
        # a small loop already one behind: worth keeping only if its body changes vtype (unrolled, every change is
        # paid in full) and it runs long enough for the steady trips to outweigh the unrolled head and tail
        if not push_first and not too_big:
            return "skip: pop-first and small (unrolled instead)"
        touch, why = self.body_touches(ops)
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
            written = {a.root for i in range(len(ops)) if inb[i] for a in touch[i].mem if a.writes}
            more = [i for i in range(len(ops)) if not inb[i] and touch[i].mem
                    and all(not a.writes for a in touch[i].mem) and any(a.root in written for a in touch[i].mem)]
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
        why = self.retime_refusal(ops, touch, late, needed)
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
        # the unit ops as the pipelined code issues them: prologue, steady trips (the pop side lag behind), epilogue;
        # the lag as far as the unit holds them beside what is in it already
        while True:
            sim = min(trips, lag + 4)
            order = [(t_, i) for t_ in range(lag) for i in range(len(ops)) if not inb[i]]
            order += [(t_ - lag if inb[i] else t_, i) for t_ in range(lag, sim) for i in range(len(ops))]
            order += [(t_, i) for t_ in range(sim - lag, sim) for i in range(len(ops)) if inb[i]]
            if self.fits(body, ops, order):
                break
            lag -= 1
            if lag < 1:
                return "skip: the unit cannot hold another iteration beside what it holds as the loop is entered"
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
        self._retimed, self._entered = module, None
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
        touch, why = self.body_touches(ops)
        if why:
            return "carry skip: " + why
        # B_late: the last k groups' pops and every op that must stay after one of them.
        # The units' own order is retime_breaks', on their state machines: the graph leaves it out.
        g = graph(self.effects, ops, entry=False)
        n, preds = len(ops), g.preds
        succs = [[] for _ in range(n)]
        for i in range(n):
            for p_ in preds[i]:
                succs[p_].append(i)
        # the unit ops as the carried code issues them: the first trip's early part, then per trip the late part of
        # the trip before and its own early part, then the last trip's late part; as many groups late as the unit
        # holds beside what is in it already
        sim = min(trips, 4)
        while True:
            late, stack = set(), list(pops[-k * q:])
            while stack:
                x = stack.pop()
                if x not in late:
                    late.add(x)
                    stack.extend(succs[x])
            order = [(0, i) for i in range(n) if i not in late]
            for t_ in range(1, sim):
                order += [(t_ - 1, i) for i in sorted(late)] + [(t_, i) for i in range(n) if i not in late]
            order += [(sim - 1, i) for i in sorted(late)]
            if self.fits(body, ops, order):
                break
            k -= 1
            if k < 1:
                return "carry skip: the unit cannot hold a late group beside what it holds as the loop is entered"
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
        why = self.retime_refusal(ops, touch, late, needed, carried=True)
        if why:
            return "carry skip: " + why
        nxt = self.op_after(loop)
        if nxt is None:
            return "carry skip: nothing follows the loop in its block (no place for the last trip's late part)"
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
                    trips = u.trip_count(o) or 1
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
                r = self.role(o)
                if not r:
                    continue
                u_ = r[0]
                stp = self.step(o, r, states[u_] if u_ in states else self.start_state(u_))

                def where():
                    return "%s (op %d of %d in %s)" % (op_key(o), i, len(ops), " > ".join(path) or "the function body")
                if stp["fault"] and not any(b_.kind == Problem.FAULT for b_ in bad):
                    bad.append(Problem(Problem.FAULT, "unit %s cannot take %s: %s" % (u_, where(), stp["fault"])))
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
                                                                           self.budget(u_, h_), where())))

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

    def out_of_order(self):
        """[the first Problem] of the placed blocks against their order graphs: an op ahead of one it depends on."""
        for block, ops, g in self.graphs:
            at = native().positions(ops)
            for i, preds in enumerate(g.preds):
                for j in preds:
                    if at[j] > at[i]:
                        return [Problem(Problem.ORDER, "%s (op %d) stands ahead of %s (op %d), which it depends on" % (
                            op_key(ops[i]), i, op_key(ops[j]), j))]
        return []

    def conflicts_in_flight(self):
        """In words, each op the placed code puts between a transfer and its wait that conflicts with the transfer
        (order.in_flight_conflicts). Reported, not refused: a program may arrive with one."""
        out = []
        for block, ops, g in self.graphs:
            at = native().positions(ops)
            out += ["%s (op %d) between %s (op %d) and its wait (op %d)" % (
                op_key(ops[x]), x, op_key(ops[j]), j, g.taken[j])
                for j, x in in_flight_conflicts(self.effects, g, sorted(range(len(ops)), key=at.__getitem__))]
        return out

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

    def undeclared(self, op):
        """Whether `op` is a unit op no unit of this run declares. check_declared has refused every one that clashes
        with a declaration before any placement."""
        return self.sms._is_vcix(op) and self.declared(op) is None

    def opaque(self, op):
        """Whether `op` is opaque (OPAQUE_DOC): undeclared, and its effects not known."""
        return self.undeclared(op) and self.effects.whole(op).unknown is not None

    def holds_opaque(self, op):
        """Whether `op` is opaque or a region op that holds one."""
        return self.opaque(op) or (len(op.regions) > 0 and any(self.opaque(x) for x in self.u.walk(op)))

    def check_declared(self, module):
        """Every unit op is declared -- with state (ROLES: a push / pop / sync) or pure (PURE) -- or undeclared (an
        ordinary op by the effects it states, or opaque: OPAQUE_DOC), unless it clashes with a declaration (clash:
        refused, Reason.UNIT_SCHEDULE). A pure op's Step (in the unit's starting state) must not fault, nor change the
        state. Returns the opaque ops met, by name (op_key) -> {"encoding": its instructions (instructions_of),
        "count": how many in the module as it stands (before unrolling)}."""
        accel = self.subtarget.accel
        opaque = {}
        for o in self.u.walk(module.operation):
            r = role_of(o) or pure_role(o)
            if not r and not self.undeclared(o):
                continue
            if not r:
                why = clash(o)
                if why:
                    raise Refused("generic_sched: a declaration clash, not an undeclared op: " + why)
                if not self.opaque(o):
                    continue
                k = op_key(o)
                if k not in opaque:
                    opaque[k] = {"encoding": ", ".join(str(i_) for i_ in instructions_of(o)) or "None", "count": 0}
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
                # a counter's offset (an affine.apply of constants) is a constant index too: what reads it is an
                # access at constant indices (affine_access)
                for o in ops:
                    new = m[o.results[0]].owner if o.name == "affine.apply" else None
                    at = [u.const_int(v) for v in new.operands] if new is not None else [None]
                    if None not in at:
                        amap = ir.AffineMapAttr(new.attributes["map"]).value
                        n = self.affine_eval(amap.results[0], at[:amap.n_dims], at[amap.n_dims:])
                        if n is not None:
                            new = getattr(new, "operation", new)
                            m[o.results[0]] = u.const_index(n)
                            getattr(m[o.results[0]].owner, "operation", m[o.results[0]].owner).move_before(new)
                            new.results[0].replace_all_uses_with(m[o.results[0]])
                            new.erase()
                values = [m.get(v, v) for v in yielded]
        for r, f in zip(loop.results, values):
            r.replace_all_uses_with(f)
        loop.erase()

    def unroll_in_part(self, loop):
        """`loop` with as many of its trips in one as UNROLL_MAX allows, a divisor of them all; whether that is more than
        one."""
        ir, u = self.ir, self.u
        trips, held = u.trip_count(loop) or 0, self.unrolled_ops(loop)
        factor = max((f for f in range(2, trips) if trips % f == 0 and held * f <= self.UNROLL_MAX * trips), default=1)
        body, step = loop.regions[0].blocks[0], u.loop_bounds(loop)[2]
        *ops, term = [o.operation for o in body.operations]
        iv, carried = body.arguments[0], list(body.arguments[1:])
        yielded = values = list(term.operands)
        ip = ir.InsertionPoint(term)
        with ip, loop.location:
            for k in range(1, factor):
                later = ir.AffineMap.get(1, 0, [ir.AffineExpr.get_dim(0) + k * step])
                at = ir.Operation.create("affine.apply", results=[ir.IndexType.get()], operands=[iv],
                                         attributes={"map": ir.AffineMapAttr.get(later)}).results[0]
                m = {iv: at, **dict(zip(carried, values))}
                u.clone_ops(ops, m, ip)
                values = [m.get(v, v) for v in yielded]
        for i, v in enumerate(values):
            term.operands[i] = v
        loop.attributes["step"] = ir.IntegerAttr.get(ir.IndexType.get(), step * factor)
        return factor > 1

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
        """(buffer, constant indices, length, writes) of an affine load or store, of an element or a vector, whose
        indices are all constants (as they are once its loops are unrolled); None otherwise."""
        ir = self.ir
        if op.name in ("affine.vector_load", "affine.load"):
            base, rest, vec, writes = op.operands[0], list(op.operands)[1:], op.results[0].type, False
        elif op.name in ("affine.vector_store", "affine.store"):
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
            shape = ir.VectorType(vec).shape if isinstance(vec, ir.VectorType) else [1]
            if isinstance(vec, ir.VectorType) and ir.VectorType(vec).scalable:
                return None     # its length is its registers'
        except (KeyError, IndexError, ValueError, TypeError):
            return None         # not an access this reads
        if any(i is None for i in idx) or len(shape) != 1:
            return None
        return base, idx, shape[0], writes

    def unknown_trips(self, op):
        """The units `op`, a region op, drives in a loop whose trips are not a constant, or under a region op that is no
        counted loop: the walk of the unit's state (run_unit_ops) takes such an op as one trip."""
        out = set()
        for x in [op] + self.u.walk(op):
            if len(x.regions) and self.u.trip_count(x) is None:
                out.update(role_of(y)[0] for y in self.u.walk(x) if role_of(y))
        return out

    def moved_by(self, op, before, start):
        """The units whose state behind `op`, a region op behind the ops `before` of a block entered with the unit
        states `start`, depends on how often its regions run: all but those each region leaves as it finds them."""
        found, out = dict(start), set()
        self.run_unit_ops(before, found)
        for region in op.regions:
            left, held = dict(found), {}
            for o in (o.operation for b in region.blocks for o in b.operations):
                if len(o.regions):
                    out |= self.unknown_trips(o)
                self.run_unit_ops([o], left, held)
            out |= {u_ for u_, s_ in left.items() if s_ != (found[u_] if u_ in found else self.start_state(u_))}
            out |= {u_ for (u_, _), v_ in held.items() if abs(v_) > 1e-9}
        return out

    def unit_edges(self, role, steps, producer_of):
        """f(i): the ops of the block that op i stays behind by what its unit's Steps (`steps`, program order's) say
        beyond the cells; asked for each op in program order (order.graph):
          a pop     the last push it takes from (`producer_of`: with the cells' order it is behind every one);
          an op that adds to a resource     the unit's ops before it whose Step limits the resource;
          an op that holds a port of its unit (its Step's interval)     the unit's last op of its role that holds it.
                    The cells already order the two, through ops of other ports, which wait for nothing: the wait is
                    an edge of its own (OrderBlock.cpp buildGraph gives it the interval)."""
        limits, ports = {}, {}

        def behind(i):
            r = role.get(i)
            if not r:
                return ()
            out, step, mine = [], steps[i], set(self.cells(r[0], r[1]))
            for res, d in step["delta"].items():
                if d > 0:
                    out += [j for j, _ in limits.get((r[0], res), ())]
            for res in step["limit"]:
                # those that share a cell with this one are ordered before it: it stands for them
                before = limits.get((r[0], res), [])
                limits[(r[0], res)] = [(j, c_) for j, c_ in before if not c_ & mine] + [(i, mine)]
            if i in producer_of:
                out.append(producer_of[i])
            for port, held in [(step["port"], step["interval"])] * bool(step["interval"]) + list(step["beside"].items()):
                key = (r[0], r[1], port)
                if key in ports:
                    out.append(ports[key])
                if held:
                    ports[key] = i
            return out
        return behind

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

    def pair(self, ops, role, walks, exact):
        """Push/pop pairing of one block from the units' state machines: the block's unit ops issued in
        program order, from each state the block is entered with (`walks`: program_order's Steps of each); the Steps of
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
        for steps in walks:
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
    def schedule(self, block, st):
        ir, sms = self.ir, self.sms
        ops = [o.operation for o in block.operations]
        term = ops.pop() if ops and ops[-1].has_trait(ir.IsTerminatorTrait) else None
        import time
        tick = time.perf_counter()
        n = len(ops)
        unit_ops = [i for i in range(n) if not len(ops[i].regions) and self.drives_unit(ops[i])]
        role = {i: role_of(ops[i]) for i in unit_ops}
        # Program order from the state the block is first entered in, by the walk of the function (by the clock, which
        # takes a kernel's loop as one trip, where no walk knows the block): each unit op's Step -- what it adds /
        # takes (amt), the results it makes, its bind (kept by every order below).
        entry_min, entry_max = self.entries.get(block, (None, None))
        starts = self.entry_sm.get(block) if entry_min is not None else None
        first = dict(starts[0] if starts else self.ustate)
        ref, _ = self.program_order(ops, first)
        refs = [(first, ref)]       # program order's Steps from each state the block is entered in, the first one first
        amt = {i: self.deltas(role[i], ref[i]) for i in ref}
        made = {i: ref[i]["made"] for i in ref}
        for i in unit_ops:
            if role[i] and role[i][1] == "push":
                role[i] = (role[i][0], "push", bool(ref[i]["parts"]))
        if starts:
            refs += [(st_, self.program_order(ops, st_)[0]) for st_ in starts if st_ != first]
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
            starts = [first]
        # Which push a pop's results come from, from the state machines over EVERY state the block is
        # entered with (entry_states walked the function), not from where ops stand.
        walks = [next(steps for s_, steps in refs if s_ == st_) for st_ in starts]
        producer_of, pops_of, unpopped = self.pair(ops, role, walks, exact=entry_min is not None)
        tick = self.clock("block: units in program order", tick)
        # A unit one of the block's region ops drives an unknown number of times: its state behind that op is not
        # known, so its ops keep program order in the whole block -- unless the op leaves the unit as it finds it,
        # from every state the block is entered with: how often it ran then does not show.
        self.serial = frozenset(u_ for i, o in enumerate(ops) if len(o.regions) and self.unknown_trips(o)
                                for u_ in (self.unknown_trips(o) if entry_min is None else
                                           set().union(*(self.moved_by(o, ops[:i], s_) for s_ in starts))))
        entry = self.is_entry(block)
        g = graph(self.effects, ops, entry, self.unit_edges(role, ref, producer_of))
        self.graphs.append((block, ops, g))
        preds, reads = g.preds, g.reads
        for t in g.touch:
            if t.unknown is not None:
                self.unknown_met[t.unknown] = self.unknown_met.get(t.unknown, 0) + 1
        # what an op waits for: the results it reads and the transfers it completes (order.py)
        asyn = [async_role(o) is not None for o in ops]
        needs = [list(reads[i]) + sorted(j for j in g.completes[i] if j not in reads[i]) for i in range(n)]
        tick = self.clock("block: dependencies", tick)
        users = [[] for _ in range(n)]
        for i in range(n):
            for p in reads[i]:
                users[p].append(i)
        term_vals = set(term.operands) if term is not None else set()
        escapes = [any(r in term_vals for r in ops[i].results) for i in range(n)]
        regs = [self.regs(o) for o in ops]
        rlat = [self.result_latency(o) for o in ops]      # an ordinary op's result latency (in-order issue clock)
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
        # the order is critical.py's two stages: no cycle-by-cycle placement, no register cap, no comparison of
        # the order with program order on the clock.
        return self.place_critical(block, st, ops, term, dict(
            graph=g, entry=entry, serial=self.serial, holdings=self.holdings(block, g), preds=preds, reads=reads,
            role=role, ref=ref, amt=amt, made=made, producer_of=producer_of,
            unpopped=unpopped, refs=refs, entry_max=entry_max, regs=regs, escapes=escapes, users=users,
            asyn=asyn, needs=needs, rlat=rlat, prog_peak=prog_peak, unit_ops=unit_ops, tick=tick))

    def is_entry(self, block):
        """Whether `block` is the first of its function: it runs once, before every other."""
        f = getattr(block.owner, "operation", block.owner)
        return f.name == "func.func" and f.regions[0].blocks[0] == block

    def holdings(self, block, g):
        """What the block's order holds of a finite pool (critical.FIELDS lives, pools, amounts), the scratchpad: a
        buffer from the first op that touches it to the last, as materialize_scratchpad_buffers shares globals --
        among the buffers of one type -- against the bytes a kernel may claim (Subtarget.spad_budget). Of a function's
        entry block alone: what a loop's body holds is not counted, a buffer its trip makes (bank_layout.MADE_IN_LOOP)
        included; a kernel its order takes over the budget is refused at codegen."""
        if not self.is_entry(block):
            return {"lives": [], "pools": {}, "amounts": {}}
        from .....support.bank_layout import bytes_per_lane, in_scratchpad
        spans, lives, amounts = {}, [], {}
        for i, mem in enumerate(g.mem):
            if g.touch[i].life is None:
                for root in {a.root for a in mem}:
                    spans.setdefault(root, []).append(i)
        spad = {root for root in spans if isinstance(root, self.ir.Value) and in_scratchpad(root.type)}
        for root, at in spans.items():
            if root in spad and self.is_allocation(root):
                kind = str(root.type)
                amounts[("scratchpad", kind)] = bytes_per_lane(root.type)
                lives.append(("scratchpad", kind, at))
        return {"lives": lives, "amounts": amounts, "pools": {"scratchpad": self.subtarget.spad_budget}}

    # ---- the placement generic-critical (critical.py) -----------------------------------------------------------
    # The most times a block is ordered again for what the walk of its unit ops found (unit_walk_edges): an
    # implementation limit. Every round adds an edge of program order, so the rounds end; a round holds a unit
    # to program order from the op it found on, so a unit asks for about as many rounds as it has stretches the
    # order mixed otherwise, not one an op. A block that needs more keeps program order and says so.
    CRITICAL_ROUNDS = 64

    @_fact
    def modelled(self, o):
        """What critical_model takes from an op's form alone: whether it has regions, is no instruction, is a constant if
        it touches nothing and is none; its class, micro-ops and load-to-use as an ordinary op; and the fields of
        critical.FIELDS that are the form's."""
        from .....support.tts_access import is_buffer
        types = [x.type for x in o.results]
        vt, load, c_ = self.vtype(o), o.name in LOADS, self.slot_class(o)
        return (len(o.regions) > 0, self.no_instruction(o), not len(o.operands) and not any(map(is_buffer, types)),
                (("load" if load else "store") if c_ == "vmem" else c_), self.micro_ops(o), load,
                {"vt": tuple(vt) if vt else None, "load": load, "store": o.name in self.VMEM and not load,
                 "mask": any((self.vec(x) or (0,))[0] == 1 for x in types), "result": len(types) > 0,
                 "assoc": ACCUMULATES.get(o.name) or (SCALAR_ACCUMULATES.get(o.name) if not vt else None)})

    def critical_model(self, ops, st, f, holds):
        """The block as critical.py reads it (critical.FIELDS): every fact from the dependences schedule() made
        (`f`), the issue model and the units' declarations -- their Steps in program order (`f["ref"]`), their rates,
        their `ordering`. No unit is named here."""
        import math
        n = len(ops)
        role, ref, amt, g = f["role"], f["ref"], f["amt"], f["graph"]

        def ceil(x):
            return int(math.ceil(float(x) - 1e-9))

        def use_cycles(unit, stp):
            # the cycles an op takes the rates it uses for (advance: its result no earlier than the end of them)
            return max([ceil(a / self.rates(unit)[k]) for k, a in stp["use"].items() if a] + [0])
        m = {k: [None] * n for k in ("kind", "region", "span_cycles", "preds", "reads", "noinst", "const", "cls",
                                     "mops", "lat", "role", "asyn", "async_lat", "push_delay", "holds", "room",
                                     "ahead", "boundary", "completes", "cells", "life", "settles", "regs_as_operand", "stands",
                                     "producer", "amt", "regs", "escapes", "vt", "load", "store", "mask", "vector",
                                     "result", "assoc")}
        for i, o in enumerate(ops):
            r = role.get(i)
            pr = self.pure(o) if not r else None
            ar = f["asyn"][i]
            region, noinst, bare, ordinary, micro_ops, load, fields = self.modelled(o)
            t = g.touch[i]
            # a barrier issues nothing, but what it waits for has a time: it is a node of the order, of no slot
            settles = noinst and i in g.barriers
            stp = ref[i] if r else self.alone(o, pr) if pr else None
            unit = r[0] if r else pr[0] if pr else None
            cls, lat, k = None, 0, 1
            if noinst or region:
                pass
            elif stp is not None:
                cls, k = self.issued_as(o)
                lat = 0 if (r and r[1] == "push") else max(ceil(stp["delay"]), use_cycles(unit, stp))
            elif ar:
                cls = "op"
            else:
                cls, k = ordinary, micro_ops
                lat = ceil(self.lul or 0) if load else int(f["rlat"][i] or 0)
            # a region op is a boundary of the order and gets no virtual cycle (OrderBlock.cpp): no duration
            # is asked of the clock for it
            span = 0
            held = self.held_rates(unit, stp) if stp is not None else []
            m["kind"][i], m["boundary"][i] = g.kind(i), region or t.unknown is not None
            m["settles"][i], m["life"][i] = settles, t.life
            m["completes"][i] = sorted(g.completes[i])
            m["cells"][i] = [(u_, c_) for (_, u_), c_, _ in (k_ for k_ in t.keyed if k_[0][0] == UNIT)
                             if c_ is not None]
            m["region"][i], m["span_cycles"][i] = region, span
            m["preds"][i], m["reads"][i] = sorted(f["preds"][i]), sorted(set(f["reads"][i]))
            # an op that is no instruction, has no operand, touches nothing and makes no buffer is a constant: made
            # again at each use
            m["noinst"][i] = noinst and not settles
            m["const"][i] = noinst and bare and t.nothing and t.life is None
            m["cls"][i], m["mops"][i], m["lat"][i] = cls, k, lat
            m["role"][i], m["asyn"][i] = (r[0], r[1]) if r else None, ar
            m["async_lat"][i] = ceil(sum(self.async_times(o)[1:])) if ar else 0
            m["push_delay"][i] = max(ceil(stp["delay"]), use_cycles(unit, stp)) if (r and r[1] == "push") else 0
            m["holds"][i] = [(k_, c_, a_) for k_, c_, a_ in held]
            m["ahead"][i] = int(stp["ahead"]) if (r and stp["interval"]) else 0
            m["room"][i] = [] if stp is None else self.asked_rates(unit, stp)
            m["producer"][i] = f["producer_of"].get(i)
            m["amt"][i] = [tuple(a) for a in amt.get(i, ())]
            m["regs"][i], m["escapes"][i] = f["regs"][i], f["escapes"][i]
            m["stands"][i] = self.constant_readers(o, f["users"][i], ops)
            m["regs_as_operand"][i] = (self.group_regs(self.vec(o.results[0].type)[1]) if m["stands"][i] else 0)
            m["vector"][i] = bool(fields["vt"]) or f["regs"][i] > 0 or stp is not None
            for k_, v_ in fields.items():
                m[k_][i] = v_
        keys = sorted({(a[0], a[1]) for i in amt for a in amt[i]})
        m.update(f["holdings"])
        m.update(n=n, held0={k_: holds(k_) for k_ in keys}, budget={k_: self.budget(*k_) for k_ in keys},
                 width=int(self.width), valu=self.valu, ports=tuple(self.ports) if self.ports else None,
                 mem=self.vmem, vset_cycles=self.vset_cycles, mem_issue=self.issue.get("mem_issue"),
                 store_buffer=self.issue.get("store_buffer"),
                 on_demand={u_ for u_, d_ in UNITS.items() if d_["ordering"] == "on_demand"},
                 registers=int(self.core["vector_registers"]), widest_group=self.max_group,
                 load_to_use=ceil(self.lul or 0),
                 stack_registers=max(0, self.stack_bytes) * 8 // self.subtarget.vlen_bits)
        return m

    def queue_first_loads(self, ops, m, b, sets):
        """`b`, the model `m` of a function's first block as critical.py orders it, with the async ops that no work
        stands ahead of queued: they begin together, on units idle until then, and each waits for those that the order
        without queues puts ahead of it. (Behind work or a loop, what a unit still does is not known: an op counts
        alone.)"""
        import math
        from . import critical
        late, first, busy = [], {}, {}
        ahead = m["boundary"].index(True) if True in m["boundary"] else len(ops)
        for i, o in enumerate(ops[:ahead]):
            late.append(any(late[p] or m["vector"][p] or m["settles"][p] for p in m["preds"][i]))
            if m["asyn"][i] and not late[i]:
                first[i] = self.async_times(o)
        if len(first) < 2:
            return b
        for i in b.order(sets, [])["order"]:
            if i in first:
                unit, takes, delay = first[i]
                busy[unit] = busy.get(unit, 0) + takes
                m["async_lat"][i] = int(math.ceil(float(busy[unit] + delay) - 1e-9))
        return critical.block(m)

    def unit_walk_edges(self, ops, order, role, refs, held0):
        """What the units' Steps say of `order` that its model does not hold: the block's unit ops issued in that
        order through the declarations (as verify() walks them), from each state the block is entered in (`refs`:
        [(start, program order's Steps from it)]). The first op of a unit whose Step faults, binds otherwise than
        program order's, or takes the unit past its budget is held to program order against its unit's ops: the edges
        (a, b), a before b in program order, for every op of the unit the order put on its other side -- and, as
        what the unit does from that op on depends on how its ops are mixed, the unit's ops from that op on are
        held to program order among themselves (each to the next). When no op of the unit is on that op's other
        side, the mix of the unit's ops before it differs: all the unit's ops are held to program order. Returns
        the edges; the caller orders the block again with the new ones. A unit whose op is found with all the
        unit's ops in program order cannot be ordered. Every edge is of program order and at least one of them
        is new (one the order did not keep), so this ends."""
        from .critical import Unorderable
        pos = {x: k for k, x in enumerate(order)}
        seq = [ops[i] for i in order]
        edges = set()
        of_unit = {}
        for j in sorted(role):
            if role[j]:
                of_unit.setdefault(role[j][0], []).append(j)
        for start, ref in refs:
            states, held, first = dict(start), dict(held0), {}

            def seen(k, o, r, stp):
                i = order[k]
                if r[0] in first:
                    return
                over = any(d_ > 0 and held.get((u_, h_), 0) > self.budget(u_, h_) + 1e-9
                           for u_, h_, d_ in self.deltas(r, stp))
                if stp["fault"] or stp["bind"] != ref[i]["bind"] or over:
                    first[r[0]] = (i, "faults (%s)" % stp["fault"] if stp["fault"] else "is over the unit's budget"
                                   if over else "binds %r, not %r" % (stp["bind"], ref[i]["bind"]))
            self.run_unit_ops(seq, states, held, tok=lambda k, o: order[k], on_step=seen)
            for unit, (i, what) in first.items():
                mine = of_unit[unit]
                got = {(min(i, j), max(i, j)) for j in mine if j != i and (j < i) != (pos[j] < pos[i])}
                chain = mine if not got else [j for j in mine if j >= i]
                if not got and all(pos[a] < pos[b] for a, b in zip(chain, chain[1:])):
                    raise Unorderable("unit %s: %s (op %d) %s although the unit's ops are in program order"
                                      % (unit, op_key(ops[i]), i, what))
                edges |= got | set(zip(chain, chain[1:]))
        return edges

    def place_critical(self, block, st, ops, term, f):
        """The placement generic-critical of one block: critical.py's order (stage 1, stage 2), checked
        (OrderBlock.check), walked through the declarations and ordered again while the walk asks for an edge
        (unit_walk_edges), then issued on the clock once -- which carries the units' running state into the next
        block and fills the report and the dump; its estimate decides nothing. A block critical.py cannot order
        keeps program order, with the reason in its report."""
        import time
        from . import critical
        n = len(ops)
        role, ref, amt, regs, escapes, users = f["role"], f["ref"], f["amt"], f["regs"], f["escapes"], f["users"]
        reads, needs, asyn, producer_of = f["reads"], f["needs"], f["asyn"], f["producer_of"]
        tick = f["tick"]
        if not self.width:
            raise ValueError("generic_sched: the placement generic-critical reads the in-order issue model, and the "
                             "machine states no gem5.%s" % CORE["issue_width"]["gem5"])
        lift = {}
        if f["entry_max"] is not None:
            for k_, v_ in f["entry_max"].items():
                if v_ > self.unit_now.get(k_, 0) + 1e-9:
                    lift[k_] = v_ - self.unit_now.get(k_, 0)

        def holds(k_):
            return self.unit_now.get(k_, 0) + lift.get(k_, 0)
        start_held = {self.label(*k_): holds(k_) for k_ in set(self.unit_now) | set(lift) if holds(k_)}
        sets = critical.settings(self.subtarget.critical_scheduler)
        m = self.critical_model(ops, st, f, holds)
        b = critical.block(m)
        tick = self.clock("block: setup", tick)
        extra, rounds, why, res = set(), 0, None, None
        try:
            if f["entry"]:
                b = self.queue_first_loads(ops, m, b, sets)
            while True:
                res = b.order(sets, sorted(extra))
                bad, _ = b.check(res["order"])
                if bad:
                    raise critical.Unorderable("the order produced is not valid: " + "; ".join(bad))
                new = self.unit_walk_edges(ops, res["order"], role, f["refs"], m["held0"]) - extra
                if not new:
                    break
                rounds += 1
                if rounds > self.CRITICAL_ROUNDS:
                    raise critical.Unorderable("the walk of the unit ops still asks for edges after %d rounds"
                                               % self.CRITICAL_ROUNDS)
                extra |= new
            over = critical.over_pools(b, res["order"])
            if over:
                raise critical.Unorderable("the order would hold " + over)
            order = res["order"]
        except critical.Unorderable as e:
            why, order, res = str(e), list(range(n)), None
        tick = self.clock("block: placement", tick)
        live = b.live_registers(order)
        _, held_peak = b.check(order)
        max_out = dict(start_held)
        for k_, v_ in held_peak.items():
            max_out[self.label(*k_)] = max(max_out.get(self.label(*k_), 0), v_)
        # ---- the order issued on the clock, once (as the list placement's issue1 does)
        t0, w0, v0 = st.t, st.wait, st.nvset
        dump_unit, dump_region, dump_init = {}, {}, None
        if self.dump_dir:
            keys = sorted(m["held0"])
            dump_init = {"t0": st.t, "wait0": st.wait, "vt0": list(st.vt) if st.vt else None, "loop": st.loop,
                         "fifo0": {k_: list(v_) for k_, v_ in st.fifo.items()}, "part0": dict(st.part),
                         "held0": [[u_, h_, m["held0"][(u_, h_)]] for u_, h_ in keys],
                         "budget": [[u_, h_, m["budget"][(u_, h_)]] for u_, h_ in keys],
                         "cyc0": st.cyc, "used0": st.used, "cls0": dict(st.cls), "last0": st.last,
                         "rate0": {repr(k_): list(v_) for k_, v_ in st.rate.items()}}
        ready_at, pushed_at = {}, {}
        made, unpopped, rlat = f["made"], f["unpopped"], f["rlat"]
        for i in order:
            o = ops[i]
            r = role.get(i)
            before = (st.t, st.vt, st.nvset, st.wait)
            self._dumping = {} if self.dump_dir else None
            self.result_ready = None
            self.vset_before(o, st)
            w_ = 0.0 if m["noinst"][i] else max([ready_at.get(p, 0.0) - st.t for p in needs[i]] + [0.0])
            if w_ > 0:
                st.wait += w_
                st.t += w_
            if r and r[1] == "push":
                # the results no pop of this block takes enter the unit's ready FIFO (the list placement's
                # results_made)
                pops, part = 0, unpopped.get(i)
                if part and made.get(i):
                    m_ = st.part.get(r[0], 0) + made[i] * part
                    pops = int(m_ + 1e-9)
                    st.part[r[0]] = m_ - pops
                self.advance(o, st, pops=pops, paired=True)
                pushed_at[i] = self.push_ready
            elif r:
                self.advance(o, st, pops=None, paired=True, after=pushed_at.get(producer_of.get(i)))
                if self._dumping is not None and self._dumping.get("from"):
                    self._dumping["from"] = producer_of[i]
            else:
                self.advance(o, st, pops=None, paired=True)
            if self._dumping:
                dump_unit[i] = dict(self._dumping)
            if self.dump_dir and len(o.regions):
                fv_ = None
                for x_ in self.u.walk(o):
                    if not len(x_.regions) and not role_of(x_):
                        fv_ = self.vtype(x_)
                        if fv_:
                            break
                dump_region[i] = {"first_vt": list(fv_) if fv_ else None, "inner": st.t - before[0],
                                  "t_in": before[0], "cyc": st.cyc, "used": st.used, "cls": dict(st.cls),
                                  "rate": {repr(k_): list(v_) for k_, v_ in st.rate.items()},
                                  "exit_vt": list(st.vt) if st.vt else None, "wait": st.wait - before[3],
                                  "nvset": st.nvset - before[2]}
            self._dumping = None
            if m["noinst"][i]:
                if any(p in ready_at for p in needs[i]):
                    ready_at[i] = max(ready_at.get(p, 0.0) for p in needs[i])
            elif asyn[i]:
                ready_at[i] = self.result_ready
            elif self.lul and regs[i] and o.name in LOADS:
                ready_at[i] = st.last + self.lul
            elif regs[i] and self.result_ready is not None:
                ready_at[i] = self.result_ready
            elif rlat[i]:
                ready_at[i] = st.last + rlat[i]
        st.peak = max(st.peak, live["peak"])
        tick = self.clock("block: the order on the clock", tick)
        by = {}
        for j, g in live["held"].items():
            key = ops[j].name + ("(escapes)" if escapes[j] else "") + " x%d" % g
            by[key] = by.get(key, 0) + g
        peak_here = [live["peak"], (live["at"] + 1, sorted(by.items(), key=lambda kv: -kv[1])[:8])]
        stats = (res or {}).get("stats", {})
        report = {"settings": sets, "program_order_kept": why, "walk_rounds": rounds, "walk_edges": len(extra),
                  "segments": (res or {}).get("segments", []), "forced": len((res or {}).get("forced", ())),
                  "fixed": stats.get("fixed", 0), "movable": stats.get("movable", 0), "moved": stats.get("moved", 0),
                  "held_to_frontier": stats.get("held_to_frontier", 0), "ops_over_registers": live["over"],
                  "median_live": live["median"], "p90_live": live["p90"]}
        report.update((res or {}).get("graph", {}))
        if self.dump_dir:
            self.dump_block(ops, n, m["kind"], role, amt, regs, escapes, f["preds"], reads, order, dump_init,
                            dump_unit, dump_region, st.t - t0, st.wait - w0, st.nvset - v0, live["peak"],
                            critical=dict(report, model=critical.model_json(m), stage1=(res or {}).get("stage1"),
                                          B=(res or {}).get("B"), forced_ops=(res or {}).get("forced", []),
                                          fixed_ops=(res or {}).get("fixed", []), peak_live=live["peak"],
                                          walk_edge_list=sorted(extra),
                                          binds={str(i): repr(ref[i]["bind"]) for i in ref
                                                 if ref[i]["bind"] is not None}))
        if term is not None:
            for i in order:
                ops[i].move_before(term)
        self.clock("block: moving the ops", tick)
        self.blocks.append({"ops": n, "unit_ops": len(f["unit_ops"]),
                            "constants": sum(1 for o in ops if o.name == "arith.constant"),
                            "moved": sum(1 for a, b in zip(order, range(n)) if a != b),
                            # the clock's estimate of the order (reported; it decided nothing)
                            "est": round(st.t - t0, 1), "wait": round(st.wait - w0, 1), "prog_est": None,
                            "placed_est": round(st.t - t0, 1), "kept_program": why is not None,
                            "vset": st.nvset - v0, "max_outstanding": max_out, "alias_edges_dropped": 0,
                            "peak": peak_here, "prog_peak": f["prog_peak"], "cap": None,
                            "opaque_ops": sum(1 for o in ops if self.holds_opaque(o)),
                            # ops of unknown effects: nothing crosses them; units a loop of unknown trips drives,
                            # whose ops keep program order here
                            "unknown_effects": sum(t.unknown is not None for t in f["graph"].touch),
                            "units_in_program_order": sorted(f["serial"]),
                            "holds": {k_: list(v_) for k_, v_ in b.pools(order).items()},
                            "yielded_to_pops": 0, "lift": {self.label(*k_): v_ for k_, v_ in lift.items()},
                            "start": dict(start_held), "critical": report})

    # ---- entry --------------------------------------------------------------------------------
    def dump_block(self, ops, n, kind, role, amt, regs, escapes, preds, reads, order, init, unit, region, est, wait,
                   nvset, peak, critical=None):
        """One placed block's model as JSON in dump_dir (DUMP_ENV), to be read offline. Decides
        nothing."""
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
                "ops": [{"name": ops[i].name, "kind": kind[i],
                         "cost": self.cost(ops[i]),
                         "vt": vt(i), "role": list(role[i][:2]) if role.get(i) else None,
                         "amt": [list(a) for a in amt.get(i, [])], "regs": regs[i], "escapes": escapes[i],
                         "load": ops[i].name in LOADS,
                         "preds": sorted(preds[i]), "reads": list(reads[i]),
                         "async": async_role(ops[i]) is not None,
                         "unit": unit.get(i), "region": region.get(i),
                         # an opaque op, or a region holding one (OPAQUE_DOC): "cost" is the ordinary op's
                         # convention the clock ranks with, not a cost known of the op
                         "opaque": self.holds_opaque(ops[i]),
                         # the in-order issue clock: the op's slot class (None: a constant, which takes none) and an
                         # ordinary op's result latency (Sched.result_latency)
                         "slot": (None if self.no_instruction(ops[i]) or len(ops[i].regions) else
                                  self.issued_as(ops[i])[0]),
                         # its micro-ops (Sched.issued_as)
                         "mops": 1 if len(ops[i].regions) else self.issued_as(ops[i])[1],
                         "lat": self.result_latency(ops[i])} for i in range(n)],
                # the in-order issue clock beyond the width (issue_model)
                "issue": {"valu_slots": self.valu, "vset_cycles": self.vset_cycles,
                          "spad_ports": list(self.ports) if self.ports else None,
                          "mem_issue": self.issue.get("mem_issue"), "store_buffer": self.issue.get("store_buffer")},
                "order": order, "est": est, "wait": wait, "nvset": nvset, "peak": peak}
        if critical is not None:
            # generic-critical (place_critical): the block's model, stage 1's order, the virtual cycles, the forced
            # placements, the peak of live registers
            dump["critical"] = critical
        path = os.path.join(self.dump_dir, sig + ".json")
        k_ = 1
        while os.path.exists(path):
            path = os.path.join(self.dump_dir, "%s.%d.json" % (sig, k_))
            k_ += 1
        with open(path, "w") as f:
            json.dump(dump, f)

    def resolve_pressure(self):
        """The widest register group and the cap for this run: the machine's vector registers, or the lower cap the
        spill feedback set (report["cap"]). Read at every run: a rebuild after a spill runs again."""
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
        from .....support.bank_layout import found_per_lane
        self.resolve_core()
        self.resolve_pressure()
        self.blocks, self.done_blocks, self.text_orders = [], set(), []
        self.graphs, self.unknown_met, self.serial, self.effects.kept = [], {}, frozenset(), None
        self.forms = {}
        self.ctx.keep_reads(False)
        self.stack_bytes = self.subtarget.spad_size - self.subtarget.spad_budget - found_per_lane(module.operation)
        tick = time.perf_counter()
        self.opaque_met = self.check_declared(module)
        self._resources, self._queues, self._res_keys = {}, {}, {}
        self.push_sizes = self.scan_pushes(module)
        tick = self.clock("declarations checked", tick)
        if self.policy != "program":
            self.pipeline_all(module)
        tick = self.clock("pipelining", tick)
        unrolled = self.unroll_all(module)
        tick = self.clock("unrolling", tick)
        if self.policy != "program":
            self.carry_all(module)
        tick = self.clock("carrying", tick)
        split = split_groups.run(module, self.vlen, self.issue)
        tick = self.clock("splitting", tick)
        fused = fuse_products.run(module, self.subtarget)
        tick = self.clock("fusing", tick)
        conversions = pack_conversions.run(module, self.vlen, self.issue, PURE)
        tick = self.clock("conversions", tick)
        self.static_vtype_changes = self.count_vtype_changes(module)     # reported; decides nothing
        st = State()
        self.unit_now, self.ustate, self.bind_seen, self.entry_sm = {}, {}, None, {}
        tick = time.perf_counter()
        # from here on ops move and none is made or erased
        self.effects.kept, self.effects.still, self.effects.roots, self.facts = {}, {}, {}, {}
        all_ops = self.u.walk(module.operation)
        self.forms = dict(zip(all_ops, native().op_forms(all_ops)))
        self.ctx.keep_reads(True)
        self.entries = self.entry_states(module)
        tick = self.clock("entry states", tick)
        for f in [o for o in self.u.walk(module.operation) if o.name == "func.func"]:
            if not any(self.drives_unit(o) for o in self.u.walk(f)):
                continue            # nothing of it is placed, so its clock ranks nothing
            for block in f.regions[0].blocks:
                self.block(block, st)
        tick = self.clock("blocks (all)", tick)
        peak, bad = self.verify(module)
        bad += self.out_of_order()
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
            "capacity_check": check,
            # reasons an op's effects were not known -> ops, and ops the code puts between a transfer and its wait that
            # conflict with the transfer
            "unknown_effects": dict(self.unknown_met), "in_flight_conflicts": self.conflicts_in_flight(),
            # the placed order failed the check and program order was put back (why), or None
            "fell_back": fell_back, "policy": self.policy,
            "est_cycles": round(st.t, 1), "est_wait": round(st.wait, 1), "est_vset": st.nvset,
            "peak_live_regs": st.peak, "unrolled": unrolled, "pipelined": list(self.piped), "split": split,
            "fused": fused,
            "conversions": conversions,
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
            "latency": {k: list(v) for k, v in sorted(self.latency.items())},
            "issue": dict(self.issue),
            "static_vtype_changes": self.static_vtype_changes,
            "blocks": self.blocks})
        self.tell(self.report["models"][-1])

    def tell(self, model):
        """What of a run's report its reader has to know without asking, on the log: an order given up for program
        order, and why; ops nothing crosses, as their effects are not known; ops that race a transfer."""
        kept = ([model["fell_back"]] if model["fell_back"] else []) + [
            b["critical"]["program_order_kept"] for b in model["blocks"] if b["kept_program"]]
        for why in kept:
            LOG.warning("generic_sched: program order kept: %s", why)
        for why, n in sorted(model["unknown_effects"].items()):
            LOG.warning("generic_sched: %d op(s) keep their place: %s", n, why)
        units = sorted({u for b in model["blocks"] for u in b["units_in_program_order"]})
        if units:
            LOG.warning("generic_sched: unit(s) %s keep program order: a loop of unknown trips drives them",
                        ", ".join(units))
        race = model["in_flight_conflicts"]
        if race:
            LOG.warning("generic_sched: %d op(s) may touch what a transfer in flight does: %s", len(race), race[0])


def run(module, subtarget, report, **kw):
    """The generic scheduler over `module`, right behind the target's block-scheduling pass (schedule_unit_instructions,
    whose block placement it replaces): the machine's units declared (machine_units), the kernel's generic unit calls
    written as instructions first (lower_generic_calls), then one Sched.run over every unit op of the module. `report`: the
    compile's dict (the cap the spill feedback set, and each run's model appended under "models")."""
    load_units(machine_units(subtarget.accel))
    s = Sched(subtarget, report)
    s.noalias = frozenset(kw.get("noalias_args") or ())
    from ....common import pytorchsim_extern_to_vcix as ext
    calls = [o for o in s.u.walk(module.operation) if o.name == ext.VcixOp.OPERATION_NAME]
    if calls:
        lower_generic_calls(ext, module, subtarget)
    s.run(module)
    return module


def lower_generic_calls(ext, module, subtarget):
    """The kernel's generic unit calls written as instructions, by the compiler's own pass, at the scheduling
    point. A call names its instruction by form, opcode and imm (the fields it leaves free are 0); what the
    instruction is to this run -- a declared unit's op, opaque, or a clash -- is check_declared's word, on the
    instructions as written."""
    ext.convert(module, subtarget=subtarget)
    left = [o for o in ir_walk(module) if o.name == ext.VcixOp.OPERATION_NAME]
    if left:
        raise Refused("generic_sched: %d generic unit call(s) are not instructions after %s (not on tiles): "
                           "they cannot be scheduled with the other units: %s" % (len(left), ext.NAME, left[0]))


def ir_walk(module):
    from .....support.ir_utils import walk
    return walk(module.operation)


def _effects_on(op, value):
    """What `op` states it does to `value` through the compiler's memory-effects interface (the dialect's)."""
    from .....dialect.pytorchsim import effects_on
    return effects_on(op, value)


def _is_fresh(root):
    """Whether `root` (a buffer root) is a buffer no other root can name: a global (a key, not a value), or one the
    op making it states it allocates (its effects, not its name). The compiler's own rule, read here from the
    dialect's effects."""
    if isinstance(root, tuple):
        return True
    from .....support.ir_utils import producer
    p = producer(root)
    return p is not None and "allocate" in _effects_on(p, root)
