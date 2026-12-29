"""The ordering policy `generic-critical` (compiler.unit_scheduler): a block's order chosen in two stages, as the
reference compiler's instruction scheduler chooses it -- no ready list, no clock, no register count -- and then placed
once more within the vector register file.

  stage 1  only the CRITICAL ops (a unit's pushes, pops and sync ops, and the async ops) are sorted, by their
           latency-weighted longest path to the end of their segment; every other op is emitted when a critical op
           needs it (an ancestor), by the program-order window since the critical op before, or at the end.
  stage 2  that order is placed as soon as possible, in the order given, on a calendar of the core's per-cycle
           limits (Calendar); the ops whose result is a register are then moved toward their users; the order is
           the ops sorted by (virtual cycle, stage-1 position).
  last     where the vector registers do not hold its values, that order is placed once more with them as a resource
           (Ordering::fewRegisters, within).

The stages are C++ (dialect/src/lib/OrderBlock.cpp, dialect/src/include/PyTorchSim/OrderBlock.h); here are what they read --
a block's model and the settings -- and what the names in them mean.

The reference is the scheduler described in the two reverse-engineering notes this module cites as
  [N x.y]  llo_scheduler.md, section x.y    [P x.y]  bundle_packer.md, section x.y
(their own marks: [O] read from code, [I] inferred), and as
  [A n] / [Q n]  the answers a later reading of the reference's binary gave to the questions the notes left open
                 (static analysis; where an answer corrects a note, the answer is what is implemented).
A point that is still open is ONE named switch of SETTINGS (marked "UNRESOLVED") with the notes' reading as its
value, so that an answer is a change of a value, not of the code. A switch marked "RESOLVED" keeps its other value
only so that the first prototype's numbers can be reproduced offline.

Functions of a block MODEL alone (a dict of lists, one entry an op in program order; FIELDS below): no IR, no unit
name, no machine value of their own. The compiler builds the model from its dependences and the units' declarations
(scheduler.Sched.place_critical) and an offline check from a dumped block
(model_from_json): the same code orders both.

What differs from the reference, and why (each also where it is implemented):
  - an op is its micro-ops: a vector op issues one micro-op a register of its group, so a requirement may span
    several cycles and a data edge is `span - 1` cycles longer than the op's result latency (the reference: one
    instruction, one slot);
  - ops that are no instruction (model "noinst": a constant, a register renamed) are not nodes: an edge passes
    through them (switch `no_instruction_nodes`);
  - a segment is the reference's basic block [N 1 Scope]: ops never cross an op of unknown effects or a region op,
    the stages read no edge that leaves the segment, and stage 2 places each on a calendar of its own from cycle
    0. (The reference's other cut, a kSchedulingBarrier INSIDE a block -- one graph for stage 1, stage 2's ranges
    reading each other's cycles [Q 7] -- has no counterpart: no op here is one.) An op of unknown effects is a
    segment of its own. In the reference the wait for a transfer closes a block too and is the first node of the
    next; here it is a node like another, of no slot, behind its transfer by the transfer's latency: what shares
    nothing with the transfer passes it;
  - an op whose unit queues it in front of the port it holds (model "ahead": a matmul's rows in its array's input
    queue) has two cycles: the one it is issued in and the later one its amount is taken from. The op before it on
    that port bounds the second; the first only by the unit's order, and by the queue's depth behind the second.
    What follows the op's data (the next op of its port, the pop of its result) is timed from the second. The
    reference's matmul slots are a per-bundle count and its bundles hold no core that waits, so it has no
    counterpart; here the core issues in order and every cycle it does not issue in (a pop whose result is not
    there, an operand that is late) is one the array's input idles in unless its rows were queued before;
  - a unit's room is a static edge (pop -> the push it frees room for) from the amounts of program order, the
    reference's FIFO-room hazard [N 2 edge 3; A 3: the pop that frees the entry the push needs, over the
    cumulative pushes and pops];
  - the reference's one on-demand unit is, while it schedules, ONE instruction (send and receive fused, neither a
    push nor a pop, no FIFO edge, split after stage 2 [A 4]); here its push and its pop are two ops with the
    push's delay between them and the unit's room as edges (switch `on_demand_pops_flow`);
  - what a unit op does that depends on the interleaving (a bind, a fault, an amount) is not in the model: the
    caller walks the produced order through the declarations and hands back program-order edges
    (OrderBlock.order's `extra`), and the block is ordered again;
  - the ops of one virtual cycle are ordered by vector configuration, not by stage-1 position alone (switch
    `configurations_adjacent`: the reference has no configuration instruction, this core issues in order and a
    vsetvli ends its cycle's issue group);
and, only with the switch `one_vector_configuration_a_cycle` (off: the reference has no counterpart):
  - a cycle holds vector ops of one vector configuration only (the vsetvli).
Not carried (off by default in the reference, or of other targets): the LP alternative and phase A [N 4.2, 4.3],
group scheduling [N 3.9], the `relative` sort key [N 3.1], DelayVpopForMxuLatency (a no-op on the reference machine
[N 3.4]), GroupNodes (only for regions that are no custom call [N 3.7c]), DistributeMatpushesEvenly [N 3.3], the
final packer (our core issues in program order: there is nothing to back-fill into).
DistributeMatpushesEvenly has two parts and neither is carried. Its arithmetic (len of a weight latch raised by a
share of the latency between the matmuls before it) adds nothing while a unit's pushes are one chain of
zero-latency edges: the declarations state no rate between two pushes. Its edges (the latches of one epoch
chained in program order with latency 1 [N 3.3; Q 5]) WOULD change the lengths here -- each latch one longer than
the next -- and are not made: which of a unit's pushes is a weight latch is not in a declaration, and whether the
pass runs at the reference's defaults is inferred, not read (its gate, [N 3.3] I)."""
from .....dialect.pytorchsim import native

FIELDS = {
    "n": "ops of the block (without its terminator), in program order: index = program position",
    "kind": "per op: 'value' (it touches nothing) | 'unit' | 'access' | 'unknown' (its effects): order.Graph.kind",
    "boundary": "per op: it keeps its place and no op crosses it (unknown effects, a region op)",
    "region": "per op: whether it is a region op (a loop kept in the block)",
    "span_cycles": "per op: for a region op, the cycles it takes (0: not known); 0 for any other",
    "preds": "per op: every op it depends on (all earlier in program order)",
    "reads": "per op: the ops whose result it reads (a subset of preds)",
    "completes": "per op: the async ops it waits for (a subset of preds): the edges that carry their latency",
    "noinst": "per op: it is no instruction (it moves no data): no slot, no latency, no vector configuration",
    "settles": "per op: it is a barrier of the TOG: no slot of the core, but a node, as what it waits for takes time",
    "life": "per op: 'first' / 'last' when it only begins / ends buffers' lives, else None",
    "const": "per op: its result is made again at each use (a constant): it holds no register",
    "cls": "per op: its issue class -- None (no instruction, a region op), 'op', 'valu', 'load', 'store', 'unit'",
    "mops": "per op: its micro-ops (a vector op: one a register of its group; a unit's instruction: Sched.issued_as)",
    "lat": "per op: cycles from its last micro-op's issue to its result (a load: load-to-use; an ordinary op: its "
           "class's latency; a pop, sync or pure op: its Step's delay and its time on the rates it uses)",
    "role": "per op: None or (unit, 'push' | 'pop' | 'sync')",
    "cells": "per op: [(unit, cell)] of its unit's state it uses alone: the ops of one cell keep program order",
    "asyn": "per op: an async op (the core issues it and goes on)",
    "async_lat": "per op: an async op's cycles from its issue to the ops it completes at",
    "push_delay": "per op: a push's cycles from its issue to the readiness of what it gives its pops",
    "holds": "per op: [(rate key, capacity a cycle, amount)] it takes of its unit's rates (an interval: its port)",
    "room": "per op: [(rate key, capacity a cycle)] it waits for room on (those it takes, and its unit's own port)",
    "ahead": "per op: the cycles it may be issued before what it holds (`holds`) is free -- its unit takes it into a "
             "queue in front of the port and its amount is taken from there; 0 (or the field absent): it issues "
             "when its holds are free",
    "producer": "per op: a pop's last push of the block it takes data from, else None",
    "amt": "per op: [(unit, resource, change)] of what its unit holds, in program order's state",
    "regs": "per op: the registers its result holds (its register group); 0 for a scalar",
    "regs_as_operand": "per op: the registers a vector constant takes for the readers in `stands`; 0 for any other",
    "stands": "per op: a vector constant's readers that need it in registers (the others' instructions hold it)",
    "escapes": "per op: its result is live past the block",
    "vt": "per op: its vector configuration (element bits, registers, elements) or None",
    "load": "per op: a vector load", "store": "per op: a vector store",
    "mask": "per op: its result is a vector mask",
    "assoc": "per op: the class of the reference's accumulation opcodes the op is of (any hashable), else None "
             "[Q 3]; absent: no op is of one",
    "vector": "per op: it is of the vector domain (a vector configuration, a vector result, a unit's instruction)",
    "result": "per op: it has a result value",
    "held0": "{(unit, resource): what the unit holds when the block is entered, at the most}",
    "budget": "{(unit, resource): the most the unit may be asked to hold}",
    "width": "instructions the core issues a cycle", "valu": "of them vector ALU micro-ops (None: the width alone)",
    "ports": "(load, store, both) micro-ops the scratchpad serves a cycle, or None",
    "mem": "vector load and store micro-ops a cycle when `ports` is None (None: the width alone)",
    "mem_issue": "vector load and store micro-ops the core issues a cycle (None: not stated)",
    "store_buffer": "store micro-ops the store buffer holds (None: not stated)",
    "vset_cycles": "cycles from a vsetvli's issue to the next vector instruction's (0: the same cycle; None or 1: the next)",
    "on_demand": "the units whose ops are no seeds of the critical order (their declaration's `ordering`)",
    "registers": "vector registers of the core (what the last stage places within)",
    "widest_group": "the registers of the widest register group (LMUL)",
    "load_to_use": "cycles from a vector load's last micro-op to the ops that read it: of a value read back from memory",
    "stack_registers": "the registers a lane's scratchpad has room for beside the bytes a kernel may claim of it and the "
                       "tensors it finds there: the most an order may store",
    "lives": "[(pool, kind, [ops])]: something held of a finite pool from the first of the ops to the last; things of "
             "one kind that are not held at once share a place",
    "amounts": "{(pool, kind): what one place takes of the pool}",
    "pools": "{pool: the most an order may hold of it, unless program order holds more}",
}

# name -> (default, what it is). The five distances are the reference's flag defaults [N 6, 7]; they are compiler
# settings, not machine values: the machine file's compiler.critical_scheduler mapping may state any of them.
SETTINGS = {
    "hoist_range_for_register_producers": (
        128, "phase B: a register producer is placed no more than this many cycles behind the latest cycle placed "
             "so far (plus what its own path to the end is longer than the frontier's). "
             "[N 6] xla_tpu_extra_hoisting_range_for_register_producers"),
    "long_live_range_threshold": (
        64, "phase C: a value whose users are farther apart than this is `long` and anchors nothing. "
            "[N 6] xla_tpu_threshold_for_long_live_range_in_flowdown"),
    "max_mask_live_range": (
        8, "phase D: a vector mask's producer ends no more than this many cycles before the cycle its move aimed "
           "at. [N 6] xla_tpu_max_vmreg_live_range"),
    "max_load_live_range": (
        2, "phase D: the same for a vector load. [N 6] xla_tpu_max_vld_live_range"),
    "room_for_register_dependency": (
        2, "phase D: cycles kept free before a successor on a near-critical edge. "
           "[N 6] xla_tpu_room_for_potential_register_dependency"),
    "dense_ratio": (
        64, "stage 1: critical ops x this >= the segment's ops turns on the anchoring of the other ops to their "
            "closest critical op (PREP_DENSE). 0: never (unless stores are critical). [N 3.1, 3.7] constant 64"),
    "anchor_distance_cap": (
        0x201, "stage 1, dense: an op farther than this from every critical op is anchored to none. [N 3.7b] 0x201"),
    "order_edge_latency": (
        1, "the latency of a dependence that is no data and no order of one unit's ops: a memory dependence, an op "
           "of unknown effects. 1: the reference's memory (but a load behind a write: its machine's 7, which has "
           "no counterpart here), barrier and event edges [N 2]. 0: the first prototype"),
    "anchor_min_edge_latency": (
        1, "UNRESOLVED: stage 1, dense: the anchoring's cost reads an edge's latency as at least this. Here a data "
           "edge may have latency 0 (a scalar op whose dependents issue in its cycle), and an op with many "
           "users -- a base address every load reads -- would then put all of them at distance 0 of each other; "
           "the reference's cost, latency x degree^2, keeps anchors from spreading through such an op only if "
           "its edges have a latency. That its data edges always have one (1 without its latency table [N 2 "
           "edge 2]) is not read from its code. 0: the latency as it is"),
    "hoist_range_divisor": (
        1, "phase B divides the hoist range of a vector or mask result by q*q, q = ceil(a target count / the "
           "vector-load slots of a cycle); 1 on the reference's machine [Q 8: 2 / 2; the count's value there is "
           "inferred, not read]. This is that divisor, the reference's value"),
    "flowdown_side_effecting": (
        False, "phase C: whether side-effecting register producers (a unit's pops, sync ops) may be moved toward "
               "their users. The reference: its flag (default on) AND a region that is no custom call or is "
               "convolution-like [N 4.2 LP gate]; a kernel given to this compiler is the counterpart of a custom "
               "call, hence False"),
    "region_is_custom_call": (
        True, "stage 1: vector stores are critical when no op but async ones is and no store has a load among its "
              "successors -- in the reference only for a custom call [N 3.1]. A kernel given to this compiler is "
              "taken as one"),
    "no_instruction_nodes": (
        False, "RESOLVED [A 2]: ops that are no instruction (a constant, a register renamed) are no nodes of the "
               "graph, edges pass through them (the reference's constants are module objects with no edges). "
               "True: every op is a node (the first prototype)"),
    "dense_outgoing_store_load_free": (
        False, "RESOLVED [Q 4]: in the dense anchoring a vector store -> vector load edge costs nothing in the "
               "incoming direction only. True: in both"),
    "members_exclude_store_critical": (
        True, "UNRESOLVED [N 9]: in the dense members list, 'not critical' is asked with the block's "
              "stores_critical (True) or with False"),
    "long_range_needs_both": (
        True, "RESOLVED [Q 10]: phase C1's `long` holds when the test on the placed cycles AND the same test on "
              "the latest cycles hold. False: when either does"),
    "find_before_keeps_own": (
        True, "RESOLVED [A 5, Q 12]: phase D searches the cycle to move an op to with the op's own requirement "
              "still counted where it stands, and removes it only when the op moves. False: taken out first (the "
              "first prototype)"),
    "async_ops_lead": (
        True, "an async op (the core issues it and goes on: its time runs outside the core) is ordered ahead of the "
              "ops placed since the async op or boundary before it that it does not depend on, the scalars it "
              "reads with it -- and for a load, whose time runs while the core works, the work it needs -- as far "
              "as the finite pools allow (model lives). Issuing it sooner never delays it, and what stands between "
              "two async ops is a piece of work of its own to whatever reads the order by them (the tile-operation "
              "graph makes a compute node of it): an async op the calendar gave a later cycle only for a scalar "
              "operand would cut the work it is placed in. False: it stays where its virtual cycle put it"),
    "one_time_line": (
        False, "False, the reference: a segment is a basic block [N 1 Scope] -- every segment of more than two ops "
               "is placed on a calendar of its own from cycle 0, and no cycle of another segment is read (the "
               "reference's graph has no edge between two blocks). True (the first prototype): one calendar and "
               "one time line over the block, a segment starting at the latest cycle placed before it"),
    "accumulation_weight": (
        True, "stage 1, dense: a chain of ops of one associative class, each the sole user of the one before, "
              "adds its length to the distance of every edge at one of its ops, so that anchors do not spread "
              "through an accumulation [N 3.7a; Q 3]. False: no weight (the first prototype)"),
    "on_demand_pops_flow": (
        True, "UNRESOLVED [A 4, Q 9]: whether stage 2 may move the pop of an on-demand unit toward its users "
               "when `flowdown_side_effecting` is off. The reference's receive is side effecting, but while it "
               "schedules it has no receive: one fused instruction whose class is not read. False: the pop is "
               "side effecting"),
    "unit_pops_flow": (
        True, "whether stage 2 may move a unit's pop (not an on-demand unit's) toward its users, as it moves any "
               "other register producer: within its edges (the unit's order, the room it frees for a push). "
               "False, the reference: a result pop is fixed where phase B placed it [N 4.2 phase C]. True: a pop "
               "placed early -- by the frontier rule, or because its users found no free slot until later -- "
               "does not hold its registers until then (and phase D's room is then taken on the edges to "
               "readers only)"),
    "unit_loops_unrolled": (
        True, "whether a loop that drives a unit and is small enough to unroll is always unrolled, so that its "
               "trips are placed together with the rest of the block (trips overlap, instruction by "
               "instruction). False: such a loop whose body changes vector configuration is kept as a loop, its "
               "pops retimed to a later trip; the block placement then sees one trip at a time. True: the "
               "reference's final code for the same work holds no inner loop"),
    "micro_ops_take_earlier_slots": (True, "an op of several micro-ops whose cycles b .. b + span - 1 have not "
                                     "the slots for all of them takes the rest in the cycles before b, down "
                                     "to the cycle its operands are there: it still ends in b + span - 1 (the "
                                     "edges out of it are unchanged). Off: it is placed only where those "
                                     "cycles alone take every micro-op"),
    "memory_issue_and_service": (True, "a vector load or store micro-op is issued and served apart, as the core "
                                 "does: issued mem_issue a cycle (loads and stores together), a load's served "
                                 "by the load ports in the cycles its value counts from as before, a store's "
                                 "served by the store ports at the first cycles from its issue that have one, "
                                 "no later than the store buffer holds it. Off (or mem_issue, store_buffer not "
                                 "stated): a port is counted in the cycle the micro-op is issued"),
    "loads_issue_at_their_reader": (True, "a load of data is issued right before the first op that waits for "
                                    "it, whatever cycle the calendar gave it. A load's value is in memory "
                                    "already: led ahead of its reader it holds its registers over every op "
                                    "between them, and when the block holds more than the core's registers "
                                    "the register allocator stores it and reads it back, where issued at the "
                                    "reader it is read once. A reader right behind its load waits the load's "
                                    "latency with nothing else to issue (the core issues in order), so the "
                                    "load then leads its reader by the ops that take that long to issue, as "
                                    "far as registers are free for it (Ordering::loadsLeadReaders; the reference's "
                                    "loads stand some bundles ahead of their readers). Off: the load keeps "
                                    "the place of its cycle"),
    "within_registers": (
        True, "where the core's vector registers do not hold the values of stage 2's order, it is placed once more with "
              "them a resource (Ordering::within): what makes no register keeps the order stage 2 gave it, a value is "
              "made when it is needed, or earlier as far as registers are free. That order is taken where the core issues "
              "it in no more cycles, or stage 2's stores more than there is room for (Ordering::issueCycles). The reference allocates registers after "
              "this scheduler and orders again with the spills in; the register allocator behind this one orders "
              "nothing. False: stage 2's order, its loads at their readers (loads_issue_at_their_reader)"),
    "one_vector_configuration_a_cycle": (
        False, "stage 2's calendar lets a cycle hold vector ops of one vector configuration only (a vsetvli "
               "between two takes the next cycle at the earliest). False, the reference: its slot tracker has "
               "no such rule [P 2.2, 2.4]. True: the rule of this core's issue model (the first prototype)"),
    "reserve_vset_slot": (
        True, "only with one_vector_configuration_a_cycle: the calendar keeps one slot of the width in every "
              "cycle that holds an op with a vector configuration, for the vsetvli that may precede it"),
    "configurations_adjacent": (
        True, "the ops stage 2 gave one virtual cycle are ordered by vector configuration: those of the "
              "configuration in force first, those of the configuration the next cycle begins with last "
              "(Ordering::configurationsAdjacent), so that the core, which issues in order, needs fewer vsetvli. The "
              "reference has no counterpart (no configuration instruction). False: by stage-1 position alone"),
    "stage2": (
        True, "False: stage 1's order is the result (for the offline comparison of the stages; not a mode of the "
              "compiler)"),
}


def settings(stated=None):
    """SETTINGS' defaults with the values `stated` (a mapping, e.g. the machine file's
    compiler.critical_scheduler) over them; an unknown name or a value of another type is an error."""
    out = {k: v[0] for k, v in SETTINGS.items()}
    for k, v in (stated or {}).items():
        if k not in SETTINGS:
            raise ValueError("generic-critical: %r is no setting (%s)" % (k, ", ".join(sorted(SETTINGS))))
        want = type(SETTINGS[k][0])
        if want is bool:
            if not isinstance(v, bool):
                raise ValueError("generic-critical: %s=%r is not true or false" % (k, v))
        elif isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError("generic-critical: %s=%r is not a whole number >= 0" % (k, v))
        out[k] = v
    return out


Unorderable = native().Unorderable
"""The block cannot be ordered by this policy (the reference's RET_CHECKs; a unit program order overfills): the caller keeps
program order for the block and reports why."""


def block(m):
    """The model as the C++ that orders it reads it, handed over once: .order(settings, extra), .check(order),
    .live_registers(order), .pools(order) (dialect/src/python/OrderBlock.cpp)."""
    return native().OrderBlock(m)


def over_pools(b, order):
    """What `order` holds past a finite pool, in words, or None."""
    return "; ".join("%d of the %s, which allow %d" % (h, p, most) for p, (h, most) in b.pools(order).items()
                     if h > most) or None


# ---- the model as JSON (the block dump) ---------------------------------------------------------------
def model_json(m):
    """The model as JSON values (rate keys and resource keys by their repr; tuples as lists)."""
    out = {k: v for k, v in m.items() if k not in ("holds", "room", "held0", "budget", "on_demand", "role", "vt",
                                                   "cells", "amounts")}
    out["cells"] = [[[u, repr(c)] for u, c in x] for x in m["cells"]]
    out["amounts"] = [[p, k, v] for (p, k), v in sorted(m["amounts"].items())]
    out["holds"] = [[[repr(k), c, a] for k, c, a in h] for h in m["holds"]]
    out["room"] = [[[repr(k), c] for k, c in h] for h in m["room"]]
    out["held0"] = [[u, r, v] for (u, r), v in sorted(m["held0"].items(), key=repr)]
    out["budget"] = [[u, r, v] for (u, r), v in sorted(m["budget"].items(), key=repr)]
    out["on_demand"] = sorted(m["on_demand"])
    out["role"] = [list(r) if r else None for r in m["role"]]
    out["vt"] = [list(v) if v else None for v in m["vt"]]
    return out


def model_from_json(j):
    """model_json's inverse (rate keys stay their repr: they are only compared)."""
    m = dict(j)
    m["holds"] = [[(k, c, a) for k, c, a in h] for h in j["holds"]]
    m["room"] = [[(k, c) for k, c in h] for h in j["room"]]
    m["held0"] = {(u, r): v for u, r, v in j["held0"]}
    m["budget"] = {(u, r): v for u, r, v in j["budget"]}
    m["on_demand"] = set(j["on_demand"])
    m["cells"] = [[(u, c) for u, c in x] for x in j["cells"]]
    m["amounts"] = {(p, k): v for p, k, v in j["amounts"]}
    m["role"] = [tuple(r) if r else None for r in j["role"]]
    m["vt"] = [tuple(v) if v else None for v in j["vt"]]
    m["ports"] = tuple(j["ports"]) if j.get("ports") else None
    return m
