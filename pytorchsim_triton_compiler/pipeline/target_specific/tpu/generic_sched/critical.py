"""The ordering policy `generic-critical` (compiler.unit_scheduler): a block's order chosen in two stages, as the
reference compiler's instruction scheduler chooses it -- no ready list, no clock, no register count -- and then placed
once more within the vector register file.

  stage 1  only the CRITICAL ops (a unit's pushes, pops and sync ops, and the async ops) are sorted, by their
           latency-weighted longest path to the end of their segment; every other op is emitted when a critical op
           needs it (an ancestor), by the program-order window since the critical op before, or at the end.
  stage 2  that order is placed as soon as possible, in the order given, on a calendar of the core's per-cycle
           limits (Calendar); the ops whose result is a register are then moved toward their users; the order is
           the ops sorted by (virtual cycle, stage-1 position).
  last     that order is placed once more, now with the vector registers as a resource (registers.py).

The reference is the scheduler described in the two reverse-engineering notes this module cites as
  [N x.y]  llo_scheduler.md, section x.y    [P x.y]  bundle_packer.md, section x.y
(their own marks: [O] read from code, [I] inferred), and as
  [A n] / [Q n]  the answers a later reading of the reference's binary gave to the questions the notes left open
                 (static analysis; where an answer corrects a note, the answer is what is implemented).
A point that is still open is ONE named switch of SETTINGS (marked "UNRESOLVED") with the notes' reading as its
value, so that an answer is a change of a value, not of the code. A switch marked "RESOLVED" keeps its other value
only so that the first prototype's numbers can be reproduced offline.

Pure functions of a block MODEL (a dict of lists, one entry an op in program order; FIELDS below): no IR, no unit
name, no machine value of its own. The compiler builds the model from its dependences and the units' declarations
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
    (order_block's `extra`), and the block is ordered again;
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
import heapq
import math

from . import registers

EPS = 1e-9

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
    "settles": "per op: it is a wait: no slot of the core, but a node, as what it waits for takes time",
    "life": "per op: 'first' / 'last' when it only begins / ends buffers' lives, else None",
    "const": "per op: its result is made again at each use (a constant): it holds no register",
    "cls": "per op: its issue class -- None (no instruction, a region op), 'op', 'valu', 'load', 'store', 'unit'",
    "mops": "per op: its micro-ops (a vector op: one a register of its group; a unit's instruction: one)",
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
    "vset_cycles": "cycles from a vsetvli's issue to the next vector instruction's (None or 1: the next cycle)",
    "on_demand": "the units whose ops are no seeds of the critical order (their declaration's `ordering`)",
    "registers": "vector registers of the core (what registers.py places within)",
    "widest_group": "the registers of the widest register group (LMUL)",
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
              "ops placed since the async op or boundary before it that it does not depend on, the scalars it reads "
              "with it, as far as the finite pools allow (model lives). Issuing it sooner never delays it, and what "
              "stands between two async ops is a piece of work of its own to whatever reads the order by them (the "
              "tile-operation graph makes a compute node of it): an async op the calendar gave a later cycle only "
              "for a scalar operand would cut the work it is placed in. False: it stays where its virtual cycle put "
              "it"),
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
    "micro_ops_take_earlier_slots": (False, "an op of several micro-ops whose cycles b .. b + span - 1 have not "
                                     "the slots for all of them takes the rest in the cycles before b, down "
                                     "to the cycle its operands are there: it still ends in b + span - 1 (the "
                                     "edges out of it are unchanged). Off: it is placed only where those "
                                     "cycles alone take every micro-op"),
    "memory_issue_and_service": (False, "a vector load or store micro-op is issued and served apart, as the core "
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
                                    "far as registers are free for it (loads_lead_readers; the reference's "
                                    "loads stand some bundles ahead of their readers). Off: the load keeps "
                                    "the place of its cycle"),
    "within_registers": (
        True, "the order is placed once more with the core's vector registers a resource (registers.py): what makes no "
              "register keeps the order stage 2 gave it, a value is made when it is needed, or earlier as far as "
              "registers are free; the order stage 2 gave stays when, its spills counted, it is "
              "the shorter. The reference allocates registers after this scheduler and orders again with the "
              "spills in; the register allocator behind this one orders nothing. False: stage 2's order, its loads "
              "at their readers (loads_issue_at_their_reader)"),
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
              "(configurations_adjacent), so that the core, which issues in order, needs fewer vsetvli. The "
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


class Unorderable(RuntimeError):
    """The block cannot be ordered by this policy (the reference's RET_CHECKs; a unit program order overfills):
    the caller keeps program order for the block and reports why."""


# ---- the calendar (the reference's SlotTracker [P 2.4]) ---------------------------------------------------------
class Calendar:
    """What the core issues in each cycle: cycle -> use. One resource model for stage 2: a requirement is asked
    for the first cycle from t where it fits (find_after), the last one up to t (find_before), and is added to or
    removed from a cycle; it may hold several cycles.

    A requirement (req()) is what one op needs, placed at its first cycle b:
      micro-ops   k of them, of the op's class, issued front first over cycles b .. b + span - 1 (span =
                  ceil(k / the class's limit a cycle)); each takes one slot of the width, a vector ALU one also one
                  of the VALU slots, a vector load or store one also a scratchpad port of its kind and one of both.
                  It fits when those cycles have k slots of every pool left, the first cycle at least one.
      holds       (rate, capacity a cycle, amount) of its unit's rates (capacity.py): the amount is taken from
                  cycle b on, `capacity` a cycle, the rest in the last -- ceil(amount / capacity) cycles; an
                  interval is the rate of capacity one of its port, held that many cycles. It fits when each of
                  those cycles has that much left.
      room        rates that must have capacity left in cycle b (the unit's own port: an op that holds the whole
                  unit keeps every other op of the unit out).
      waits       the cycles behind b in which the core issues nothing: a unit's instruction with a result
                  register whose result takes more than a cycle (model lat; a pop whose slots leave its unit's
                  output at the unit's rate) -- lat - 1 cycles. The core commits in order and an instruction of a
                  unit commits when its result is there; the instructions in flight behind it are few, so the
                  issue stops with the commit. It fits when no micro-op is placed in those cycles, and no
                  micro-op is placed in them after; another such op of the same cycle b waits with it (two
                  units' pops side by side). The reference's bundles hold no instruction that waits: no
                  counterpart there.
      vt          only with the switch one_vector_configuration_a_cycle (else None: not asked). Its vector
                  configuration: a cycle holds vector ops of one configuration (a vsetvli between two takes the
                  next cycle at the earliest: scheduler.py's issue model); a vector load or store asks only for
                  the same vector length, as llc's vsetvli insertion does. With vset_cycles > 1 two cycles of
                  different configurations are that far apart.

    The scratchpad's ports. The clock of the list placement (scheduler.Sched.take_port) issues a load or store
    micro-op on a slot of the width alone and lets the scratchpad serve it at the first later cycle with a port
    left; a load's value counts from the cycle it is served in. Here a port is counted in the cycle the micro-op is
    ISSUED: a requirement fits a cycle only with a port left in it. Why: stage 2 places an op once, at one cycle,
    against edge latencies that are fixed numbers (the graph's edge words; the reference calls no latency table
    in stage 2 [N 4.2]). Were issue not bounded by the ports, the cycle a load is served in -- and so the latency
    of its edge -- would depend on what else was placed around it. Counting the port at issue makes `span - 1 +
    load-to-use` exact for the placement: a micro-op issued in a cycle with a port left is served in that cycle.
    It is the reference's own form too (loads 3 / stores 2 / 4 together a bundle [P 2.2]).

    An async op takes a slot of the width and none of its unit's rates: the core issues it and goes on, a later
    one queues behind it in the unit, not in the core (its dependents wait its latency, an edge)."""

    def __init__(self, m, st):
        self.width = int(m["width"])
        self.valu = m["valu"]
        self.ports = tuple(m["ports"]) if m["ports"] else None
        self.mem = m.get("mem")
        self.gap = max(1, int(m.get("vset_cycles") or 1))
        self.vtrule = bool(st["one_vector_configuration_a_cycle"])
        self.reserve = self.vtrule and bool(st["reserve_vset_slot"])
        self.earlier = bool(st["micro_ops_take_earlier_slots"])
        self.missue = m.get("mem_issue") if st["memory_issue_and_service"] else None
        self.sbuf = m.get("store_buffer")
        self.apart = bool(self.missue and self.sbuf and self.ports)
        self.use = {}           # cycle -> {pool or rate key: used}
        self.top = -1           # the latest cycle anything was ever added to (find_after's end)
        self.cfg = {}           # cycle -> [{configuration: ops}, {vector length: load and store ops}]
        self.reqs = {}          # what an op needs -> its requirement (req): a block has few that differ

    def limits(self, cls):
        """[(pool, a cycle)] the micro-ops of class `cls` are counted against."""
        out = [("w", self.width)]
        if cls in ("load", "store") and getattr(self, "apart", False):
            return out + [("missue", self.missue)]
        if cls == "valu" and self.valu:
            out.append(("valu", self.valu))
        elif cls in ("load", "store"):
            if self.ports:
                out.append((cls, self.ports[0] if cls == "load" else self.ports[1]))
                out.append(("mem", self.ports[2]))
            elif self.mem:
                out.append(("mem", self.mem))
        return out

    def span(self, cls, k, vt=False):
        """Cycles the `k` micro-ops of class `cls` take at the least; `vt`: of an op that asks a vector
        configuration (with the reserved slot, one slot of the width less a cycle)."""
        if cls is None or k <= 0:
            return 1
        if cls == "load" and self.apart:           # the cycles the load ports serve it in: its value's edge
            return max(1, -(-k // self.ports[0]))
        per = min(c - (1 if (pool == "w" and vt and self.reserve) else 0) for pool, c in self.limits(cls))
        if per <= 0:
            raise Unorderable("calendar: no cycle takes a micro-op of class %r (the width %d)" % (cls, self.width))
        return max(1, -(-k // per))

    def asks_vt(self, m, i):
        """Whether op i asks a vector configuration of its cycles: only under the switch, and not a unit's op with
        state (the issue model: no vsetvli before it)."""
        return bool(self.vtrule and m["vt"][i] and not m["role"][i])

    def req(self, m, i):
        """The requirement of op i of the model."""
        cls = m["cls"][i]
        if cls is None:
            return None
        k = int(m["mops"][i])
        vt = tuple(m["vt"][i]) if self.asks_vt(m, i) else None
        # a unit's instruction with a result: the commit waits for the result, and the issue with it (the class
        # text: `waits`)
        waits = max(0, int(m["lat"][i]) - 1) if (cls == "unit" and m["result"][i] and not m["asyn"][i]) else 0
        key = (cls, k, vt, waits, () if m["asyn"][i] else tuple(m["holds"][i]),
               () if m["asyn"][i] else tuple(m["room"][i]))
        got = self.reqs.get(key)
        if got is None:
            holds = tuple((k_, float(c_), float(a_)) for k_, c_, a_ in key[4] if a_ > 0)
            room = tuple((k_, float(c_)) for k_, c_ in key[5])
            got = self.reqs[key] = (cls, k, self.limits(cls), self.span(cls, k, vt is not None), holds, room, vt,
                                    cls in ("load", "store"), waits)
        return got

    # -- vector configuration of a cycle
    def _vt_fits(self, c, vt, memonly):
        for d in range(-(self.gap - 1), self.gap):
            got = self.cfg.get(c + d)
            if not got:
                continue
            strict, mem = got
            if d == 0 and memonly:
                if any(v[2] != vt[2] for v in strict) or any(vl != vt[2] for vl in mem):
                    return False
            elif d == 0:
                if any(v != vt for v in strict) or any(vl != vt[2] for vl in mem):
                    return False
            elif any(v != vt and not (memonly and v[2] == vt[2]) for v in strict):
                return False
        return True

    def _vt_count(self, c, vt, memonly, by):
        got = self.cfg.setdefault(c, [{}, {}])
        key, d = (vt[2], got[1]) if memonly else (vt, got[0])
        was = sum(got[0].values()) + sum(got[1].values())
        d[key] = d.get(key, 0) + by
        if not d[key]:
            del d[key]
        now = sum(got[0].values()) + sum(got[1].values())
        if self.reserve and (was == 0) != (now == 0):
            u = self.use.setdefault(c, {})
            u["w"] = u.get("w", 0) + (1 if now else -1)
        if not now:
            del self.cfg[c]

    # -- one requirement at one cycle
    def _free(self, r, c):
        """Micro-op slots cycle c has left for requirement r (0: also when its vector configuration does not fit)."""
        limits, vt, memonly = r[2], r[6], r[7]
        if vt is not None and not self._vt_fits(c, vt, memonly):
            return 0
        u = self.use.get(c) or {}
        if u.get("waits"):
            return 0
        free = self.width
        for pool, lim in limits:
            left_ = lim - u.get(pool, 0)
            if left_ < free:
                free = left_
        if vt is not None and self.reserve and c not in self.cfg:
            free = min(free, self.width - u.get("w", 0) - 1)        # the vsetvli's slot would go with it
        return max(0, int(free + EPS))

    def _takes(self, r, b, floor=None):
        """[(cycle, micro-ops)] and [(cycle, rate, amount)] of requirement r placed at b, or None: no fit.
        `floor` (with micro_ops_take_earlier_slots): the first cycle a micro-op of it may be issued in -- what
        cycles b .. b + span - 1 do not take is taken in b - 1 down to floor, the last cycle taking one at
        least."""
        cls, k, limits, span, holds, room, vt, memonly = r[:8]
        if self.apart and cls in ("load", "store"):
            return self._takes_apart(r, b)
        take, left = [], k
        for j in range(span):
            c = b + j
            if vt is not None and not self._vt_fits(c, vt, memonly):
                if self.earlier and floor is not None and j < span - 1:
                    continue
                return None
            f = min(left, self._free(r, c))
            if j == 0 and f <= 0 and not (self.earlier and floor is not None and span > 1):
                return None
            if f:
                take.append((c, f))
                left -= f
        if left:
            if not (self.earlier and floor is not None) or not take or take[-1][0] != b + span - 1:
                return None
            c = b - 1
            while left and c >= floor:
                f = min(left, self._free(r, c))
                if f:
                    take.append((c, f))
                    left -= f
                c -= 1
            if left:
                return None
        u = self.use.get(b) or {}
        for key, cap in room:
            if u.get(key, 0.0) >= cap - EPS:
                return None
        rates = self._rates(holds, b)
        if rates is None:
            return None
        for c in range(b + 1, b + 1 + r[8]):
            if (self.use.get(c) or {}).get("w"):
                return None
            rates.append((c, "waits", 1))
        return take, rates

    def _rates(self, holds, b):
        """[(cycle, rate, amount)] of the holds taken from cycle b on, or None: a cycle has not that much left."""
        rates = []
        for key, cap, amount in holds:
            c, rest = b, amount
            while rest > EPS:
                a = min(rest, cap)
                if (self.use.get(c) or {}).get(key, 0.0) + a > cap + EPS:
                    return None
                rates.append((c, key, a))
                rest -= a
                c += 1
        return rates

    def _issue_alone(self, r):
        """Requirement r without its holds, and without the room on what it holds: what its issue asks of a cycle
        when its unit queues it (model "ahead")."""
        held = set(h[0] for h in r[4])
        return r[:4] + ((), tuple(x for x in r[5] if x[0] not in held)) + r[6:]

    def find_ahead(self, r, t, te, ahead):
        """(b, e) for a requirement whose unit queues it up to `ahead` cycles (model "ahead"): e, the first cycle
        >= te from which its holds fit; b, the first cycle of [max(t, e - ahead), e] that takes its micro-ops (t:
        the first cycle it may be issued in). When no cycle of that range takes them, the next e."""
        issue = self._issue_alone(r)
        e = max(t, te)
        while True:
            if self._rates(r[4], e) is not None:
                for b in range(max(t, e - ahead), e + 1):
                    if self._takes(issue, b) is not None:
                        return b, e
            if e > self.top + self.gap:
                raise Unorderable("calendar: a requirement of %d micro-op(s) of class %r fits no empty cycle"
                                  % (r[1], r[0]))
            e += 1

    def find_waiting(self, r, lo, t):
        """For a requirement that waits (`waits`) and whose result's time starts at t: the issue cycle c, lo <= c < t,
        of an op placed before whose wait still runs in t - 1 -- the core issues nothing from c + 1 to t either
        way, so r issued in c, behind that op, waits beside it instead of after it. Returns (c, r with the cycles
        of that op's wait as its own), or (None, r) when there is none or r does not fit there. The t - c cycles
        r waits past that op's wait are not kept free: what was placed behind the first wait before r stays, and
        slips by them in the core (not modelled; under the first op's wait, so less than it)."""
        c = t - 1
        while c >= lo and (self.use.get(c) or {}).get("waits"):
            c -= 1
        if c < lo or c == t - 1:
            return None, r
        end = t
        while (self.use.get(end) or {}).get("waits"):
            end += 1
        beside = r[:8] + (end - 1 - c,)
        return (c, beside) if self._takes(beside, c) is not None else (None, r)

    def add_ahead(self, r, b, e):
        """r issued at b with its holds taken from e on (find_ahead's). Returns what remove() takes back."""
        got = self._takes(self._issue_alone(r), b)
        rates = self._rates(r[4], e)
        if got is None or rates is None:
            raise Unorderable("calendar: a requirement added where it does not fit (cycle %d, holds from %d)" % (b, e))
        got = (got[0], rates)
        self._apply(r, got, 1)
        return got

    def _takes_apart(self, r, b):
        """_takes of a vector load or store with memory_issue_and_service. Issued from b, mem_issue a cycle of
        loads and stores together, in ceil(k / mem_issue) cycles. A load's micro-ops are served by the load ports
        (and the ports of both) in b .. b + span - 1, all of them -- its value counts from the last, the edge the
        graph has. A store's are served by the store ports (and those of both) at the first cycles from b that
        have one; the buffer holds what is not yet served, so the last is served no later than
        ceil(store_buffer / store ports) cycles after the last is issued."""
        cls, k, limits, span, holds, room, vt, memonly = r[:8]
        loads, stores, both = self.ports
        take, left, c = [], k, b
        ispan = -(-k // min(self.missue, self.width))
        for j in range(ispan):
            c = b + j
            if vt is not None and not self._vt_fits(c, vt, memonly):
                return None
            u = self.use.get(c) or {}
            free = min(self.width - u.get("w", 0), self.missue - u.get("missue", 0))
            if vt is not None and self.reserve and c not in self.cfg:
                free = min(free, self.width - u.get("w", 0) - 1)
            f = min(left, max(0, int(free + EPS)))
            if j == 0 and f <= 0:
                return None
            if f:
                take.append((c, f))
                left -= f
        if left:
            return None
        left, c = k, b
        own, cap = ("load", loads) if cls == "load" else ("store", stores)
        end = b + span - 1 if cls == "load" else b + ispan - 1 + -(-self.sbuf // stores)
        while left and c <= end:
            u = self.use.get(c) or {}
            f = min(left, max(0, int(min(cap - u.get(own, 0), both - u.get("mem", 0)) + EPS)))
            if f:
                take.append((c, f, (own, "mem")))
                left -= f
            c += 1
        if left:
            return None
        return take, []

    def fits(self, r, b):
        return r is None or self._takes(r, b) is not None

    def find_after(self, r, t, floor=None):
        """The first cycle >= t where r fits. The calendar has no end: past everything placed every cycle is the
        empty one, and a requirement that does not fit there fits nowhere (Unorderable)."""
        if r is None:
            return t
        while self._takes(r, t, floor) is None:
            if t > self.top + self.gap:
                raise Unorderable("calendar: a requirement of %d micro-op(s) of class %r fits no empty cycle"
                                  % (r[1], r[0]))
            t += 1
        return t

    def find_before(self, r, t, lo, floor=None):
        """The last cycle in [lo, t] where r fits, or None."""
        if r is None:
            return t if t >= lo else None
        while t >= lo:
            if self._takes(r, t, floor) is not None:
                return t
            t -= 1
        return None

    def add(self, r, b, floor=None):
        """r placed at b (it must fit). Returns what remove() takes back."""
        if r is None:
            return None
        got = self._takes(r, b, floor)
        if got is None:
            raise Unorderable("calendar: a requirement added where it does not fit (cycle %d)" % b)
        self._apply(r, got, 1)
        return got

    def remove(self, r, got):
        """Take back what add() returned."""
        if r is not None and got is not None:
            self._apply(r, got, -1)

    def _apply(self, r, got, sign):
        take, rates = got
        vt, memonly = r[6], r[7]
        for e in take:
            c, f = e[0], e[1]
            served = len(e) > 2                 # (cycle, micro-ops, pools): the scratchpad's part, no issue
            if vt is not None and not served:
                self._vt_count(c, vt, memonly, sign)
            u = self.use.setdefault(c, {})
            for pool in (e[2] if served else [p for p, _ in r[2]]):
                u[pool] = u.get(pool, 0) + sign * f
            if c > self.top:
                self.top = c
        for c, key, a in rates:
            u = self.use.setdefault(c, {})
            u[key] = u.get(key, 0.0) + sign * a
            if c > self.top:
                self.top = c


# ---- the graph [N 2] ----------------------------------------------------------------------------------------------
def build_graph(m, st, extra=()):
    """The dependency graph of the block: nodes, per node its incoming edges E[i] = {pred: latency} and outgoing
    S[i], the data operands R[i] and users U[i] (through ops that are no instruction), with the capacity edges and
    `extra` ((pred, succ) pairs in program order, latency 0: what the caller's walk of the declarations asked).
    MEM[i]: the predecessors whose edge to i is (also) a memory dependence -- the reference's flag bit of an edge
    [N 2 Edge; edge 5]: a dependence between two ops that access memory (kind 'access') that is no order of one
    unit's ops; an edge that is also a data edge keeps the flag only when the op reads nothing of the other.

    Edge latencies (cycles, whole; one edge a pair, the largest of what applies [N 2 UpdateEdge]):
      an async op -> an op it completes at          its latency (model async_lat, completes)
      p's result read by i                          span(p) - 1 + lat(p): the cycles its micro-ops take beyond the
                                                    first, then its result's latency [N 2 edge 2, adapted]
      a pop's producer -> the pop                   the push's delay (push_delay) [N 2 edge 3]
      two ops of a unit (its cells)                 the first one's whole cycles on a rate the second waits for
                                                    (floor(amount / capacity): ops that share a cycle's capacity
                                                    may issue together)
      any other (a shared resource, an op of         setting order_edge_latency: 1, the reference's memory, barrier
      unknown effects)                              and event edges [N 2 edges 1, 5, 6, 7]. (With 0 an op every
                                                    load depends on is at distance 0 of all of them, and the dense
                                                    anchoring of stage 1 spreads through it.)
    A node that is no instruction (and is no node: switch no_instruction_nodes) hands its incoming edges to its
    dependents, latencies added, and its data operands to its readers."""
    n = m["n"]
    as_node = bool(st["no_instruction_nodes"])
    node = [as_node or not m["noinst"][i] for i in range(n)]
    cal = Calendar(m, st)
    span = [cal.span(m["cls"][i], m["mops"][i], cal.asks_vt(m, i)) for i in range(n)]
    out = [0 if m["noinst"][i] else span[i] - 1 + int(m["lat"][i]) for i in range(n)]
    role, asyn, prod = m["role"], m["asyn"], m["producer"]
    order_lat = int(st["order_edge_latency"])
    rset = [set(r) for r in m["reads"]]
    roomk = [set(k for k, _ in m["room"][i]) for i in range(n)]

    kind, completes = m["kind"], [set(c) for c in m["completes"]]

    def memory(p, i):
        return (kind[p] == "access" and kind[i] == "access" and p not in rset[i] and prod[i] != p
                and not (role[p] and role[i] and role[p][0] == role[i][0]))

    def lat(p, i, port=None):
        """The edge's latency; `port` (a dict) takes {p: the latency without the rate term} when i waits for
        room on a rate p holds."""
        if asyn[p] and p in completes[i]:
            return int(m["async_lat"][p])
        if p in rset[i]:
            l_ = out[p]
        elif prod[i] == p or (role[p] and role[i] and role[p][0] == role[i][0]):
            l_ = 0                              # a unit's own order: what follows
        else:
            l_ = order_lat
        if prod[i] == p:
            l_ = max(l_, int(m["push_delay"][p]))
        if roomk[i] and m["holds"][p]:
            l0 = l_
            for k_, c_, a_ in m["holds"][p]:
                if a_ > 0 and k_ in roomk[i]:
                    l_ = max(l_, int(math.floor(a_ / c_ + EPS)))
                    if port is not None:
                        port[p] = l0
        return l_

    E = [dict() for _ in range(n)]
    R = [set() for _ in range(n)]
    MEM = [set() for _ in range(n)]
    PORT = [dict() for _ in range(n)]       # per node: {pred that holds a rate the node waits for room on: the
    #                                         edge's latency without that wait (the unit's order alone)}
    through = {}            # an op that is no node -> ({real pred: latency}, the real ops whose result it carries)

    def add(p, i, l_):
        if l_ > E[i].get(p, -1):
            E[i][p] = l_

    for i in range(n):
        if node[i]:
            ins = list(m["preds"][i])
            if prod[i] is not None and prod[i] not in ins:
                ins.append(prod[i])
            for p in ins:
                if p >= i:
                    raise Unorderable("a dependency of op %d on a later op (%d)" % (i, p))
                if node[p]:
                    add(p, i, lat(p, i, PORT[i]))
                    if p in rset[i]:
                        R[i].add(p)
                    elif memory(p, i):
                        MEM[i].add(p)
                else:
                    e_, r_ = through[p]
                    for q, l_ in e_.items():
                        add(q, i, l_)
                    if p in rset[i]:
                        R[i] |= r_
        else:
            e_, r_ = {}, set()
            for p in m["preds"][i]:
                if node[p]:
                    e_[p] = max(e_.get(p, 0), lat(p, i))
                    if p in rset[i]:
                        r_.add(p)
                else:
                    pe, pr = through[p]
                    for q, l_ in pe.items():
                        e_[q] = max(e_.get(q, 0), l_)
                    if p in rset[i]:
                        r_ |= pr
            through[i] = (e_, r_)
    ncap = capacity_edges(m, E)
    nextra = 0
    for p, i in extra:
        if not (0 <= p < i < n) or not node[p] or not node[i]:
            raise Unorderable("an extra edge %d -> %d that is not in program order" % (p, i))
        if p not in E[i]:
            nextra += 1
        add(p, i, 0)
    S = [dict() for _ in range(n)]
    for i in range(n):
        for p, l_ in E[i].items():
            S[p][i] = l_
    U = [[] for _ in range(n)]
    esc = list(m["escapes"])
    for i in range(n):
        if node[i]:
            for p in R[i]:
                U[p].append(i)
        elif m["escapes"][i]:
            for p in through[i][1]:
                esc[p] = True
    return {"n": n, "node": node, "E": E, "S": S, "R": R, "U": U, "MEM": MEM, "esc": esc, "span": span,
            "through": through, "PORT": PORT,
            "capacity_edges": ncap, "extra_edges": nextra}


def capacity_edges(m, E):
    """The room of the units as edges, added to E; returns how many are new. For each resource (unit, r), with H what
    the unit holds of it at the block's entry, the ops that add to it k = 1.. (amounts a_k) and those that take of
    it j = 1.. (amounts b_j), each in program order: need_k = H + a_1 + .. + a_k - budget; when need_k > 0, the edge
    (taker j -> adder k), j the first with b_1 + .. + b_j >= need_k, latency 0.

    The reference's FIFO-room hazard: 'a push that would overflow goes after the pop that frees the entry'
    [N 2 edge 3: that it is made while the graph is built is I; question A3]. It is exact when a unit's adders keep
    their order and its takers theirs (the chains) AND the amounts do not depend on how the two interleave. A unit
    whose amounts do (a push that forgets what a pop did not take) is held to its budget by the caller's walk of the
    produced order, not by these edges."""
    push, pop = {}, {}
    for i in range(m["n"]):
        for u_, r_, d_ in m["amt"][i]:
            if d_ > 0:
                push.setdefault((u_, r_), []).append((i, d_))
            elif d_ < 0:
                pop.setdefault((u_, r_), []).append((i, -d_))
    new = 0
    for key, ps in push.items():
        cum, q, freed, j = m["held0"].get(key, 0), pop.get(key, []), 0, -1
        cap = m["budget"][key]
        for i, a in ps:
            cum += a
            need = cum - cap
            if need <= EPS:
                continue
            while freed < need - EPS:
                j += 1
                if j >= len(q):
                    raise Unorderable("unit %s holds %s of %s at op %d and no op of the block frees it (budget %s)"
                                      % (key[0], cum - freed, key[1], i, cap))
                freed += q[j][1]
            if q[j][0] > i:
                raise Unorderable("program order overfills unit %s (%s) at op %d" % (key[0], key[1], i))
            if q[j][0] not in E[i]:
                new += 1
                E[i][q[j][0]] = 0
    return new


def segments(m, G):
    """The block cut into the reference's basic blocks [N 1 Scope], [(is a boundary, [ops])] in program order: a
    boundary op is a segment of its own and keeps its place; the nodes between two are a segment the stages order. Ops
    that are no nodes are in none. (The reference's wait for a transfer closes its block [N 1 barrier opcodes]; here it
    is a node like another, behind its transfer by the transfer's latency.)"""
    out, cur = [], []
    for i in range(m["n"]):
        if not G["node"][i]:
            continue
        if m["boundary"][i]:
            if cur:
                out.append((False, cur))
                cur = []
            out.append((True, [i]))
        else:
            cur.append(i)
    if cur:
        out.append((False, cur))
    return out


# ---- which ops are critical [N 3 IsCriticalNode] ----------------------------------------------------------------
def is_critical(m, i, stores_critical):
    """An async op; a push, pop or sync op of a unit that is not `on_demand`; a vector store when stores are
    critical. The reference: pops from / pushes to a result FIFO, writers of architectural state, every DMA op --
    and NOT the pushes and result pops of one unit, by an opcode test (model on_demand: the unit's declaration)."""
    if stores_critical and m["store"][i]:
        return True
    if m["asyn"][i]:
        return True
    r = m["role"][i]
    return bool(r) and r[0] not in m["on_demand"]


def length_to_end(G, nodes, sid, seg, ln):
    """[N 3.2] len(n) = max over successors s in the segment of (lat(n, s) + len(s)); edge latencies only.
    `nodes` in a topological order; returns the largest."""
    top = 0
    E = G["E"]
    for x in reversed(nodes):
        lx = ln[x]
        if lx > top:
            top = lx
        for p, l_ in E[x].items():
            if seg[p] == sid and l_ + lx > ln[p]:
                ln[p] = l_ + lx
    return top


def hoist(m, G, nodes, sid, seg, ln, stores_critical):
    """[N 3.5] HoistTowardsCriticalOperands: an op that reads a critical op (or a vector load behind a critical
    vector store) becomes as urgent as it; an async op as early as its operands allow; then the backward pass
    again. Rewrites ln, returns the largest."""
    L = max([ln[x] for x in nodes] + [0])
    E, R, MEM = G["E"], G["R"], G["MEM"]
    len0, est, est2, crit = {}, {}, {}, {}
    for x in nodes:
        len0[x] = ln[x]
        cx = is_critical(m, x, stores_critical)
        new, e1, e2 = ln[x], 0, 0
        for p, l_ in E[x].items():
            if seg[p] != sid:
                continue
            e1 = max(e1, est[p] + l_)
            # [N 3.5; Q 15] the predecessor's latest start under the first lengths when it is of the vector
            # domain, makes a vector or mask result, or is a register producer behind a memory dependence (the
            # reference's fourth case, a memory barrier, is no op of a segment here: it is a boundary)
            late = m["vector"][p] or m["mask"][p] or (p in MEM[x] and produces_register(m, G, p))
            e2 = max(e2, (L - len0[p] if late else est2[p]) + l_)
            # IsOperandOf [Q 15]: any operand, or a push and the pop of its result
            if crit[p] and (p in R[x] or m["producer"][x] == p or (m["load"][x] and m["store"][p])):
                new = max(new, ln[p] - l_)
                cx = True
        e2 = max(e1, e2)
        if m["asyn"][x]:
            new = max(new, L - e2)
        est[x], est2[x], crit[x] = e1, e2, cx
        ln[x] = min(L - e1, new)
    return length_to_end(G, nodes, sid, seg, ln)


def stores_are_critical(m, G, nodes, sid, seg, st):
    """[N 3.1] stores_critical: a custom call, no critical op but async ones, and no vector store with a vector
    load among its successors (AllStoresAreSink)."""
    if not st["region_is_custom_call"]:
        return False
    if any(is_critical(m, x, False) and not m["asyn"][x] for x in nodes):
        return False
    S = G["S"]
    return not any(m["store"][x] and any(seg[s] == sid and m["load"][s] for s in S[x]) for x in nodes)


class _Map:
    """The reference's std::map topo -> node of [N 3.8]. Every op here has a program position, so its Drain is:
    the entries taken out, all of them, and emitted in program order (the map's own order, the topological index,
    only orders ops that have no program position). An entry added while they are emitted stays for the next
    drain."""

    def __init__(self):
        self.d = set()

    def put(self, x):
        self.d.add(x)

    def drop(self, x):
        self.d.discard(x)

    def __contains__(self, x):
        return x in self.d

    def drain(self, emit):
        xs = sorted(self.d)
        self.d = set()
        for x in xs:
            emit(x)


def accumulation_weights(m, G, nodes, sid, seg):
    """[N 3.7a; Q 3] D.f70. An accumulation op: exactly two incoming edges, two different operands, of an
    associative class (model "assoc"). It shares its group with its sole user when it has one outgoing edge, one
    user, and that user is an accumulation op of the same class. Every op of a group gets the count of the ops
    that joined the group's last op. {op: weight} (absent: 0)."""
    assoc = m.get("assoc")
    if not assoc:
        return {}
    E, S, R, U = G["E"], G["S"], G["R"], G["U"]

    def acc(x):
        return assoc[x] is not None and len(E[x]) == 2 and len(set(R[x])) == 2

    def shares(x):
        if len(S[x]) != 1 or len(U[x]) != 1:
            return None
        s_ = next(iter(S[x]))
        return s_ if (U[x][0] == s_ and seg[s_] == sid and acc(s_) and assoc[s_] == assoc[x]) else None
    rep, f = {}, {}
    for x in reversed(nodes):
        if not acc(x):
            continue
        s_ = shares(x)
        r = rep[s_] if s_ is not None else x
        rep[x] = r
        if r != x:
            f[r] = f.get(r, 0) + 1
    return {x: f.get(r, 0) for x, r in rep.items() if f.get(r, 0)}


# ---- stage 1 [N 3] -----------------------------------------------------------------------------------------------
def stage1(m, G, nodes, sid, seg, st):
    """The critical order of one segment (`nodes`: its nodes in program order, which is a topological order and
    the reference's `seq`: every node here has a program position). Returns (order, info).
    Follows [N 3.1]: lengths to the end, hoisting, the critical ops sorted, the dense preparation, then one
    ScheduleCritical a critical op and the rest in program order.

    The sort [N 3.1, 3.6, both O asm]: by (-len, topological index) and then every run of equal -len whose ops
    all have a program position sorted again by that position. Every op here has one, so the order is (-len,
    program position) and the topological index decides nothing: it is not computed. (The reference's index is
    that of Kahn's algorithm with a stack [Q 1], not the program position; it would order only ops that a graph
    optimization added without a position. The same holds for the maps of [N 3.8], whose Drain emits runs of
    positioned ops by position: _Map.)"""
    E, S = G["E"], G["S"]
    sc = stores_are_critical(m, G, nodes, sid, seg, st)
    ln = {x: 0 for x in nodes}
    length_to_end(G, nodes, sid, seg, ln)
    L = hoist(m, G, nodes, sid, seg, ln, sc)
    C = [x for x in nodes if is_critical(m, x, sc)]
    C.sort(key=lambda x: (-ln[x], x))                               # [N 3.6] $_1 then $_2
    cset = set(C)
    indeg = {x: sum(1 for p in E[x] if seg[p] == sid) for x in nodes}
    anchor, members = {}, {}
    dense = not (len(C) * st["dense_ratio"] < len(nodes) and not sc)        # [N 3.1]
    if dense and C:
        # [N 3.7] PREP_DENSE. (a) the accumulation weight D.f70 (accumulation_weights). (b)
        # CalculateClosestCriticalNode: Dijkstra from every critical op at distance 0, over incoming and outgoing
        # edges, cost = the larger weight of the edge's two ops + latency x max(out-degree of the edge's source,
        # in-degree of its target)^2, the latter 0 for a vector store -> vector load edge taken backwards [Q 4];
        # an op within the cap takes the anchor of the closest.
        # (c) GroupNodes: not for a custom call. (d) the members of each anchor, in program order.
        cap, lmin = st["anchor_distance_cap"], st["anchor_min_edge_latency"]
        outdeg = {x: sum(1 for s in S[x] if seg[s] == sid) for x in nodes}
        # The degrees of the cost are those of the reference's graph: its vector load or store holds its address
        # (a base register and an offset in the instruction), where here the address is scalar ops of its own
        # that the access reads. A memory access's in-degree counts no scalar op it reads: with them a store
        # is that many squared farther from the op whose result it stores than the reference's store is, and
        # takes the anchor of a later load of what it wrote instead -- its value then waits in registers
        # from its op to that load.
        R_ = G["R"]
        indeg_c = {x: (sum(1 for p in E[x] if seg[p] == sid and not (p in R_[x] and not m["vector"][p]))
                       if (m["load"][x] or m["store"][x]) else indeg[x]) for x in nodes}
        f70 = accumulation_weights(m, G, nodes, sid, seg) if st["accumulation_weight"] else {}
        dist, pq, cnt = {}, [], 0
        for c in C:
            anchor[c], dist[c] = c, 0
            pq.append((0, cnt, c))
            cnt += 1
        heapq.heapify(pq)
        while pq:
            d, _, x = heapq.heappop(pq)
            if d != dist[x]:
                continue
            for p, l_ in E[x].items():
                if seg[p] != sid:
                    continue
                cost = 0 if (m["store"][p] and m["load"][x]) else max(l_, lmin) * max(outdeg[p], indeg_c[x]) ** 2
                nd = d + max(f70.get(p, 0), f70.get(x, 0)) + cost
                if nd < cap and (p not in anchor or nd < dist[p]):
                    anchor[p], dist[p] = anchor[x], nd
                    heapq.heappush(pq, (nd, cnt, p))
                    cnt += 1
            for s, l_ in S[x].items():
                if seg[s] != sid:
                    continue
                free = st["dense_outgoing_store_load_free"] and m["store"][x] and m["load"][s]
                cost = 0 if free else max(l_, lmin) * max(outdeg[x], indeg_c[s]) ** 2
                nd = d + max(f70.get(x, 0), f70.get(s, 0)) + cost
                if nd < cap and (s not in anchor or nd < dist[s]):
                    anchor[s], dist[s] = anchor[x], nd
                    heapq.heappush(pq, (nd, cnt, s))
                    cnt += 1
        mc = sc if st["members_exclude_store_critical"] else False
        for x in nodes:
            if x in anchor and not is_critical(m, x, mc):
                members.setdefault(anchor[x], []).append(x)
    # [N 3.8] the emit machinery (the maps are sets here: _Map).
    done, out = set(), []
    ready, not_ready = _Map(), _Map()
    first, last = nodes[0], nodes[-1]
    nxt = {}                    # program index -> the next index not yet emitted (path-compressed), for the window

    def unemitted_from(x):
        path = []
        while x <= last and (x in done or seg[x] != sid):
            path.append(x)
            x = nxt.get(x, x + 1)
        for y in path:
            nxt[y] = x
        return x

    def emit(x, erase_ready):
        if x in done:
            return
        if indeg[x] != 0:
            not_ready.put(x)
            return
        done.add(x)
        out.append(x)
        for s in S[x]:
            if seg[s] != sid:
                continue
            indeg[s] -= 1
            if indeg[s] == 0 and (m["store"][s] or s in not_ready):
                not_ready.drop(s)
                ready.put(s)            # eager stores: flushed at the start of the next critical step
        if erase_ready:
            ready.drop(x)

    import bisect
    crit_seqs = sorted(C)
    for c in C:
        ready.drain(lambda x: emit(x, False))                       # 1
        M, blocked = _Map(), set()

        def add_with_ancestors(start):
            """The op and its ancestors not yet emitted join M, unless one of them is critical or blocked."""
            visited, stack = {start}, [(start, iter(E[start]))]
            while stack:
                x, it = stack[-1]
                for p in it:
                    if seg[p] != sid or p in done or p in visited or p in M:
                        continue
                    if p in blocked or p in cset:
                        blocked.update(y for y, _ in stack)
                        return False
                    visited.add(p)
                    stack.append((p, iter(E[p])))
                    break
                else:
                    stack.pop()
            for x in visited:
                M.put(x)
            return True
        if not add_with_ancestors(c):                               # 2 (the reference's RET_CHECK, line 0x5d7)
            raise Unorderable("stage 1: the critical op %d has a critical ancestor that is not emitted" % c)
        for x in members.get(c, ()):                                # 3
            if x not in done and not add_with_ancestors(x):
                not_ready.put(x)
        k = bisect.bisect_left(crit_seqs, c)                        # 4: the window since the critical op before
        lo = crit_seqs[k - 1] + 1 if k > 0 else first
        del crit_seqs[k]
        x = unemitted_from(lo)
        while x < c:
            a = anchor.get(x)
            if not (a is not None and (a == c or a not in done)):
                M.put(x)
            x = unemitted_from(x + 1)
        M.drain(lambda x: emit(x, True))                            # 5
    for x in nodes:                                                 # the rest, in program order
        if x not in done:
            done.add(x)
            out.append(x)
    return out, {"ops": len(nodes), "critical": len(C), "L": L, "dense": bool(dense and C), "stores_critical": sc,
                 "anchored": sum(len(v) for v in members.values())}


# ---- stage 2 [N 4] -----------------------------------------------------------------------------------------------
def produces_register(m, G, i):
    """The reference's 'produces a register' (a predicate, scalar, vector mask or vector result): an op with a
    result that an instruction makes -- not a constant (made again at its uses)."""
    return bool(m["result"][i]) and not m["const"][i] and not m["store"][i]


def side_effecting(m, i):
    """The reference's LloInstructionIsSideEffecting: an op that pushes or pops a FIFO or writes machine state
    [Q 9: every unit's result pop is; a vector load is not] -- a unit's op with state, or an async op."""
    return bool(m["role"][i]) or bool(m["asyn"][i])


def stage2(m, G, order, sid, seg, cal, B, base, st, stats, forced, fixed_out):
    """[N 4.1, 4.2] One segment's stage-1 order placed on the calendar and sorted by (virtual cycle, position).
    B: op -> virtual cycle, over the block (filled here). Phases B (as soon as possible in the given order, a
    register producer no farther behind the frontier than the hoist range), C (which register producers may move
    toward their users), D (move them, latest first; a load or a mask that finds no cycle close enough is put there
    all the same and not counted: a forced placement) and E (the sort)."""
    n = len(order)
    E, S, R, U, esc = G["E"], G["S"], G["R"], G["U"], G["esc"]
    idx = {x: k for k, x in enumerate(order)}
    sc = stores_are_critical(m, G, order, sid, seg, st)             # [N 4.1 step 1]
    ln = {x: 0 for x in order}
    length_to_end(G, order, sid, seg, ln)
    hoist(m, G, order, sid, seg, ln, sc)                            # [N 4.1 step 3]
    req = [cal.req(m, x) for x in order]
    got = [None] * n
    floor = [None] * n          # the first cycle a micro-op of the op may be issued in: its operands are there
    reg = [produces_register(m, G, x) for x in order]
    has_users = [bool(U[x]) or esc[x] for x in order]
    R_ = st["hoist_range_for_register_producers"]
    thr = st["long_live_range_threshold"]
    cur_max = end_est = max_b = base
    one = st["one_time_line"]
    # An op its unit queues (model "ahead") is issued in B[x] and its holds are taken from F[x] >= B[x] on. What
    # follows its data -- the next op of the port it holds, the pop of its result -- is timed from F[x]; every
    # other edge from its issue. An op that may itself be queued waits for the port's op before it only with its
    # holds (te): its issue follows that op's by the unit's order alone.
    # An op that waits for its result, issued in the cycle of another that waits (Calendar.find_waiting): its
    # result's time starts at F[x] > B[x] for every edge out of it, and it stays where it is (phase C).
    ahead, PORT, F, beside = m.get("ahead") or (), G["PORT"], {}, set()
    for k, x in enumerate(order):                                   # ---- phase B
        t = te = base
        q = int(ahead[x]) if ahead else 0
        for p, l_ in E[x].items():
            # a predecessor of this segment (placed: the order is topological). One of another segment is of
            # another basic block: the reference's graph has no such edge [N 1 Scope]. (On the first
            # prototype's one time line it bounds with the cycle it got.)
            if seg[p] != sid and not one:
                continue
            at = B.get(p, 0)
            if p in F and (p in PORT[x] or m["producer"][x] == p or p in beside):
                at = F[p]
            if q and p in PORT[x]:
                te = max(te, at + l_)
                l_, at = PORT[x][p], B.get(p, 0)
            if at + l_ > t:
                t = at + l_
        if reg[k] and has_users[k]:
            # a scalar result: the whole range; a vector (or mask) result: the range over the divisor [N 4.2]
            div = 1 if not (m["regs"][x] or m["mask"][x]) else max(1, st["hoist_range_divisor"])
            lb = cur_max - (-(-R_ // div) + max(0, ln[x] - (end_est - cur_max)))
            if lb > t:
                stats["held_to_frontier"] += 1
                t = lb
        if q and req[k] is not None and req[k][4]:
            b, e = cal.find_ahead(req[k], t, te, q)
            got[k] = cal.add_ahead(req[k], b, e)
            if e > b:
                F[x] = e
                stats["issued_ahead"] += 1
                stats["ahead_cycles"] += e - b
        else:
            b = None
            if req[k] is not None and req[k][8]:
                # the first cycle the unit's order alone lets it be issued in: what it takes from a push need
                # not be there yet (it waits for it in the unit, as for its own result)
                lo = max([base] + [B.get(p, 0) + (0 if m["producer"][x] == p else l_) for p, l_ in E[x].items()
                                   if seg[p] == sid or one])
                b, req[k] = cal.find_waiting(req[k], lo, t)
            if b is not None:
                got[k] = cal.add(req[k], b)
                F[x] = t
                beside.add(x)
                stats["waits_beside"] += 1
            else:
                b = cal.find_after(req[k], t, t)
                got[k] = cal.add(req[k], b, t)
        B[x], floor[k] = b, t
        cur_max, end_est, max_b = max(cur_max, b), max(end_est, b + ln[x]), max(max_b, b)
    fixed, alap, lng, anchor = [False] * n, [0] * n, [False] * n, [None] * n
    for k in range(n - 1, -1, -1):                                  # ---- phase C1
        x = order[k]
        r = m["role"][x]
        pop = bool(r) and r[1] == "pop"
        flows = pop and st["on_demand_pops_flow" if r[0] in m["on_demand"] else "unit_pops_flow"]
        critical_pop = pop and r[0] not in m["on_demand"] and not flows            # the reference's Matres
        effect = side_effecting(m, x) and not flows
        # a pop that flows and whose result nothing reads (a result the kernel drops) is bound by its successors
        # alone -- the unit's order, the room it frees: fixed where phase B put it, it would hold every pop
        # before it of the unit's order there too
        drain = flows and reg[k] and not has_users[k]
        if ((not reg[k] or not has_users[k] or (not st["flowdown_side_effecting"] and effect) or critical_pop)
                and not drain) or x in beside:
            fixed[k], alap[k] = True, B[x]
            continue
        # [Q 10] over every successor of the graph that is placed (those of this segment: a later one is not yet)
        a = max_b
        ss = [s for s in S[x] if seg[s] == sid]
        for s in ss:
            a = min(a, alap[idx[s]] - S[x][s])
        alap[k] = a
        if ss:
            l1 = thr < max([B[x]] + [B[s] for s in ss]) - min([max_b] + [B[s] for s in ss])
            l2 = thr < max([B[x]] + [alap[idx[s]] for s in ss]) - min([max_b] + [alap[idx[s]] for s in ss])
            lng[k] = (l1 and l2) if st["long_range_needs_both"] else (l1 or l2)
    for k in range(n):                                              # ---- phase C2
        if fixed[k]:
            anchor[k] = k
            continue
        x = order[k]
        anc, conflict = None, False
        for p in sorted(R[x]):
            if seg[p] != sid or not produces_register(m, G, p):
                continue
            j = idx[p]
            if lng[j]:
                continue
            if alap[j] < alap[k] - thr:                             # a far operand
                if anc is None:
                    anc = j
                elif anc != j or conflict:
                    fixed[k] = True
            else:                                                   # a near operand: its anchor
                a = anchor[j]
                if a is None:
                    continue                                        # [Q 11]: one with no anchor is not read
                if anc is None:
                    anc = a
                elif a != anc:
                    conflict = True
        if conflict:
            fixed[k] = True
        anchor[k] = k if fixed[k] else anc
    stats["fixed"] += sum(fixed)
    stats["movable"] += n - sum(fixed)
    room, vm, vld = st["room_for_register_dependency"], st["max_mask_live_range"], st["max_load_live_range"]
    by_cycle = sorted(range(n), key=lambda k: (B[order[k]], k))
    for k in reversed(by_cycle):                                    # ---- phase D
        if fixed[k]:
            continue
        x = order[k]
        us = [B[u] for u in U[x] if u in B]
        if not us and not has_users[k]:                             # a pop that flows, of a result nothing reads
            us = [B[s] for s in S[x] if s in B]
        if not us:
            continue
        t = max(B[x], min(us))
        if t == B[x]:
            continue
        for s, l_ in S[x].items():
            if s in B:
                # with unit_pops_flow the room is a register dependency's only: an edge to an op that does not
                # read x (the order of a unit's pops) carries no register, and with the room on it every pop
                # of a unit would be held two cycles ahead of the next one, all the way back from the last
                reads = s in U[x] or not st["unit_pops_flow"]
                extra = room if (reads and (ln[x] - l_ - ln.get(s, 0)) < room) else 0
                t = min(t, B[s] - (l_ + extra))
        if t <= B[x]:
            continue
        # The reference searches [0, t] and then gives up a cycle that is no later than the op's own; searching
        # down to the op's own cycle + 1 (a load or a mask: no lower than its range allows) finds the same.
        near = vm if m["mask"][x] else vld if m["load"][x] else None
        lo = B[x] + 1 if near is None else max(B[x] + 1, t - near)
        if not st["find_before_keeps_own"]:
            cal.remove(req[k], got[k])
        b = cal.find_before(req[k], t, lo, floor[k])
        ok = b is not None
        if not ok and near is not None:
            b = t - near                                            # forced: put there, not counted in the calendar
        if b is not None and b > B[x]:
            if st["find_before_keeps_own"]:
                cal.remove(req[k], got[k])
            got[k] = cal.add(req[k], b, floor[k]) if ok else None
            if not ok:
                forced.append(x)
            stats["moved"] += 1
            stats["moved_cycles"] += b - B[x]
            B[x] = b
        elif not st["find_before_keeps_own"]:
            got[k] = cal.add(req[k], B[x], floor[k])
    fixed_out.extend(order[k] for k in range(n) if fixed[k])
    return [order[k] for k in sorted(range(n), key=lambda k: (B[order[k]], k))]     # ---- phase E


# ---- the block -------------------------------------------------------------------------------------------------
def order_block(m, st, extra=()):
    """The order of one block: {"order": every op of the model, "stage1": the nodes in stage 1's order (segments
    in program order), "B": per op its virtual cycle (None: no node), "forced": the ops phase D placed without
    counting them, "fixed": the ops phase C fixed, "segments": stage 1's facts a segment, "stats", "graph"}.
    Raises Unorderable."""
    from collections import defaultdict
    n = m["n"]
    G = build_graph(m, st, extra)
    segs = segments(m, G)
    seg = [-1] * n
    for sid, (_, xs) in enumerate(segs):
        for x in xs:
            seg[x] = sid
    cal = Calendar(m, st)
    B, top, longest = {}, 0, 0  # op -> virtual cycle; the latest cycle placed so far; the longest segment's last
    stats = defaultdict(int)
    s1, real, forced, fixed, info = [], [], [], [], []
    for sid, (boundary, xs) in enumerate(segs):
        one = st["one_time_line"]
        if boundary:
            # a boundary keeps its place. The reference gives it no cycle [Q 16]; on
            # the first prototype's one time line it stands behind everything placed and what it waits for
            x = xs[0]
            if one:
                B[x] = max([top] + [B[p] + l_ for p, l_ in G["E"][x].items() if p in B])
                top = B[x] + int(m["span_cycles"][x] or 0)
            s1.append(x)
            real.append(x)
            continue
        base = top if one else 0
        o1, inf = stage1(m, G, xs, sid, seg, st)
        s1 += o1
        if st["stage2"] and len(xs) > 2:                            # [N 4.1 step 5]: runs of 1-2 nodes are untouched
            if not one:
                cal = Calendar(m, st)                               # a block's own tracker
            o2 = stage2(m, G, o1, sid, seg, cal, B, base, st, stats, forced, fixed)
        else:
            o2 = o1
            if one:
                for x in o1:
                    B[x] = base
        if st["configurations_adjacent"] and st["stage2"] and len(xs) > 2:
            o2 = configurations_adjacent(m, G, o2, B)
        inf["first_cycle"], inf["last_cycle"] = base, max([base] + [B[x] for x in o2 if x in B])
        longest = max(longest, inf["last_cycle"])
        info.append(inf)
        real += o2
        top = inf["last_cycle"]
    order = with_non_instructions(m, G, real)
    if st["loads_issue_at_their_reader"]:
        order = loads_lead_readers(m, at_first_need(m, order, m["load"]))
    if st["within_registers"]:
        kept, placed = registers.within(m, G, registers.few_registers(m, G, real), Calendar(m, st), configuration)
        within = with_non_instructions(m, G, kept)
        # the shorter of the two, each with the cycles its spills take
        now = top + registers.spill_cycles(m, order, Calendar(m, st))
        then = max(placed.values(), default=0) + registers.spill_cycles(m, within, Calendar(m, st))
        if then < now:
            order = within
            B.update(placed)
    order = at_first_need(m, order, m["settles"], last=True)
    if st["async_ops_lead"]:
        order = async_ops_lead(m, G, order)
    if sorted(order) != list(range(n)):
        raise Unorderable("the order is no permutation of the block's ops")
    return {"order": order, "stage1": s1, "B": [B.get(i) for i in range(n)], "forced": sorted(forced),
            "fixed": sorted(fixed), "segments": info, "stats": dict(stats),
            "graph": {"capacity_edges": G["capacity_edges"], "extra_edges": G["extra_edges"],
                      "nodes": sum(G["node"]), "virtual_cycles": longest}}


def configuration(m, i):
    """The vector configuration op i's instruction is issued under (element bits, registers, elements), or None:
    it asks none here -- no instruction, a scalar, an op that names no vector, a load or store (a whole register
    group's states its own element width and length; one of fewer elements does ask a vector length, which this
    does not read: it is then ordered as if it asked none). A unit's op that names no result is of its vector
    operand's configuration (its instruction is encoded under one like any vector instruction: llc sets it); an
    op between two element widths at one element count (a widening, a narrowing) is of the narrower one's, as
    the instruction set has it."""
    if m["cls"][i] is None or m["load"][i] or m["store"][i]:
        return None
    vt = tuple(m["vt"][i]) if m["vt"][i] else None
    for p in m["reads"][i]:
        v = m["vt"][p]
        if not v:
            continue
        if vt is None:
            vt = tuple(v)
        elif v[2] == vt[2] and v[0] < vt[0]:
            vt = tuple(v)
    return vt


def configurations_adjacent(m, G, order, B):
    """`order` (one segment's, sorted by virtual cycle) with the ops of each virtual cycle ordered so that those
    of one vector configuration stand together: first those of the configuration in force (that of the last op
    before), last those of the configuration the next cycle begins with. The calendar gave them one cycle and no
    order; the core issues in order, needs a vsetvli between two ops of different configurations, and a vsetvli
    ends the cycle's issue group. Within a cycle an op stays behind every op of the cycle it has an edge from;
    ops of one configuration, and ops that ask none, keep their order."""
    E = G["E"]
    cfg = {x: configuration(m, x) for x in order}
    groups, k, n = [], 0, len(order)
    while k < n:
        e = k
        while e < n and B[order[e]] == B[order[k]]:
            e += 1
        groups.append(order[k:e])
        k = e
    lead = [next((cfg[x] for x in g if cfg[x]), None) for g in groups]
    for i in range(len(groups) - 2, -1, -1):                        # a cycle that asks none: the next one's
        lead[i] = lead[i] or lead[i + 1]
    out, cur = [], None
    for i, group in enumerate(groups):
        asked = {cfg[x] for x in group if cfg[x]}
        if len(group) > 1 and len(asked | ({cur} if cur else set())) > 1:
            nxt = lead[i + 1] if i + 1 < len(groups) else None
            left = {x: j for j, x in enumerate(group)}
            while left:
                ready = [x for x in left if not any(p in left for p in E[x])]
                here = {cfg[x] for x in left if cfg[x]}
                last = nxt if (nxt in here and len(here) > 1 and nxt != cur) else None

                def rank(x):
                    c = cfg[x]
                    return 0 if (c is None or c == cur) else 2 if c == last else 1
                x = min(ready, key=lambda x: (rank(x), left[x]))
                del left[x]
                out.append(x)
                cur = cfg[x] or cur
        else:
            out += group
            for x in group:
                cur = cfg[x] or cur
    return out


def at_first_need(m, order, which, last=False):
    """`order` with each op of `which` that something depends on moved to right before the first op that does: a load
    (loads_issue_at_their_reader), a wait -- the core stands at it until its transfers have landed, so it stands where
    their data, or their buffers, are needed. It only moves later, and no later than that op, so it stays behind
    everything it depends on; those moved before the same op keep their order. `last`: one nothing of the block
    depends on goes behind every op."""
    n = len(order)
    pos = {x: k for k, x in enumerate(order)}
    lands = {}                  # op that moves -> position of the op it lands before
    for i in reversed(order):   # its dependents have landed when it is read
        if which[i] and last:
            lands.setdefault(i, n)
        at = lands.get(i, pos[i])
        for p in m["preds"][i]:
            if which[p]:
                lands[p] = min(lands.get(p, n), at)
    return sorted(order, key=lambda x: (lands[x], 0, pos[x]) if x in lands else (pos[x], 1, 0))


def registers_held(m, order, spilled=None):
    """Per position of `order`, the registers the core holds while that op is issued (its operands and its result
    together), when a core of m["registers"] registers keeps what fits and, whenever a result does not fit, gives
    up the value that is read again the latest (it is stored, and read back at its next reader) -- what a register
    allocator does with a value live over more than the registers hold. A value holds its register group from its
    op (or its read-back) to its last reader, or to the end when it escapes. `spilled`: a list each value given up
    while it is still to be read, and each read back, is added to as ("store" or "load", value); a value is stored
    once."""
    n, R, regs = m["n"], m["registers"], m["regs"]
    pos = {x: k for k, x in enumerate(order)}
    users = [[] for _ in range(n)]
    for i in range(n):
        for p in set(m["reads"][i]):
            if regs[p]:
                users[p].append(pos[i])
    for u in users:
        u.sort()
    nxt = [0] * n                                                   # per value: index of its next reader in users

    def next_use(v, k):
        u = users[v]
        while nxt[v] < len(u) and u[nxt[v]] <= k:
            nxt[v] += 1
        return u[nxt[v]] if nxt[v] < len(u) else (math.inf if m["escapes"][v] else -1)
    here, total, held, stored = {}, 0, [], set()
    for k, i in enumerate(order):
        pinned = {p for p in m["reads"][i] if regs[p]}
        for p in pinned:
            if p not in here:                                       # read back
                if spilled is not None:
                    spilled.append(("load", p))
                here[p] = regs[p]
                total += regs[p]
        if regs[i] and (users[i] or m["escapes"][i]):
            here[i] = regs[i]
            total += regs[i]
            pinned.add(i)
        while total > R:
            far = [(next_use(v, k), v) for v in here if v not in pinned]
            if not far:
                break
            end, v = max(far)
            total -= here.pop(v)
            if spilled is not None and end >= 0 and ("store", v) not in stored:
                stored.add(("store", v))
                spilled.append(("store", v))
        held.append(total)
        for p in list(pinned):
            if p in here and next_use(p, k) == -1:
                total -= here.pop(p)
    return held


def async_ops_lead(m, G, order):
    """`order` with each async op moved up to just behind the last op before it that it must follow: the async op
    or boundary before it -- async ops keep their order -- or the last op it depends on that is work of the core (an
    instruction with a vector operand or result, a memory access, a unit's op) or a wait. The scalar ops and those
    that are no instruction it depends on that stand behind that point move with it, in their order (switch
    `async_ops_lead`). An op moves only over ops it has no edge from.
    One that begins something held of a finite pool (model lives: a load's buffer, its semaphore) holds it over every
    op it passes: it passes only as many as leave each pool within what it allows (_Held)."""
    E = G["E"]
    held = _Held(m, order)

    def before(x):
        return set(m["preds"][x]) | set(E[x])

    def carried(x):      # a scalar value op or no instruction: it holds no register group and is no wait or boundary
        return m["noinst"][x] or (m["kind"][x] == "value" and not m["regs"][x] and not m["role"][x]
                                  and not m["asyn"][x])

    out, floor = [], 0   # floor: the position behind the last async op or boundary of `out`
    for x in order:
        if m["boundary"][x]:
            out.append(x)
            floor = len(out)
            continue
        if not m["asyn"][x]:
            out.append(x)
            continue
        need, at, todo = set(), floor, list(before(x))
        seen = set(todo)
        where = {y: k for k, y in enumerate(out[floor:], floor)}
        while todo:
            y = todo.pop()
            if y not in where:
                continue
            if carried(y):
                need.add(y)
                for z in before(y):
                    if z not in seen:
                        seen.add(z)
                        todo.append(z)
            else:
                at = max(at, where[y] + 1)
        at = held.lead(x, out, at)
        moved = [y for y in out[at:] if y in need]
        out[at:] = moved + [x] + [y for y in out[at:] if y not in need]
        floor = at + len(moved) + 1
    return out


def held_at(m, order):
    """({(pool, kind): [things held at each position of `order`]}): a thing (model lives) is held from the first of its
    ops to the last."""
    pos = {x: k for k, x in enumerate(order)}
    out = {}
    for pool, kind, ops in m["lives"]:
        d = out.setdefault((pool, kind), [0] * (len(order) + 1))
        d[min(pos[x] for x in ops)] += 1
        d[max(pos[x] for x in ops) + 1] -= 1
    for d in out.values():
        for k in range(1, len(d)):
            d[k] += d[k - 1]
        d.pop()
    return out


def holds(m, order):
    """{pool: (the most `order` holds of it, the most it may)}: the places of every kind -- as many as things of the
    kind are held at once -- against the pool's size, or program order's when that is more."""
    def total(o):
        out = dict.fromkeys(m["pools"], 0)
        for key, d in held_at(m, o).items():
            out[key[0]] += max(d) * m["amounts"][key]
        return out
    here, program = total(order), total(range(m["n"]))
    return {p: (here[p], max(size, program[p])) for p, size in m["pools"].items()}


def over_pools(m, order):
    """What `order` holds past a finite pool, in words, or None."""
    return "; ".join("%d of the %s, which allow %d" % (h, p, most) for p, (h, most) in holds(m, order).items()
                     if h > most) or None


class _Held:
    """The pools as async_ops_lead moves ops up: per kind the things held at each op, and the most held at once."""

    def __init__(self, m, order):
        self.m = m
        self.room = {p: most - h for p, (h, most) in holds(m, order).items()}      # negative: over already
        at = held_at(m, order)
        self.at = {key: dict(zip(order, d)) for key, d in at.items()}
        self.most = {key: max(d) for key, d in at.items()}
        pos = {x: k for k, x in enumerate(order)}
        self.begins = {}                                            # op -> {(pool, kind): the things it begins}
        for pool, kind, ops in m["lives"]:
            b = self.begins.setdefault(min(ops, key=lambda x: pos[x]), {})
            b[(pool, kind)] = b.get((pool, kind), 0) + 1

    def lead(self, x, out, at):
        """The first position from `at` op x may stand at, ahead of out[position:], within the pools; counted as
        placed there."""
        begins = self.begins.get(x)
        if begins:
            k = len(out)
            while k > at:
                y, need = out[k - 1], {}
                for key, c in begins.items():
                    more = self.at[key][y] + c - self.most[key]
                    if more > 0:
                        need[key] = more
                ask = {}
                for (pool, kind), more in need.items():
                    ask[pool] = ask.get(pool, 0) + more * self.m["amounts"][(pool, kind)]
                if any(a > self.room[p] for p, a in ask.items()):
                    break
                for p, a in ask.items():
                    self.room[p] -= a
                for key, more in need.items():
                    self.most[key] += more
                for key, c in begins.items():
                    self.at[key][y] += c
                k -= 1
            at = k
        if at < len(out):
            for d in self.at.values():
                d[x] = d[out[at]]
        return at


def loads_lead_readers(m, order):
    """`order` (its loads right before their first readers: at_first_need) with each such load moved ahead of
    the ops before it, one op at a time, until the ops it passed take as long to issue as the load takes from its
    first micro-op to its value (its micro-ops on the load ports, then its latency): issued in order, the reader
    then finds the value there instead of holding the core for it. A load passes no op it depends on and no op
    that is a boundary of the order, and none while whose issue
    the core's registers (registers_held, with the loads already led over it) have no room for the load's group:
    there it would be stored and read back, which load-at-the-reader exists to avoid. An op's time to issue is the
    least its class allows: its micro-ops over the slots of its class a cycle. Loads led before the same op keep
    their order; a load passes other loads freely (they are counted where they stood)."""
    n, R, regs = m["n"], m["registers"], m["regs"]
    width = float(m["width"])
    valu = float(m["valu"] or width)
    lp, sp = ((float(m["ports"][0]), float(m["ports"][1])) if m["ports"] else (float(m["mem"] or width),) * 2)
    per = {"valu": valu, "load": lp, "store": sp}

    def cost(y):
        return 0.0 if m["cls"][y] is None else m["mops"][y] / per.get(m["cls"][y], width)
    held = registers_held(m, order)
    more = [0] * len(order)                                         # registers of the loads led over a position
    before, moved = {}, set()
    for k, x in enumerate(order):
        if not (m["load"][x] and regs[x]):
            continue
        r = k + 1
        while r < len(order) and m["load"][order[r]]:
            r += 1
        if r == len(order) or x not in m["preds"][order[r]]:        # not one that stands at its reader
            continue
        need = math.ceil(m["mops"][x] / lp) - 1 + m["lat"][x]
        deps, g, took, j, at = set(m["preds"][x]), regs[x], 0.0, k - 1, None
        while j >= 0 and took < need - EPS:
            y = order[j]
            if (y in deps or m["boundary"][y] or m["asyn"][y]
                    or held[j] + more[j] + g > R):
                break
            if not m["load"][y]:
                at = y
                upto = j
            took += cost(y)
            j -= 1
        if at is None:
            continue
        for j in range(upto, k):
            more[j] += g
        before.setdefault(at, []).append(x)
        moved.add(x)
    out = []
    for x in order:
        if x in moved:
            continue
        out += before.get(x, ())
        out.append(x)
    return out


def with_non_instructions(m, G, real):
    """`real` (the nodes in their order) with the ops that are no nodes put back: each right before the first op
    that depends on it (so behind everything it depends on: its predecessors' edges were handed to that op); one
    that no node depends on, right behind the last thing it depends on. One that only begins buffers' lives and needs
    nothing goes to the block's beginning, one that only ends them and that nothing follows to its end, each in program
    order."""
    n = m["n"]
    if len(real) == n:
        return list(real)
    pos = {x: k for k, x in enumerate(real)}
    succs = [[] for _ in range(n)]
    for i in range(n):
        for p in m["preds"][i]:
            succs[p].append(i)
    slot = {x: (k, 1) for x, k in pos.items()}       # (position of a node, before it 0 / the node 1 / behind it 2)
    dead = []
    for x in range(n - 1, -1, -1):
        if G["node"][x]:
            continue
        at = [slot[s][0] for s in succs[x] if s in slot]
        if at:
            slot[x] = (min(at), 0)
        else:
            dead.append(x)
    for x in reversed(dead):
        slot[x] = max([(-1, 2)] + [(slot[p][0], 2) if G["node"][p] else slot[p] for p in m["preds"][x]])
    for x in range(n):
        if m["life"][x] == "first" and not m["preds"][x]:
            slot[x] = (-1, 0)
        elif m["life"][x] == "last" and not succs[x]:
            slot[x] = (len(real), 0)
    return sorted(range(n), key=lambda x: (slot[x], x))


# ---- checks and counts (also the offline check's) -------------------------------------------------------------
def check_order(m, order):
    """Whether `order` is a valid order of the block: a permutation; every op behind each op it depends on and a
    pop behind its producer; the ops of each cell of a unit in program order among themselves; no unit
    resource above its budget at any point (the amounts of program order's Steps). Returns (problems, the most
    each unit resource held)."""
    n = m["n"]
    bad = []
    if sorted(order) != list(range(n)):
        return ["not a permutation of the block's %d ops" % n], {}
    pos = [0] * n
    for k, x in enumerate(order):
        pos[x] = k
    dep = sum(1 for i in range(n) for p in m["preds"][i] if pos[p] > pos[i])
    if dep:
        bad.append("%d dependences point backwards" % dep)
    pair = sum(1 for i in range(n) if m["producer"][i] is not None and pos[m["producer"][i]] > pos[i])
    if pair:
        bad.append("%d pops are ahead of the push they take from" % pair)
    lastc, chain = {}, 0
    for x in order:
        for key in m["cells"][x]:
            chain += lastc.get(key, -1) > x
            lastc[key] = x
    if chain:
        bad.append("%d unit ops are out of their unit's order" % chain)
    held, peak, over = dict(m["held0"]), {}, 0
    for x in order:
        for u_, r_, d_ in m["amt"][x]:
            k = (u_, r_)
            held[k] = held.get(k, 0) + d_
            if held[k] > peak.get(k, 0):
                peak[k] = held[k]
            if d_ > 0 and held[k] > m["budget"][k] + EPS:
                over += 1
    if over:
        bad.append("%d pushes take a unit over its budget" % over)
    return bad, peak


def live_registers(m, order, regs=None):
    """The live registers over `order`, counted as the scheduler's report does: a value holds its register group
    from its op to its last reader, or to the end when it escapes. {"peak", "at" (position), "median", "p90",
    "over" (ops issued with more than the core's registers live), "held" (the live values at the peak: op ->
    registers)}."""
    n = m["n"]
    regs = m["regs"] if regs is None else regs
    uses = [0] * n
    for i in range(n):
        for p in m["reads"][i]:
            uses[p] += 1
    has = [uses[i] > 0 or m["escapes"][i] for i in range(n)]
    live, peak, at, hist = 0, 0, 0, []
    for k, i in enumerate(order):
        if has[i]:
            live += regs[i]
        for p in m["reads"][i]:
            uses[p] -= 1
            if uses[p] == 0 and not m["escapes"][p]:
                live -= regs[p]
        hist.append(live)
        if live > peak:
            peak, at = live, k
    uses = [0] * n
    for i in range(n):
        for p in m["reads"][i]:
            uses[p] += 1
    held = {}
    for i in order[:at + 1]:
        if has[i] and regs[i]:
            held[i] = regs[i]
        for p in m["reads"][i]:
            uses[p] -= 1
            if uses[p] == 0 and not m["escapes"][p]:
                held.pop(p, None)
    srt = sorted(hist)
    return {"peak": peak, "at": at, "median": srt[len(srt) // 2] if srt else 0,
            "p90": srt[int(len(srt) * 0.9)] if srt else 0,
            "over": sum(1 for h in hist if h > m["registers"]), "held": held}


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
