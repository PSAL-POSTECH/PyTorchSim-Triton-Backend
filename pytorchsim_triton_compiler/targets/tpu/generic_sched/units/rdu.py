"""Declaration of an example reduce unit (rdu::Rdu) for the generic scheduler: data and small pure
functions, no scheduler code. The form is scheduler.UNIT_FIELDS (a state machine). Loaded on a machine whose accelerator it names.

The model (rdu.hpp): rdu_push queues its registers in the input queue (head(), 80-96); its imm is log2 of the
registers a group has, and the unit counts registers, not instructions: a register is a group's last when
++counted_ == 1 << imm (89-90), however the compiler split the tile into instructions. One register a cycle enters a
tree of rdu_latency_cycles (63); a group's last register leaves the tree only when the result queue
(rdu_result_entries) has room, the others leave whatever it holds (53-61). rdu_pop takes the oldest result
(97-107). Many pushes, one pop.

State machine (exact, data-free): (registers counted towards the open group, the open group's pushes, the closed
groups not yet popped -- each the pushes that made it). A push closes a group when its registers bring the count to
2^imm; the pop takes the oldest closed group, and its data come from exactly that group's pushes (counted, not read
from where the pop stands among the pushes).

What it holds: "results", the closed groups plus the open group's share (registers / 2^imm), bounded by
rdu_result_entries -- what is guaranteed whatever the timing: a closed group waits in the result queue; the open
group's registers never wait (a non-last row leaves the tree whatever the queue holds, 54-55).

Identity: the unit is driven through the generic vcix call, so its ops are named by their instructions (Encodings:
form and opcode) -- sf.vc.iv 3 and sf.vc.v.i 1, the very encodings the cross-lane unit has on a pytorchsim_tpuv6e
machine. Which of
the two an instruction drives is the machine's word: this entry is for pytorchsim_tpurdu (libtpurdu.so has the
reduce unit in the XLU's place), the scheduler refuses its ops on any other machine, and it cannot be loaded
together with a unit that occupies the same encodings.

The model is not part of this repository's Coprocessor checkout: its source (rdu.hpp, tpurdu.cc) is kept with the
offline tools, tools/sched_oracle/rdu_model/, as the example of a unit a kernel drives through the generic call."""

LATENCY, RESULTS = "rdu_latency_cycles", "rdu_result_entries"


def _start(c):
    return (0, (), ())


def _step(op, role, state, tok, c):
    counted, open_, closed = state
    if role == "push":
        if c.elem_bits(op.operands[0]) != 32:
            return {"state": state, "fault": "rdu_push of %d-bit elements: rdu.hpp:81 faults (32 bits only)"
                                             % c.elem_bits(op.operands[0])}
        # the unit counts the instruction's register group (cp::group_size), not the value's registers
        regs = c.register_group(op.operands[0])
        size = 1 << c.int_attr(op, "imm")
        if counted >= size:
            # ++counted_ == 1 << imm never holds again (rdu.hpp:89-90): the open group never ends and the next pop
            # faults (108-110)
            return {"state": state,
                    "fault": "rdu_push with 2^imm = %d while the open group already counts %d registers: rdu.hpp:89-90 "
                             "never ends that group" % (size, counted)}
        groups = list(closed)
        part = list(open_)
        made = 0
        left = regs
        while left:
            k = min(left, size - counted)       # this push's registers that go to the open group
            part.append((tok, k, regs))
            counted += k
            left -= k
            if counted == size:
                groups.append(tuple(part))
                part, counted = [], 0
                made += 1
        # the open group's pushes the scheduler does not follow are one entry
        return {"state": (counted, _merge(part), tuple(_merge(g_) for g_ in groups)),
                "delta": {"results": regs / float(size)}, "parts": ["results"], "made": made,
                # its last register enters `regs` cycles after its first, then the tree
                "delay": c.key(LATENCY) + regs}
    if not closed:
        # a group not ended by the pushes ahead of the pop never ends before it: the unit takes its instructions in
        # order, so the pushes behind the pop wait; the open group's rows drain and the pop faults (rdu.hpp:108-110)
        return {"state": state, "delta": {"results": -1}, "short": 1, "takes": 1,
                "fault": "rdu_pop with no group ended by the pushes ahead of it: rdu.hpp:108-110 faults"}
    group = closed[0]
    src = [(t_, "results", k / float(total) if t_ is not None else 0.0) for t_, k, total in group]
    return {"state": (counted, open_, closed[1:]), "delta": {"results": -1}, "src": src, "takes": 1}


def _merge(part):
    """Adjacent entries of pushes the scheduler does not follow, as one (the state stays small and comparable)."""
    out = []
    for t_, k, total in part:
        if t_ is None and out and out[-1][0] is None:
            out[-1] = (None, out[-1][1] + k, None)
        else:
            out.append((t_, k, total if t_ is not None else None))
    return tuple(out)


def declare(g):
    from ..encoding import encoding
    push, pop = encoding("vcix.iv", 3), encoding("vcix.v.i", 1)
    g.declare_unit({
        "name": "rdu",
        "doc": __doc__,
        "machines": ("pytorchsim_tpurdu",),
        "encodings": (push, pop),
        "ops": {push: "push", pop: "pop"},
        "resources": lambda c, sizes: {"results": c.key(RESULTS)},
        "start": _start,
        "step": _step,
    })
