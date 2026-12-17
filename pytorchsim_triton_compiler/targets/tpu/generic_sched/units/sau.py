"""Declaration of a systolic attention unit (sau::Sau, an example unit) for the generic scheduler: data and small pure
functions, no scheduler code. The form is scheduler.UNIT_FIELDS (a state machine).

The model (tools/sched_oracle/sau_model/sau.hpp, after SystolicAttention/FSA, MICRO 2026): one tile is a Q block, then K and V
blocks, the tile's last V block (imm bit 4) closing it; a block is 2^((imm >> 2) & 3) registers, counted over the
instructions the compiler wrote it as (one a register); sau_pop takes the next registers of the oldest closed tile's
normalized output (Q's registers a tile). imm = kind | log2(registers) << 2 | last << 4, kind 0 Q, 1 K, 2 V. The unit computes in order:
a K's scores wait in a score slot (sau_score_entries) for the V that uses them; a closed tile waits in the result
queue (sau_result_entries), and the array with it, while that queue is full.

State machine (exact, data-free): (the block being pushed or None, the open tile or None, the closed tiles not yet
popped). The block: (kind, registers, last, registers pushed). The open tile: (Q registers, the registers of its Ks
not yet matched by a V, its pushes, the array cycles it needs). A closed tile: (registers left to pop, its pushes). A last V closes it and
"makes" one result, ready -- in this declaration's clock -- after the tile's own array cycles (the cycles of the
tiles before it are not counted: a representative value, not the model's time).

What it holds: "results", the closed tiles not popped (a pop of one register takes 1 / Q's registers of a tile), bounded by sau_result_entries: a closed tile needs a slot when
its last V leaves the array, and with at most that many closed and unpopped in program order it always finds one,
whatever the timing; the open tile needs no result slot.

Faults (the model's program-order checks at the instruction head, sau.hpp head()): a push of another block, or
past the block's registers, before the block is complete; at a block's first register: a Q while a tile is open; a K or
V with no open tile; a V with no unmatched K, or of other rows than it; a last V with other Ks unmatched; a last flag
on a Q or K; an imm that is no kind; elements other than 32 bits; a pop with no closed tile ahead of it (the model's
open tile drains and the pop faults). A K with every score slot taken is no fault of the model but a wait that never
ends (the V that frees a slot is behind it): a fault here. These depend on the state: state_faults.

Identity: driven through the generic vcix call, sf.vc.iv 3 and sf.vc.v.i 1 -- the encodings the cross-lane unit has on
a pytorchsim_tpuv6e machine and the reduce unit on pytorchsim_tpurdu; this entry is for pytorchsim_tpusau
(libtpusau.so has the attention unit in the XLU's place)."""

RESULTS, SCORES = "sau_result_entries", "sau_score_entries"
# the model's timing keys and its defaults (sau.hpp configure)
TIMING = {"sau_load_cycles_per_row": 1, "sau_qk_cycles_per_row": 3, "sau_exp_cycles": 10,
          "sau_pv_cycles_per_row": 2, "sau_final_cycles_per_row": 2, "sau_final_cycles": 20}


def _t(c, k):
    return c.key(k, TIMING[k])


def _start(c):
    return (None, None, ())


def _pop(op, state, c):
    blk, open_, closed = state
    need = c.register_group(op.results[0])
    tiles, src, took = list(closed), [], 0.0
    while need and tiles:
        left, toks = tiles[0]
        br = toks[0][1]
        k = min(need, left)
        src += [(t_, "data", k / float(br) if t_ is not None else 0.0) for t_, _ in toks]
        took += k / float(br)
        need -= k
        tiles[0] = (left - k, toks)
        if left - k == 0:
            tiles.pop(0)
    out = {"state": (blk, open_, tuple(tiles)), "delta": {"results": -took if not need else -1}, "src": src,
           "takes": 1}
    if need:
        out["short"] = need
        out["fault"] = ("sau_pop with no tile closed by the pushes ahead of it: the open tile drains and the pop faults "
                        "(sau.hpp head)")
    return out


def _step(op, role, state, tok, c):
    if role == "pop":
        return _pop(op, state, c)
    blk, open_, closed = state
    imm = c.int_attr(op, "imm") & 31
    kind, size, last = imm & 3, 1 << ((imm >> 2) & 3), bool((imm >> 4) & 1)
    regs = c.register_group(op.operands[0])
    vl = c.need_const(op.operands[-1], "the vl of a sau_push")
    rows = size * vl // regs                  # the block's rows: its registers, as wide as this instruction's
    first = blk is None
    count = 0 if first else blk[3]
    closes = (count + regs) % size == 0 if count + regs <= size else False
    delta = {"results": 1} if (kind == 2 and last and closes) else {}
    why = None
    if c.elem_bits(op.operands[0]) != 32:
        why = "an element of %d bits (32 only)" % c.elem_bits(op.operands[0])
    elif kind == 3:
        why = "imm %d is no kind" % imm
    elif last and kind != 2:
        why = "the last flag on a Q or K"
    elif not first and (kind, size, last) != blk[:3]:
        why = "a push of another block before the open block is complete"
    elif count + regs > size:
        why = "a push past its block's registers"
    elif first and kind == 0 and open_ is not None:
        why = "a Q while a tile is open"
    elif first and kind != 0 and open_ is None:
        why = "a K or V with no open tile"
    elif first and kind == 1 and len(open_[1]) >= c.key(SCORES, 1):
        why = "a K with every score slot taken: it waits for a V behind it, forever"
    elif first and kind == 2 and not open_[1]:
        why = "a V with no K before it"
    elif first and kind == 2 and open_[1][0] != size:
        why = "a V of %d registers for a K of %d" % (size, open_[1][0])
    elif first and kind == 2 and last and len(open_[1]) > 1:
        why = "a last V with Ks unmatched"
    if why:
        return {"state": state, "delta": delta, "parts": ["data"], "made": 1 if delta else 0,
                "fault": "sau_push: " + why}
    if first:
        # the block's work in the array, counted once, at its first register (one register a cycle in, then its step)
        if kind == 0:
            open_ = (size, (), (), _t(c, "sau_load_cycles_per_row") * rows + size)
        elif kind == 1:
            br, pend, toks, work = open_
            open_ = (br, pend + (size,), toks,
                     work + _t(c, "sau_qk_cycles_per_row") * rows + _t(c, "sau_exp_cycles") + size)
        else:
            br, pend, toks, work = open_
            work += _t(c, "sau_pv_cycles_per_row") * rows + size
            if last:
                work += _t(c, "sau_final_cycles_per_row") * br * vl // regs + _t(c, "sau_final_cycles")
            open_ = (br, pend[1:], toks, work)
    br, pend, toks, work = open_
    open_ = (br, pend, toks + ((tok, br),), work)
    blk = None if closes else (kind, size, last, count + regs)
    if not (kind == 2 and last and closes):
        return {"state": (blk, open_, closed), "parts": ["data"]}
    return {"state": (None, None, closed + ((br, open_[2]),)), "delta": delta, "parts": ["data"], "made": br,
            "delay": work}


def declare(g):
    from ..encoding import encoding
    push, pop = encoding("vcix.iv", 3), encoding("vcix.v.i", 1)
    g.declare_unit({
        "name": "sau",
        "doc": __doc__,
        "machines": ("pytorchsim_tpusau",),
        "encodings": (push, pop),
        "ops": {push: "push", pop: "pop"},
        "resources": lambda c, sizes: {"results": c.key(RESULTS, 2)},
        "start": _start,
        "step": _step,
        "state_faults": True,
    })
