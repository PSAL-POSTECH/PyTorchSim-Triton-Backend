"""lower_matmul: every pytorchsim.dot onto the matrix unit (tpu/mxu.hpp), an array R lane tiles wide and deep
(R from the machine file) fed by vmatprep/vmatpush/vmatmul and drained by vpop."""
import sys
from collections import namedtuple

from ... import toolchain
from ...contract.stop import Reason, Refusal
from ...contract.target import MXU_REGISTERS_KEY

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ...dialect.pytorchsim import is_bank_view, is_retyped_view, is_target_op  # noqa: E402
from ...passes.utils import matmul as mm  # noqa: E402
from . import pack as lib_pack  # noqa: E402
from . import generic_sched, mxu  # noqa: E402
from .to_vcix import E5M2_RD, TRANSPOSED_ATTR  # noqa: E402
from .pytorchsim_tpu import MiscPackOp, MxuMatmulOp, MxuPopOp, MxuPrepOp, MxuPushOp  # noqa: E402
from ...passes.utils.bank_layout import bank_view  # noqa: E402
from ...passes.utils.ir_utils import (
    build_trip_loop, const_index, elem_bits, transfer_read, transfer_write, zero_of)
from ...passes.utils.vcix import bitcast, i64 as a64  # noqa: E402
from ...passes import pass_name  # noqa: E402

NAME = pass_name(__name__)
TRANSFER_OP = "pytorchsim.transfer"

FORBIDS = mm.MATMUL_OPS

MARKERS = FORBIDS

# The operand formats the unit takes (the mxu ops' `format`): int8, 8-bit floats and bf16; 0, singles, only where
# the model states SINGLES_KEY (the unit rounds each to bf16 as it enters, two words a cycle where bf16 enters one;
# else an f32 operand is rounded to bf16 first, round_dot_operands). A pop's is FORMAT_F32 (singles) or FORMAT_INT8
# (int32).
FORMAT_F32, FORMAT_INT8, FORMAT_E4M3, FORMAT_BF16 = 0, 1, 2, 3
FORMAT_E5M2 = FORMAT_E4M3 | E5M2_RD


# The model's keys the lowering reads from the subtarget's coprocessor block: each array's queue size, which
# the subtarget must state, and its delay in cycles, which it may.
QUEUE_KEY, DELAY_KEY = "tpu_mxu_queue_entries", "tpu_mxu_delay_cycles"
# The matrix unit's shape the subtarget must state (the model reads the same keys): the registers an operand
# spans, and a mapping of each operand format to the multiply-accumulates a processing element does a cycle on
# it. The member a format's rate is read from (the model's MACS_KEYS); a format with none the machine has not.
REGISTERS_KEY, MACS_KEY = MXU_REGISTERS_KEY, "tpu_mxu_macs_per_pe"
MACS_MEMBER = {FORMAT_INT8: "int8", FORMAT_E4M3: "fp8", FORMAT_E5M2: "fp8", FORMAT_BF16: "bf16",
               FORMAT_F32: "bf16"}
# The rows that enter an array's line together at most (the model's LINE_ROWS).
LINE_ROWS = 4
# The unit takes singles where the model states it: each is rounded to bf16 as it enters, at bf16's rows a cycle.
SINGLES_KEY = "tpu_mxu_single_inputs"
# Arrays of the unit: with two, a dot's K pairs go to them by twos and one pop takes both sums, or its N pairs by
# twos where that leaves each array less of the dot (_spread), as the v6e gives each array half the panels.
UNITS_KEY = "tpu_mxu_units"
# The fewest rows a vmatpush stages: the v6e's is a 64 x 128 tile (its LLO of the vLLM decode attention pushes 512
# a unit for 4 Mi elements of K or V, bf16 and E4M3 alike), whatever the rows of the inputs under it.
PUSH_ROWS = 64
# The array a unit op is for (rd[3:0], a vpop's rs2) and a vpop that adds the next array's rows ([3]).
ARRAY_ATTR, ADD_ATTR = "array", "add"
# The registers of an operand, and {format member: multiply-accumulates a cycle} as the machine states them.
Shape = namedtuple("Shape", "registers macs")


def _stated(subtarget):
    """(queue entries, delay cycles or None) from the subtarget's coprocessor block; refused, by the key's
    name, when it does not state the queue size."""
    from ...contract.target import TargetError
    if QUEUE_KEY not in subtarget.cp:
        raise TargetError(f"{subtarget.name}: the coprocessor block does not state {QUEUE_KEY}, which "
                          f"{NAME} schedules the matrix unit's stream by")
    return int(subtarget.cp[QUEUE_KEY]), (int(subtarget.cp[DELAY_KEY]) if DELAY_KEY in subtarget.cp
                                         else None)


def _shape(subtarget):
    """The subtarget's Shape, its macs the members of MACS_KEY the formats read; refused, by key, when the
    registers or the mapping are unstated, R is not 1 or 2, the key is no mapping, or R times a member is not 1 to
    LINE_ROWS rows a cycle (the model's check)."""
    from ...contract.target import TargetError
    missing = [k for k in (REGISTERS_KEY, MACS_KEY) if k not in subtarget.cp]
    if missing:
        raise TargetError(f"{subtarget.name}: the coprocessor block does not state {', '.join(missing)}, the "
                          f"matrix unit's shape {NAME} builds the stream for")
    stated = subtarget.cp[MACS_KEY]
    if not isinstance(stated, dict):
        raise TargetError(f"{subtarget.name}: {MACS_KEY} is {stated!r}, not a mapping of the operand formats "
                          f"({', '.join(sorted(set(MACS_MEMBER.values())))}) to multiply-accumulates a cycle")
    shape = Shape(int(subtarget.cp[REGISTERS_KEY]),
                  {m: int(stated[m]) for m in sorted(set(MACS_MEMBER.values())) if m in stated})
    if shape.registers not in (1, 2):
        raise TargetError(f"{subtarget.name}: {REGISTERS_KEY} is {shape.registers}; an operand is one "
                          f"register or two")
    for member, macs in shape.macs.items():
        if macs < 1 or shape.registers * macs > LINE_ROWS:
            raise TargetError(f"{subtarget.name}: {MACS_KEY}.{member} is {macs}; {REGISTERS_KEY} "
                              f"({shape.registers}) times it is 1 to {LINE_ROWS} rows a cycle")
    return shape


def _rows_a_cycle(subtarget, shape, fmt):
    """Rows of `fmt` that enter the array a cycle, as the model's rows_a_cycle: the registers times the format's
    member of MACS_KEY; refused, by the key and the member, for a format the mapping has no member for."""
    from ...contract.target import TargetError
    member = MACS_MEMBER[fmt]
    if member not in shape.macs:
        raise TargetError(f"{subtarget.name}: {MACS_KEY} has no {member}, so the machine's matrix unit takes no "
                          f"operand of that format, which {NAME} builds a dot's stream for")
    return shape.registers * shape.macs[member]


def run(module, *, subtarget, grid=(), lmul=None, dot_lmul=None, dot_widths=None, residents=(), **_):
    """Every matmul in `module` lowered in place, in three steps over the whole function.

    1. Shape: a loop around a dot (Inductor's mm template walks K in blocks) gives its first trip
       and its last apart (_peel_k_loops), the only trips whose C is known before or read after;
       programs whose dots compute different lane tiles get a body each (_version_programs).
    2. What each dot needs, decided for every dot before any is rewritten (_facts), on two rules:
       nothing is computed that nobody reads or that is known -- the lane tiles past the
       operands' data, a C known to be zero, a zero fill every later write covers -- and a value
       is used where it is made -- the epilogue at the last pops, a panel the unit still holds.
    3. Each run of dots on the same weights (_groups) rewritten as one stream; the fills step 2
       found dead go.
    `grid` is the launch grid, which bounds the program ids a masked load's clamp is made of. A
    dot's pushes, inputs and pops each take a group of registers (_group): `lmul` is the kernel's
    LMUL and `dot_lmul` the retry's, by the dot's number in program order; the LMUL each dot was
    built at goes to `dot_widths`, by that number. The product a resident (kernel_spec.Resident) copies to the
    scratchpad leaves in one piece: draining it early saves no DMA."""
    from ...driver.machine import ISA_MAX_LMUL
    from ...passes.utils.ir_utils import walk
    vectorlane, vlen = subtarget.vector_lanes, subtarget.vlen_bits
    queue_entries, delay = _stated(subtarget)
    shape = _shape(subtarget)
    _peel_k_loops(module)
    _version_programs(module, grid, vectorlane)
    dots = [o for o in walk(module.operation) if o.name in mm.MATMUL_OPS]
    prologues = _find_prologues(dots)
    hoisted = [_hoist_epilogue_loads(o) for o in dots]
    lmul = ISA_MAX_LMUL if lmul is None else lmul
    groups_of = [_group(o, vectorlane, vlen, queue_entries, min(lmul, (dot_lmul or {}).get(n, lmul)),
                        shape.registers)
                 for n, o in enumerate(dots, 1)]
    if dot_widths is not None:
        dot_widths.update(enumerate(groups_of, 1))
    widths = [vlen * g for g in groups_of]
    places = [ir.Location.file(mm.DOT_FILE, n, 0) for n in range(1, len(dots) + 1)]
    facts = [_facts(o, dots[i - 1] if i else None, vectorlane, w, grid)
             for i, (o, w) in enumerate(zip(dots, widths))]
    dead = mxu.dead_initializers([f.init for f in facts if f.init is not None])
    units = []
    whole = {r.arg for r in residents if r.cost == "copy" and r.dir == "out"}
    arrays = int(subtarget.cp.get(UNITS_KEY, 1))
    for o, w, f, at, h in zip(dots, widths, facts, places, hoisted):
        with at:
            units.append(_prepare(o, vectorlane, w, queue_entries, f, shape.registers, arrays, h, whole,
                                  bool(int(subtarget.cp.get(SINGLES_KEY, 0)))))
            # A loop an earlier dot runs at its pops (its epilogue) is gone with that dot: it is no prologue.
            pro = prologues.get(o.operation)
            if pro is not None and any(u.epi is not None and u.epi.nest == pro for u in units):
                pro = None
            _take_prologue(units[-1], o, pro)
    # A loop that moves a C on and is no dot's epilogue stays a loop: it ends with the live N tiles.
    nests = [u.epi.nest for u in units if u.epi is not None]
    for o, f in zip(dots, facts):
        for load in f.carriers:
            if not any(mxu.within(load, nest) for nest in nests):
                _cut_carrier(load, o, f.live[0])
    held = None
    groups, why = _groups(dots, facts, units, dead)
    # the generic unit scheduler takes the stream lowered mechanically: each input popped one input behind its push
    mechanical = generic_sched.enabled(subtarget)
    for group in groups:
        u = units[group[0]]
        at = dots[group[-1]].operation
        block = [o.operation for o in at.block.operations]
        before = block[block.index(at) - 1] if block.index(at) else None
        # The inputs' rate; the weights' format, where it is another, is the machine's as well or refused.
        rates = {fmt: _rows_a_cycle(subtarget, shape, fmt) for fmt in (u.fmt, u.wt.fmt)}
        # At the last dot, where everything the run reads is defined, and at its place (DOT_FILE).
        with places[group[-1]]:
            held = _build_dot([units[i] for i in group], ir.InsertionPoint(at),
                              u.n_parts, u.k_parts, u.inputs,
                              1 if mechanical else
                              _lag(vectorlane, u.rows, queue_entries, delay, shape, u.inputs, rates[u.fmt]),
                              held if facts[group[0]].follows else None)
        if group[0] in why:
            _stamp_apart(before, at, why[group[0]])
        for i in group:
            _finish(dots[i], units[i])
    for nest in dead:
        nest.erase()
    return module


def _group(op, lanes, vlen, queue, lmul, regs):
    """The LMUL of `op`'s push, input and pop groups: the widest up to `lmul` the unit and M take whose
    stream fits the vector registers; llc's spill check stays the guard."""
    from ...driver.machine import ISA_MAX_LMUL, VECTOR_REGISTERS
    A, C = op.operands[0], op.operands[2]
    elt, acc_elt = ir.MemRefType(A.type).element_type, ir.MemRefType(C.type).element_type
    M, N, K = mm.get_mnk(op)
    pack = _pack(elt) or 1
    upper = regs - 1
    streams = (1 + upper * (K > lanes)) + (1 + upper * (N > lanes)) + 1
    fits = []
    got = lmul
    while got > 1:
        words = vlen * got // 32
        rows = words * pack
        if rows <= lanes and rows <= queue and rows // 2 < M:
            try:
                _refuse(op, M, K, rows, pack, queue, elt, acc_elt)
                g = mxu.Pops(rows, words, ((-(-N // lanes), None, -(-M // rows)), K, M, rows, lanes))
                walk = mxu.runs_at_pops(op, g, ir.VectorType.get([words], acc_elt))
                held = got * streams + (0 if walk is None else mxu.registers_at_pops(walk, words, vlen))
                if held <= VECTOR_REGISTERS and (
                        walk is None or words * mxu.widest_element_bits(walk) <= vlen * ISA_MAX_LMUL):
                    fits.append((got, walk is not None))
            except mm.ArrayRefusal:
                pass
        got //= 2
    if not fits:
        return 1
    with_walk = [w for w, at_pops in fits if at_pops]
    return with_walk[0] if with_walk and mxu.epilogue_loop(op) is not None else fits[0][0]


def _groups(dots, facts, units, dead):
    """The dots as runs in order, a dot joining the one before when it follows it (_follows) and
    nothing keeps them apart (_apart); and, by dot, why one that follows was kept apart."""
    out, why = [], {}
    for i, o in enumerate(dots):
        reason = _apart(dots[i - 1], o, units[i - 1], units[i], dead) if facts[i].follows else ""
        if i and reason is None:
            out[-1].append(i)
            continue
        if i and reason:
            why[i] = reason
        out.append([i])
    return out, why


def _stamp_apart(before, at, reason):
    """`reason` stamped as KEPT_APART on the first loop of the stream built between `before` and
    `at` (on its first op of no result when it has none: what makes a value can fold away), never on
    a unit instruction, which convert-to-vcix replaces."""
    ops = [o.operation for o in at.block.operations]
    new = ops[(ops.index(before) + 1 if before is not None else 0):ops.index(at)]
    kept = [x for x in new if not is_target_op(x)] or new
    o = next((x for x in kept if x.regions), next((x for x in kept if not len(x.results)), kept[0]))
    o.attributes[mm.KEPT_APART] = ir.StringAttr.get(f"not one stream with the dot before: {reason}")


def _plan(u):
    """What a dot's stream is but for its A, C and what follows C."""
    return (u.M, u.K, u.rows, u.inputs, u.last_rows, u.k_rows, u.fmt, u.n_parts, u.k_parts)


def _apart(before, op, ub, uo, dead):
    """Why `op` cannot join `before`'s stream, or None: a different plan, an op between them that is
    not `before`'s epilogue or store, a dead fill, or of no effect, or that epilogue writing `op`'s."""
    if _plan(ub) != _plan(uo):
        return "a different plan"
    ops = [o.operation for o in op.operation.block.operations]
    a, b = ops.index(before.operation), ops.index(op.operation)
    kept = [x for x in (ub.epi.nest if ub.epi is not None else None,
                        ub.split.store if ub.split is not None else None) if x is not None]
    gone = [d.operation if hasattr(d, "operation") else d for d in dead]
    for o in ops[a + 1:b]:
        if any(o == k or mxu.within(o, k) for k in kept) or any(o == d for d in gone):
            continue
        if o.regions or not (o.name.startswith(_PURE) or is_bank_view(o) or is_retyped_view(o)):
            return f"{o.name} between them"
    if ub.epi is not None:
        outs = [mxu.buffer_root(v) for v in ub.epi.outputs]
        if any(mxu.buffer_root(v) in outs for v in op.operands[:3]):
            return "the epilogue before writes an operand"
    return None


# What step 2 decides of a dot: its _zero_init proof (or None), the (N, K) lane tiles it computes,
# whether it follows the dot before with the same weights (_follows), and the loads of the loops
# that move its C on when it leaves N tiles out (_live_tiles).
_Facts = namedtuple("_Facts", "init live follows known carriers read")


def _facts(op, before, lanes, vlen, grid):
    """_Facts of the dot `op`, `before` the matmul before it in program order, or None."""
    known = mxu.program_ids(op, grid)
    carriers = []
    live = _live(op, lanes, known, carriers)
    return _Facts(_zero_init(op, lanes, vlen), live,
                  before is not None and _follows(before, op), known, carriers, _read_tiles(op, lanes, live))


def _read_tiles(op, lanes, live):
    """(first N tile, N tiles) of the run of tiles in which something reads C to an effect (mxu.tiles_read), when
    `live` computes every N tile and that run is fewer -- a C whose other columns only selects that drop them
    read, as one of several sums over the same weights of which each column takes one; else None. _prepare
    computes only that run when no loop runs at the dot's pops and no store of C is cut along N."""
    from ...passes.utils.indexing_maps import MATMUL_N, matmul_axis
    _, N, _ = mm.get_mnk(op)
    n_tiles = -(-N // lanes)
    if live[0] != n_tiles or n_tiles < 2:
        return None
    read = mxu.tiles_read(op, op.operands[2], matmul_axis(op, 2, MATMUL_N), lanes, n_tiles)
    if not read or len(read) == n_tiles or read != list(range(read[0], read[-1] + 1)):
        return None
    return read[0], len(read)


def _live(op, lanes, known, carriers=None):
    """_live_tiles of the dot `op` when the program ids are within `known`."""
    from ...passes.utils.indexing_maps import MATMUL_K, MATMUL_N, matmul_axis
    A, B = op.operands[0], op.operands[1]
    reach = (mxu.data_reach(op, A, matmul_axis(op, 0, MATMUL_K), known, lanes),
             mxu.data_reach(op, B, matmul_axis(op, 1, MATMUL_K), known, lanes),
             mxu.data_reach(op, B, matmul_axis(op, 1, MATMUL_N), known, lanes))
    return _live_tiles(op, lanes, reach, known, carriers)


def _cut_carrier(load, op, n_live):
    """The loop around `load`, which moves the dot `op`'s C on (mxu._carried_to), ended where the dot's
    `n_live` live N tiles end: its later trips write only what nobody reads (_live_tiles). Only a loop that
    walks a lane's bank from 0, each load and store at its counter, C's N tiles one after the other."""
    from ...passes.utils.indexing_maps import MATMUL_N, matmul_axis
    from ...passes.utils.ir_utils import loop_bounds, op_of
    loop = mxu._parent(load)
    loop = op_of(loop) if loop is not None else None
    M = mm.get_mnk(op)[0]
    b = loop_bounds(loop) if loop is not None and loop.name == "affine.for" else None
    if (b is None or None in b or b[0] != 0 or load.operands[0] != op.operands[2]
            or matmul_axis(op, 2, MATMUL_N) != 0 or int(loop.attributes["operandSegmentSizes"][1])):
        return
    iv = loop.regions[0].blocks[0].arguments[0]
    for o in _pro_body(loop):
        if o.regions:
            return
        if o.name in ("affine.vector_load", "affine.vector_store"):
            idx = list(o.operands[2:] if o.name == "affine.vector_store" else o.operands[1:])
            m = ir.AffineMapAttr(o.attributes["map"]).value if "map" in o.attributes else None
            if idx != [iv] or m is None or str(m) != "(d0) -> (0, d0)":
                return
    end = -(-(n_live * M) // b[2]) * b[2]
    if end < b[1]:
        loop.attributes["upperBoundMap"] = ir.AffineMapAttr.get(ir.AffineMap.get_constant(end))


# The ops of a function's body every program's version shares: they read nothing a version makes.
_SHARED = ("memref.alloc", "arith.constant")


def _version_programs(module, grid, lanes):
    """A body for each run of program ids whose dots compute the same lane tiles (_live), where the launch
    grid states the ids and they differ in that: a masked template's edge program, whose tile is mostly past
    the tensor, then computes its own tiles and not the widest program's. Axis by axis, the function's ops
    from its first that is not shared to its last before the frees go under an scf.if on the id, once per
    run, each reading the id clamped to its run -- what it is there -- so every later question of how far a
    clamp reaches (liveness.interval) is answered for that run alone."""
    from ...dialect.pytorchsim import ProgramIdOp
    from ...passes.utils.ir_utils import funcs, walk
    for fn in funcs(module):
        block = fn.operation.regions[0].blocks[0]
        for axis in range(3):
            ids = [o.operation for o in block.operations if isinstance(o.operation.opview, ProgramIdOp)
                   and o.operation.opview.axis.value == axis]
            extent = (list(grid or ()) + [None] * 3)[axis]
            dots = [o for o in walk(fn.operation) if o.name in mm.MATMUL_OPS]
            if not ids or not dots or extent is None or extent < 2:
                continue
            known = mxu.program_ids(dots[0], grid)
            runs = []
            for p in range(int(extent)):
                at = dict(known)
                at.update({o.results[0]: (p, p) for o in ids})
                live = [_live(d, lanes, at) for d in dots]
                if runs and runs[-1][2] == live:
                    runs[-1][1] = p
                else:
                    runs.append([p, p, live])
            if len(runs) > 1:
                _version(block, ids, [(lo, hi) for lo, hi, _ in runs])


def _version(block, ids, runs):
    """The body of `block` once per run of `runs` ((first id, last id), in order) under scf.ifs on the program
    id `ids` name; not when a shared op in it reads what the body makes or the body frees a buffer."""
    from mlir.dialects import arith, scf
    from ...passes.utils.ir_utils import clone_ops
    ops = [o.operation for o in block.operations]
    shared = [o for o in ops if o.name in _SHARED or o in ids]
    body = [o for o in ops if o not in shared]
    while body and (body[-1].name in ("memref.dealloc", "func.return")):
        body.pop()
    made = {r for o in body for r in o.results}
    if not body or any(o.name == "memref.dealloc" for o in body) \
            or any(v in made for o in shared for v in o.operands):
        return
    first = body[0]
    for o in shared:
        if ops.index(o) > ops.index(first):
            o.move_before(first)
    ty = ids[0].results[0].type

    def const(v):
        return arith.ConstantOp(ty, ir.IntegerAttr.get(ty, v)).result

    def clone(ip, lo, hi):
        """The body at `ip`, reading each id as it is within [lo, hi]."""
        with ip, first.location:
            at = {o.results[0]: const(lo) if lo == hi
                  else arith.MinSIOp(arith.MaxSIOp(o.results[0], const(lo)).result, const(hi)).result
                  for o in ids}
        clone_ops(body, at, ip)

    def build(ip, rest):
        (lo, hi), rest = rest[0], rest[1:]
        if not rest:
            clone(ip, lo, hi)
            return
        with ip, first.location:
            branch = scf.IfOp(arith.CmpIOp(arith.CmpIPredicate.sle, ids[0].results[0], const(hi)).result,
                              has_else=True)
        for blk in (branch.then_block, branch.else_block):
            with ir.InsertionPoint(blk), first.location:
                scf.YieldOp([])
        clone(ir.InsertionPoint.at_block_terminator(branch.then_block), lo, hi)
        build(ir.InsertionPoint.at_block_terminator(branch.else_block), rest)

    build(ir.InsertionPoint(first), list(runs))
    for o in reversed(body):
        o.erase()


def _peel_k_loops(module):
    """Every scf.for whose body holds a matmul that carries C from trip to trip (_carries), of
    constant bounds and no loop-carried values, with its first trip and its last taken out of it:
    a kernel that walks K in blocks (Inductor's mm template, acc += dot over K) then has a dot
    before the loop and one after it. The first takes a C its fill proves zero as it is, and the
    fill goes; the last has the cast after the loop as its epilogue, run at its pops; and the K
    offset of each is a constant, so how far its operands' data reaches is known (_live_tiles).
    The trips between stay a loop."""
    from mlir.dialects import arith
    from ...passes.utils.ir_utils import loop_bounds, trip_count, walk
    loops = [o for o in walk(module.operation) if o.name == "scf.for"
             and any(_carries(x.operation) for x in o.regions[0].blocks[0].operations)]
    for loop in loops:
        trips = trip_count(loop)
        if trips is None or trips < 2 or len(loop.results) or len(loop.operands) > 3:
            continue
        lb, _, step = loop_bounds(loop)
        ops = [o.operation for o in loop.block.operations]
        after = ops[next(k for k, o in enumerate(ops) if o == loop.operation) + 1]
        _clone_trip(loop, lb, ir.InsertionPoint(loop))
        _clone_trip(loop, lb + (trips - 1) * step, ir.InsertionPoint(after))
        if trips == 2:
            loop.erase()
            continue
        # The trips between, as a loop from 0 (the TOG's sample takes a loop's first trip to start
        # at 0) that adds the first of them to its induction variable.
        ty = loop.operands[0].type
        with ir.InsertionPoint(loop), loop.location:
            zero = arith.ConstantOp(ty, ir.IntegerAttr.get(ty, 0)).result
            hi = arith.ConstantOp(ty, ir.IntegerAttr.get(ty, (trips - 2) * step)).result
        loop.operands[0] = zero
        loop.operands[1] = hi
        block = loop.regions[0].blocks[0]
        iv = block.arguments[0]
        with ir.InsertionPoint(block.operations[0]), loop.location:
            off = arith.ConstantOp(ty, ir.IntegerAttr.get(ty, lb + step)).result
            at = arith.AddIOp(iv, off)
        for x in [o.operation for o in block.operations]:
            for y in [x] + walk(x):
                if y == at.operation:
                    continue
                for k, v in enumerate(list(y.operands)):
                    if v == iv:
                        y.operands[k] = at.result


def _carries(op):
    """Whether `op` is a matmul whose C one trip of its loop hands to the next: nothing in the loop
    body before it writes C (a loop that fills its C each trip, as one over N windows does, has
    nothing to take apart)."""
    return op.name in mm.MATMUL_OPS and mxu.last_writer(op, op.operands[2]) is None


def _clone_trip(loop, value, ip):
    """The body of `loop` once at `ip`, its induction variable the constant `value`."""
    from mlir.dialects import arith
    from ...passes.utils.ir_utils import clone_ops
    block = loop.regions[0].blocks[0]
    iv = block.arguments[0]
    with ip, loop.location:
        at = arith.ConstantOp(iv.type, ir.IntegerAttr.get(iv.type, value)).result
    clone_ops([x.operation for x in block.operations][:-1], {iv: at}, ip)   # not the scf.yield


def _live_tiles(op, lanes, reach, known, carriers=None):
    """(N tiles, K tiles) the dot has to compute, of `reach` = how far A's and B's data reach
    along K and B's along N (mxu.data_reach). A K tile where A or B holds only its load's zeros
    adds nothing to any sum. An N tile where B holds only zeros computes zeros, and it is left out
    when nothing reads C there: C, and whatever an elementwise loop moves it to (the epilogue
    among them), is read past the dot only by stores that clamp to the same columns; `carriers`
    takes those loops' loads of it."""
    from ...passes.utils.indexing_maps import MATMUL_N, matmul_axis
    _, N, K = mm.get_mnk(op)
    n_tiles, k_tiles = -(-N // lanes), -(-K // lanes)
    k_live = min([k_tiles] + [max(1, -(-d // lanes)) for d in reach[:2] if d is not None])
    n_live = n_tiles
    if reach[2] is not None and max(1, -(-reach[2] // lanes)) < n_tiles:
        want = max(1, -(-reach[2] // lanes))
        found = []
        if mxu.read_only_within(op, op.operands[2], matmul_axis(op, 2, MATMUL_N), want * lanes,
                                known, carriers=found):
            n_live = want
            if carriers is not None:
                carriers.extend(found)
    return n_live, k_live


def _follows(before, op):
    """Whether `op` runs straight after the dot `before` with the same weights: the next matmul of
    its block, B the same buffer, and nothing between that writes it. The unit then still holds
    the panel `before` staged last, and a first panel of `op` that is that one is not staged
    again."""
    if before.operation.block != op.operation.block:
        return False
    a, b = before.operands[1], op.operands[1]
    if mxu.buffer_root(a) != mxu.buffer_root(b) or a.type != b.type or _k_bound(before) != _k_bound(op):
        return False
    return mxu.used_between(b, before.operation, op.operation, writes=True) is None


def _bare_bf16_cast(epi):
    """Is the epilogue nothing but a cast of the sum to bf16, stored? Not one marked KEEP_CONVERT
    (commute_rounding): it stays the vector convert."""
    from ...passes.transforms.commute_rounding import KEEP_CONVERT
    body = list(epi.body)
    return (not epi.inputs and len(body) == 1 and body[0].name == "arith.truncf"
            and KEEP_CONVERT not in body[0].attributes
            and str(ir.VectorType(body[0].results[0].type).element_type) == "bf16"
            and epi.stored == body[0].results[0])


def _read_after(op, buf, skip):
    """Whether an op after `op` -- later in its block, then in each block around it, a loop around
    it too (its next trip) -- reads `buf`'s buffer, `skip` (an op, with what it holds) aside; one
    that does not touch its data (a dealloc, touches_data) is no reader."""
    from ...passes.utils.ir_utils import touches_data, walk, writes_through_this_operand
    root = mxu.buffer_root(buf)

    def reads(o):
        for x in [o] + [y for y in walk(o) if y != o]:
            if skip is not None and mxu.within(x, skip):
                continue
            for k, v in enumerate(list(x.operands)):
                if isinstance(v.type, ir.MemRefType) and mxu.buffer_root(v) == root \
                        and touches_data(x, mxu._Use(k)) \
                        and not writes_through_this_operand(x, mxu._Use(k)):
                    return True
        return False
    o = op.operation
    while o is not None and o.name != "func.func":
        ops = [x.operation for x in o.block.operations]
        at = next(i for i, x in enumerate(ops) if x == o)
        if any(reads(x) for x in ops[at + 1:]):
            return True
        o = mxu._parent(o)
        o = o.operation if o is not None and hasattr(o, "operation") else o
        if o is not None and o.name in ("scf.for", "affine.for") and reads(o):
            return True
    return False


def _zero_init(op, lanes, vlen):
    """mxu's proof that C holds zero over every element the pops touch -- here all of C, rows past the last
    whole input of M too: its last writers in the block are zero-splat store nests that together cover them
    (a fill vectorized as a loop and its tail). None otherwise. pytorchsim-bufferize fills a zero C again
    before each dot that takes it, so none is copied in."""
    C = op.operands[2]
    if (any(mxu.buffer_root(v) == mxu.buffer_root(C) for v in op.operands[:2])
            or not mxu.is_plain(C)):
        return None
    elt = ir.MemRefType(op.operands[0].type).element_type
    if not _pack(elt):
        return None
    words = vlen // 32
    rows = words * _pack(elt)
    M, N, K = mm.get_mnk(op)
    # the registers the pops write (_build_pops): a register of `words` rows, the last input's rows past M dropped
    runs = mxu.merged_runs([[n * M + r, n * M + min(r + words, M)] for n in range(-(-N // lanes))
                            for r in range(0, M, words)])
    nests, filled = [], []
    writer = mxu.last_writer(op.operation, C)
    while writer is not None:
        got = mxu.store_nest(writer, C)
        if got is None:
            return None
        nests.append((writer, got))
        filled = mxu.merged_runs(filled + [list(r) for r in got])
        if mxu.covers(filled, runs):
            return mxu.ZeroInit(op.operation, C, runs, tuple(nests))
        writer = mxu.last_writer(writer, C)
    return None


def _format(elt):
    if isinstance(elt, ir.BF16Type):
        return FORMAT_BF16
    if _get_fp8_format(elt) is not None:
        return _get_fp8_format(elt)
    return FORMAT_INT8


def _pack(elt):
    """Rows of `elt` in one of the unit's words: 2 bf16, 4 int8, E4M3 or E5M2; 0 for a type it has no
    format for, f32 and f16 among them."""
    if isinstance(elt, ir.BF16Type):
        return 2
    if _get_fp8_format(elt) is not None or _is_int8(elt):
        return 4
    return 0


def _is_int8(elt):
    return isinstance(elt, ir.IntegerType) and elem_bits(elt) == 8


def _get_fp8_format(elt):
    """The unit's format for an 8-bit float element -- E4M3, or E5M2 with its rd bit -- else None."""
    for cls, fmt in ((ir.Float8E4M3FNType, FORMAT_E4M3), (ir.Float8E5M2Type, FORMAT_E5M2)):
        try:
            cls(elt)
            return fmt
        except (TypeError, ValueError):
            pass
    return None


class OneRowRefused(mm.ArrayRefusal, Refusal):
    """One row of A: a vector op, not one for the matrix unit."""
    reason = Reason.MATRIX_UNIT_ONE_ROW


class NoMatrixFormat(NotImplementedError, Refusal):
    """An element type the matrix unit has no word format for."""
    reason = Reason.MATRIX_UNIT_NO_FORMAT


def _refuse(op, M, K, rows, pack, queue, elt, acc_elt):
    """A dot the unit cannot take: one row of A (M = 1, a vector op, not a matrix one), a row of A that
    ends inside a word, or queues of `queue` rows that hold less than one input."""
    if not _pack(elt):
        raise mm.ArrayRefusal(
            f"the matrix unit takes words of two bf16, or four int8 or 8-bit floats, "
            f"not {elt}: {op}")
    if elem_bits(acc_elt) != 32:
        raise mm.ArrayRefusal(f"the matrix unit pops f32 or int32, and C is {acc_elt}: {op}")
    if M == 1:
        raise OneRowRefused(
            f"matmul M=1 K={K}: one row of A times B is a vector op, not one for the matrix unit: {op}")
    for d, name in ((M, "M"), (K, "K")):
        if d % pack:
            raise mm.ArrayRefusal(
                f"matmul {name}={d} rows of {elt} end inside a word of {pack}, so its tiles "
                f"start inside one: {op}")
    if queue < rows:
        raise mm.ArrayRefusal(
            f"the matrix unit's queues hold {queue} rows, less than one input of {rows}: {op}")


def _tail(d, tile):
    """The rows of the last tile of `d`: `tile` when `d` is whole tiles."""
    return (d - 1) % tile + 1


def _refuse_formats(elt, acc_elt, b_elt):
    """Element types the unit has no format for: its words are four int8, four fp8 or two bf16
    (formats 1 to 3), one per push, and its pops, int32 of an int8 dot and f32 of the rest, are added into C."""
    if b_elt != elt and not (_get_fp8_format(b_elt) is not None and isinstance(elt, ir.BF16Type)):
        raise NotImplementedError(
            f"matmul operands A ({elt}) and B ({b_elt}) have "
            f"different element types; every push is typed from A's element type at one sew, "
            f"so B's elements would be read as A's")
    if isinstance(acc_elt, ir.BF16Type):
        raise NotImplementedError(
            f"a bf16 accumulator ({acc_elt}): the pop is added into C, and bf16 arithmetic "
            f"has no instruction on this machine; accumulate in f32")
    if isinstance(elt, (ir.F16Type, ir.F32Type, ir.F64Type)):
        raise NoMatrixFormat(
            f"an {elt} matmul has no format on the matrix unit: its words are four int8, four fp8 or "
            f"two bf16 (Coprocessor examples/tpu/mxu.hpp, formats 1 to 3); an f32 dot's operands are "
            f"rounded to bf16 before it (round_dot_operands)")
    if _is_int8(elt):
        if not (isinstance(acc_elt, ir.IntegerType) and elem_bits(acc_elt) == 32):
            raise NoMatrixFormat(f"an int8 matmul sums into the int32 the matrix unit pops, not {acc_elt}")
        return
    for t in (elt, acc_elt):
        if isinstance(t, ir.IntegerType):
            raise NoMatrixFormat(
                f"integer matmul ({t}) has no path to the matrix unit: its one integer word is four "
                f"int8 (Coprocessor examples/tpu/mxu.hpp, format 1), summed as int32")


def _prepare(op, lanes, vlen, queue, facts, regs, arrays=1, hoisted=(), whole=(), singles=False):
    """The _Unit `op`'s stream is built from (_build_dot); the loads `hoisted` in front of it go back before
    the loop after it when that loop does not run at the pops. Short dimensions take the whole last tile, as
    the v6e pads; lane tiles past the operands' data (facts.live) are not computed."""
    from mlir.dialects import arith

    A, B, C = op.operands[0], op.operands[1], op.operands[2]
    mtA, mtB, mtC = (ir.MemRefType(x.type) for x in (A, B, C))
    elt, acc_elt = mtA.element_type, mtC.element_type
    M, N, K = mm.get_mnk(op)
    mm.refuse_batched(op)
    _refuse_formats(elt, acc_elt, mtB.element_type)
    mm.refuse_accumulator_in_its_loop(op)
    words = vlen // 32
    pack = _pack(elt)
    rows = words * pack
    bt = _transposed_weights(op)
    mixed = _get_fp8_format(mtB.element_type) is not None and isinstance(mtA.element_type, ir.BF16Type)
    b_elt = mtB.element_type if mixed else elt
    pack_b = _pack(b_elt)
    _refuse(op, M, K, rows, pack, queue, elt, acc_elt)
    if (N if bt else K) % pack_b:
        raise mm.ArrayRefusal(f"matmul {'N' if bt else 'K'}={N if bt else K} rows of {b_elt} end inside a word of "
                              f"{pack_b}, so its tiles start inside one: {op}")
    if bt and N % lanes and N > lanes:
        raise mm.ArrayRefusal(f"transposed weights of N={N}, past one tile and no multiple of {lanes} lanes: a "
                              f"register's columns would run past the last tile's: {op}")

    i32 = ir.IntegerType.get_signless(32)
    word_ty = ir.VectorType.get([words], i32)
    inputs = -(-M // rows)
    n_tiles, k_tiles = -(-N // lanes), -(-K // lanes)
    n_live, k_live = facts.live
    # The last K tile computed is short only when it is K's own last tile.
    k_rows = _tail(K, lanes) if k_live == k_tiles else lanes
    u = _Unit(lanes=lanes, regs=regs, words=words, rows=rows, pack=pack, fmt=_format(elt), M=M, K=K, N=N, bt=bt,
              k_step=(N if bt else lanes) // pack_b,
              vec=ir.VectorType.get([rows], elt), word=word_ty,
              acc=ir.VectorType.get([words], acc_elt), inputs=inputs,
              last_rows=_tail(M, rows), k_rows=k_rows, live=None,
              singles=singles)
    ip = ir.InsertionPoint(op)
    with ip:
        u.rvl = arith.ConstantOp(ir.IntegerType.get_signless(64), a64(words)).result
        u.zero = arith.ConstantOp(word_ty, ir.DenseElementsAttr.get_splat(
            word_ty, ir.IntegerAttr.get(i32, 0))).result
        u.a, u.b, u.c = (bank_view(x, lanes) for x in (A, B, C))
        if pack > 1:
            u.a, u.b = (lib_pack.pack(x, op) for x in (u.a, u.b))
        u.word_pad = zero_of(i32)
        u.pad, u.acc_pad = zero_of(elt), zero_of(acc_elt)
        if u.k_rows < lanes:
            u.live = _live_lanes(word_ty, u.k_rows)
        u.k_bound = None
        if _k_bound(op) is not None:
            if bt:
                raise mm.ArrayRefusal(f"a k_bound on transposed weights, whose K rides the lanes: {op}")
            u.k_bound = arith.IndexCastOp(ir.IndexType.get(), _k_bound(op)).result
        u.wt = _weights_unit(u, b_elt, pack_b, lanes, vlen, N if bt else K)
        if u.k_bound is not None:
            _bound_rows(u.wt)
            if _tail_free(op, B) and _zero_tail(u.wt, n_tiles):
                u.wt.k_bound = None

    # Lane tiles go to the array in pairs; an odd last N tile goes alone, its pushes with no vmatprep, so the
    # weights hold no upper columns and the unit leaves none of its outputs in the upper half's queue;
    # an odd last K tile stages the first half of the depth alone. The dot's inputs are one stream
    # over every (N pair, K pair) in turn: the input `lag` behind the one pushed is popped before
    # the push, weights change while results are on their way, and what is left is popped at the
    # end -- the unit's delay is waited out once a dot. Which pair a pop's rows are of, so which
    # columns of C they go to, whether C is read under them and whether the epilogue runs on them,
    # is settled here, pair by pair, and the loops are cut where it changes: no input tests it at
    # run time.
    n_parts, k_parts = _spread(_pairs(n_live, lanes, lanes, regs), _pairs(k_live, u.k_rows, lanes, regs), regs,
                               arrays, k_dual=not bt)
    pairs_total = sum(part[1] for part in k_parts)
    u.zero_c = facts.init is not None
    # The epilogue is matched against all of C: past the live N tiles it reads what only stores
    # that clamp those columns away read on (_live_tiles).
    g = mxu.Pops(rows, words, ((n_tiles, pairs_total, inputs), K, M, rows, lanes))
    # A short last input runs the epilogue too when its rows are whole pop registers: each pop is then one
    # vector of the walk's elements. The v6e packs each popped sum, and a single register with a half-register
    # masked store (attn Q-proj fusion.16, bundles 0xcc6 vpack.c.f32.bf16 / 0xcc8 vst sm:$0xf). A tail that is
    # part of a pop register keeps the loop after the dot, so the gain needs the dot at an LMUL where M's tail
    # is whole pop registers.
    u.epi = None
    if u.last_rows % words == 0:
        u.epi = mxu.find_epilogue(op, g, mxu.GemmOperand(u.c, u.acc, u.acc_pad), ip)
    if u.epi is None and hoisted:
        loop = mxu.epilogue_loop(op, [])
        for o in hoisted:
            o.move_before(loop)
    # The sum's last write to C is left out when nothing after the dot reads C but its epilogue,
    # which takes the sum at the pops: C would hold what nobody reads.
    u.c_read_after = u.epi is None or _read_after(op, C, u.epi.nest)
    # An epilogue that only casts the f32 sum to bf16 goes through the unit's pack: two registers of one N
    # tile, end to end in the buffer, rounded and packed two to a word -- the v6e's vpack -- and stored as
    # words, so the casts take no 16-bit vtype and a pop run no vsetvli each way (see _build_pops).
    u.dpack = None
    if (u.epi is not None and rows == 2 * words and _bare_bf16_cast(u.epi)):
        with ip:
            u.dpack = lib_pack.pack(u.epi.d.value, op)
    # The store of what the dot made goes out an N pair at a time, as each pair's last pops land.
    u.split = _SplitStore.of(op, u.epi.d.value if u.epi is not None and u.epi.d is not None
                             else C, u.epi, lanes, whole)
    # Only the N tiles something reads to an effect (_read_tiles), where nothing is tied to the others: no
    # loop run at the pops, no store cut along N.
    if facts.read is not None and u.epi is None and u.split is None:
        first, n_live = facts.read
        n_parts, k_parts = _spread([(p[0] + first,) + tuple(p[1:]) for p in _pairs(n_live, lanes, lanes, regs)],
                                   _pairs(k_live, u.k_rows, lanes, regs), regs, arrays, k_dual=not bt)
    # The first input whose pops' columns along M are all past what the epilogue has an effect of
    # (mxu.epilogue_reach): its pops are popped, their epilogue not run.
    u.epi_from = inputs
    if u.epi is not None and u.dpack is None:
        reach = mxu.epilogue_reach(op, u.epi, facts.known, M)
        if reach < M:
            u.epi_from = -(-reach // rows)
    # Inputs whose sums nobody reads -- not C after the dot, not the epilogue -- are not pushed: the stream
    # ends at the last input the epilogue has an effect of, a whole register of rows (M's tail was past it).
    if u.epi_from < inputs and not u.c_read_after:
        u.inputs, u.last_rows = u.epi_from, rows
    u.n_parts, u.k_parts, u.n_live = n_parts, k_parts, n_live
    # The epilogue's rows the pops are in (mxu.Row), by in-lane row: opened before a pair's first
    # last pops, closed after its last.
    u.open = {}
    u.pro = None
    return u


def _weights_unit(u, b_elt, pack_b, lanes, vlen, depth):
    """`u` as the weights' pushes see it: `u` itself, or a push of up to PUSH_ROWS rows (a power of two no more than
    B's `depth`, the lanes and a group the ISA has) in B's own words -- four a word for 8-bit float weights under
    bf16 inputs."""
    from mlir.dialects import arith
    from ...driver.machine import ISA_MAX_LMUL
    rows = u.rows
    cap = min(PUSH_ROWS, lanes, depth, vlen * ISA_MAX_LMUL // 32 * pack_b)
    if rows < PUSH_ROWS and cap >= pack_b:
        rows = max(rows, 1 << (cap.bit_length() - 1))
    if pack_b == u.pack and rows == u.rows:
        return u
    i32 = ir.IntegerType.get_signless(32)
    words = rows // pack_b
    word = ir.VectorType.get([words], i32)
    w = _Unit(**dict(u.__dict__))
    w.pack, w.words, w.word, w.fmt, w.rows = pack_b, words, word, _format(b_elt), rows
    w.vec = ir.VectorType.get([rows], b_elt)
    w.rvl = arith.ConstantOp(ir.IntegerType.get_signless(64), a64(words)).result
    w.zero = arith.ConstantOp(word, ir.DenseElementsAttr.get_splat(word, ir.IntegerAttr.get(i32, 0))).result
    w.pad = u.pad
    w.live = _live_lanes(word, u.k_rows) if u.bt and u.k_rows < lanes else None
    return w


def _finish(op, u):
    """`op` gone once its stream is built: its store covered by the N pairs', its epilogue run at
    its pops."""
    if u.split is not None:
        u.split.done(u.n_live)
    if u.open:
        raise RuntimeError(f"{NAME}: the epilogue's rows {sorted(u.open)} were never closed")
    if u.epi is not None:
        u.epi.nest.erase()
    if u.pro is not None:
        u.pro.erase()
    op.erase()


def _hoist_epilogue_loads(op):
    """The whole-tile loads between the dot `op` and the loop after it (mxu.epilogue_loop) moved in front of
    `op` with the pure ops their operands take, so that loop can take the sum at the pops; the loads moved."""
    loads = []
    if mxu.epilogue_loop(op, loads) is None or not loads:
        return []
    for k, o in enumerate(loads):
        ops = [x.operation for x in op.operation.block.operations]
        if not _hoist_operands(o, op.operation, ops[next(i for i, x in enumerate(ops) if x == op.operation) + 1:]):
            return loads[:k]
        o.move_before(op.operation)
    return loads


# Ops with no effect a store's operands may be made of: moved before the dot, they are the same.
_PURE = ("arith.", "index.", "affine.apply", "memref.reinterpret_cast", "memref.cast",
         "memref.subview", "memref.get_global")


def _hoist_operands(store, dot, after):
    """Whether every value `store` takes is defined before `dot` once the ops among `after` (the
    ops after `dot`, in order) that only compute them are moved in front of it; moves them."""
    later = {o: i for i, o in enumerate(after)}
    need, seen = [], set()

    def visit(v):
        o = v.owner
        o = o.operation if hasattr(o, "operation") else o
        if not isinstance(o, ir.Operation) or o not in later or o in seen:
            return True
        if not o.name.startswith(_PURE) or o.regions:
            return False
        seen.add(o)
        if not all(visit(x) for x in o.operands):
            return False
        need.append(o)
        return True
    if not all(visit(v) for v in store.operands):
        return False
    for o in sorted(need, key=lambda o: later[o]):
        o.move_before(dot)
    return True


class _SplitStore:
    """The one store of a dot's result -- the epilogue's buffer, or C -- cut into one store an N
    pair: emitted where the pair's last pops have written its columns, it drains them while the
    stream goes on, as the v6e writes results back while it computes. A store that moves its whole
    tile, after the dot in its block with nothing between reading or writing the buffer; one the
    descriptor already cuts, gathers or strides at run time is left as it is."""

    def __init__(self, store, lanes):
        from ...passes.utils.bank_layout import bank_strides
        self.store, self.lanes = store, lanes
        tx = store.opview
        self.shape = list(ir.MemRefType(tx.sram.type).shape)
        self.stride0 = bank_strides(tx.sram)[0]
        self.dram_stride0 = ir.IntegerAttr(ir.ArrayAttr(tx.dram_stride)[0]).value
        self.masked = ([] if tx.masked_axes is None
                       else [ir.IntegerAttr(a).value for a in ir.ArrayAttr(tx.masked_axes)])
        self.emitted = []

    @classmethod
    def of(cls, op, out, epi, lanes, whole=()):
        from ...dialect.pytorchsim import TransferOp, is_load
        from ...passes.utils.ir_utils import walk
        root = mxu.buffer_root(out)
        ops = [o.operation for o in op.operation.block.operations]
        at = next(i for i, o in enumerate(ops) if o == op.operation)
        for o in ops[at + 1:]:
            if epi is not None and mxu.within(o, epi.nest):
                continue
            touches = [v for x in [o] + [y for y in walk(o) if y != o] for v in x.operands
                       if isinstance(v.type, ir.MemRefType) and mxu.buffer_root(v) == root]
            if not touches:
                continue
            if o.name != TransferOp.OPERATION_NAME or is_load(o):
                return None
            tx = o.opview
            if ir.IntegerAttr(tx.dram_arg).value in whole:
                return None
            if (mxu.buffer_root(tx.sram) != root or tx.index is not None or len(tx.dyn_strides)
                    or tx.dyn_offset_stride is not None or tx.dyn_fill is not None
                    or any(a in o.attributes for a in ("subtile_size", "cut", "indirect_dim"))):
                return None
            split = cls(o, lanes)
            if len(split.shape) != 2 or split.shape[0] % lanes or not set(split.masked) <= {0, 1}:
                return None
            if not _hoist_operands(o, op.operation, ops[at + 1:]):
                return None
            return split
        return None

    def emit(self, ip, tile, width, tiles=None):
        """The store of lane tiles tile .. tile + width - 1 (axis 0 of the buffer), at `ip`. Inside a
        loop over N pairs `tile` is the trip's index value and `tiles` the first tile of each trip."""
        from mlir.dialects import arith
        w = width * self.lanes
        if isinstance(tile, int):
            n0, dram_off, sram_off = tile * self.lanes, None, None
        else:
            with ip:
                n0 = arith.MulIOp(tile, const_index(self.lanes)).result
                dram_off = arith.MulIOp(tile, const_index(self.lanes * self.dram_stride0)).result
                sram_off = arith.MulIOp(tile, const_index(self.stride0)).result
        tx = self.store.opview
        clamp = list(tx.clamp)
        first = len(list(self.store.operands)) - len(clamp) - len(list(tx.dyn_strides)) \
            - (tx.dyn_fill is not None) - (tx.dyn_offset_stride is not None)
        with ip:
            # The operands first, then the store that takes them.
            dram_idx = arith.AddIOp(tx.dram_idx, const_index(n0 * self.dram_stride0)
                                    if dram_off is None else dram_off).result
            # Axis 0 rides the lanes: a lane tile further on is one row of axis 0 further in a bank.
            sram_idx = arith.AddIOp(tx.sram_idx, const_index(tile * self.stride0)
                                    if sram_off is None else sram_off).result
            if 0 in self.masked:
                k = self.masked.index(0)
                for j in (2 * k, 2 * k + 1):
                    v = arith.SubIOp(clamp[j], const_index(n0) if isinstance(n0, int) else n0).result
                    v = arith.MaxSIOp(v, const_index(0)).result
                    clamp[j] = arith.MinSIOp(v, const_index(w)).result
            new = self.store.clone(ip=ip)
            new = new.operation if hasattr(new, "operation") else new
            new.operands[1] = dram_idx
            new.operands[3] = sram_idx
            for j, v in enumerate(clamp):
                new.operands[first + j] = v
            i64 = ir.IntegerType.get_signless(64)
            new.attributes["subtile_size"] = ir.ArrayAttr.get(
                [ir.IntegerAttr.get(i64, w)] + [ir.IntegerAttr.get(i64, d) for d in self.shape[1:]])
        self.emitted.extend((t, width) for t in (tiles if tiles is not None else [tile]))

    def done(self, n_tiles):
        """Every lane tile the dot computes stored once, and the whole store gone."""
        covered = sorted(t + j for t, w in self.emitted for j in range(w))
        if covered != list(range(n_tiles)):
            raise RuntimeError(f"{NAME}: the N pairs' stores cover lane tiles {covered}, "
                               f"not 0..{n_tiles - 1}: {self.store}")
        self.store.erase()


def _lag(lanes, rows, queue, delay, shape, inputs, rate):
    """Inputs pushed before the first pop: a panel's `inputs` as far as the R queues hold them, and never
    fewer than the delay line at an input's cycles (its `rows` at `rate` a cycle) plus two -- a pop then
    finds its rows made, and the core's work at the pops does not hold up the inputs behind them. An
    unstated `delay` is width + depth - 1, as the model's (examples/tpu/mxu.hpp)."""
    regs = shape.registers
    delay = 2 * regs * lanes - 1 if delay is None else delay
    cycles = -(-rows // rate)
    by_delay = -(-(delay + cycles) // cycles) + 1
    held = regs * queue // rows
    return max(1, min(max(by_delay, inputs), held))


# A pop before an input: the rows of input `row` of the N pair `back` before this one, `first` when
# that is the first K pair of its N pair (C holds nothing yet), `last` when the last (the sum is done).
_Pop = namedtuple("_Pop", "row back first last dual")


def _runs_epilogue(us, inputs, p):
    """Whether the epilogue runs at the pops of input `p` of a pair's inputs over the dots `us`."""
    return p % inputs < us[p // inputs].epi_from


def _build_dot(us, ip, n_parts, k_parts, inputs, lag, held=None):
    """The stream of the dots `us` (_groups): per (N pair, K pair) a panel, then the inputs of us[0],
    us[1], ..., popped `lag` positions behind; then the drain, each N pair code of its own. `held` is the
    panel the dot before left staged (_follows), not staged again; the panel left staged is returned."""
    u = us[0]
    per = inputs * len(us)      # the inputs of one pair, over every dot
    pt = sum(part[1] for part in k_parts)
    last_k = pt - 1
    n_groups = [(first + u.regs * (2 if dual else 1) * t, upper, dual)
                for first, pairs, upper, _, dual in n_parts for t in range(pairs)]
    n_count = len(n_groups)
    total = n_count * pt * per
    lag = min(total, lag)

    def n_tile_of(i):
        return n_groups[i][0]

    def n_upper_of(i):
        return n_groups[i][1]

    def n_dual_of(i):
        return n_groups[i][2]

    def short(v):
        return u.short(v % inputs)

    k_pairs = [(first + u.regs * (2 if dual else 1) * t, upper, rows, dual)
               for first, pairs, upper, rows, dual in k_parts for t in range(pairs)]

    def staged(i, q):
        """What K pair `q` of N pair `i` stages: its tiles, their rows and its format."""
        return (n_tile_of(i), n_upper_of(i), n_dual_of(i)) + k_pairs[q] + (u.fmt, u.K)
    reuse = held is not None and held == staged(0, 0)

    def plan(i, q):
        """The inputs of K pair `q` of N pair `i` as segments (v_lo, v_hi, pop): before input v,
        nothing, or the rows of input `pop.row + v - v_lo` of the pair the pop is of. A dot's
        inputs, its pops, and a short last input are segments of their own."""
        segments = []
        for v in range(per):
            p = (i * pt + q) * per + v
            if p < lag:
                key, pop = (None, v // inputs, short(v)), None
            else:
                b = p - lag
                n_b, k_b = divmod(b // per, pt)
                key = (i - n_b, k_b, v // inputs, short(v), b % per // inputs, short(b % per),
                       _runs_epilogue(us, inputs, b % per))
                pop = _Pop(b % per, i - n_b, k_b == 0, k_b == last_k, k_pairs[k_b][3])
            if segments and segments[-1][2] == key:
                segments[-1][1] = v + 1
            else:
                segments.append([v, v + 1, key, pop])
        return tuple((lo, hi, pop) for lo, hi, _, pop in segments)

    def store(at, pair, g, tile=None, tiles=None):
        """N pair `pair`'s columns of dot `g` stored at `at`, its last pops behind it, and its
        epilogue's rows closed; inside a loop over N pairs, at `tile` (a value), for every trip's
        first tile `tiles`."""
        if us[g].split is not None:
            us[g].split.emit(at, n_tile_of(pair) if tile is None else tile,
                             sum(1 + up for _, _, up in _n_offsets(u, n_dual_of(pair), n_upper_of(pair))),
                             tiles)
        for _, off, up in _n_offsets(u, n_dual_of(pair), n_upper_of(pair)):
            _close_rows(us[g], at, n_tile_of(pair) + off, up)

    def ends(pl):
        """Whether a plan's pops finish an N pair of a dot: its last K pair's last input popped."""
        return any(pop is not None and pop.last and pop.row % inputs + (hi - lo) - 1 == inputs - 1
                   for lo, hi, pop in pl)

    def ahead_of(q, n_tile, n_upper, n_index):
        """The panel staged under the inputs of K pair `q`, past its part's last pair: the
        stream's next, as (N tile, upper, N dual, K tile, upper, rows, K dual), or None at the dot's end."""
        if q + 1 < pt:
            return (n_tile, n_upper, n_dual_of(n_index)) + k_pairs[q + 1]
        if n_index + 1 < n_count:
            return (n_tile_of(n_index + 1), n_upper_of(n_index + 1), n_dual_of(n_index + 1)) + k_pairs[0]
        return None

    def epilogue_at(i, q):
        """Whether K pair `q` of N pair `i` pops an N pair's last K pair, the epilogue run at those
        pops: its inputs carry the epilogue's work, and its next panel is staged as a whole after
        them, not among them."""
        return (any(x.epi is not None for x in us)
                and any(pop is not None and pop.last for _, _, pop in plan(i, q)))

    def staged_by_before(i, q, n_index):
        """Whether the pair before K pair `q` of N pair `i` in the stream staged its panel."""
        if q > 0:
            return not epilogue_at(i, q - 1)
        return n_index > 0 and not epilogue_at(i - 1, pt - 1)

    def emit_n(n_ip, i, n_tile, n_upper, n_index, step=None, trips=1):
        """The K pairs of N pair `i`, numbered `n_index`. A loop of K pairs stages each next one; a part's
        last pair is emitted on its own, as what it stages is another part's, another N pair's or none.
        With `step`, `n_tile` is the index value of a loop over N pairs `step` tiles apart (_n_runs), and
        a pop's tile and the panel staged ahead are reckoned from it."""
        from mlir.dialects import arith

        def target(dn):
            if step is None:
                return const_index(n_tile_of(n_index - dn)), n_upper_of(n_index - dn), n_dual_of(n_index - dn)
            at = n_tile if not dn else arith.SubIOp(n_tile, const_index(dn * step)).result
            return at, n_upper_of(n_index - dn), n_dual_of(n_index - dn)

        def tile_at(dn):
            """The N tile a pop `dn` pairs back is of, whether it has an upper one and whether it is dual."""
            return n_tile_of(n_index - dn), n_upper_of(n_index - dn), n_dual_of(n_index - dn)

        def finished(at, dn, g):
            if step is None:
                store(at, n_index - dn, g)
                return
            with at:
                tile = target(dn)[0] if dn else n_tile
            store(at, n_index - dn, g, tile, [n_tile_of(n_index + t - dn) for t in range(trips)])
        before = 0
        n_dual = n_dual_of(n_index)
        for k_first, part_pairs, k_upper, k_rows, dual in k_parts:
            kstep = u.regs * (2 if dual else 1)
            q = before
            end = before + part_pairs
            while q < end:
                pl, hi = plan(i, q), q + 1
                kept = reuse and n_index == 0 and q == 0    # its panel is in the unit already
                # A K pair whose pops finish an N pair is its own code: the store goes after it once.
                single = kept or (any(x.split is not None for x in us) and ends(pl))
                staged_before = staged_by_before(i, q, n_index)
                apart = epilogue_at(i, q)
                # A loop's trips share one body: a pair whose panel the one before staged is not
                # looped with one that stages its own.
                while (not single and not apart and q + 1 < end and hi + 1 < end
                       and plan(i, hi) == pl and staged_by_before(i, hi, n_index) == staged_before):
                    hi += 1
                if hi - q > 1 and any(pop is not None and pop.last
                                      and us[pop.row // inputs].epi is not None
                                      for _, _, pop in pl):
                    raise RuntimeError(f"{NAME}: an epilogue's pops in a loop over K pairs")
                k_ip, k_tile = _trip_loop(n_ip, k_first + kstep * (q - before), hi - q, kstep)
                if apart:
                    ahead = None
                elif q + 1 < end:
                    with k_ip:
                        ahead = (n_tile, n_upper, n_dual, arith.AddIOp(k_tile, const_index(kstep)).result,
                                 k_upper, k_rows, dual)
                else:
                    ahead = ahead_of(q, n_tile, n_upper, n_index)
                    if step is not None and ahead is not None and q + 1 >= pt:
                        with k_ip:
                            ahead = (arith.AddIOp(n_tile, const_index(step)).result,) + ahead[1:]
                _build_pair(us, k_ip, n_tile, n_upper, k_tile, k_upper, k_rows, pl, target,
                            tile_at, not kept and not staged_before, finished, ahead,
                            staged_before and not kept, step is not None, dual, n_dual)
                q = hi
            before += part_pairs
    def code_of(i):
        """What emit_n builds for N pair `i`, its tiles aside: the pairs' plans and stagings, whether a
        pair follows and whether that one has an upper tile (its panel is staged ahead), and the upper
        tiles of the pairs its pops are of; each with whether it is dual."""
        backs = sorted({pop.back for q in range(pt) for _, _, pop in plan(i, q) if pop is not None})
        return (n_upper_of(i), n_dual_of(i), i + 1 < n_count,
                i + 1 < n_count and (n_upper_of(i + 1), n_dual_of(i + 1)),
                tuple((n_upper_of(i - b), n_dual_of(i - b)) for b in backs),
                tuple((plan(i, q), staged_by_before(i, q, i), epilogue_at(i, q)) for q in range(pt)))

    def rows_close_within(i):
        """Whether every epilogue row N pair `i`'s code opens it also closes: the last K pair of each
        N pair its pops end is popped in whole there, so no row is open from one trip to the next."""
        popped = {}
        for q in range(pt):
            for lo, hi, pop in plan(i, q):
                if pop is not None and pop.last:
                    g, row = divmod(pop.row, inputs)
                    popped.setdefault((pop.back, g), set()).update(range(row, row + hi - lo))
        return all(rows == set(range(inputs)) for rows in popped.values())

    def steps_evenly(i, step):
        """Whether N pair `i`'s tile, the next one's and those its pops reach are `step` tiles apart."""
        backs = {pop.back for q in range(pt) for _, _, pop in plan(i, q) if pop is not None}
        return (i + 1 >= n_count or n_tile_of(i + 1) - n_tile_of(i) == step) and all(
            n_tile_of(i) - n_tile_of(i - b) == b * step for b in backs)

    # N pairs alike but for their tiles, those tiles a step apart, are one loop: the stream of a wide N
    # tile was otherwise its N pairs' code over again, tens of thousands of instructions in one block
    # that llc's scheduler spent minutes on. A split stores at the trip's tile and records every trip's;
    # a dot with an epilogue loops where each trip closes every row it opens (rows_close_within) and none
    # is open as the loop starts, a row's state being the trace's (u.open), one trip's. The first pair
    # may reuse the panel the dot before left.
    keeps_rows = any(x.epi is not None for x in us)
    i = 0
    while i < n_count:
        j, step = i + 1, None
        loopable = not keeps_rows or (all(not x.open for x in us) and rows_close_within(i))
        if loopable and not (reuse and i == 0) and i + 1 < n_count:
            step = n_tile_of(i + 1) - n_tile_of(i)
            code = code_of(i)
            while j < n_count and code_of(j) == code and steps_evenly(j, step) and steps_evenly(i, step):
                j += 1
        if j - i > 1:
            loop_ip, tile = _trip_loop(ip, n_tile_of(i), j - i, step)
            emit_n(loop_ip, i, tile, n_upper_of(i), i, step, j - i)
        else:
            emit_n(ip, i, const_index_at(ip, n_tile_of(i)), n_upper_of(i), i)
        i = j
    for b_lo, b_hi, (g_b, d, is_short, runs) in _plan_drain(total, lag, per, inputs, short,
                                                            lambda p: _runs_epilogue(us, inputs, p)):
        n_b, k_b = divmod(g_b, pt)
        offsets = _n_offsets(u, n_dual_of(n_b), n_upper_of(n_b))
        if k_b == last_k:
            for _, off, up in offsets:
                _open_rows(us[d], ip, n_tile_of(n_b) + off, up)
        d_ip, row, close = _pop_loop(ip, b_lo % per - d * inputs, b_hi - b_lo, us[d])
        with d_ip:
            for array, off, up in offsets:
                _build_pops(us[d], const_index(n_tile_of(n_b) + off), row, up, k_b == 0,
                            k_b == last_k, u.last_rows if is_short else u.rows, n_tile_of(n_b) + off,
                            k_pairs[k_b][3], array, runs)
        close()
        if k_b == last_k and b_hi % inputs == 0:
            store(ip, n_b, d)
    return staged(n_count - 1, last_k)


def _plan_drain(total, lag, per, inputs, short, runs):
    """What the stream leaves to pop, as runs (b_lo, b_hi, (pair, dot, short, whether the epilogue runs))
    over the stream's positions; a dot's pops, a short last input's, and those the epilogue does not run
    at (_runs_epilogue), are runs of their own."""
    out = []
    for b in range(total - lag, total):
        key = (b // per, b % per // inputs, short(b % per), runs(b % per))
        if out and out[-1][2] == key:
            out[-1][1] = b + 1
        else:
            out.append([b, b + 1, key])
    return [tuple(x) for x in out]


def _build_pair(us, ip, n_tile, n_upper, k_tile, k_upper, k_rows, segments, target, tile_at,
                weights=True, finished=None, ahead=None, staged_rest=False, looped=False, dual=False,
                n_dual=False):
    """A panel (unless `weights` is False, the unit holding it from the dot before or the pair
    before; with `staged_rest`, the pairs the pair before did not stage), then the pair's inputs
    segment by segment behind their pops; `target(back)` is a pop's N tile, whether it has an
    upper one and whether it is dual, `tile_at(back)` the same as numbers. The first input latches the panel it
    or the pair before staged (one the unit holds active from the dot before is computed with as it is: a latch
    with no push since the last would take weights of no upper columns, tpu/mxu.hpp); a
    segment that ends a dot's N pair is followed by `finished(ip, back, dot)`. `ahead`, the stream's next
    panel (_Staging's) or None, is staged under these inputs, as the v6e
    pushes the next tile between the vmatmuls of the one in use (_Staging). `looped`: the pair is a
    trip of a loop over N pairs, an epilogue row's tile its value (target) rather than a constant. `dual`: the
    pair is two K pairs, the first on array 0 and the next on array 1, popped as one sum; `n_dual`: two N
    pairs, each input pushed to both arrays and each array's rows popped to its own columns."""
    from mlir.dialects import arith
    u = us[0]
    inputs = u.inputs
    st = _Staging(u, ahead, inputs * len(us)) if ahead is not None else None

    def row_of(m, m_lo, p_row):
        """The row popped before input `m` (an int, or an index value) of a segment from `m_lo`."""
        if isinstance(m, int):
            return const_index(p_row + m - m_lo)
        if p_row == m_lo:
            return m
        if p_row > m_lo:
            return arith.AddIOp(m, const_index(p_row - m_lo)).result
        return arith.SubIOp(m, const_index(m_lo - p_row)).result

    if weights:
        with ip:
            for array, n, k, upper, rows in _panels(u, n_tile, k_tile, n_dual, dual, k_upper, k_rows):
                _build_weights(u, n, k, _n_upper_on(array, n_upper, n_dual), upper, rows, array)
    elif staged_rest:
        with ip:
            _Staging(u, (n_tile, n_upper, n_dual, k_tile, k_upper, k_rows, dual), inputs * len(us)).build_rest()
    with ip:
        feeds = ([(k_tile, (0, 1), k_upper, k_rows)] if n_dual
                 else [(k, (array,), upper, rows)
                       for array, _, k, upper, rows in _panels(u, n_tile, k_tile, False, dual, k_upper, k_rows)])
    for v_lo, v_hi, pop in segments:
        g_in, m_lo = v_lo // inputs, v_lo % inputs
        if pop is not None:
            g_pop, p_row = pop.row // inputs, pop.row % inputs
            if pop.last:
                p_tile, p_upper, p_dual = tile_at(pop.back)
                for _, off, up in _n_offsets(u, p_dual, p_upper):
                    _open_rows(us[g_pop], ip, p_tile + off, up,
                               (lambda b=pop.back, off=off: _plus(target(b)[0], off)) if looped else None)
        ends = (finished is not None and pop is not None and pop.last
                and p_row + (v_hi - v_lo) - 1 == inputs - 1)
        v = v_lo
        while v < v_hi:
            # Inputs [v, hi) are one loop body: the first input alone, then runs of inputs that
            # stage the same (_Staging.key), then the inputs past the staging.
            staging = st is not None and v < st.end
            hi = v + 1
            if v > 0:
                stop = min(v_hi, st.end) if staging else v_hi
                while hi < stop and (not staging or st.key(hi) == st.key(v)):
                    hi += 1
            m = v - g_in * inputs
            at, mv, close = _pop_loop(ip, m, hi - v, us[g_pop] if pop is not None else None)
            if hi - v == 1:
                mv = m
            if pop is not None:
                with at:
                    tile, upper, p_dual = target(pop.back)
                    row = row_of(mv, m_lo, p_row)
                    for array, off, up in _n_offsets(u, p_dual, upper):
                        _build_pops(us[g_pop], _plus(tile, off), row, up, pop.first, pop.last,
                                    u.rows_of(p_row + m - m_lo), tile_at(pop.back)[0] + off, pop.dual, array,
                                    _runs_epilogue(us, inputs, pop.row))
            with at:
                for k, arrays, upper, rows in feeds:
                    _build_input(us[g_in], k, const_index(mv) if isinstance(mv, int) else mv,
                                 upper, rows, v == 0 and (weights or staged_rest), u.rows_of(m), arrays)
                if staging:
                    st.build(v, None if hi - v == 1 else (mv, m))
            close()
            v = hi
        if ends:
            finished(ip, pop.back, g_pop)


class _Staging:
    """How the panel `ahead` is staged under a pair's `inputs` inputs: its P prep/push pairs
    (lanes // rows a half of the depth, the first half then the second, deepest first, as
    _build_weights stages them), one after each input from the first (which latched) on. With
    fewer inputs than pairs the rest is pushed before the next pair's first input (build_rest):
    more after an input keeps their registers live across its pops and spills."""

    def __init__(self, u, ahead, inputs):
        self.u = u
        self.n_tile, self.n_upper, self.n_dual, self.k_tile, self.k_upper, self.k_rows, self.dual = ahead
        self.half = u.lanes // u.wt.rows
        self.depths = [self._sched((upper, rows)) for _, _, _, upper, rows in
                       _panels(u, 0, 0, self.n_dual, self.dual, self.k_upper, self.k_rows)]
        self.P = max((2 if upper else 1) * self.half for upper, _ in self.depths)
        self.end = min(inputs, self.P)

    def _sched(self, depth):
        """What a panel's pairs walk: its depth (upper, rows), or with transposed weights its columns."""
        return (self.n_upper, self.u.lanes) if self.u.bt else depth

    def _pair(self, j, depth):
        """(whether it stages the depth's second half, the row, of its rows how many are B's) of pair j of an
        array whose panel is `depth` (upper, rows) deep, or None past its pairs; transposed, of its columns."""
        u = self.u.wt
        upper, rows = self._sched(depth)
        if j >= (2 if upper else 1) * self.half:
            return None
        h, k = divmod(j, self.half)
        row = h * u.lanes + u.lanes - u.rows - u.rows * k
        return bool(h), row, max(0, min(u.rows, (u.lanes if upper else 0) + rows - row))

    def key(self, m):
        """What input m stages but where: on each array its pair's half and how many of its rows are B's."""
        return tuple(None if p is None else (p[0], p[2]) for p in (self._pair(m, d) for d in self.depths))

    def _k_at(self):
        """(array, N tile, offset of its K pair in the bank, depth) of each array the panel goes to."""
        from mlir.dialects import arith
        k_tile = const_index(self.k_tile) if isinstance(self.k_tile, int) else self.k_tile
        n_tile = const_index(self.n_tile) if isinstance(self.n_tile, int) else self.n_tile
        return [(array, n, arith.MulIOp(k, const_index(self.u.k_step)).result, (upper, rows))
                for array, n, k, upper, rows in
                _panels(self.u, n_tile, k_tile, self.n_dual, self.dual, self.k_upper, self.k_rows)]

    def build(self, m, at):
        """The pair after input m, or with `at` = (index value, its value at m) after each input of
        a loop over inputs that stage as m does."""
        from mlir.dialects import arith
        u = self.u
        k_ats = [(array, n_tile, k_at, p, depth) for array, n_tile, k_at, depth in self._k_at()
                 for p in [self._pair(m, depth)] if p is not None]
        off = k_ats[0][3][1] // u.wt.pack
        if at is not None:
            step = u.wt.rows // u.wt.pack
            off = arith.SubIOp(const_index(off + step * at[1]),
                               arith.MulIOp(at[0], const_index(step)).result).result
        for array, n_tile, k_at, (half, _, live), depth in k_ats:
            _push_pair(u, n_tile, k_at, _n_upper_on(array, self.n_upper, self.n_dual), half, off, live, array, depth)

    def build_rest(self):
        """The pairs no input staged."""
        k_ats = self._k_at()
        for j in range(self.end, self.P):
            for array, n_tile, k_at, depth in k_ats:
                p = self._pair(j, depth)
                if p is not None:
                    _push_pair(self.u, n_tile, k_at, _n_upper_on(array, self.n_upper, self.n_dual), p[0],
                               p[1] // self.u.wt.pack, p[2], array, depth)


class _Unit:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def short(self, m):
        """Is input `m` the last and shorter than a register?"""
        return m == self.inputs - 1 and self.last_rows < self.rows

    def rows_of(self, m):
        """The rows of input `m`; only a short one's segment starts at it."""
        return self.last_rows if self.short(m) else self.rows


def const_index_at(ip, v):
    with ip:
        return const_index(v)


def _pairs(tiles, last, lanes, regs):
    """(first tile, trips, whether each trip has an upper tile, rows of each trip's last tile) for groups of
    `regs` tiles, then an odd last tile; a short last group (`last` < `lanes` rows) goes apart."""
    whole, odd = tiles // regs, tiles % regs
    apart = not odd and last < lanes
    out = []
    if whole - apart:
        out.append((0, whole - apart, regs > 1, lanes))
    if apart:
        out.append((tiles - regs, 1, regs > 1, last))
    if odd:
        out.append((tiles - 1, 1, False, last))
    return out


def _split(parts, regs, lone=False):
    """_pairs' parts as (first tile, trips, upper, rows, dual): a part of whole pairs by twos (dual, the first
    on array 0 and the next on array 1) and an odd last pair alone. With `lone`, a last odd pair and the part
    after it go as one: array 1 takes that part's tiles, dual its (upper, rows), as the v6e gives K 384's
    128-deep panel to the other array; of N, array 1 takes the odd last tile (its upper columns zeros) while
    array 0 takes the pair, each input pushed to both, so 7 tiles are two streams of the inputs, as 8 are,
    not three."""
    out = []
    for first, pairs, upper, rows in parts:
        twos = pairs // 2 if upper and pairs >= 2 else 0
        if twos:
            out.append((first, twos, upper, rows, True))
        if pairs - 2 * twos:
            out.append((first + 2 * regs * twos, pairs - 2 * twos, upper, rows, False))
    if lone and len(out) >= 2 and not out[-2][4] and out[-2][1] == 1 and out[-2][2] and out[-1][1] == 1:
        (first, _, upper, rows, _), (_, _, next_upper, next_rows, _) = out[-2], out[-1]
        out[-2:] = [(first, 1, upper, rows, (next_upper, next_rows))]
    return out


def _spread(n_pairs, k_pairs, regs, arrays, k_dual=True):
    """(N parts, K parts) as _split's: with two arrays the K pairs by twos (unless not `k_dual`), or the N pairs
    where array 0 is then left fewer (N pair, K pair) panels; with one, none dual."""
    def plain(parts):
        return [p + (False,) for p in parts]

    def trips(parts):
        return sum(p[1] for p in parts)
    if arrays < 2:
        return plain(n_pairs), plain(k_pairs)
    # The choice is the pairs' own: K pairs by twos sum each output on two arrays, N pairs on one, so it sets
    # the sums' order; an odd last N pair and the odd tile after it then go as one (_split's lone).
    by_n, by_k = _split(n_pairs, regs), _split(k_pairs, regs, lone=True)
    if not k_dual or trips(by_n) * trips(k_pairs) < trips(n_pairs) * trips(by_k):
        return _split(n_pairs, regs, lone=True), plain(k_pairs)
    return plain(n_pairs), by_k


def _plus(v, d):
    """`v` (an int or an index value) plus `d`."""
    from mlir.dialects import arith
    if not d:
        return v
    return v + d if isinstance(v, int) else arith.AddIOp(v, const_index(d)).result


def _panels(u, n_tile, k_tile, n_dual, k_dual, k_upper, k_rows):
    """(array, N tile, K tile, upper, rows) of each array a pair's panel goes to: array 0 the pair's own, array 1
    the next K tiles (`k_dual`, of the (upper, rows) it holds, else the pair's) or the next N pair (`n_dual`)."""
    if k_dual:
        upper, rows = k_dual if isinstance(k_dual, tuple) else (k_upper, k_rows)
        return [(0, n_tile, k_tile, k_upper, k_rows), (1, n_tile, _plus(k_tile, u.regs), upper, rows)]
    if n_dual:
        return [(0, n_tile, k_tile, k_upper, k_rows), (1, _plus(n_tile, u.regs), k_tile, k_upper, k_rows)]
    return [(0, n_tile, k_tile, k_upper, k_rows)]


def _n_offsets(u, n_dual, n_upper):
    """(array, N tile offset, whether that array's pair has an upper tile) of each array an N pair's pops come
    from: array 1's own (_n_upper_on)."""
    if not n_dual:
        return [(0, 0, n_upper)]
    return [(0, 0, n_upper), (1, u.regs, _n_upper_on(1, n_upper, n_dual))]


def _n_upper_on(array, n_upper, n_dual):
    """Whether the N pair on `array` has an upper tile: array 1 of a lone N dual (_split's, `n_dual` the
    (upper, rows) array 1 holds) its own; otherwise the pair's."""
    if array and isinstance(n_dual, tuple):
        return n_dual[0]
    return n_upper


def _on(op, array, add=False):
    """`op` (a unit op) for `array`, a vpop that also adds the next array's rows with `add`; array 0 unmarked."""
    o = op.operation if hasattr(op, "operation") else op
    if array:
        o.attributes[ARRAY_ATTR] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), array)
    if add:
        o.attributes[ADD_ATTR] = ir.UnitAttr.get()
    return op


def _live_lanes(word_ty, rows):
    """Which lanes of a register group hold one of a short last K tile's `rows`. A lane's number is
    the same in each of its elements, and the unit writes it as 64 bits: it is made as wide as one
    instruction reaches at 64 bits, as 32 bits, and repeated across the group."""
    from mlir.dialects import arith, vector
    from ...driver import machine
    from ...dialect.pytorchsim import LaneIdOp
    words = ir.VectorType(word_ty).shape[0]
    made = min(words, machine.VLEN_BITS * machine.ISA_MAX_LMUL // 64)
    i32 = ir.IntegerType.get_signless(32)
    lane = LaneIdOp(ir.VectorType.get([made], ir.IndexType.get()), machine.VECTORLANE_SIZE).result
    lane = arith.IndexCastOp(ir.VectorType.get([made], i32), lane).result
    if made < words:
        lane = ir.Operation.create(
            "vector.shuffle", results=[ir.VectorType.get([words], i32)], operands=[lane, lane],
            attributes={"mask": ir.DenseI64ArrayAttr.get([i % made for i in range(words)])}).results[0]
    return arith.CmpIOp(arith.CmpIPredicate.ult, lane,
                        vector.BroadcastOp(ir.VectorType.get([words], i32),
                                           arith.ConstantOp(i32, rows).result).result).result


def _open_rows(u, ip, n_tile, upper, tile_value=None):
    """The rows of `u`'s epilogue at N tile `n_tile` (and the one above it with `upper`) opened
    at `ip`, those not open yet. `tile_value()`, inside a loop over N pairs, makes N tile `n_tile`
    as that trip's index value, which the rows take in place of the constant."""
    from mlir.dialects import arith
    if u.epi is None:
        return
    for n in range(n_tile, n_tile + 1 + upper):
        if n not in u.open:
            with ip:
                at = None
                if tile_value is not None:
                    at = tile_value()
                    at = at if n == n_tile else arith.AddIOp(at, const_index(n - n_tile)).result
                u.open[n] = mxu.open_row(u.epi, n, at)


def _close_rows(u, ip, n_tile, upper):
    """The open rows of `u`'s epilogue at N tile `n_tile` (and the one above it with `upper`)
    closed at `ip`."""
    for n in range(n_tile, n_tile + 1 + upper):
        row = u.open.pop(n, None)
        if row is not None:
            with ip:
                mxu.close_row(u.epi, row)


def _pop_loop(ip, first, trips, u):
    """_trip_loop at step 1 for a run of `u`'s pops (u None: none), the loop carrying the running
    reductions of `u`'s open rows from trip to trip; the third value, called once the body is
    built, ends the loop with them and has the rows take its results."""
    from mlir.dialects import affine, arith
    rows = [] if u is None else [r for r in u.open.values() if r.acc is not None]
    if trips == 1 or not rows:
        inner, v = _trip_loop(ip, first, trips, 1)
        return inner, v, lambda: None
    with ip:
        lp = affine.AffineForOp(0, trips, 1, iter_args=[r.acc for r in rows])
    for r, a in zip(rows, lp.inner_iter_args):
        r.acc = a
    inner = ir.InsertionPoint(lp.body)
    with inner:
        v = lp.induction_variable
        v = v if first == 0 else arith.AddIOp(v, const_index(first)).result

    def close():
        with ir.InsertionPoint(lp.body):
            affine.AffineYieldOp([r.acc for r in rows])
        for r, res in zip(rows, lp.results):
            r.acc = res
    return inner, v, close


def _trip_loop(ip, first, trips, step):
    """A loop over the values first, first + step, ... `trips` times: (the point inside, the value
    as an index). One trip is no loop and the value a constant."""
    from mlir.dialects import arith
    if trips == 1:
        return ip, const_index_at(ip, first)
    iv, inner = build_trip_loop(ip, trips)
    with inner:
        v = iv if step == 1 else arith.MulIOp(iv, const_index(step)).result
        return inner, (v if first == 0 else arith.AddIOp(v, const_index(first)).result)


def _at(tile, upper, extent, inner, span, at):
    """[0, (tile + upper) * extent + inner * span + at], the in-bank offset of one register."""
    from mlir.dialects import arith
    if upper:
        tile = arith.AddIOp(tile, const_index(1)).result
    flat = arith.MulIOp(tile, const_index(extent)).result
    if inner is not None:
        flat = arith.AddIOp(flat, arith.MulIOp(inner, const_index(span)).result).result
    return [const_index(0), arith.AddIOp(flat, const_index(at) if isinstance(at, int) else at).result]


def _words(u, bank, at, rows=None):
    """One register of the operand at `at` -- an offset in words where the bank is packed -- as
    the words the unit takes; of `rows` < a register's, one read of the register's width that takes only
    those rows' words, the rest zero words and never read."""
    from mlir.dialects import vector
    rows = u.rows if rows is None else rows
    if rows == 0:
        return u.zero
    n = rows // u.pack
    mask = None
    if n != u.words:
        mask = vector.ConstantMaskOp(ir.VectorType.get([u.words], ir.IntegerType.get_signless(1)), [n]).result
    if u.pack == 1:
        got = transfer_read(ir.VectorType.get([u.words], u.vec.element_type), bank, at, u.pad, True, mask)
        return bitcast(got, ir.VectorType.get([u.words], u.word.element_type))
    return transfer_read(ir.VectorType.get([u.words], u.word.element_type), bank, at, u.word_pad, True, mask)


# ---- prologue (probe): the elementwise loop that makes A, run at each input instead of read back ----
def _find_prologues(dots):
    """By dot operation, the loop just before it that makes its A and nothing else (an elementwise body: vector
    loads at the trip's offset, arith/math ops, one store of A at that offset), A read by dots only; each such
    loop moved up before the first dot of its run of dots, where nothing it reads is written."""
    from ...passes.utils.ir_utils import loop_bounds
    found, first = {}, None
    for d in dots:
        op = d.operation
        ops = [o.operation for o in op.block.operations]
        i = ops.index(op) - 1
        while i >= 0 and not ops[i].regions and (ops[i].name.startswith(_PURE) or is_bank_view(ops[i])
                                                    or is_retyped_view(ops[i])):
            i -= 1
        loop = ops[i] if i >= 0 else None
        if loop is None or loop.name != "affine.for" or not _is_prologue(loop, d, loop_bounds):
            first = None
            continue
        found[op] = loop
        if first is not None and first.block == op.block:
            lo = ops.index(first)
            between = ops[lo:i]
            roots = {mxu.buffer_root(v) for o in between for v in o.operands
                     if isinstance(v.type, ir.Type) and _is_memref(v)}
            mine = {mxu.buffer_root(o.operands[0 if o.name == "affine.vector_load" else 1])
                    for o in _pro_body(loop) if o.name in ("affine.vector_load", "affine.vector_store")}
            made = {r for o in between for r in o.results}
            outside = [v for o in _pro_body(loop) for v in o.operands if v in made]
            only_dots = all(o.name in mm.MATMUL_OPS or (not o.regions and (o.name.startswith(_PURE)
                            or is_bank_view(o) or is_retyped_view(o))) for o in between)
            if only_dots and not (roots & mine) and not outside:
                loop.move_before(first)
                continue
        first = op
    return found


def _is_memref(v):
    try:
        ir.MemRefType(v.type)
        return True
    except (TypeError, ValueError):
        return False


def _pro_body(loop):
    return [o.operation for o in loop.regions[0].blocks[0].operations][:-1]


def _is_prologue(loop, dot, loop_bounds):
    block = loop.regions[0].blocks[0]
    if len(block.arguments) != 1:
        return False
    iv, body = block.arguments[0], _pro_body(loop)
    b = loop_bounds(loop)
    if b is None or b[0] != 0 or None in b:
        return False
    stores = [o for o in body if o.name == "affine.vector_store"]
    if len(stores) != 1 or mxu.buffer_root(stores[0].operands[1]) != mxu.buffer_root(dot.operands[0]):
        return False
    A = mxu.buffer_root(dot.operands[0])
    for o in body:
        if o.regions:
            return False
        if o.name in ("affine.vector_load", "affine.vector_store"):
            idx = list(o.operands[2:] if o.name == "affine.vector_store" else o.operands[1:])
            m = ir.AffineMapAttr(o.attributes["map"]).value if "map" in o.attributes else None
            if idx != [iv] or m is None or str(m) != "(d0) -> (0, d0)":
                return False
            if o.name == "affine.vector_load" and mxu.buffer_root(o.operands[0]) in (
                    A, mxu.buffer_root(dot.operands[1]), mxu.buffer_root(dot.operands[2])):
                return False
        elif not o.name.startswith(("arith.", "math.")):
            return False
    if ir.VectorType(stores[0].operands[0].type).shape[0] != b[2]:
        return False
    # A is made by such loops and read by dots (as their A) only
    for use in dot.operands[0].uses:
        o = use.owner
        o = o.operation if hasattr(o, "operation") else o
        if o.name == "affine.vector_store" or o.name == "memref.dealloc":
            continue
        if o.name in mm.MATMUL_OPS and o.operands[0] == dot.operands[0] and o.operands[1] != dot.operands[0] \
                and o.operands[2] != dot.operands[0]:
            continue
        return False
    return True


def _take_prologue(u, op, loop):
    """`loop` as `u`'s prologue when its trips are the unit's inputs' registers (a trip one register of rows,
    the lane's bank covered); its sources' bank views made here."""
    from ...passes.utils.ir_utils import loop_bounds
    if loop is None:
        return
    _, end, step = loop_bounds(loop)
    if step != u.rows or u.pack * u.words != u.rows:
        return
    u.pro = loop
    u.pro_views = {}
    with ir.InsertionPoint(op):
        for o in _pro_body(loop):
            if o.name == "affine.vector_load":
                u.pro_views[o.results[0]] = (bank_view(o.operands[0], u.lanes),
                                             zero_of(ir.MemRefType(o.operands[0].type).element_type))


def _pro_singles(u):
    """The prologue's value before it is rounded to the unit's bf16 -- the f32 operand of the arith.truncf whose
    result the body stores -- where the unit takes singles (SINGLES_KEY); else None."""
    if u.pro is None or not u.singles or u.pack != 2:
        return None
    body = _pro_body(u.pro)
    stored = next(o.operands[0] for o in body if o.name == "affine.vector_store")
    last = next((o for o in body if o.name == "arith.truncf" and o.results[0] == stored), None)
    if last is None or not isinstance(ir.VectorType(last.operands[0].type).element_type, ir.F32Type):
        return None
    return last


def _a_singles(u, at):
    """A whole register of A's rows from a prologue as singles, not rounded: the unit's words of its first half
    of the rows, then of its second (a word a row, _pro_singles); the unit rounds each as it enters. What the body
    computes from a function's result (lower_vector_functions.EUP_FUNCTIONS: a unit's pop) is computed a half at a
    time, from that half of the result and of the body's other values, when it is elementwise: the result is then
    popped a half at a time (lower_vector_functions._parts), and no value of the whole register waits for the
    second vmatmul."""
    from mlir.dialects import arith, vector
    from ...passes.utils.ir_utils import clone_ops
    from .lower_vector_functions import EUP_FUNCTIONS
    last = _pro_singles(u)
    flat = arith.MulIOp(at[1], const_index(u.pack)).result
    body = [o for o in _pro_body(u.pro) if o.name != "affine.vector_store" and o != last]
    wide_ty = last.operands[0].type
    tail, after = [], set()
    for o in body:
        if any(x in after for x in o.operands):
            tail.append(o)
        if o in tail or o.name in EUP_FUNCTIONS:
            after.update(o.results)
    if not all(o.name.startswith(("arith.", "math.")) and len(o.results) == 1 and
               all(x.type == wide_ty for x in list(o.operands) + list(o.results)) for o in tail):
        tail = []
    vals, here = {}, ir.InsertionPoint.current
    for o in body:
        if o.name == "affine.vector_load":
            view, pad = u.pro_views[o.results[0]]
            vals[o.results[0]] = transfer_read(o.results[0].type, view, [const_index(0), flat], pad, True)
        elif o not in tail:
            clone_ops([o], vals, here)
    i64 = ir.IntegerType.get_signless(64)
    arr = lambda xs: ir.ArrayAttr.get([ir.IntegerAttr.get(i64, x) for x in xs])
    half = ir.VectorType.get([u.words], ir.VectorType(wide_ty).element_type)

    def part(v, j):
        return ir.Operation.create(
            "vector.extract_strided_slice", results=[half], operands=[vals.get(v, v)],
            attributes={"offsets": arr([j * u.words]), "sizes": arr([u.words]), "strides": arr([1])}).results[0]
    out = []
    for j in range(u.pack):
        halves = {}
        for o in tail:
            halves[o.results[0]] = ir.Operation.create(
                o.name, results=[half], operands=[halves[x] if x in halves else part(x, j) for x in o.operands],
                attributes={o.attributes[i].name: o.attributes[i].attr
                            for i in range(len(o.attributes))}).results[0]
        got = halves[last.operands[0]] if last.operands[0] in halves else part(last.operands[0], j)
        out.append(vector.BitCastOp(u.word, got).result)
    return out


def _a_words(u, at, rows=None):
    """_words of A; with a prologue, the prologue's body at that offset instead (a short input's registers end
    at the input's end: the body is run one register back from there and its last rows taken)."""
    from mlir.dialects import arith
    if u.pro is None:
        return _words(u, u.a, at, rows)
    rows = u.rows if rows is None else rows
    if rows == 0:
        return u.zero
    flat = at[1] if u.pack == 1 else arith.MulIOp(at[1], const_index(u.pack)).result
    if rows < u.rows:
        flat = arith.SubIOp(flat, const_index(u.rows - rows)).result
    vals, out = {}, None
    here = ir.InsertionPoint.current
    for o in _pro_body(u.pro):
        if o.name == "affine.vector_load":
            view, pad = u.pro_views[o.results[0]]
            vals[o.results[0]] = transfer_read(o.results[0].type, view, [const_index(0), flat], pad, True)
        elif o.name == "affine.vector_store":
            out = vals.get(o.operands[0], o.operands[0])
        else:
            from ...passes.utils.ir_utils import clone_ops
            clone_ops([o], vals, here)
    from mlir.dialects import vector as _v
    got = out if u.pack == 1 and out.type == u.word else _v.BitCastOp(u.word, out).result
    if rows == u.rows:
        return got
    n = rows // u.pack
    i64 = ir.IntegerType.get_signless(64)
    arr = lambda xs: ir.ArrayAttr.get([ir.IntegerAttr.get(i64, x) for x in xs])
    part = ir.Operation.create("vector.extract_strided_slice",
                               results=[ir.VectorType.get([n], u.word.element_type)], operands=[got],
                               attributes={"offsets": arr([u.words - n]), "sizes": arr([n]),
                                           "strides": arr([1])}).results[0]
    from mlir.dialects import vector
    return vector.InsertStridedSliceOp(part, u.zero, [0], [1]).result


def _build_weights(u, n_tile, k_tile, n_upper, k_upper, k_rows, array=0):
    """A panel staged as the v6e stages it: the first half of the depth, then the second (none with
    no upper K tile, XLA's K = 128), a register of rows at a time, deepest first; the vmatprep has
    the upper N tile's columns. Rows past the last tile's `k_rows`, or of no tile, are zeros."""
    from mlir.dialects import arith
    # Offsets are in the bank's elements, words where a word is `pack` of B's.
    k_at = arith.MulIOp(k_tile, const_index(u.k_step)).result
    upper, held = (n_upper, (u.lanes if n_upper else 0) + u.lanes) if u.bt else (k_upper, (u.lanes if k_upper else 0) + k_rows)
    for half, base in ((False, 0), (True, u.lanes)):
        if base and not upper:
            continue
        for row in range(base + u.lanes - u.wt.rows, base - 1, -u.wt.rows):
            _push_pair(u, n_tile, k_at, n_upper, half, row // u.wt.pack,
                       max(0, min(u.wt.rows, held - row)), array, (k_upper, k_rows))


def _push_pair(u, n_tile, k_at, n_upper, half, at, live, array=0, depth=None):
    """One register of a panel's rows at offset `at` into the depth's first or (`half`) second half: a
    vmatprep of the upper N tile where the pair has one (R 2 only), then the vmatpush; `live` rows are B's, the
    rest zeros. A pair with no upper N tile takes no vmatprep: the push then stages zero upper columns, and the
    unit sends the outputs of weights that hold none to the lower half's queue alone (tpu/mxu.hpp), which is all
    _build_pops takes of such a pair. Transposed weights (u.bt) go by _push_pair_transposed."""
    if u.bt:
        return _push_pair_transposed(u.wt, n_tile, k_at, half, at, live, array, depth)
    w = u.wt
    extent = w.K // w.pack
    if w.regs > 1 and n_upper:
        upper = _bounded(w, _words(w, w.b, _at(n_tile, True, extent, k_at, 1, at), live), k_at, at, live)
        _on(MxuPrepOp(upper, w.rvl, w.fmt, False), array)
    lower = _bounded(w, _words(w, w.b, _at(n_tile, False, extent, k_at, 1, at), live), k_at, at, live)
    _on(MxuPushOp(lower, w.rvl, w.fmt, half), array)


def _k_bound(op):
    """The dot's k_bound (its rows of B at and past it are zeros), or None."""
    return op.operands[3] if len(op.operands) > 3 else None


def _bound_rows(w):
    """The weights unit `w` of a dot with a k_bound given, once a dot: the row numbers of a register as elements of
    B's own width (`k_rows`) and their zeros (`k_zero`), which _bounded compares and selects by."""
    import numpy as np
    from mlir.dialects import arith
    n = w.words * w.pack
    elems = ir.VectorType.get([n], ir.IntegerType.get_signless(32 // w.pack))
    w.k_elems = elems
    w.k_rows = arith.ConstantOp(elems, ir.DenseElementsAttr.get(
        np.arange(n, dtype=f"int{32 // w.pack}"), type=elems)).result
    w.k_zero = arith.ConstantOp(elems, ir.DenseElementsAttr.get_splat(
        elems, ir.IntegerAttr.get(elems.element_type, 0))).result


def _bounded(w, words, k_at, at, live):
    """`words`, the register of weights `_words` read at K word `k_at` + `at`, with its rows at and past the dot's
    k_bound zeros -- the select by k < bound the dot was folded from, made as the v6e's masked vmatprep makes it;
    `words` itself on a dot with none, or whose rows past the bound _zero_tail made zeros in B."""
    from mlir.dialects import arith
    if w.k_bound is None or not live:
        return words
    first = arith.AddIOp(k_at, const_index(at) if isinstance(at, int) else at).result
    return _rows_below(w, words, arith.MulIOp(first, const_index(w.pack)).result)


def _rows_below(w, words, first):
    """`words`, a register of the weights whose first row is B's K row `first`, with its rows at and past the dot's
    k_bound zeros: one compare of its row numbers with the rows left before the bound, and one select, both at B's
    own width."""
    from mlir.dialects import arith, vector
    n = w.words * w.pack
    left = arith.MaxSIOp(arith.MinSIOp(arith.SubIOp(w.k_bound, first).result, const_index(n)).result,
                         const_index(0)).result
    left = vector.BroadcastOp(w.k_elems, arith.IndexCastOp(w.k_elems.element_type, left).result).result
    mask = arith.CmpIOp(arith.CmpIPredicate.slt, w.k_rows, left).result
    kept = arith.SelectOp(mask, vector.BitCastOp(w.k_elems, words).result, w.k_zero).result
    return vector.BitCastOp(w.word, kept).result


def _zero_tail(w, n_tiles):
    """B's rows at and past the dot's k_bound made zeros in its buffer, once, before the dot: from the register the
    bound falls inside to the end of each N tile's depth, a register at a time (_rows_below), so its pushes read B as
    it is. False, writing nothing, where B is not words of packed rows, its depth no whole number of registers or a
    register's rows no power of two (the TOG's C states the first register by a shift)."""
    from mlir.dialects import arith, scf
    from ...passes.utils.ir_utils import transfer_write
    extent = w.K // w.pack
    per = w.words * w.pack
    if w.pack == 1 or w.K % w.pack or extent % w.words or per & (per - 1):
        return False
    i64 = ir.IntegerType.get_signless(64)
    start = arith.MaxSIOp(arith.MinSIOp(w.k_bound, const_index(w.K)).result, const_index(0)).result
    first = arith.ShRUIOp(arith.IndexCastOp(i64, start).result,
                          arith.ConstantOp(i64, ir.IntegerAttr.get(i64, per.bit_length() - 1)).result).result
    first = arith.IndexCastOp(ir.IndexType.get(), first).result
    for n_tile in range(n_tiles):
        loop = scf.ForOp(first, const_index(extent // w.words), const_index(1))
        with ir.InsertionPoint(loop.body):
            c = loop.induction_variable
            at = [const_index(0), arith.AddIOp(const_index(n_tile * extent),
                                               arith.MulIOp(c, const_index(w.words)).result).result]
            words = transfer_read(w.word, w.b, at, w.word_pad, True)
            transfer_write(_rows_below(w, words, arith.MulIOp(c, const_index(per)).result), w.b, at, True)
            scf.YieldOp([])
    return True


def _tail_free(op, buf):
    """Whether, after the dot `op`, `buf`'s buffer is written again (a DMA into it, a store) before anything reads
    it -- on to the end of the function and, in each loop around `op`, into its next trip -- so B's rows past the
    bound may be made zeros in place. Any op that touches it otherwise counts as a reader."""
    from ...passes.utils.ir_utils import touches_data, walk, writes_through_this_operand
    root = mxu.buffer_root(buf)
    writers = (TRANSFER_OP, "affine.vector_store", "memref.store", "vector.transfer_write")

    def first(ops):
        for o in ops:
            for x in [o] + walk(o):
                for k, v in enumerate(list(x.operands)):
                    if not isinstance(v.type, ir.MemRefType) or mxu.buffer_root(v) != root:
                        continue
                    if not touches_data(x, mxu._Use(k)):
                        continue
                    if x.name in writers and writes_through_this_operand(x, mxu._Use(k)):
                        return "write"
                    return "read"
        return None
    o = op.operation
    while o is not None and o.name != "func.func":
        ops = [x.operation for x in o.block.operations]
        got = first(ops[ops.index(o) + 1:])
        if got is not None:
            return got == "write"
        parent = mxu._parent(o)
        parent = parent.operation if parent is not None and hasattr(parent, "operation") else parent
        if parent is not None and parent.name in ("scf.for", "affine.for", "scf.while"):
            if first([x.operation for x in o.block.operations]) != "write":
                return False
        o = parent
    return True


def _push_pair_transposed(u, n_tile, k_at, half, at, live, array, depth):
    """_push_pair of transposed weights, B a [K, N] buffer with K on the lanes: `live` columns of the N pair from
    `at` (words) at every depth, the K tile from the lanes and the next (`depth`'s upper) under the vmatprep;
    lanes past the last K tile's rows read zeros. The unit sends outputs to the upper half's queue only once a
    push of the columns' second half (`half`) came since the last latch, which a pair with an upper N tile has."""
    from mlir.dialects import arith
    k_upper, k_rows = depth
    if u.N < u.lanes:
        live = max(0, min(live, u.N - (at if isinstance(at, int) else 0) * u.pack))
    n_at = arith.MulIOp(const_index(n_tile) if isinstance(n_tile, int) else n_tile,
                        const_index(u.lanes // u.pack)).result
    base = arith.AddIOp(k_at, n_at).result
    base = arith.AddIOp(base, const_index(at) if isinstance(at, int) else at).result

    def lanes_of(words, last):
        if last and k_rows < u.lanes:
            return arith.SelectOp(u.live, words, u.zero).result
        return words
    if u.regs > 1:
        upper = (lanes_of(_words(u, u.b, [const_index(0), arith.AddIOp(base, const_index(u.k_step)).result], live),
                          True) if k_upper else u.zero)
        _on(MxuPrepOp(upper, u.rvl, u.fmt, False), array)
    lower = lanes_of(_words(u, u.b, [const_index(0), base], live), not k_upper)
    push = _on(MxuPushOp(lower, u.rvl, u.fmt, half), array)
    (push.operation if hasattr(push, "operation") else push).attributes[TRANSPOSED_ATTR] = ir.UnitAttr.get()


def _transposed_weights(op):
    """Whether the dot's B is laid with K on the lanes ([K, N], the anchor's choice for a B that is a transposed
    tile): the unit takes it pushed transposed (vmatpush.xpose)."""
    from ...passes.utils.indexing_maps import MATMUL_K, matmul_axis
    return matmul_axis(op, 1, MATMUL_K) == 0


def _build_input(u, k_tile, m_idx, k_upper, k_rows, latch, m_rows, arrays=(0,)):
    """One register of `m_rows` rows of A: a vmatprep of the upper K tile (R 2 only), then the vmatmul, to each
    of `arrays`, read once; zero past `k_rows`; `latch` makes the staged weights active."""
    from mlir.dialects import arith
    extent, span = u.M // u.pack, u.rows // u.pack

    def words_of(words, last):
        if last and k_rows < u.lanes:
            return arith.SelectOp(u.live, words, u.zero).result
        return words
    if m_rows == u.rows and _pro_singles(u) is not None:
        # singles: a register of rows is `pack` registers of words, each its own vmatprep and vmatmul
        uppers = [u.zero] * u.pack
        if u.regs > 1 and k_upper:
            uppers = [words_of(w, True) for w in _a_singles(u, _at(k_tile, True, extent, m_idx, span, 0))]
        lowers = [words_of(w, not k_upper) for w in _a_singles(u, _at(k_tile, False, extent, m_idx, span, 0))]
        for j in range(u.pack):
            for array in arrays:
                if u.regs > 1:
                    _on(MxuPrepOp(uppers[j], u.rvl, FORMAT_F32, True), array)
                _on(MxuMatmulOp(lowers[j], u.rvl, FORMAT_F32, bool(latch) and j == 0), array)
        return
    upper = None
    if u.regs > 1:
        upper = (words_of(_a_words(u, _at(k_tile, True, extent, m_idx, span, 0), m_rows), True)
                 if k_upper else u.zero)
    words = words_of(_a_words(u, _at(k_tile, False, extent, m_idx, span, 0), m_rows),
                     not k_upper)
    for array in arrays:
        if upper is not None:
            _on(MxuPrepOp(upper, u.rvl, u.fmt, True), array)
        _on(MxuMatmulOp(words, u.rvl, u.fmt, bool(latch)), array)


def _build_pops(u, n_tile, m_idx, n_upper, first, last, m_rows, n_at, dual=False, array=0, epilogue=True):
    """One vmatmul's rows of `array`, a register of f32 (of an int8 dot, int32) at a time (the lower N tile, then
    the upper at R 2 when the pair has one: else its weights held no upper columns and the unit left none), added
    into C, the epilogue at the last;
    rows past `m_rows` are dropped. `dual`: arrays 0 and 1 hold the two K pairs' sums, which an int32 vpop adds
    as it takes them (vpop.add) and singles are popped from each and added (the v6e's vpop.f32 of each,
    vadd.f32). Without `epilogue` the rows are past what the epilogue has an effect of (_Unit.epi_from): popped,
    it does not run."""
    from mlir.dialects import arith, vector
    pack = last and getattr(u, "dpack", None) is not None
    int32 = u.fmt == FORMAT_INT8
    held = {}
    for row in range(0, u.rows, u.words):
        live = max(0, min(u.words, m_rows - row))
        for upper in (False, True)[:u.regs if n_upper else 1]:
            fmt = FORMAT_INT8 if int32 else FORMAT_F32
            got = bitcast(_on(MxuPopOp(u.word, u.rvl, upper, fmt), array, dual and int32).result, u.acc)
            if dual and not int32:
                more = bitcast(_on(MxuPopOp(u.word, u.rvl, upper, fmt), 1).result, u.acc)
                got = arith.AddFOp(got, more).result
            if not live:
                continue
            if live < u.words:
                got = vector.ExtractStridedSliceOp(ir.VectorType.get([live], u.acc.element_type), got,
                                                 [0], [live], [1]).result
            at = _at(n_tile, upper, u.M, m_idx, u.rows, row)
            if first and u.zero_c:
                total = got
            else:
                total = (arith.AddIOp if int32 else arith.AddFOp)(
                    transfer_read(got.type, u.c, at, u.acc_pad, True), got).result
            # The sum's last write to C is left out when nobody reads C but the epilogue, which takes it here.
            if not (last and not u.c_read_after):
                transfer_write(total, u.c, at, True)
            if pack:
                # The first row half's sum is kept until the second's; the two go to one pack, written as
                # words where the first half's elements sit. A short input's one register is packed alone,
                # its own two halves to half a register of words.
                where = _at(n_tile, upper, u.M // 2, m_idx, u.rows // 2, 0)
                if row + u.words < m_rows:
                    held[upper] = bitcast(total, u.word)
                elif upper in held:
                    got = MiscPackOp(u.word, held[upper], bitcast(total, u.word)).result
                    transfer_write(got, u.dpack, where, True)
                else:
                    # dpack is only made when an input is two pop registers (_prepare: rows == 2 * words), so
                    # a short input of whole registers is one register, which this packs by its halves.
                    if u.rows != 2 * u.words or m_rows != u.words:
                        raise RuntimeError(f"{NAME}: a lone pack of {m_rows} rows, an input of {u.rows} rows "
                                           f"in registers of {u.words}")
                    h = u.words // 2
                    f32h, half = (ir.VectorType.get([h], t) for t in (u.acc.element_type, u.word.element_type))
                    lo, hi = (bitcast(vector.ExtractStridedSliceOp(f32h, total, [at0], [h], [1]).result, half)
                              for at0 in (0, h))
                    got = MiscPackOp(half, lo, hi, vl=arith.ConstantOp(u.rvl.type, a64(h)).result).result
                    transfer_write(got, u.dpack, where, True)
            elif last and u.epi is not None and epilogue:
                if n_at + upper not in u.open:
                    raise RuntimeError(f"{NAME}: an epilogue's pops of a row not open")
                mxu.build_epilogue(u.epi, total, at, u.open[n_at + upper],
                                   lambda: arith.AddIOp(arith.MulIOp(m_idx, const_index(u.rows)).result,
                                                        const_index(row)).result)
