"""pytorchsim-lower-residents: each transfer of an argument the graph keeps in the scratchpad and charges as a
copy (KernelSpec.residents, cost COPY) becomes a copy inside each lane's bank, between the kernel's tile and the
resident, in a segment of its own (RESIDENT_COPY); the waits only it signalled go. Runs on the legalized
transfers. Only a tile contract/placement.classify finds in the lanes that hold it is copied: any other stops
the compile by name, never goes back to DRAM."""
import itertools
import math

from ...contract import placement as pl
from ...contract.stop import Reason, Refused
from ...dialect.pytorchsim import TransferOp, WaitOp, is_load, loop_like
from ..utils import ir_utils as iu
from ..utils.bank_layout import SPAD_SPACE, bank_view
from ..utils.descriptor import TransferFacts
from ..utils.liveness import interval, program_ids
from .. import pass_name

NAME = pass_name(__name__)
MARKERS = (TransferOp.OPERATION_NAME,)

RESIDENT = "pytorchsim.resident"
"""On a resident's memref.global, the argument (spec.args index) it holds: a lane's share of the whole tensor,
at an address the launch gives, so no slot of .spad and no other buffer's to share."""

RESIDENT_READ = "pytorchsim.resident_read"
"""Beside RESIDENT when the kernel copies from the resident, which the launch then fills."""

RESIDENT_COPY = "pytorchsim.resident_copy"
"""On the loop that copies between a tile and the resident, the argument: a segment alone (togsim/build_tog)."""


def accesses(module, grid):
    """Each transfer of `module` as a planner of residents reads it: {arg, dir, shape, stride} of its tile,
    lane axis first and less its padding, {offset, base} of its starts (None where they are no sum of counted loops), and `why`
    a resident could not carry it whatever its lanes, or None."""
    from mlir.ir import IntegerAttr
    out = []
    for func in iu.funcs(module):
        for op in iu.walk(func.operation):
            if op.name != TransferOp.OPERATION_NAME:
                continue
            tx = TransferFacts(op)
            start = _base(tx.dram_idx, op, grid)
            out.append({"arg": IntegerAttr(op.attributes["dram_arg"]).value, "dir": "in" if is_load(op) else "out",
                        "shape": list(_extent(tx, op, grid)), "stride": list(tx.dram_stride),
                        "offset": start and start[0], "base": start and [list(b) for b in start[1]],
                        "why": _unstated(tx, op, grid)})
    return out


def run(module, *, residents=(), grid=None, subtarget=None, tiles=None, **_):
    """Lower the transfers of `module` that `residents` (kernel_spec.Resident) charge as copies; `grid` the
    programs per axis the compile assumes; `tiles` takes the accesses() it found."""
    from mlir.ir import IntegerAttr, UnitAttr
    if tiles is not None:
        tiles[:] = accesses(module, grid)
    wanted = {(r.arg, r.dir): r.placement for r in residents if r.cost == "copy"}
    if not wanted:
        return module
    if subtarget is None:
        from ...driver import machine
        subtarget = machine.subtarget()
    for func in iu.funcs(module):
        held, read = {}, {r.arg for r in residents if r.cost == "copy" and r.dir == "in"}
        for op in [o for o in iu.walk(func.operation) if o.name == TransferOp.OPERATION_NAME]:
            arg = IntegerAttr(op.attributes["dram_arg"]).value
            use = (arg, "in" if is_load(op) else "out")
            if use in wanted:
                _lower(module, func, op, use, wanted[use], held, grid, subtarget)
        for op in module.operation.regions[0].blocks[0].operations:
            at = op.operation.attributes
            if RESIDENT in at and IntegerAttr(at[RESIDENT]).value in read:
                at[RESIDENT_READ] = UnitAttr.get()
    return module


def _lower(module, func, op, use, placement, held, grid, subtarget):
    """The transfer `op` of `use` (argument, direction) as its copy; `held` {argument: its resident buffer}. A tile
    whose masks cut it to a shape that differs by program or trip is copied by one branch per shape. A store whose
    rows end inside a lap of the lanes writes that whole lap, so its rows must end where the resident's do: the
    lanes past them are then no row of it, and a load of it fills them."""
    tx, lanes = TransferFacts(op), subtarget.vector_lanes
    who = f"{NAME}: argument {use[0]} dir={use[1]} on {[list(a) for a in placement]}"

    def refuse(why, reason=Reason.RESIDENT_NOT_A_COPY):
        raise Refused(reason, f"{who}: {why}")

    def judged(tile):
        got = pl.classify(tile, placement, lanes)
        if got.kind == pl.CROSS:
            refuse(got.why, Reason.RESIDENT_CROSS_LANE)
        if got.kind != pl.SAME:
            refuse(got.why)
        return got.runs
    why = _unstated(tx, op, grid)
    if why:
        refuse(why)
    shapes = _shapes(tx, op, grid)
    if len(shapes) == 1:
        start = _base(tx.dram_idx, op, grid)
        if start is None:
            refuse("where its tile starts is no sum of program ids and counted loops")
        valid = next(iter(shapes))
        cases = [(valid, judged(pl.Tile(valid, tuple(tx.dram_stride), *start)), shapes[valid])]
    else:
        cases = []
        for valid, starts in sorted(shapes.items(), reverse=True):
            if None in starts:
                refuse(f"where its {list(valid)} tile starts is no number for some program")
            runs = {judged(pl.Tile(valid, tuple(tx.dram_stride), s)) for s in sorted(starts)}
            if len(runs) > 1:
                refuse(f"its {list(valid)} tiles take different copies at their starts")
            cases.append((valid, runs.pop(), starts))
    (extent, step), strides = placement[0], tx.tile_stride
    for valid, runs, starts in cases:
        rows = valid[0]
        ends = {None if s is None else s // step % extent + rows for s in starts}
        if use[1] == "out" and rows % lanes and rows != extent and ends != {extent}:
            refuse(f"its {rows} rows leave lanes idle, whose copy would land on other rows of the resident's {extent}")
        if use[1] == "in" and valid != tuple(tx.tile_shape) and tx.dyn_fill is not None:
            refuse("its padding takes a run-time value")
        joined = _joined([(r.count, r.weight * strides[r.axis], r.bank) for r in runs])
        if joined and joined[-1][1:] != (1, 1):
            refuse(f"no run of it is contiguous in both banks: (count, tile step, resident step) {joined}")
    _drop_waits(op, refuse)
    if use[0] not in held:
        held[use[0]] = _resident(module, func, use[0], pl.lane_elements(placement, lanes), tx.elem, lanes)
    width = subtarget.vlen_bits * subtarget.max_lmul // iu.elem_bits(tx.elem)
    tile, resident = bank_view(tx.sram, lanes), bank_view(held[use[0]], lanes)
    ip = _segment(op, use[0])
    hi = {axis: h for axis, _, h in tx.masked_pairs}
    for valid, runs, _ in cases:
        at = ip if len(cases) == 1 else _when(ip, valid, hi, tx.tile_shape)
        runs = _joined([(r.count, r.weight * strides[r.axis], r.bank) for r in runs])
        padded = use[1] == "in" and valid != tuple(tx.tile_shape)
        if padded:
            _pad(at, tile, valid, lanes, tx, width)
        _copy(at, op, use, tile, resident, runs, placement, lanes, tx, width)
        if padded and valid[0] < tx.tile_shape[0] and valid[0] % lanes:
            _fill_lanes(at, tile, valid, lanes, tx, width, subtarget.vlen_bits * subtarget.max_lmul)
    op.erase()


def _segment(op, arg):
    """At `op`, the one-trip loop marked RESIDENT_COPY that holds a copy alone (togsim/build_tog): the point
    inside it."""
    from mlir.ir import InsertionPoint, IntegerAttr, IntegerType
    with op.location:
        iv, body = iu.build_trip_loop(InsertionPoint(op), 1)
    iv.owner.owner.attributes[RESIDENT_COPY] = IntegerAttr.get(IntegerType.get_signless(64), arg)
    return body


def _when(ip, valid, hi, shape):
    """At `ip`, an scf.if taken where the masks cut the tile to `valid`: each masked axis's bound `hi` at least
    the tile's extent where `valid` keeps it whole, else equal to `valid`'s; the point inside its then."""
    from mlir.ir import InsertionPoint, Location
    from mlir.dialects import arith, scf
    with ip, Location.unknown():
        cond = None
        for axis, h in sorted(hi.items()):
            whole = valid[axis] == shape[axis]
            c = arith.CmpIOp(arith.CmpIPredicate.sge if whole else arith.CmpIPredicate.eq, h,
                             iu.const_index(valid[axis])).result
            cond = c if cond is None else arith.AndIOp(cond, c).result
        guard = scf.IfOp(cond)
    with InsertionPoint(guard.then_block), Location.unknown():
        scf.YieldOp([])
    return InsertionPoint.at_block_terminator(guard.then_block)


def _shapes(tx, op, grid):
    """{the tile's shape less its padding: the DRAM starts it takes} over every program and trip, each masked axis
    cut to its clamp [0, n); a start is None where it is no number. None where a clamp is no such interval or the
    programs and trips are too many to ask."""
    if not tx.masked_pairs:
        return {tuple(tx.tile_shape): {None}}
    starts = _starts(op, grid)
    if math.prod(len(at) for at in starts.values()) > MOST_STARTS:
        return None
    found = {}
    for at in itertools.product(*starts.values()):
        shape, known = list(tx.tile_shape), {v: (n, n) for v, n in zip(starts, at)}
        for axis, lo, hi in tx.masked_pairs:
            lo, hi = interval(lo, known, choices=True), interval(hi, known, choices=True)
            if lo is None or hi is None or lo[0] != lo[1] or hi[0] != hi[1] or lo[0] > 0 or hi[0] <= 0:
                return None
            shape[axis] = min(shape[axis], hi[0])
        start = interval(tx.dram_idx, known, choices=True)
        found.setdefault(tuple(shape), set()).add(start[0] if start and start[0] == start[1] else None)
        if len(found) > MOST_SHAPES:
            return None
    return found


def _valid(tx, op, grid):
    """The tile's shape less its padding where every program and trip has one, else None."""
    shapes = _shapes(tx, op, grid)
    return next(iter(shapes)) if shapes and len(shapes) == 1 else None


def _extent(tx, op, grid):
    """The most of each axis a program's tile keeps past its padding; the whole tile where that is unknown."""
    shapes = _shapes(tx, op, grid)
    return tuple(map(max, *shapes)) if shapes and len(shapes) > 1 else (_valid(tx, op, grid) or tuple(tx.tile_shape))


def _pad(body, tile, valid, lanes, tx, width):
    """The load's fill at `op` in each element of the tile past `valid`: per cut axis in turn the rest of it, the
    axes before it held to their valid part, so each element is written once."""
    from mlir.ir import VectorType, DenseElementsAttr
    from mlir.dialects import arith
    laps = [-(-n // lanes) if a == 0 else n for a, n in enumerate(tx.tile_shape)]
    kept = [-(-n // lanes) if a == 0 else n for a, n in enumerate(valid)]
    for d in [a for a in range(len(laps)) if kept[a] < laps[a]]:
        counts = kept[:d] + [laps[d] - kept[d]] + laps[d + 1:]
        runs = _joined([(n, s, s) for n, s in zip(counts, tx.tile_stride) if n > 1]) or [(1, 1, 1)]
        if runs[-1][1] != 1:
            runs.append((1, 1, 1))
        if True:
            with body:
                zero, at = iu.const_index(0), iu.const_index(kept[d] * tx.tile_stride[d])

            def stepped(at, k, step, ip):
                with ip:
                    return arith.AddIOp(at, arith.MulIOp(k, iu.const_index(step)).result).result

            def fill(n, at):
                ty = VectorType.get([n], tx.elem)
                value = arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, _element(tx.masked_fill, tx.elem))).result
                iu.transfer_write(value, tile, [zero, at], True)
            for n, step, _ in runs[:-1]:
                k, body = iu.build_trip_loop(body, n)
                at = stepped(at, k, step, body)
            whole, rest = divmod(runs[-1][0], width)
            if whole:
                k, ip = iu.build_trip_loop(body, whole)
                t = stepped(at, k, width, ip)
                with ip:
                    fill(width, t)
            if rest:
                with body:
                    fill(rest, arith.AddIOp(at, iu.const_index(whole * width)).result)


def _fill_lanes(body, tile, valid, lanes, tx, width, width_bits):
    """At `body`, after the copy: the last lap of the lanes that `valid`'s rows end inside takes the load's fill
    in each lane past its last row, the other axes held to their valid part."""
    from mlir.ir import DenseElementsAttr, VectorType
    from mlir.dialects import arith
    kept = [-(-n // lanes) if a == 0 else n for a, n in enumerate(valid)]
    counts = [1] + kept[1:]
    runs = _joined([(n, s, s) for n, s in zip(counts, tx.tile_stride) if n > 1]) or [(1, 1, 1)]
    if runs[-1][1] != 1:
        runs.append((1, 1, 1))
    with body:
        zero, at = iu.const_index(0), iu.const_index((kept[0] - 1) * tx.tile_stride[0])

    def stepped(at, k, step, ip):
        with ip:
            return arith.AddIOp(at, arith.MulIOp(k, iu.const_index(step)).result).result

    def fix(n, at):
        ty = VectorType.get([n], tx.elem)
        fill = arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, _element(tx.masked_fill, tx.elem))).result
        live = _live_lanes(n, valid[0] % lanes, lanes, width_bits, iu.elem_bits(tx.elem))
        got = iu.transfer_read(ty, tile, [zero, at], iu.zero_of(tx.elem), True)
        iu.transfer_write(arith.SelectOp(live, got, fill).result, tile, [zero, at], True)
    for n, step, _ in runs[:-1]:
        k, body = iu.build_trip_loop(body, n)
        at = stepped(at, k, step, body)
    whole, rest = divmod(runs[-1][0], width)
    if whole:
        k, ip = iu.build_trip_loop(body, whole)
        t = stepped(at, k, width, ip)
        with ip:
            fix(width, t)
    if rest:
        with body:
            fix(rest, arith.AddIOp(at, iu.const_index(whole * width)).result)


def _live_lanes(n, rows, lanes, width_bits, bits):
    """vector<n x i1>: whether each lane is below `rows`. The lane's number is made as wide as one instruction
    reaches at 64 bits and repeated across the n (lower_matmul._live_lanes), compared at the data's own `bits`
    so the n of them fit one instruction as the data does, and lowered to the target's op here, whose own
    lowering has run before this pass (lower_vector_functions, then to_vcix)."""
    from mlir import ir
    from mlir.dialects import arith
    from ...dialect.pytorchsim import LaneIdOp
    made = min(n, width_bits // 64)
    ity = ir.IntegerType.get_signless(max(bits, 8))
    op = LaneIdOp(ir.VectorType.get([made], ir.IndexType.get()), lanes)
    lane = arith.IndexCastOp(ir.VectorType.get([made], ity), op.result).result
    _lower_lane_id(op.operation)
    if made < n:
        lane = ir.Operation.create(
            "vector.shuffle", results=[ir.VectorType.get([n], ity)], operands=[lane, lane],
            attributes={"mask": ir.DenseI64ArrayAttr.get([i % made for i in range(n)])}).results[0]
    ty = ir.VectorType.get([n], ity)
    bound = arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(ity, rows))).result
    return arith.CmpIOp(arith.CmpIPredicate.ult, lane, bound).result


def _lower_lane_id(op):
    """`op`, a pytorchsim.lane_id, as the target lowers it, and each unit op that makes encoded in place."""
    from mlir.ir import InsertionPoint
    from ...targets import target
    from ...targets.tpu.lower_vector_functions import _rewrite_lane_id
    before = op.block
    _rewrite_lane_id(op)
    encoders = target().TO_VCIX
    for o in [o for o in before.operations if o.operation.name in encoders]:
        with InsertionPoint(o), o.location:
            encoders[o.operation.name](o.operation)


def _element(bits, elem):
    """The attribute of type `elem` whose bit pattern is `bits`."""
    import struct
    from mlir.ir import FloatAttr, IntegerAttr
    n = iu.elem_bits(elem)
    bits &= (1 << n) - 1
    if str(elem).startswith("i"):
        return IntegerAttr.get(elem, bits - (1 << n) if n > 1 and bits >> (n - 1) else bits)
    if str(elem) == "bf16":
        bits, n = bits << 16, 32
    at, code = {16: ("<H", "<e"), 32: ("<I", "<f"), 64: ("<Q", "<d")}[n]
    return FloatAttr.get(elem, struct.unpack(code, struct.pack(at, bits))[0])


def _unstated(tx, op, grid):
    """What of a transfer no copy of one box of its tile states, or None."""
    got = [what for what, there in (
        ("it gathers by an index", tx.indirect), ("its tile is masked by a bound no program states", _shapes(tx, op, grid) is None),
        ("its tile is masked element by element", op.opview.element_masked),
        ("it moves a piece of its tile", tx.piece_box or tx.cut or tx.subtile),
        ("it strides by a run-time value", tx.dyn_strides or tx.dyn_ostride is not None),
        ("its tile starts inside its buffer", iu.const_int(tx.sram_idx) != 0)) if there]
    return "; ".join(got) or None


MOST_STARTS = 4096
"""The programs and trips _shapes asks one by one; past them a masked tile is not a copy."""

MOST_SHAPES = 8
"""The shapes a masked tile may take over its programs and trips, one branch of the copy each."""


def _starts(op, grid):
    """{value: each number it takes} where `op` runs: the program ids, the counters of constant loops around it."""
    known, p = {v: range(lo, hi + 1) for v, (lo, hi) in program_ids(op, grid).items()}, op.operation.parent
    while p is not None and iu.name_of(p) != "func.func":
        bounds = iu.loop_bounds(p) if iu.name_of(p) in ("scf.for", "affine.for") else (None,)
        if None not in bounds:
            first, end, step = bounds
            known[loop_like(p).ivs[0]] = range(first, max(end, first + 1), step)
        p = p.parent
    return known


def _base(v, op, grid):
    """(offset, ((count, step), ...)) of the index `v` where `op` reads it, a sum of program ids, counters of
    constant loops and what interval() bounds of them, each taken independent of the others; or None."""
    from mlir.ir import BlockArgument
    from mlir.dialects import arith
    known, trips = dict(program_ids(op, grid)), {}
    p = op.operation.parent
    while p is not None and iu.name_of(p) != "func.func":
        bounds = iu.loop_bounds(p) if iu.name_of(p) in ("scf.for", "affine.for") else (None,)
        if None not in bounds:
            first, end, step = bounds
            n = max(1, -(-(end - first) // step))
            iv = loop_like(p).ivs[0]
            trips[iv], known[iv] = (first, n, step), (first, first + (n - 1) * step)
        p = p.parent
    terms = {}

    def add(v, scale):
        c = iu.const_int(v)
        o = None if isinstance(v, BlockArgument) else iu.producer(v)
        view = None if o is None else o.opview
        if c is not None:
            return [scale * c]
        if v not in known and isinstance(view, (arith.IndexCastOp, arith.IndexCastUIOp, arith.ExtSIOp, arith.ExtUIOp)):
            return add(o.operands[0], scale)
        if isinstance(view, (arith.AddIOp, arith.SubIOp)):
            a, b = add(o.operands[0], scale), add(o.operands[1], -scale if isinstance(view, arith.SubIOp) else scale)
            return None if a is None or b is None else a + b
        if isinstance(view, arith.MulIOp):
            for x, k in ((o.operands[0], iu.const_int(o.operands[1])), (o.operands[1], iu.const_int(o.operands[0]))):
                if k is not None:
                    return add(x, scale * k)
        if interval(v, known, choices=True) is None:
            return None
        terms[v] = terms.get(v, 0) + scale
        return []
    consts = add(v, 1)
    if consts is None:
        return None
    offset, base = sum(consts), []
    for x, scale in terms.items():
        lo, hi = interval(x, known, choices=True)
        step = trips[x][2] if x in trips else 1
        n = (hi - lo) // step + 1
        offset += scale * (lo if scale > 0 else lo + (n - 1) * step)
        if n > 1 and scale:
            base.append((n, abs(scale) * step))
    return offset, tuple(base)


def _drop_waits(op, refuse):
    """Erase the waits only `op` signals; place-transfer-waits gives each transfer a semaphore of its own, which
    the pieces legalize-transfers made of it share."""
    from mlir.ir import IntegerAttr
    arg = IntegerAttr(op.attributes["dram_arg"]).value
    sem = op.opview.sem
    signals = [u.owner for u in sem.uses if u.owner.name == TransferOp.OPERATION_NAME]
    if any(IntegerAttr(t.attributes["dram_arg"]).value != arg or is_load(t) != is_load(op) for t in signals):
        refuse("another argument's transfer signals its semaphore")
    if len(signals) == 1:
        for w in [u.owner for u in sem.uses if u.owner.name == WaitOp.OPERATION_NAME]:
            w.erase()


def _resident(module, func, arg, depth, elem, lanes):
    """Argument `arg`'s resident buffer in `func`: a memref.global of `depth` elements a lane, marked RESIDENT."""
    from mlir.ir import InsertionPoint, IntegerAttr, IntegerType, Location, MemRefType, Operation, StringAttr, TypeAttr
    from mlir.dialects import memref
    i64 = IntegerType.get_signless(64)
    ty = MemRefType.get([lanes, depth], elem, memory_space=IntegerAttr.get(i64, SPAD_SPACE))
    name = f"resident{arg}"
    with InsertionPoint.at_block_begin(module.operation.regions[0].blocks[0]), Location.unknown():
        Operation.create("memref.global", results=[], operands=[], attributes={
            "sym_name": StringAttr.get(name), "type": TypeAttr.get(ty), RESIDENT: IntegerAttr.get(i64, arg)})
    with InsertionPoint.at_block_begin(func.operation.regions[0].blocks[0]), Location.unknown():
        return memref.GetGlobalOp(ty, name).result


def _joined(runs):
    """`runs` [(count, tile step, resident step)] by the tile's steps, outer first, each joined to the one
    inside it where both banks run on."""
    out = []
    for n, a, b in sorted(runs, key=lambda r: r[1]):
        if out and a == out[-1][0] * out[-1][1] and b == out[-1][0] * out[-1][2]:
            out[-1] = (n * out[-1][0],) + out[-1][1:]
        else:
            out.append((n, a, b))
    return out[::-1]


def _copy(body, op, use, tile, resident, runs, placement, lanes, tx, width):
    """The copy of `op` at `body`: the tile's depth in the resident from its DRAM index, then a loop per outer run
    and whole vectors of `width`, then the rest, along the inner one."""
    from mlir.ir import VectorType
    from mlir.dialects import arith
    with op.location:
        with body:
            zero, at_tile = iu.const_index(0), iu.const_index(0)
            at_resident = _depth(tx.dram_idx, placement, lanes)

        def stepped(at, k, step, ip):
            with ip:
                return arith.AddIOp(at, arith.MulIOp(k, iu.const_index(step)).result).result
        for n, a, b in runs[:-1]:
            k, body = iu.build_trip_loop(body, n)
            at_tile, at_resident = stepped(at_tile, k, a, body), stepped(at_resident, k, b, body)
        inner = runs[-1][0] if runs else 1

        def move(n, t, r):
            src, dst = ((resident, r), (tile, t)) if use[1] == "in" else ((tile, t), (resident, r))
            got = iu.transfer_read(VectorType.get([n], tx.elem), src[0], [zero, src[1]], iu.zero_of(tx.elem), True)
            iu.transfer_write(got, dst[0], [zero, dst[1]], True)
        whole, rest = divmod(inner, width)
        if whole:
            k, ip = iu.build_trip_loop(body, whole)
            t, r = stepped(at_tile, k, width, ip), stepped(at_resident, k, width, ip)
            with ip:
                move(width, t, r)
        if rest:
            with body:
                done = iu.const_index(whole * width)
                move(rest, arith.AddIOp(at_tile, done).result, arith.AddIOp(at_resident, done).result)


def _depth(index, placement, lanes):
    """placement.lane_offset of the storage element `index`, a run-time value."""
    from mlir.dialects import arith
    out = None
    for k, (extent, stride) in enumerate(placement):
        c = index if stride == 1 else arith.DivUIOp(index, iu.const_index(stride)).result
        if math.prod(e for e, s in placement if s >= stride and e > 1) > extent:
            c = arith.RemUIOp(c, iu.const_index(extent)).result
        if k == 0:
            out = arith.DivUIOp(c, iu.const_index(lanes)).result
        elif extent > 1:
            out = arith.AddIOp(arith.MulIOp(out, iu.const_index(extent)).result, c).result
    return out
