"""lower_convert_layout: every `pytorchsim.convert_layout` onto one move of the cross-lane unit (tpu::Xlu), as
its xlu set_pattern, pushes and pops, or into the DMA load it copies when that load's chunks cost less; one from
a buffer every lane holds is each lane's copy from its own bank (lower_in_bank). A convert no XLU op carries is
refused -- the model has no other carrier for it."""

import math

from ....dialect import pytorchsim
from .pytorchsim_tpu import XluPopOp, XluPushOp, XluSetPatternOp
from ....support.bank_layout import (
    bank_view, build_a_scratchpad_alloc, get_rows_per_lane, is_uniform, lane_size, row_major, view_lanes)
from ....support.layout_convert import kind_of, pairs_of, physical_groups
from ....support.ir_utils import const_index, elem_bits, funcs, name_of, op_of, strides_and_offset, transfer_read
from ....support.ir_utils import transfer_write, walk, zero_of
from ....support.vcix import bitcast, i64 as a64, word_vector
from .lower_in_bank import lower_in_bank
from .units import lane_number
from .xlu import (
    MAPPED, OUTPUT_KEY, QUEUE_KEY, UNITS_KEY, XLU_GATHER, XLU_PERMUTE, as_type, build_pop_rows, build_push_rows,
    build_row_loop, build_tiles, crossing_vector, crossing_words, crossings_of, element_from_words,
    exchanges_ahead, lane_runs, output_entries, permute_runs, read_rows, refuse, register_bits, round_rows, row_at,
    tile_row)

import mlir.ir as ir  # noqa: E402

FORBIDS = (pytorchsim.ConvertLayoutOp.OPERATION_NAME,)

MARKERS = FORBIDS

# why a permute's pops each wait on their own push, on the function that holds it
XLU_PIPELINE = "pytorchsim.xlu_pipeline"


def run(module, *, subtarget, lmul=None, **_opts):
    """Each convert, in the order it stands, onto its carrier, a push or a pop a group of `lmul` registers
    at most: the kernel's LMUL. A pop of an exchange takes what the scratchpad takes of a store in a cycle."""
    from ....contract.machine import ISA_MAX_LMUL
    from ....support.ir_utils import LANES_ATTR, lanes_of_module
    from .generic_sched.scheduler import issue_model
    from .generic_sched.split_groups import store_group
    lanes = subtarget.vector_lanes
    per_cycle = lanes_of_module(module) if LANES_ATTR in module.operation.attributes else None
    queue = int(subtarget.cp[QUEUE_KEY]) if QUEUE_KEY in subtarget.cp else None
    converts = [op_of(o) for f in funcs(module) for o in walk(f.operation)
                if name_of(o) == pytorchsim.ConvertLayoutOp.OPERATION_NAME]
    cap = output_entries(subtarget) if converts else None
    units = int(subtarget.cp.get(UNITS_KEY, 1))
    ahead = exchanges_ahead(subtarget) if converts else 1
    lmul = ISA_MAX_LMUL if lmul is None else lmul
    pop_lmul = min(lmul, store_group(issue_model(subtarget)) or lmul)
    for op in converts:
        _rewrite(op, lanes, subtarget.vlen_bits, per_cycle, cap, queue, lmul, units, ahead, pop_lmul)
    return module


def _rewrite(op, lanes, vlen, per_cycle, cap, queue, lmul, units=1, ahead=1, pop_lmul=1):
    """A convert from a UNIFORM buffer, which every lane holds, is each lane's copy from its own bank
    when it writes each destination row it writes in every lane the destination holds there; any
    other convert is one move of the cross-lane unit."""
    from ....contract.machine import ISA_MAX_LMUL
    from .xlu import XLU_PERMUTE, choose_mode
    if not _is_packed(op.operands[1]):
        _convert_through_a_buffer(op, lanes, vlen)
    if lower_in_bank(op, lanes, ISA_MAX_LMUL * vlen):
        return
    kind = kind_of(op)
    src, dst = op.operands[0], op.operands[1]
    s_shape, d_shape = list(src.type.shape), list(dst.type.shape)
    pairs = pairs_of(op, kind, lanes)
    src_uniform = is_uniform(src)
    modes = {"modes": (XLU_PERMUTE,)} if "into_window" in op.attributes else {}
    chosen = choose_mode(pairs, s_shape, d_shape, lanes, src_uniform, view_lanes(src), **modes)
    if chosen is None:
        raise NotImplementedError(f"a {kind} convert_layout no XLU move carries: {op}")
    if not src_uniform and _absorbed_into_its_load(
            op, _move_cost(chosen, src, dst, lanes, len(pairs), per_cycle)):
        return
    mode, plan = chosen
    _lower_one_xlu_move(op.operation, mode, [tuple(r) for r in plan], lanes, vlen, cap, queue, lmul, units, ahead,
                        pop_lmul)


def _is_packed(v):
    """Whether `v` starts at a row known here and a lane's elements of it lie as a buffer of its shape has them."""
    shape = list(ir.MemRefType(v.type).shape)
    strides, offset = strides_and_offset(v)
    return offset != ir.ShapedType.get_dynamic_stride_or_offset() and all(
        n == 1 or s == packed for n, s, packed in zip(shape, strides, row_major(shape)))


def _convert_through_a_buffer(op, lanes, vlen):
    """`op`, whose destination is a strided view, converts into a buffer of its shape, and each lane copies its rows of
    that into the view, a register group at a time."""
    from mlir.dialects import affine
    from ....contract.machine import ISA_MAX_LMUL
    func, dst = op.operation, op.operands[1]
    while name_of(func) != "func.func":
        func = op_of(func.parent)
    ty = ir.MemRefType(dst.type)
    buffer = build_a_scratchpad_alloc(func, list(ty.shape), ty.element_type)
    op.operation.operands[1] = buffer
    trips = [-(-ty.shape[0] // lanes), *ty.shape[1:]]
    run = trips[-1] if len(trips) > 1 and strides_and_offset(dst)[0][-1] == 1 else 1
    width = math.gcd(run, ISA_MAX_LMUL * vlen // register_bits(ty.element_type))
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(len(trips)))

    def copy(at):
        if len(at) == len(trips):
            row = affine.AffineVectorLoadOp(ir.VectorType.get([width], ty.element_type), buffer, at, identity).result
            affine.AffineVectorStoreOp(row, dst, at, identity)
            return
        loop = affine.AffineForOp(0, trips[len(at)], width if len(at) == len(trips) - 1 else 1)
        with ir.InsertionPoint(loop.body):
            copy([*at, loop.induction_variable])
            affine.AffineYieldOp([])
    with ir.InsertionPoint.after(op.operation), op.operation.location:
        copy([])


def _move_cost(chosen, src, dst, lanes, moved, per_cycle):
    """The unit's ideal cycles for the move, from the subtarget's cp keys and the runs the permute
    emits (xlu.permute_runs), a permute's tile through the move stages (tpu_xlu_move_latency_cycles,
    else tpu_xlu_fold_latency_cycles, as the unit reads them), its elements tpu_xlu_bytes_per_cycle
    a cycle (one a cycle unsaid); another XLU op's elements over the lanes a cycle. The core's own instructions around the pushes and pops are not counted (#291). None when a
    fact is unsaid."""
    from mlir.ir import MemRefType
    from ....contract import machine
    from ....support.ir_utils import elem_bits
    from .xlu import XLU_PERMUTE, crossing_bits, crossings_of, permute_runs, register_bits
    mode, plan = chosen
    if mode != XLU_PERMUTE:
        return None if per_cycle is None else -(-moved // per_cycle)
    t = machine.subtarget()
    if "tpu_xlu_fold_latency_cycles" not in t.cp:
        return None
    latency = int(t.cp.get("tpu_xlu_move_latency_cycles", t.cp["tpu_xlu_fold_latency_cycles"]))
    elt = MemRefType(src.type).element_type
    # Elements a cycle, as the unit's rate(): bytes a cycle over an element of every lane, the element
    # the crossing a push carries (crossing_bits: the element at its own width where the unit takes it,
    # a wider one as its words).
    per_bytes = int(t.cp.get("tpu_xlu_bytes_per_cycle", 0))
    width = max(1, per_bytes // (t.vector_lanes * crossing_bits(elt) // 8)) if per_bytes else 1
    crossings, _ = crossings_of(elem_bits(elt))
    if not crossings:
        return None
    runs = permute_runs(plan, min(view_lanes(dst) or lanes, lanes), t.vlen_bits // register_bits(elt))
    return latency + 1 + crossings * sum(-(-n // math.gcd(w, width)) + -(-n // w)
                                         for _, (*_, n), w, _ in runs)


def _absorbed_into_its_load(op, move_cost):
    """The copy done by the one plain DMA load that fills its source, restated into its destination
    (renumbered_per_axis), when that load's extra chunks at dma_load_latency_cycles each cost less
    than the move; True when it was. The source buffer and its load go."""
    from mlir.ir import InsertionPoint, Operation
    from ....contract import machine
    from ....support.descriptor import read_delinearization, contiguous_ranges
    from ....support.ir_utils import int_array, producer
    latency = machine.subtarget().dma_load_latency_cycles
    src, dst = op.operands[0], op.operands[1]
    groups = physical_groups(op)
    load = _sole_plain_load(op) if groups is not None else None
    if move_cost is None or latency is None or load is None:
        return False
    try:
        restated = pytorchsim.renumbered_per_axis(load, groups, list(src.type.shape))
    except NotImplementedError:
        return False
    attrs = {k: v for k, v in dict(dict(load.attributes.items()), **restated).items() if v is not None}
    operands = list(load.operands)
    operands[2] = dst
    with InsertionPoint(op):
        new = Operation.create(pytorchsim.TransferOp.OPERATION_NAME, operands=operands,
                               attributes=attrs)
    cut, shape = read_delinearization(new) or {}, list(dst.type.shape)
    stride = list(int_array(new.attributes["dram_strides"]))
    chunks = math.prod(len(contiguous_ranges(basis, shape[d], stride[d])) for d, basis in cut.items())
    if (chunks - 1) * latency >= move_cost:
        new.erase()
        return False
    alloc = producer(src)
    for u in [_operation(u.owner) for u in src.uses if name_of(u.owner) == "memref.dealloc"]:
        u.erase()
    load.operation.erase()
    op.operation.erase()
    if not list(alloc.results[0].uses):
        alloc.operation.erase()
    return True


_LOAD_ONLY = ("delinearize", "gather_dim", "chunk_sizes", "dyn_stride_axes", "offset_stride", "subview")


def _sole_plain_load(op):
    """The DMA load that is the only writer of the copy's fresh source, before it in its block, with no
    cut, index tile or run-time stride (a mask renumbers or refuses); None for any other source."""
    from ....support.ir_utils import producer
    src = op.operands[0]
    if name_of(producer(src)) != "memref.alloc":
        return None
    users = [_operation(u.owner) for u in src.uses]
    loads = [u for u in users if name_of(u) == pytorchsim.TransferOp.OPERATION_NAME]
    rest = [u for u in users if name_of(u) not in (pytorchsim.TransferOp.OPERATION_NAME,
                                                     "memref.dealloc")]
    if len(loads) != 1 or len(rest) != 1 or rest[0] != op.operation:
        return None
    load = loads[0]
    if (load.operands[2] != src or not pytorchsim.is_load(load)
            or any(a in load.attributes for a in _LOAD_ONLY) or any(
                pytorchsim.operand_number(load, a) != pytorchsim.operand_number(load, b)
                for a, b in (("gather_indices", "bounds"), ("dyn_strides", "dyn_offset_stride")))
            or pytorchsim.operand_number(load, "dyn_offset_stride") != len(load.operands)
            or load.block != op.operation.block):
        return None
    order = [_operation(o) for o in op.operation.block.operations]
    at = lambda o: next(k for k, x in enumerate(order) if x == o)
    return load.opview if at(load) < at(op.operation) else None


def _operation(x):
    return getattr(x, "operation", x)


def _lower_one_xlu_move(move, mode, plan, lanes, vlen, cap, queue=None, lmul=1, units=1, ahead=1, pop_lmul=1):
    """`move`, a convert_layout, as the pushes and pops of the XLU move `mode` that carries it, by `plan`'s rounds.
    A permute is a move, its tile's result a slot an element pushed, so its tiles are bounded by `cap` (the
    output queue's slots, OUTPUT_KEY), and on the first XLU alone, which xlu_set_pattern sets; a gather's or a
    transpose's is an exchange, whose result is a slot a lane: its tiles take the machine's `units` XLUs in turn,
    at most `ahead` on each pushed and not popped. A pop takes `pop_lmul` registers of it, the XLUs popped together
    in turn: one part is stored while they give the next."""
    if mode == XLU_GATHER:
        return _xlu_all_gather(move, mode, plan, lanes, vlen, pop_lmul, units, ahead)
    if mode == XLU_PERMUTE:
        return _xlu_permute(move, mode, plan, lanes, vlen, cap, queue, lmul)
    src, dst = move.operands[0], move.operands[1]
    if not _xlu_end_is_contiguous(src, lanes) or not _xlu_end_is_contiguous(
            dst, lanes):
        return refuse(
            mode, move, "a lane's rows of one end of this move are not evenly "
            "spaced, so the bank has no single step to walk")
    return _xlu_row_passes(move, lanes, vlen, mode, plan, lmul, units, ahead, pop_lmul)


def _xlu_all_gather(move, mode, plan, lanes, vlen, lmul=1, units=1, ahead=1):
    """Every pass reads row j < rounds of the source, one tile a word of the element, and takes `per` rows of its
    result, `step` apart, `chunk` at a time, lap after lap: in the destination when the last one ends inside it."""
    from mlir.dialects import arith
    src, dst = move.operands[0], move.operands[1]
    bits = elem_bits(ir.MemRefType(src.type).element_type)
    crossings, why = crossings_of(bits)
    if not crossings:
        return refuse(mode, move, why)
    got = _xlu_all_gather_shape(src, dst, lanes, vlen * lmul // register_bits(ir.MemRefType(src.type).element_type))
    if got is None:
        return refuse(mode, move, "the shapes are not the unit's")
    n, per, chunk, elt = got
    i64 = ir.IntegerType.get_signless(64)


    with ir.InsertionPoint(move):
        src_bank = bank_view(src, lanes)
        dst_bank = bank_view(dst, lanes)
    rounds = ir.MemRefType(src_bank.type).shape[1]
    trips, step = len(plan), plan[0][2]
    apart = per if step == 1 else 1
    if trips % rounds or plan != [(i % rounds, i // rounds * rounds * per + i % rounds * apart, step)
                                  for i in range(trips)]:
        return refuse(
            mode, move, f"the written passes are not {rounds} values per lane "
            f"gathered {per} at a time, lap after lap")
    lane_round = trips * per
    lane_rounds, rest = divmod(ir.MemRefType(dst_bank.type).shape[1], lane_round)
    if rest or not lane_rounds:
        return refuse(
            mode, move, "a lane would not end up with the whole tile")

    one_ty = ir.VectorType.get([1], elt)
    chunk_ty = ir.VectorType.get([chunk], elt)
    with ir.InsertionPoint(move):
        rvl1 = arith.ConstantOp(i64, a64(1)).result
        rvlc = arith.ConstantOp(i64, a64(chunk)).result
        pad = zero_of(elt)

        def push(i, unit, h):
            v = as_type(read_rows(src_bank, tile_row(i, 0, 1), 1, one_ty, pad), word_vector(one_ty))
            _push(crossing_words(v, bits)[h], rvl1, mode, unit, True)

        for lap in range(trips // rounds):
            def pop(tiles, h, base=lap * rounds * per):
                build_pop_rows(dst_bank, [(tile_row(i, base, apart), unit) for i, unit in tiles], step, per,
                               chunk_ty, rvlc, h, bits, crossings, lambda t, n, unit: _pop(t, n, mode, unit), pad)
            _exchanges(rounds, crossings, units, ahead if per == lanes else 1, push, pop)
        if lane_rounds > 1:
            _copy_first_lane_round(dst_bank, lane_round, lane_rounds, elt, vlen)
    move.erase()
    return True


def _copy_first_lane_round(bank, lane_round, lane_rounds, elt, vlen):
    """Every lane round of a gathered destination past the first is the first again: each lane
    copies its own first `lane_round` rows `laps - 1` times deeper, a register group at a time; `w`
    divides `lane_round`, so no access leaves the bank."""
    import math
    from ....contract.machine import ISA_MAX_LMUL
    w = math.gcd(lane_round, ISA_MAX_LMUL * vlen // register_bits(elt))
    ty = ir.VectorType.get([w], elt)

    def rows(i):
        v = transfer_read(ty, bank, [const_index(0), row_at(0, i, w)], zero_of(elt), True)
        for k in range(1, lane_rounds):
            transfer_write(v, bank, [const_index(0), row_at(k * lane_round, i, w)], True)
    build_row_loop(lane_round // w, rows)


def _exchanges(n, crossings, units, ahead, push, pop, loop=True):
    """A move's `n` tiles, one word of the element after another, each word's by push(i, unit, h) and pop(tiles, h).
    `ahead` is 1 where a tile's pops leave some of its result, a slot a lane: the push after a pop forgets the rest."""
    for h in range(crossings):
        build_tiles(n, units, ahead, lambda i, unit: push(i, unit, h), lambda tiles: pop(tiles, h), loop)


def _push(words, rvl, mode, unit, last):
    """An xlu.push of `words` to XLU `unit`, the last of its tile where `last`."""
    XluPushOp(words, rvl, mode, unit=unit or None, last=last or None)


def _pop(ty, rvl, mode, unit):
    """What an xlu.pop of XLU `unit` takes, as `ty`."""
    return XluPopOp(ty, rvl, mode, unit=unit or None).result


def _xlu_all_gather_shape(src, dst, lanes, per_reg):
    elt = ir.MemRefType(src.type).element_type
    n = None if is_uniform(src) else view_lanes(src)
    if n is None or (n > lanes and n % lanes):
        return None
    if lane_size(dst) is None:
        return None
    import math
    per = min(n, lanes)
    chunk = math.gcd(per, per_reg)
    return n, per, chunk, elt


def _xlu_permute(move, mode, rounds, lanes, vlen, cap, queue=None, lmul=1):
    """The move's rounds, each a push of rows and the pop that answers it, every push before the
    first pop: the unit's input queue drains into its stages with no pop, and it answers in order.
    The pushes before a pop are one tile, its result a slot an element pushed, so when they are more
    than `cap` (the output queue's slots) elements they go in tiles of at most `cap`: whole entries
    together, else an entry's trips of a sweep, its words, its rows, each tile's pops before the next
    tile's pushes.
    Each run of rounds that shares a pattern sets it once (xlu_set_pattern) before its pushes, which
    take it as they issue. A push takes a register group of the element; lane numbers (the pattern,
    the lanes a round writes) are i64, so a group of them is as wide as `lane_reg`. With no queue
    stated each pop follows its push, and the function says why on XLU_PIPELINE."""
    from mlir.dialects import arith
    src, dst = move.operands[0], move.operands[1]
    if not _xlu_end_is_contiguous(src, lanes) or not _xlu_end_is_contiguous(
            dst, lanes):
        return refuse(
            mode, move, "a lane's rows of one end are not evenly spaced")
    elt = ir.MemRefType(src.type).element_type
    bits = elem_bits(elt)
    crossings, why = crossings_of(bits)
    if not crossings:
        return refuse(mode, move, why)
    i64 = ir.IntegerType.get_signless(64)


    with ir.InsertionPoint(move):
        src_bank = bank_view(src, lanes)
        dst_bank = bank_view(dst, lanes)
    depth = ir.MemRefType(dst_bank.type).shape[1]
    row = min(view_lanes(dst) or lanes, lanes)
    if not rounds or any(not 0 <= round_rows(r)[1] < depth for r in rounds):
        return refuse(
            mode, move, "no rounds, or a round writes a destination row the bank "
            "does not have")
    src_rows_per_lane = ir.MemRefType(src_bank.type).shape[1]
    if any(not 0 <= round_rows(r)[0] < src_rows_per_lane for r in rounds):
        return refuse(
            mode, move, "a round reads a source row the bank does not have")

    i32_ty = ir.IntegerType.get_signless(32)

    def cast(v, ty):
        return v if v.type == ty else bitcast(v, ty)

    def rvl_of(w):
        return arith.ConstantOp(i64, a64(w)).result

    def splat(k, w):
        ty = ir.VectorType.get([w], i64)
        return arith.ConstantOp(
            ty, ir.DenseElementsAttr.get_splat(ty, a64(k))).result

    from mlir.dialects import vector
    with ir.InsertionPoint(move):
        rvl1 = rvl_of(1)
        pad = zero_of(elt)
        at_width = {}

        def _get_lane_number(w):
            if w not in at_width:
                at_width[w] = lane_number(rvl1 if w == 1 else rvl_of(w), w)
            return at_width[w]

        def vec(k, w):
            """`k` in each of `w` rows: a constant, or an i64 a sweep made."""
            if isinstance(k, int):
                return splat(k, w)
            return vector.BroadcastOp(ir.VectorType.get([w], i64), k).result

        def owns(lo, hi, every, w):
            """The lanes this round writes -- lo, lo + every, ... -- in each of `w` rows."""
            lane = at_width[w]
            keep = arith.CmpIOp(arith.CmpIPredicate.slt, lane, vec(hi, w)).result
            if not (isinstance(lo, int) and not lo):
                keep = arith.AndIOp(keep, arith.CmpIOp(
                    arith.CmpIPredicate.sge, lane, vec(lo, w)).result).result
            if every == 1:
                return keep
            off = (lane if isinstance(lo, int) and not lo
                   else arith.SubIOp(lane, vec(lo, w)).result)
            return arith.AndIOp(keep, arith.CmpIOp(
                arith.CmpIPredicate.eq, arith.RemSIOp(off, splat(every, w)).result,
                splat(0, w)).result).result

        def one_round(mul, add, div, lo, hi, every, part, si, di, w, h):
            """`w` rows from source row `si` and the pattern they share, in ONE push, and the pop
            that answers them into row `di` -- the push, the pop or both, as `stage` says."""
            if stage[0] != "pop":
                push_round(w, si, h)
            if stage[0] != "push":
                pop_round(owns(lo, hi, every, w) if part else None, di, w, h)

        def set_pattern(mul, add, div, w):
            """Each lane's source lane, `(lane * mul + add) / div`, in `w` entries: the pattern
            every push after it takes, entry i mod `w` for element i, so any width serves."""
            idx = at_width[w]
            if mul != 1:
                idx = arith.MulIOp(idx, splat(mul, w)).result
            if not isinstance(add, int) or add:
                idx = arith.AddIOp(idx, vec(add, w)).result
            if div != 1:
                idx = arith.DivSIOp(idx, splat(div, w)).result
            set_lanes(idx, w)

        def set_lanes(idx, w):
            lanes_of = arith.TruncIOp(ir.VectorType.get([w], i32_ty), idx).result
            XluSetPatternOp(lanes_of, rvl1 if w == 1 else rvl_of(w))

        def set_mapped(src_of, w):
            """A MAPPED round's pattern: `lane ^ x` when that is every written lane's source,
            else each run's `(lane * mul + add) / div` on its lanes, a lane past the machine's
            (which reads nothing) on the others."""
            lane = at_width[w]
            written = [k for k, s in enumerate(src_of) if s >= 0]
            x = src_of[written[0]] ^ written[0]
            if all(src_of[k] == k ^ x for k in written):
                return set_lanes(arith.XOrIOp(lane, splat(x, w)).result if x else lane, w)
            idx = splat(lanes, w)
            for lo, hi, every, mul, add, div in lane_runs(src_of):
                v = lane if mul == 1 else arith.MulIOp(lane, splat(mul, w)).result
                v = arith.AddIOp(v, splat(add, w)).result if add else v
                v = arith.DivSIOp(v, splat(div, w)).result if div != 1 else v
                idx = arith.SelectOp(owns(lo, hi, every, w), v, idx).result
            set_lanes(idx, w)

        def written_mask(src_of, w):
            """The lanes a MAPPED round writes, or None when it writes every lane of the row."""
            if all(s >= 0 for s in src_of[:row]):
                return None
            mask = None
            for lo, hi, every, *_ in lane_runs([k if s >= 0 else -1 for k, s in enumerate(src_of)]):
                m = owns(lo, hi, every, w)
                mask = m if mask is None else arith.OrIOp(mask, m).result
            return mask

        def build_mapped(src_of, runs, hs):
            """A MAPPED group: its pattern set once for every word `hs` of the element, then each
            run's rows a register group a push and a pop."""
            if stage[0] != "pop":
                set_mapped(src_of, min(max(w for *_, w in runs), lane_reg))

            def one(si, di, w, h):
                if stage[0] != "pop":
                    push_round(w, si, h)
                if stage[0] != "push":
                    pop_round(written_mask(src_of, w), di, w, h)
            for h in hs:
                for s0, ss, d0, ds, n, w in runs:
                    build_row_loop(n // w, lambda i, s0=s0, ss=ss, d0=d0, ds=ds, w=w, h=h:
                                   one(row_at(s0, i, w * ss), row_at(d0, i, w * ds), w, h))
                    if n % w:
                        k = n - n % w
                        one(past(s0, k * ss), past(d0, k * ds), n % w, h)

        def push_round(w, si, h):
            wide = ir.VectorType.get([w], elt)
            wide_w = word_vector(wide)
            rvl = rvl1 if w == 1 else rvl_of(w)
            v = transfer_read(wide, src_bank, [const_index(0), si], pad, True)
            XluPushOp(crossing_words(cast(v, wide_w), bits)[h], rvl, mode)

        def pop_round(mask, di, w, h):
            wide = ir.VectorType.get([w], elt)
            wide_w = word_vector(wide)
            wide_x = crossing_vector(w, bits)
            rvl = rvl1 if w == 1 else rvl_of(w)
            got = XluPopOp(wide_x, rvl, mode).result
            there = (cast(transfer_read(wide, dst_bank, [const_index(0), di],
                                        pad, True), wide_w) if h else None)
            got = element_from_words(got, h, bits, wide_w, there)
            transfer_write(cast(got, wide), dst_bank, [const_index(0), di], True, mask)

        per_reg = lmul * vlen // register_bits(elt)
        lane_reg = lmul * vlen // 64
        plan, by_map = [], {}
        for pattern, (s0, ss, d0, ds, n), w, part in permute_runs(rounds, row, per_reg, lane_reg):
            if pattern[0] == MAPPED:
                by_map.setdefault(pattern[1], []).append((s0, ss, d0, ds, n, w))
                continue
            mul, add, lo, hi, div, every = pattern
            plan.append(((mul, div, every, ss, ds, n, w, part), (add, lo, hi, s0, d0)))
        mapped = list(by_map.items())
        for (*_, n, w, _part), _start in plan:
            for x in {min(w, lane_reg), min(n % w, lane_reg)} - {0}:
                _get_lane_number(x)
        for _src_of, runs in mapped:
            for *_, n, w in runs:
                for x in {min(w, lane_reg), min(n % w, lane_reg)} - {0}:
                    _get_lane_number(x)
            _get_lane_number(min(max(w for *_, w in runs), lane_reg))
        def sweep_at(g, base, k):
            """`base + g * k` for sweep `g` -- the int itself outside a sweep, so a round that is
            not one emits exactly what it did."""
            if g is None:
                return base
            if not k:
                return const_index(base) if isinstance(base, int) else base
            return row_at(base, g, k)

        def i64_at(g, base, k):
            """`base + g * k` for sweep `g` as an i64 made inside the loop -- the pattern's `add`
            and the round's lanes."""
            if g is None or not k:
                return base
            got = arith.IndexCastOp(i64, g).result
            if k != 1:
                got = arith.MulIOp(got, rvl_of(k)).result
            if not isinstance(base, int):
                return arith.AddIOp(got, base).result
            return arith.AddIOp(got, rvl_of(base)).result if base else got

        def past(base, k):
            """Row `base + k`, `base` an int or a value."""
            if isinstance(base, int):
                return const_index(base + k)
            return base if not k else arith.AddIOp(base, const_index(k)).result

        def build_rows(shape, now, hs):
            """One entry's rows at the starts `now`, its pattern set once for every word `hs` of the
            element: a vector of rows per round where they run on, and the rows left over."""
            mul, div, every, ss, ds, n, w, part = shape
            add, lo, hi, si, di = now
            if stage[0] != "pop":
                set_pattern(mul, add, div, min(w, lane_reg))
            for h in hs:
                build_row_loop(n // w, lambda i, h=h: one_round(
                    mul, add, div, lo, hi, every, part, row_at(si, i, w * ss), row_at(di, i, w * ds),
                    w, h))
                if n % w:
                    k = n - n % w
                    one_round(mul, add, div, lo, hi, every, part, past(si, k * ss),
                              past(di, k * ds), n % w, h)

        def nest(shape, now, dims, hs):
            """The loops of a sweep, outer first, each moving the starts by its steps."""
            if not dims:
                return build_rows(shape, now, hs)
            (m, steps), inner = dims[0], dims[1:]

            def sweep(g):
                nest(shape, [i64_at(g, x, k) for x, k in zip(now[:3], steps[:3])]
                     + [sweep_at(g, x, k) for x, k in zip(now[3:], steps[3:])], inner, hs)
            build_row_loop(m, sweep)

        sweeps = _get_sweeps(plan)
        why = f"the subtarget states no {QUEUE_KEY}" if queue is None else None
        stage = [None]
        if why:
            func = move.operation.parent
            while func is not None and func.name != "func.func":
                func = func.parent
            if func is not None:
                func.attributes[XLU_PIPELINE] = ir.StringAttr.get(why)
            stage[0] = "both"
            for shape, start, dims in sweeps:
                nest(shape, list(start), dims or ((1, (0,) * len(start)),), range(crossings))
            for src_of, runs in mapped:
                build_mapped(src_of, runs, range(crossings))
            move.erase()
            return True

        def tile(build):
            """`build`'s pushes, then its pops: one tile."""
            for st in ("push", "pop"):
                stage[0] = st
                build()

        def at(base, i):
            """Trip `base + i` of a loop as an index, `i` an induction variable or None (trip 0)."""
            if i is None:
                return const_index(base) if isinstance(base, int) else base
            if isinstance(base, int):
                return i if not base else arith.AddIOp(i, const_index(base)).result
            return arith.AddIOp(base, i).result

        def moved(now, g, steps):
            return ([i64_at(g, x, k) for x, k in zip(now[:3], steps[:3])]
                    + [sweep_at(g, x, k) for x, k in zip(now[3:], steps[3:])])

        def trips(m, k, body):
            """`m` trips of `body(g)`, `g` the trip as an index, `k` trips a tile."""
            def chunk(base, n):
                tile(lambda: build_row_loop(n, lambda i: body(at(base, i))))
            build_row_loop(m // k, lambda j: chunk(row_at(0, j, k), k))
            if m % k:
                chunk(m - m % k, m % k)

        def rows(n, w, ss, ds, s0, d0, build):
            """`n` rows from `s0` and `d0`, `ss` and `ds` apart, `w` a push, in tiles of at most `cap`
            elements: `build(n, s0, d0)` a tile."""
            c = cap // w * w
            if not c:
                return refuse(mode, move, f"a push of {w} elements is more than the {cap} slots of the "
                                          f"output queue ({OUTPUT_KEY})")
            build_row_loop(n // c, lambda j: tile(lambda: build(c, row_at(s0, j, c * ss), row_at(d0, j, c * ds))))
            if n % c:
                k = n - n % c
                tile(lambda: build(n % c, past(s0, k * ss), past(d0, k * ds)))

        def split(shape, now, dims, hs):
            """One entry's sweep in tiles of at most `cap` elements."""
            *_, ss, ds, n, w, _part = shape
            size = n * len(hs) * math.prod(m for m, _ in dims)
            if size <= cap:
                return tile(lambda: nest(shape, now, dims, hs))
            if dims:
                (m, steps), inner = dims[0], dims[1:]
                if size // m <= cap:
                    return trips(m, cap // (size // m), lambda g: nest(shape, moved(now, g, steps), inner, hs))
                return build_row_loop(m, lambda g: split(shape, moved(now, g, steps), inner, hs))
            if len(hs) > 1:
                for h in hs:
                    split(shape, now, dims, [h])
                return
            add, lo, hi, si, di = now
            rows(n, w, ss, ds, si, di, lambda k, s, d: build_rows(shape[:5] + (k,) + shape[6:],
                                                                (add, lo, hi, s, d), hs))

        def split_mapped(src_of, runs, hs):
            if sum(n for *_, n, _w in runs) * len(hs) <= cap:
                return tile(lambda: build_mapped(src_of, runs, hs))
            for h in hs:
                for s0, ss, d0, ds, n, w in runs:
                    if n <= cap:
                        tile(lambda: build_mapped(src_of, [(s0, ss, d0, ds, n, w)], [h]))
                    else:
                        rows(n, w, ss, ds, s0, d0, lambda k, s, d: build_mapped(src_of, [(s, ss, d, ds, k, w)], [h]))

        units = [(n * crossings * math.prod(m for m, _ in dims or ()),
                  lambda shape=shape, start=start, dims=dims: nest(
                      shape, list(start), dims or ((1, (0,) * len(start)),), range(crossings)),
                  lambda shape=shape, start=start, dims=dims: split(shape, list(start), dims, range(crossings)))
                 for shape, start, dims in sweeps for n in [shape[5]]]
        units += [(sum(n for *_, n, _w in runs) * crossings,
                   lambda src_of=src_of, runs=runs: build_mapped(src_of, runs, range(crossings)),
                   lambda src_of=src_of, runs=runs: split_mapped(src_of, runs, range(crossings)))
                  for src_of, runs in mapped]
        held = []
        for size, whole, cut in units + [(None, None, None)]:
            if held and (size is None or size > cap or sum(s for s, _ in held) + size > cap):
                tile(lambda held=held: [build() for _, build in held])
                held = []
            if size is None:
                break
            if size > cap:
                cut()
            else:
                held.append((size, whole))

    move.erase()
    return True


def _xlu_end_is_contiguous(v, lanes):
    return get_rows_per_lane(v, lanes) is not None


def _get_sweeps(plan):
    entries = [(shape, tuple(start), ()) for shape, start in plan]
    while True:
        groups = []
        for shape, start, dims in entries:
            if groups and groups[-1][0] == shape and groups[-1][2] == dims:
                g = groups[-1]
                steps = g[4] if g[3] > 1 else tuple(b - a for a, b in zip(g[1], start))
                if start == tuple(a + k * g[3] for a, k in zip(g[1], steps)):
                    g[3], g[4] = g[3] + 1, steps
                    continue
            groups.append([shape, start, dims, 1, None])
        folded = [(sh, st, d if m == 1 else ((m, k),) + d) for sh, st, d, m, k in groups]
        if len(folded) == len(entries):
            return folded
        entries = folded


def _xlu_row_passes(move, lanes, vlen, mode, passes, lmul=1, units=1, ahead=1, pop_lmul=1):
    """A tile a pass and word of the element: the pass's rows pushed and the lanes' popped, a register group each;
    the passes in a loop where each is the one before it a step on."""
    from mlir.dialects import arith
    src, dst = move.operands[0], move.operands[1]
    elt = ir.MemRefType(src.type).element_type
    bits = elem_bits(elt)
    crossings, why = crossings_of(bits)
    if not crossings:
        return refuse(mode, move, why)
    i64 = ir.IntegerType.get_signless(64)
    per_reg = vlen // register_bits(elt)
    first, step = passes[0], [b - a for a, b in zip(passes[0], passes[1 % len(passes)])]
    if any((p[1], *p[3:]) != (first[1], *first[3:]) for p in passes):
        return refuse(mode, move, "its passes differ in their steps or their rows")
    even = all(
        list(p) == [a + i * b for a, b in zip(first, step)] for i, p in enumerate(passes))

    def pass_of(i):
        """Pass `i`'s source row, its step, its destination row, its step, its rows in and out."""
        return passes[i] if isinstance(i, int) else [
            tile_row(i, first[k], step[k]) if k in (0, 2) else first[k] for k in range(6)]

    with ir.InsertionPoint(move):
        src_bank, dst_bank, pad = bank_view(src, lanes), bank_view(dst, lanes), zero_of(elt)

        def group(n, lmul):
            """The most of `n` rows `lmul` registers take, `n` a whole number of them, and that count as a value."""
            w = math.gcd(n, lmul * per_reg)
            return ir.VectorType.get([w], elt), arith.ConstantOp(i64, a64(w)).result

        def push(i, unit, h):
            at, by, _, _, rows, _ = pass_of(i)
            build_push_rows(src_bank, at, by, rows, *group(rows, lmul), h, bits,
                            lambda w, n, last: _push(w, n, mode, unit, last), pad)

        def pop(tiles, h):
            by, wide = first[3], first[5]
            build_pop_rows(dst_bank, [(pass_of(i)[2], unit) for i, unit in tiles], by, wide, *group(wide, pop_lmul),
                           h, bits, crossings, lambda t, n, unit: _pop(t, n, mode, unit), pad)
        _exchanges(len(passes), crossings, units, ahead if first[5] == lanes else 1, push, pop, even)
    move.erase()
    return True
