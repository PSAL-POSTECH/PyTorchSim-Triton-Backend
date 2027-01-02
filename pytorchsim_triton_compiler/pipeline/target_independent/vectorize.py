"""pytorchsim-vectorize: every elementwise linalg op and reduce -> the banked affine nest, and every
scalar written into a uniform scratchpad buffer -> a vector<1> store every lane takes."""

import contextlib
import math
from collections import namedtuple

from ...support.bank_layout import (
    DISTRIBUTED_REDUCTION_OP, REDUCTION_ALONE, bank_strides, in_scratchpad, is_uniform, lane_split, lanes_from)
from ...support.ir_utils import (
    attr_is, attrs_of, build_vector_body, const_index, const_int, defined_outside, elem_bits, funcs, int_array,
    is_memref, is_view, name_of, op_of, producer, walk)
from ...support.math_ops import is_elementwise
from ...support.vector_loops import REDUCE_KIND, VECTOR_LOOP, build_shuffle, build_slice
from .eliminate_unread_padding import _IDENTITY

LANE_LOOP = "pytorchsim.lane_loop"

REDUCE_LOOP = "pytorchsim.reduce_loop"
LANE_SPLAT = "pytorchsim.lane_splat"

_TARGETS = ("linalg.reduce", "linalg.generic", "linalg.fill")

FORBIDS = ("linalg.*",)

_Plan = namedtuple(
    "_Plan",
    "memrefs n_in body lane_dim rows_per_lane active_lanes bounds steps vec_len vec_ty pos vec_dim bcast "
    "index_of strided reduce merged at")

# `outer_sizes`: the sizes of the reduced dims outside `dim`, one loop each.
_Reduce = namedtuple("_Reduce", "dim extent along kinds seeds rows outer_sizes")

_ABSORBED = "pytorchsim.absorbed_into_reduce"

class NotVectorisable(Exception):
    """The op is not the elementwise-on-one-iteration-space shape this widens."""


def _verify_contract(holds, what, op):
    if not holds:
        raise NotVectorisable(f"an upstream pass broke its promise -- {what}: {op}")


def run(module, lanes, **_):
    """Every reduce and elementwise op in program order: its plan, its loops, its body."""
    from mlir.ir import Location
    from mlir.passmanager import PassManager

    with Location.unknown():
        _rewrite_lane_folds(module)
        for op in walk(module.operation, "linalg.generic"):
            _split_where_an_index_decides(op, lanes)
        seeded = _find_seeding_fills(module)
        for op in [o for o in walk(module.operation) if o.name in _TARGETS]:
            if _ABSORBED in op.attributes:
                op.erase()
                continue
            at = next((i for i, (r, _s) in enumerate(seeded) if r == op), None)
            plan = _get_loop_plan(op, lanes, seeded.pop(at)[1] if at is not None else {})
            with _build_loops(op, plan) as nest:
                _build_body(op, plan, nest)
            op.erase()
        _rewrite_scalar_writes_uniform(module)
    PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    _verify_nothing_unbanked(module)
    return module


def _split_where_an_index_decides(op, lanes):
    """An elementwise op whose body selects by comparing the index of an axis with constants, as a cat's does, one op over
    each range between them, its selects gone: what a range does not take is not computed there. An axis on the lanes is
    cut where every lane has as many elements before the constant, and one a register holds elements of side by side at
    the ends of the register the constant is inside of: its select is one within a register, which holds as many elements
    as of the widest value of the loop, the index that is compared among them (32 bits at most, narrow_index_vectors)."""
    from mlir.dialects import memref
    from mlir.ir import InsertionPoint, MemRefType
    from ...contract import machine
    if _generic_reduced(op) or not all(is_memref(v) and in_scratchpad(v.type) for v in op.operands):
        return
    maps, _, size = _find_maps(op, list(op.operands))
    on_lanes = None if is_uniform(op.operands[len(op.operands) - 1]) else maps[-1][0]
    widest = max(elem_bits(MemRefType(v.type).element_type) for v in op.operands)
    beside = {d for d, step in zip(maps[-1], bank_strides(op.operands[len(op.operands) - 1])) if step == 1} - {on_lanes}
    for dim in maps[-1]:
        index = max((min(elem_bits(o.operands[0].type), 32) for o, *_ in _comparisons(op, dim)), default=0)
        held = machine.VLEN_BITS // max(widest, index)
        ends = [end for c in _compared_with(op, dim) if 0 < c < size[dim]
                for end in ((c // held * held, -(-c // held) * held) if dim in beside else (c,))]
        cuts = sorted({c for c in ends if 0 < c < size[dim] and (dim != on_lanes or c % lanes == 0)})
        if not cuts:
            continue
        for low, high in zip([0] + cuts, cuts + [size[dim]]):
            with InsertionPoint(op):
                part = op.clone()
            with InsertionPoint(part):
                for k, v in enumerate(op.operands):
                    sizes = list(MemRefType(v.type).shape)
                    at = maps[k].index(dim) if dim in maps[k] else None
                    if at is not None and sizes[at] != 1:
                        lows = [low if a == at else 0 for a in range(len(sizes))]
                        sizes[at] = high - low
                        if dim == on_lanes and low:
                            part.operands[k] = lanes_from(v, low, sizes, lanes)
                        else:
                            part.operands[k] = memref.subview(v, lows, sizes, [1] * len(sizes))
            _decide(part, dim, low, high)
            _split_where_an_index_decides(part, lanes)
        op.erase()
        return


def _index_of(v, dim):
    """The constant `v`, a value of a linalg body, is past the op's index of `dim`; None where it is no such sum."""
    o = producer(v)
    if o is None:
        return None
    if o.name == "linalg.index":
        return 0 if o.attributes["dim"].value == dim else None
    if o.name in ("arith.index_cast", "arith.extsi", "arith.trunci"):
        return _index_of(o.operands[0], dim)
    if o.name == "arith.addi":
        for a, b in (o.operands, reversed(list(o.operands))):
            past, constant = _index_of(a, dim), const_int(b)
            if past is not None and constant is not None:
                return past + constant
    return None


#: By arith.cmpi's predicate, whether an index is on the side of the constant it asks for.
_ASKS = {2: lambda i, c: i < c, 3: lambda i, c: i <= c, 4: lambda i, c: i > c, 5: lambda i, c: i >= c}


def _comparisons(op, dim):
    """(the comparison, the side it asks for, the constant) of each of `op`'s body that compares the index of `dim`."""
    for inner in op.regions[0].blocks[0].operations:
        o = inner.operation
        if o.name == "arith.cmpi" and o.attributes["predicate"].value in _ASKS:
            past, constant = _index_of(o.operands[0], dim), const_int(o.operands[1])
            if past is not None and constant is not None:
                yield o, _ASKS[o.attributes["predicate"].value], constant - past


def _is_selected_by(v):
    """Whether a select of a linalg body takes a side by `v`, alone or joined with other conditions."""
    return any(u.owner.name == "arith.select" and u.operand_number == 0
               or u.owner.name in ("arith.andi", "arith.ori") and _is_selected_by(u.owner.results[0]) for u in v.uses)


def _compared_with(op, dim):
    """The first index past each change of an answer of `op`'s comparisons of the index of `dim` that a select takes."""
    for o, asks, constant in _comparisons(op, dim):
        if not _is_selected_by(o.results[0]):
            continue
        yield constant if asks(constant, constant) != asks(constant - 1, constant) else constant + 1


def _decide(op, dim, low, high):
    """`op`, over the range of `dim` from `low` to `high`, without the comparisons it answers one way and the selects and
    ands they decide, its index counted from `low`."""
    from mlir.dialects import arith
    from mlir.ir import BoolAttr, InsertionPoint, IntegerType
    known = {o.results[0]: asks(low, constant) for o, asks, constant in list(_comparisons(op, dim))
             if asks(low, constant) == asks(high - 1, constant)}
    body = [i.operation for i in op.regions[0].blocks[0].operations]
    for o in body:
        if o.name == "linalg.index" and o.attributes["dim"].value == dim and low:
            with InsertionPoint(op):
                first = const_index(low)
            with InsertionPoint.after(o):
                past = arith.AddIOp(o.results[0], first)
            o.results[0].replace_all_uses_except(past.result, past.operation)
        elif o.name == "arith.select" and o.operands[0] in known:
            o.results[0].replace_all_uses_with(o.operands[1 if known[o.operands[0]] else 2])
        elif o.name in ("arith.andi", "arith.ori") and any(v in known for v in o.operands):
            a, b = o.operands if o.operands[0] in known else reversed(list(o.operands))
            if known[a] == (o.name == "arith.ori"):
                known[o.results[0]] = known[a]
            elif b in known:
                known[o.results[0]] = known[b]
            else:
                o.results[0].replace_all_uses_with(b)
    with InsertionPoint(op):
        for v, answer in known.items():
            if any(True for _ in v.uses):
                v.replace_all_uses_with(arith.ConstantOp(IntegerType.get_signless(1), BoolAttr.get(answer)).result)


def _rewrite_lane_folds(module):
    """A reduce whose input rides the lanes and whose result sits in one bank folds the lanes away: it
    is no nest but a DISTRIBUTED_REDUCTION_OP for the machine's lowering, which combines its result with the
    destination's by the body's one op, as its combiner region; with nothing where that holds a fill
    that adds nothing. The anchor keeps a reduce on
    the lanes only when the machine folds it, so only the lane axis is reduced and the body is that
    combine alone; anything else broke that promise."""
    from mlir.ir import InsertionPoint, Operation, UnitAttr
    for red in walk(module.operation, "linalg.reduce"):
        if len(red.operands) != 2 or not all(is_memref(v) for v in red.operands):
            continue
        src, dst = red.operands
        if not (in_scratchpad(src.type) and in_scratchpad(dst.type)
                and is_uniform(dst) and not is_uniform(src)):
            continue
        _verify_contract(list(int_array(red.attributes["dimensions"])) == [0],
                        "a reduce across the lanes reduces the lane axis alone", red)
        body = [i.operation for i in red.regions[0].blocks[0].operations]
        args = list(red.regions[0].blocks[0].arguments)
        comb = body[0] if len(body) == 2 else None
        _verify_contract(comb is not None and set(comb.operands) == set(args)
                        and list(body[1].operands) == [comb.results[0]],
                        "a reduce across the lanes is one combine of its element and its init", red)
        fill = _seeding_fill(red, 1)
        with InsertionPoint(red):
            dist = Operation.create(DISTRIBUTED_REDUCTION_OP, operands=[src, dst], regions=1)
            blk = dist.regions[0].blocks.append(*[a.type for a in reversed(args)])
            with InsertionPoint(blk):
                env = dict(zip(args, reversed(list(blk.arguments))))
                new = Operation.create(comb.name, results=[r.type for r in comb.results],
                                       operands=[env[v] for v in comb.operands],
                                       attributes=dict(comb.attributes.items()))
                Operation.create("pytorchsim.yield", operands=[new.results[0]])
        if fill is not None and _adds_nothing(comb.name, fill.operands[0]):
            dist.attributes[REDUCTION_ALONE] = UnitAttr.get()
            fill.erase()
        red.erase()


def _adds_nothing(comb, seed):
    """Whether the scalar `seed` is a constant that the op `comb` combines with a value into that value."""
    at = producer(seed)
    return comb in _IDENTITY and name_of(at) == "arith.constant" and _IDENTITY[comb](at.attributes["value"].value)


def _seeding_fill(red, k):
    """The linalg.fill that writes the buffer the reduce `red` combines into, its operand `k`, last before it; or
    None."""
    dst = red.operands[k]
    users = [op_of(u.owner) for u in dst.uses]
    if any(u.operation.block != red.operation.block for u in users):
        return None
    before = [u for u in users if u.operation.is_before_in_block(red.operation)]
    if not before or any(is_view(u) for u in before):
        return None
    last = before[0]
    for u in before[1:]:
        if last.operation.is_before_in_block(u.operation):
            last = u
    return last if last.name == "linalg.fill" and last.operands[1] == dst else None


def _find_seeding_fills(module):
    from mlir.ir import UnitAttr
    out = []
    for red in [o for o in walk(module.operation)
                if o.name == "linalg.reduce" or _generic_reduced(o)]:
        n = len(red.operands) // 2 if red.name == "linalg.reduce" else _n_ins(red)
        reduced = list(int_array(red.attributes["dimensions"])) if red.name == "linalg.reduce" \
            else _generic_reduced(red)
        maps, _r, size = _find_maps(red, [v for v in red.operands if is_memref(v)])
        if _folds_nothing(reduced, size):
            continue            # walked elementwise: its init is read from the buffer the fill wrote
        seeds = {}
        for k in range(n, len(red.operands)):
            if any(d in maps[k] for d in reduced):
                continue        # a tile written beside the reduce, not one it combines into
            fill = _seeding_fill(red, k)
            if fill is not None:
                seeds[k] = fill.operands[0]
                fill.operation.attributes[_ABSORBED] = UnitAttr.get()
        if seeds:
            out.append((red, seeds))
    return out


def _get_loop_plan(op, lanes, seeds):
    from mlir.ir import MemRefType, VectorType
    memrefs = [v for v in op.operands if is_memref(v)]
    n_in = len(op.operands) // 2 if op.name == "linalg.reduce" else \
        _n_ins(op) if _generic_reduced(op) else 0
    shape = list(MemRefType(memrefs[-1].type).shape)
    elem = MemRefType(memrefs[-1].type).element_type
    maps, reduced, iter_shape = _find_maps(op, memrefs)

    one_lane = is_uniform(memrefs[-1])
    for v, m in zip(memrefs, maps):
        spad = in_scratchpad(v.type)
        _verify_contract(spad, "" if spad else f"{v.type} is not a scratchpad buffer, so no lane rides it", op)
        _verify_contract(one_lane or m[:1] == maps[-1][:1] or (is_uniform(v) and m[:1] == [None]),
                        "every operand of one op rides its lane dim, or is UNIFORM read at row 0",
                        op)
        _verify_contract(not one_lane or is_uniform(v),
                        "every operand of a UNIFORM op is UNIFORM", op)
    lane_dim = None if one_lane else maps[-1][0]
    rows_per_lane, active_lanes = lane_split(shape, one_lane, lanes)

    nord = [a for a in range(len(shape)) if shape[a] != 1]
    bounds = [rows_per_lane if (a == 0 and not one_lane) else shape[a] for a in nord]
    if not bounds:
        bounds, nord = [1], [None]
    vec_len = bounds[-1]
    steps = [1] * (len(bounds) - 1) + [vec_len]
    pos = {maps[-1][a]: p for p, a in enumerate(nord) if a is not None}
    vec_dim = maps[-1][nord[-1]] if nord[-1] is not None else None

    reduce = None
    if reduced and _folds_nothing(reduced, iter_shape):
        reduced = []            # out = combine(in, init) per element: walked as an elementwise op
    if reduced:
        _verify_contract(len(shape) > 0, "a reduce's result has an axis to write", op)
        folded = [d for d in reduced if iter_shape[d] != 1]
        pos.update({d: len(bounds) + i for i, d in enumerate(folded)})
        *outer, dim = folded
        rows = _row_outputs(maps, n_in, dim)
        _verify_contract(all((d in m) == (dim in m) for m in maps[n_in:] for d in outer),
                        "an output walks every reduced dim or none", op)
        _verify_contract(len(rows) == len(maps) - n_in or op.name == "linalg.generic",
                        "only a generic writes tiles beside its reduce", op)
        kinds = _get_reduce_kinds(op, n_in, rows) if n_in == 1 and len(rows) == len(maps) - n_in else \
            _get_reduce_kinds(op, n_in, rows[:1]) if op.name == "linalg.generic" \
            and len(rows) == 1 else None
        _verify_contract(kinds is not None or len(rows) == len(maps) - n_in,
                        "a generic writing tiles beside its reduce combines with one op", op)
        # The operands that walk the reduced dim decide, not the first one: an input made per row
        # (a row's max, its index) never walks it and is splatted along it like any other.
        walked = [[d for d in m if d is not None and iter_shape[d] != 1] for m in maps if dim in m]
        last = bool(walked) and all(m[-1] == dim for m in walked)
        along = last and (kinds is not None or _is_pure_combiner(op, n_in))
        _verify_contract(not outer or not along or kinds is not None,
                        "a vector folded over several dims is combined by one op", op)
        if last:
            steps, vec_dim = None, dim if along else None
            vec_len = iter_shape[dim] if along else 1
        reduce = _Reduce(dim, iter_shape[dim], along, kinds,
                         {k: v for k, v in seeds.items() if k in rows}, rows, [iter_shape[d] for d in outer])

    at, merged = _get_index_written(op, memrefs, maps, iter_shape) if reduce is None else None, ()
    if at is not None:
        (dim, value), at = at, None
        n = iter_shape[dim]
        w = _get_register_run(n, memrefs) if dim == vec_dim else 1
        if dim != lane_dim and w < n:
            bounds[pos[dim]], at = w, (pos[dim], value, n, w)
            if dim == vec_dim:
                steps[-1] = vec_len = w
    if reduce is not None and not reduce.along:
        merged = _coalesced_reduce(op, memrefs, maps, n_in, reduce, vec_dim, bounds, lane_dim)
    if reduce is None and at is None:
        n = _contiguous_run(op, memrefs, maps, nord, bounds)
        if n > 1:
            merged = tuple(zip([maps[-1][a] for a in nord[-n:]], bounds[-n:]))
            for a in nord[-n:-1]:
                del pos[maps[-1][a]]
            bounds = bounds[:-n] + [math.prod(bounds[-n:])]
            vec_len = bounds[-1]
            steps = [1] * (len(bounds) - 1) + [vec_len]
            pos[vec_dim] = len(bounds) - 1

    bcast = {k: vec_dim is None or vec_dim not in m for k, m in enumerate(maps)}
    index_of = [[pos.get(d) for d in m] for m in maps]

    vec_pos = pos[reduce.dim] if reduce and reduce.along else len(bounds) - 1
    strided = {}
    for k in range(len(memrefs)):
        walked = [a for a, p in enumerate(index_of[k]) if p == vec_pos]
        if vec_len > 1 and not bcast[k] and walked:
            st = bank_strides(memrefs[k])[walked[0]]
            if st != 1:
                strided[k] = st

    body = None if op.name == "linalg.fill" else op.regions[0].blocks[0]
    for inner in (body.operations if body is not None else []):
        nm = inner.operation.name
        if nm not in ("linalg.index", "linalg.yield") and not is_elementwise(nm):
            raise NotVectorisable(f"{nm} in a linalg body is not known elementwise: {op}")
    return _Plan(memrefs, n_in, body, lane_dim, rows_per_lane, active_lanes, bounds, steps, vec_len,
                 VectorType.get([vec_len], elem), pos, vec_dim, bcast, index_of, strided, reduce, merged, at)


def _get_index_written(op, memrefs, maps, size):
    """(dim, value) when `op` changes its tiles only where its index along `dim` is `value`, made outside its body: each
    element it writes is what the tile held there but under a mask only that index passes. None for any other op."""
    if op.name != "linalg.generic":
        return None
    body = op.regions[0].blocks[0]
    args, made = list(body.arguments), list([i.operation for i in body.operations][-1].operands)
    found = None
    for k, v in enumerate(made, len(memrefs) - len(made)):
        sel = None if defined_outside(v, body) else producer(v)
        if name_of(sel) != "arith.select":
            return None
        held = [a for a, m, dims in zip(args, memrefs, maps) if m == memrefs[k] and dims == maps[k]]
        mask, new, old = sel.operands
        got = (_get_index_passed(mask, old in held, body, size) if old in held or new in held else None)
        if got is None or found not in (None, got):
            return None
        found = got
    return found


def _get_index_passed(mask, holds, body, size):
    """(dim, value) when `mask` is `holds` at no index along `dim` but `value`: a compare of the index with a value made
    outside `body`, or a conjunction one side of which is one."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, IntegerAttr, IntegerType
    o = None if defined_outside(mask, body) else producer(mask)
    if name_of(o) == ("arith.andi" if holds else "arith.ori"):
        got = [_get_index_passed(v, holds, body, size) for v in o.operands]
        return got[0] or got[1]
    equal = arith.CmpIPredicate.eq if holds else arith.CmpIPredicate.ne
    if name_of(o) != "arith.cmpi" or IntegerAttr(o.attributes["predicate"]).value != equal.value:
        return None
    for index, value in (tuple(o.operands), tuple(o.operands)[::-1]):
        p = None if defined_outside(index, body) else producer(index)
        if name_of(p) == "arith.index_cast":
            p = producer(p.operands[0])
        if name_of(p) != "linalg.index" or not defined_outside(value, body):
            continue
        dim, ty = IntegerAttr(p.attributes["dim"]).value, index.type
        # the cast tells every index of the dim apart
        if isinstance(ty, IndexType) or size[dim] <= 1 << (IntegerType(ty).width - 1):
            return dim, value
    return None


def _get_register_run(n, memrefs):
    """The elements of a run of `n` one vector register takes of each of `memrefs`, in vectors that fill the run whole."""
    from mlir.ir import MemRefType
    from ...contract import machine
    return math.gcd(n, machine.VLEN_BITS // max(elem_bits(MemRefType(v.type).element_type) for v in memrefs))


def _contiguous_run(op, memrefs, maps, nord, bounds):
    """How many of an elementwise nest's trailing loops walk ONE run of every operand's bank: every operand
    walks those loops, the last steps 1, and each one before steps the elements of the loops inside it -- one
    vector then covers them all, and legalize cuts it to what an instruction issues. What an operand does over
    the loops outside the run (a row every lane reads alike) is its own. A body reading an index coalesces only
    what fits a register."""
    if nord[-1] is None:
        return 1
    from mlir.ir import MemRefType
    strides = [{d: st for d, st, size in zip(m, bank_strides(v), MemRefType(v.type).shape) if size != 1}
               for v, m in zip(memrefs, maps)]
    n = 0
    while n < len(nord) and all(s.get(maps[-1][nord[-n - 1]]) == math.prod(bounds[len(bounds) - n:])
                                for s in strides):
        n += 1
    if n < 2:
        return 1
    # a run is worth one vector only if it is longer than the innermost loop it replaces: loops
    # of one trip around it add no element, and merging them only rewrites the nest
    while n > 1 and bounds[-n] == 1:
        n -= 1
    body = None if op.name == "linalg.fill" else op.regions[0].blocks[0]
    if body is not None and any(o.operation.name == "linalg.index" for o in body.operations):
        while n > 1 and not _fits_register(math.prod(bounds[-n:]), memrefs):
            n -= 1
    return n


def _fits_register(length, memrefs):
    """Whether a vector of `length` elements of each of `memrefs` fits a vector register."""
    from mlir.ir import MemRefType
    from ...contract import machine
    bits = max(elem_bits(MemRefType(v.type).element_type) for v in memrefs)
    return length * bits <= machine.VLEN_BITS


def _coalesced_reduce(op, memrefs, maps, n_in, red, vec_dim, bounds, lane_dim):
    """A reduce over the one dim right outside its vector coalesces the two into one vector when every
    input reads them as one run (stride the vector's length, then 1), the run fits a register
    and the dim is a power of two long, so it folds in halves: ((dim, extent), (vec_dim, length))."""
    n, w = red.extent, bounds[-1]
    if (red.kinds is None or red.outer_sizes or len(red.rows) != len(maps) - n_in or vec_dim is None
            or red.dim == lane_dim
            or n < 2 or n & (n - 1) or not _fits_register(n * w, memrefs)):
        return ()
    for v, m in zip(memrefs[:n_in], maps[:n_in]):
        if red.dim in m and vec_dim not in m:
            return ()           # one element a row: no run to load
        st = bank_strides(v)
        if vec_dim in m and st[m.index(vec_dim)] != 1:
            return ()
        if red.dim in m and st[m.index(red.dim)] != w:
            return ()
    return ((red.dim, n), (vec_dim, w))


def _find_maps(op, memrefs):
    from mlir.ir import AffineConstantExpr, AffineDimExpr, ArrayAttr, AffineMapAttr, MemRefType
    shapes = [list(MemRefType(v.type).shape) for v in memrefs]
    reduced = []
    if op.name == "linalg.generic":
        reduced = _generic_reduced(op)
        maps = []
        for m in ArrayAttr(op.attributes["indexing_maps"]):
            dims = [None if isinstance(r, AffineConstantExpr) and r.value == 0
                    else r.position if isinstance(r, AffineDimExpr) else -1
                    for r in AffineMapAttr(m).value.results]
            real = [d for d in dims if d is not None]
            _verify_contract(-1 not in real and len(set(real)) == len(real),
                            "every map is a projected permutation", op)
            maps.append(dims)
    elif op.name == "linalg.reduce":
        rank = len(shapes[0])
        reduced = list(int_array(op.attributes["dimensions"]))
        n = len(memrefs) // 2
        maps = [list(range(rank))] * n + [[d for d in range(rank) if d not in reduced]] * n
    else:
        maps = [list(range(len(shapes[-1])))]
    out = maps[-1]
    nd = len(out) + len(reduced)
    _verify_contract(sorted(out + reduced) == list(range(nd)), "the outs map every kept dim once", op)
    size = [1] * nd
    for m, sh in zip(maps, shapes):
        for ax, d in enumerate(m):
            if d is not None and sh[ax] != 1:
                size[d] = sh[ax]
    return maps, reduced, size


def _get_reduce_kinds(op, n_in, outs):
    """{operand k: its combining kind} for the outputs `outs` (operand numbers) of a reduce whose body
    makes each element from its `n_in` inputs (and values made outside the body) with vectorisable ops,
    then combines it into each output's init with one op of REDUCE_KIND that only the yield reads; None
    for any other body. The body's other outputs are elements it writes, made the same way."""
    from mlir.dialects import vector
    body = op.regions[0].blocks[0]
    args = list(body.arguments)
    ops_ = [i.operation for i in body.operations]
    yld = ops_[-1]
    combs = []
    for k in outs:
        ret = yld.operands[k - n_in]
        comb = next((st for st in ops_[:-1] if ret in list(st.results)), None)
        if comb is None or REDUCE_KIND.get(comb.name) is None \
                or [op_of(u.owner) for u in comb.results[0].uses] != [yld]:
            return None
        combs.append(comb)
    steps = [st for st in ops_[:-1] if all(st != c for c in combs)]
    inside = {r for st in ops_[:-1] for r in st.results}
    seen = set(args[:n_in])
    for st in steps:
        if st.name not in ("arith.constant", "linalg.index") and (
                not is_elementwise(st.name)
                or any((o in inside or o in args) and o not in seen for o in st.operands)):
            return None
        seen.update(st.results)
    kinds = {}
    for k, comb in zip(outs, combs):
        ops = list(comb.operands)
        acc = args[k]
        if len(ops) != 2 or acc not in ops:
            return None
        other = ops[1] if ops[0] == acc else ops[0]
        if other not in seen:
            return None
        kinds[k] = vector.CombiningKind[REDUCE_KIND[comb.name]]
    return kinds


def _row_outputs(maps, n_in, dim):
    """The outputs a reduce over `dim` combines into: those whose map does not walk it. The others
    are tiles it writes element for element as it walks."""
    return [k for k in range(n_in, len(maps)) if dim not in maps[k]]


def _idempotent(kind):
    """Whether folding a value in twice leaves the result as once: max, min, and, or."""
    k = str(kind).lower()
    return k in ("and", "or") or k.startswith(("max", "min"))


def _identity_vector(kind, width, elem):
    """A vector<width> of `kind`'s identity: 0 for add and xor, 1 for mul."""
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, FloatAttr, FloatType, IntegerAttr, VectorType
    one = "mul" in str(kind).lower()
    ty = VectorType.get([width], elem)
    if isinstance(elem, FloatType) or str(elem) in ("f32", "f16", "bf16", "f64"):
        a = FloatAttr.get(elem, 1.0 if one else 0.0)
    else:
        a = IntegerAttr.get(elem, 1 if one else 0)
    return arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, a)).result


def _combine(kind, a, b):
    """`a` and `b` combined by `kind` (add or mul), elementwise."""
    from mlir.dialects import arith
    from mlir.ir import VectorType
    is_float = str(VectorType(a.type).element_type).startswith(("f", "bf"))
    if "mul" in str(kind).lower():
        return (arith.MulFOp if is_float else arith.MulIOp)(a, b).result
    if str(kind).lower() == "xor":
        return arith.XOrIOp(a, b).result
    return (arith.AddFOp if is_float else arith.AddIOp)(a, b).result


def _folds_nothing(reduced, size):
    """A reduce whose reduced dims all have size 1 combines each element with its init once:
    no loop folds anything, so none is built (and no vector<1> carries the one element)."""
    return all(size[d] == 1 for d in reduced)


def _generic_reduced(op):
    """The reduction dims of a linalg.generic."""
    from mlir.ir import ArrayAttr
    if op.name != "linalg.generic":
        return []
    return [d for d, it in enumerate(ArrayAttr(op.attributes["iterator_types"]))
            if attr_is(it, "#linalg.iterator_type<reduction>")]


def _n_ins(op):
    return op.attributes["operandSegmentSizes"][0]


def _is_pure_combiner(op, n_in):
    """Whether the body only combines an element with the accumulator, so that the halves of a vector combine by it too:
    what it computes of the element alone, as whether it is a NaN, it computes of the accumulator as well."""
    *ops, last = [o.operation for o in op.regions[0].blocks[0].operations]
    args = list(op.regions[0].blocks[0].arguments)
    if last.name != "linalg.yield" or [a.type for a in args[:n_in]] != [a.type for a in args[n_in:]]:
        return False
    combined, same = set(args[n_in:]), dict(zip(args[:n_in], args[n_in:]))
    for o in ops:
        if any(v in combined for v in o.operands):
            combined.update(o.results)
        elif len(o.operands):
            operands = [same.get(v, v) for v in o.operands]
            twin = next((x for x in ops if x.name == o.name and list(x.operands) == operands
                         and attrs_of(x) == attrs_of(o)), None)
            if twin is None:
                return False
            same.update(zip(o.results, twin.results))
    return True


@contextlib.contextmanager
def _build_loops(op, plan):
    from mlir.ir import BoolAttr, InsertionPoint, UnitAttr
    from mlir.dialects import affine, arith
    with InsertionPoint(op):
        start = None if plan.at is None else _build_vector_start(*plan.at[1:])
        lane = affine.AffineForOp(0, plan.active_lanes, 1)
        lane.operation.attributes[LANE_LOOP] = BoolAttr.get(True)
        with InsertionPoint(lane.body):
            affine.AffineYieldOp([])
    with InsertionPoint.at_block_terminator(lane.body):
        steps = plan.steps or [1] * len(plan.bounds)
        loops, ips = [], []
        for i, (b, st) in enumerate(zip(plan.bounds, steps)):
            f = affine.AffineForOp(0, b, st)
            if plan.steps is not None and i == len(plan.bounds) - 1:
                f.operation.attributes[VECTOR_LOOP] = UnitAttr.get()
            loops.append(f)
            with InsertionPoint(f.body):
                term = affine.AffineYieldOp([])
            ip = InsertionPoint(term)
            ip.__enter__()
            ips.append(ip)
        try:
            ivs = [f.induction_variable for f in loops]
            if start is not None:
                ivs[plan.at[0]] = arith.AddIOp(start, ivs[plan.at[0]]).result
            yield _Nest(ivs, plan)
        finally:
            for ip in reversed(ips):
                ip.__exit__(None, None, None)


def _build_vector_start(value, n, w):
    """Where the vector of `w` holding element `value` of `n` starts, one of them whatever `value` is: the mask is still
    applied in it, and a vector no index of which passes is written back as it was."""
    from mlir.dialects import arith
    from mlir.ir import IndexType
    if not isinstance(value.type, IndexType):
        value = arith.IndexCastOp(IndexType.get(), value).result
    value = arith.MinSIOp(arith.MaxSIOp(value, const_index(0)).result, const_index(n - 1)).result
    if w == 1:
        return value
    return arith.MulIOp(arith.DivSIOp(value, const_index(w)).result, const_index(w)).result


def _build_body(op, plan, nest):
    from mlir.ir import MemRefType, VectorType
    from mlir.dialects import vector
    if plan.body is None:
        nest.store(vector.BroadcastOp(plan.vec_ty, op.operands[0]).result, len(plan.memrefs) - 1)
        return
    arg_mem = {a: k for k, a in enumerate(plan.body.arguments)}

    def vector_body(env):
        return build_vector_body(
            plan.body.operations, plan.vec_len, env,
            provide=lambda v: nest.load(arg_mem[v]) if v in arg_mem else None,
            index_value=nest.index_value, loc=op.location if plan.reduce else None)

    red = plan.reduce
    if red is None:
        results = vector_body({})
        first_out = len(plan.memrefs) - len(results)
        for j, val in enumerate(results):
            nest.store(val, first_out + j)
        return

    outs = list(red.rows)
    tiles = [k for k in range(plan.n_in, len(plan.memrefs)) if k not in outs]
    if red.along and red.kinds is None:
        _build_combined_reduce(op, plan, nest, vector_body, outs)
        return
    _verify_contract(not tiles or not any(list(plan.body.arguments[k].uses) for k in tiles),
                    "a tile written beside a reduce is never read by its body", op)
    # A vector of accumulators folded at the end starts from the combiner's identity when the init is
    # not a seeded fill: broadcast across it, the init would be folded in once per element (an add
    # counts it vec_len times). The init then joins once, as the fold's accumulator.
    late = {k: nest.load_splat(k) for k in outs
            if red.along and k not in red.seeds and not _idempotent(red.kinds[k])}
    seeds = [vector.BroadcastOp(VectorType.get(
                 [plan.vec_len], MemRefType(plan.memrefs[k].type).element_type), red.seeds[k]).result
             if k in red.seeds else
             _identity_vector(red.kinds[k], plan.vec_len, MemRefType(plan.memrefs[k].type).element_type)
             if k in late else nest.load(k) for k in outs]
    if plan.merged:
        _build_folded_reduce(op, plan, nest, outs, seeds)
        return
    # An input every trip of the reduce reads alike is loaded once, before them.
    kept = {plan.body.arguments[k]: nest.load(k) for k in range(plan.n_in)
            if not red.along and any(True for _ in plan.body.arguments[k].uses)
            and all(p is None or p < len(plan.bounds) for p in plan.index_of[k])}

    def build_body(accumulators):
        made = vector_body({**kept, **dict(zip([plan.body.arguments[k] for k in outs], accumulators))})
        for k in tiles:
            nest.store(made[k - plan.n_in], k)
        return [made[k - plan.n_in] for k in outs]
    for k, got in zip(outs, _build_reduction_nest(nest, [*red.outer_sizes, red.extent], red.along, seeds, build_body)):
        if red.along:
            elem = VectorType(got.type).element_type
            got = vector.BroadcastOp(VectorType.get([1], elem),
                                     vector.ReductionOp(elem, red.kinds[k], got).result).result
            if k in late:
                got = _combine(red.kinds[k], got, late[k])
        nest.store(got, k)


def _build_reduction_nest(nest, sizes, along, accumulators, build_body):
    """Builds one loop per size in `sizes`, outermost first, that carries `accumulators` through `build_body`; the
    innermost is the vector loop if `along`. Returns the final accumulators."""
    from mlir.ir import InsertionPoint, UnitAttr
    from mlir.dialects import affine
    if not sizes:
        return build_body(accumulators)
    size, *inner = sizes
    is_vector_loop = along and not inner
    loop = affine.AffineForOp(0, size, size if is_vector_loop else 1, iter_args=accumulators)
    if is_vector_loop:
        loop.operation.attributes[VECTOR_LOOP] = UnitAttr.get()
        loop.operation.attributes[REDUCE_LOOP] = UnitAttr.get()
    with InsertionPoint(loop.body):
        nest.ivs.append(loop.induction_variable)
        affine.AffineYieldOp(_build_reduction_nest(nest, inner, along, list(loop.inner_iter_args), build_body))
        nest.ivs.pop()
    return list(loop.results)


def _build_folded_reduce(op, plan, nest, outs, seeds):
    """A reduce whose dim is coalesced with its vector: each input loaded as one run, the elements
    made on it, folded in halves down to the vector's length, then combined with the seed."""
    from mlir.ir import Operation, VectorType
    from mlir.dialects import vector
    red, w = plan.reduce, plan.vec_len
    width = red.extent * w
    body = plan.body
    args, ops_ = list(body.arguments), [i.operation for i in body.operations]
    combs = [next(o for o in ops_ if body_ret in list(o.results))
             for body_ret in (ops_[-1].operands[k - plan.n_in] for k in outs)]
    nest.width = width
    nest.ivs.append(const_index(0))
    env = {args[k]: nest.load_run(k) for k in range(plan.n_in)}
    build_vector_body([o for o in ops_[:-1] if all(o != c for c in combs)], width, env,
                      index_value=nest.index_value, loc=op.location)
    nest.ivs.pop()
    nest.width = w
    for k, comb, seed in zip(outs, combs, seeds):
        acc = args[k]
        elem = next(v for v in comb.operands if v != acc)
        run = env[elem] if elem in env else vector.BroadcastOp(VectorType.get([width], elem.type), elem).result
        elt = VectorType(run.type).element_type

        def combine(a, b, n):
            got = Operation.create(comb.name, results=[VectorType.get([n], elt)], operands=[a, b],
                                   attributes=dict(comb.attributes.items()), loc=op.location)
            return got.results[0]
        while width > w:
            width //= 2
            run = combine(build_slice(run, 0, width, elt, op.location),
                          build_slice(run, width, width, elt, op.location), width)
        width = red.extent * w
        nest.store(combine(*[seed if v == acc else run for v in comb.operands], w), k)


def _build_combined_reduce(op, plan, nest, vector_body, outs):
    from mlir.ir import InsertionPoint, MemRefType, UnitAttr, VectorType
    from mlir.dialects import affine, arith, vector
    red = plan.reduce
    elems = [MemRefType(plan.memrefs[k].type).element_type for k in outs]
    accs = [vector.BroadcastOp(VectorType.get([1], e), red.seeds[k]).result
            if k in red.seeds else nest.load_splat(k) for k, e in zip(outs, elems)]
    seeds = [vector.BroadcastOp(VectorType.get([plan.vec_len], e), a).result
             for e, a in zip(elems, accs)]
    loop = affine.AffineForOp(0, red.extent, red.extent, iter_args=seeds)
    loop.operation.attributes[VECTOR_LOOP] = UnitAttr.get()
    loop.operation.attributes[REDUCE_LOOP] = UnitAttr.get()
    with InsertionPoint(loop.body):
        iv = loop.induction_variable
        nest.ivs.append(iv)
        xs = [nest.load(k) for k in range(plan.n_in)]
        got = vector_body(dict(zip(plan.body.arguments, xs + list(loop.inner_iter_args))))
        first = arith.CmpIOp(arith.CmpIPredicate.eq, iv, const_index(0)).result
        affine.AffineYieldOp([arith.SelectOp(first, x, g).result for x, g in zip(xs, got)])
        nest.ivs.pop()
    folded = _build_reduction(plan.body, list(loop.results), accs, op.location)
    for k, e, g in zip(outs, elems, folded.results):
        nest.store(vector.BroadcastOp(VectorType.get([1], e), g).result, k)


def _build_reduction(body, vectors, accs, loc):
    from mlir.ir import InsertionPoint, Operation, VectorType
    red = Operation.create("pytorchsim.reduction",
                           results=[VectorType(v.type).element_type for v in vectors],
                           operands=vectors + accs, regions=1, loc=loc)
    blk = red.regions[0].blocks.append(*[a.type for a in body.arguments])
    env = dict(zip(body.arguments, blk.arguments))
    with InsertionPoint(blk):
        for inner in body.operations:
            o = inner.operation
            operands = [env.get(v, v) for v in o.operands]
            if o.name == "linalg.yield":
                Operation.create("pytorchsim.yield", operands=operands, loc=loc)
                break
            new = Operation.create(o.name, results=[r.type for r in o.results],
                                   operands=operands, attributes=dict(o.attributes.items()), loc=loc)
            env.update(zip(o.results, new.results))
    return red


class _Nest:

    def __init__(self, ivs, plan):
        self.ivs = ivs
        self.plan = plan
        self.width = plan.vec_len

    def indices(self, k):
        return [const_index(0) if p is None else self.ivs[p] for p in self.plan.index_of[k]]

    def at_a_value(self, k):
        """Whether operand `k` is read or written at an index that is no loop's: no affine access."""
        return self.plan.at is not None and self.plan.at[0] in self.plan.index_of[k]

    def amap_of(self, k):
        from mlir.ir import AffineMap, AffineMapAttr
        return AffineMapAttr.get(AffineMap.get_identity(len(self.plan.index_of[k])))

    def load(self, k):
        """Operand `k` at this trip as a vector of the nest's width; a splatted one is one element
        per lane, broadcast."""
        from mlir.dialects import affine, memref, vector
        from mlir.ir import MemRefType, VectorType
        mem = self.plan.memrefs[k]
        e = MemRefType(mem.type).element_type
        vt = VectorType.get([self.plan.vec_len], e)
        if not MemRefType(mem.type).shape:
            return vector.BroadcastOp(vt, memref.LoadOp(mem, []).result).result
        if k in self.plan.strided:
            return self._strided("pytorchsim.strided_load", [vt], [mem], k)
        if self.plan.bcast[k]:
            return vector.BroadcastOp(vt, self.load_splat(k)).result
        if self.at_a_value(k):
            return vector.LoadOp(vt, mem, self.indices(k)).result
        return affine.AffineVectorLoadOp(vt, mem, self.indices(k), self.amap_of(k)).result

    def load_run(self, k):
        """Input `k` over a coalesced reduce's run: one load where it walks the reduced dim, its row
        repeated across the run where it walks only the vector, a splat where it walks neither."""
        from mlir.dialects import affine, vector
        from mlir.ir import MemRefType, VectorType
        p = self.plan
        mem = p.memrefs[k]
        e = MemRefType(mem.type).element_type
        here = len(p.bounds)
        if here in p.index_of[k]:
            return affine.AffineVectorLoadOp(VectorType.get([self.width], e), mem, self.indices(k),
                                             self.amap_of(k)).result
        if p.bcast[k] or not MemRefType(mem.type).shape:
            return vector.BroadcastOp(VectorType.get([self.width], e), self.load_splat(k)).result
        row = affine.AffineVectorLoadOp(VectorType.get([p.vec_len], e), mem, self.indices(k),
                                        self.amap_of(k)).result
        return build_shuffle(row, e, [i % p.vec_len for i in range(self.width)], None)

    def load_splat(self, k):
        """Operand `k` at this trip as a vector<1> marked lane_splat: one register element, which
        each lane reads from its own bank."""
        from mlir.dialects import affine, memref, vector
        from mlir.ir import MemRefType, UnitAttr, VectorType
        mem = self.plan.memrefs[k]
        one_ty = VectorType.get([1], MemRefType(mem.type).element_type)
        if not MemRefType(mem.type).shape:
            return vector.BroadcastOp(one_ty, memref.LoadOp(mem, []).result).result
        one = (vector.LoadOp(one_ty, mem, self.indices(k)) if self.at_a_value(k) else
               affine.AffineVectorLoadOp(one_ty, mem, self.indices(k), self.amap_of(k)))
        one.operation.attributes[LANE_SPLAT] = UnitAttr.get()
        return one.result

    def store(self, val, k):
        """`val` into operand `k` at this trip; a rank-0 one written by every lane into its bank."""
        from mlir.dialects import affine, vector
        from mlir.ir import MemRefType
        dst = self.plan.memrefs[k]
        if not MemRefType(dst.type).shape:
            _build_uniform_store(val, dst)
            return
        if k in self.plan.strided:
            self._strided("pytorchsim.strided_store", [], [val, dst], k)
            return
        if self.at_a_value(k):
            vector.StoreOp(val, dst, self.indices(k))
            return
        affine.AffineVectorStoreOp(val, dst, self.indices(k), self.amap_of(k))

    def _strided(self, name, results, operands, k):
        from mlir.ir import IntegerAttr, IntegerType, Operation
        i64 = IntegerType.get_signless(64)
        op = Operation.create(name, results=results, operands=operands + self.indices(k),
                              attributes={"stride": IntegerAttr.get(i64, self.plan.strided[k]),
                                          "count": IntegerAttr.get(i64, self.plan.vec_len)})
        return op.results[0] if results else None

    def index_value(self, dim):
        """A `linalg.index` in the nest -- a lane number, a vector position, or a sum of the two."""
        from mlir.dialects import arith, vector
        from mlir.ir import IndexType, VectorType
        from ...contract import machine
        from ...dialect.pytorchsim import LaneIdOp
        p = self.plan
        idx_ty = VectorType.get([self.width], IndexType.get())
        dims = [d for d, _ in p.merged]
        if dim in dims and (p.reduce is None or self.width > p.vec_len):
            return self._delinearized_index(dim, dims, idx_ty)
        if dim == p.vec_dim and dim != p.lane_dim:
            step = vector.StepOp(idx_ty).result
            base = vector.BroadcastOp(idx_ty, self.ivs[p.pos.get(dim, -1)]).result
            return arith.AddIOp(base, step).result
        if dim != p.lane_dim:
            at = vector.BroadcastOp(idx_ty, self.ivs[p.pos[dim]] if dim in p.pos else const_index(0)).result
            return arith.AddIOp(at, vector.StepOp(idx_ty).result).result if dim == p.vec_dim else at
        lane = LaneIdOp(idx_ty, machine.VECTORLANE_SIZE).result
        if p.rows_per_lane > 1:
            slot = vector.BroadcastOp(idx_ty, self.ivs[p.pos[p.lane_dim]]).result
            if p.lane_dim == p.vec_dim:
                slot = arith.AddIOp(slot, vector.StepOp(idx_ty).result).result
            span = vector.BroadcastOp(idx_ty, const_index(p.active_lanes)).result
            lane = arith.AddIOp(arith.MulIOp(slot, span).result, lane).result
        return lane

    def _delinearized_index(self, dim, dims, idx_ty):
        """`dim`'s index where one vector walks the coalesced run: the position delinearized over the
        run's extents, and on the lane dim that row times the lanes plus the lane."""
        from mlir.dialects import arith, vector
        from ...contract import machine
        from ...dialect.pytorchsim import LaneIdOp
        p = self.plan
        k = dims.index(dim)
        inner, extent = math.prod(e for _, e in p.merged[k + 1:]), p.merged[k][1]

        def splat(n):
            return vector.BroadcastOp(idx_ty, const_index(n)).result
        at = arith.AddIOp(vector.BroadcastOp(idx_ty, self.ivs[-1 if p.reduce is None else -2]).result,
                          vector.StepOp(idx_ty).result).result
        if inner > 1:
            at = arith.DivUIOp(at, splat(inner)).result
        if k > 0:
            at = arith.RemUIOp(at, splat(extent)).result
        if dim != p.lane_dim:
            return at
        lane = LaneIdOp(idx_ty, machine.VECTORLANE_SIZE).result
        return arith.AddIOp(arith.MulIOp(at, splat(p.active_lanes)).result, lane).result


def _rewrite_scalar_writes_uniform(module):
    """Each memref.store of a scalar into a one-element scratchpad buffer as a vector<1> of it stored
    where the scalar was: every lane writes its own bank, as every lane may read it."""
    from mlir.dialects import memref, vector
    from mlir.ir import InsertionPoint, MemRefType, VectorType
    stores = [op for op in walk(module.operation) if isinstance(op.opview, memref.StoreOp)
              and in_scratchpad(op.opview.memref.type)
              and math.prod(MemRefType(op.opview.memref.type).shape) <= 1
              and not isinstance(op.opview.value.type, VectorType)]
    for op in stores:
        st = op.opview
        with InsertionPoint(op), op.location:
            one = vector.BroadcastOp(VectorType.get([1], st.value.type), st.value).result
            if MemRefType(st.memref.type).shape:
                vector.StoreOp(one, st.memref, list(st.indices))
            else:
                _build_uniform_store(one, st.memref)
        op.erase()


def _build_uniform_store(val, dst):
    """`val`, a vector<1>, into rank-0 `dst` through a one-element view: every lane its own bank."""
    from mlir.dialects import affine, arith, memref
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr, IndexType, MemRefType, VectorType
    flat = memref.ExpandShapeOp(
        MemRefType.get([1], VectorType(val.type).element_type,
                       memory_space=MemRefType(dst.type).memory_space), dst,
        ArrayAttr.get([]), [], [1]).result
    zero = arith.ConstantOp(IndexType.get(), 0).result
    affine.AffineVectorStoreOp(val, flat, [zero], AffineMapAttr.get(AffineMap.get_identity(1)))


def _verify_nothing_unbanked(module):
    from mlir.ir import MemRefType

    def is_scratchpad_buffer(v):
        return is_memref(v) and MemRefType(v.type).memory_space is not None

    for func in funcs(module):
        for op in walk(func.operation):
            if op.name in ("memref.load", "memref.store"):
                buf = op.operands[0 if op.name == "memref.load" else 1]
                if is_scratchpad_buffer(buf) and not is_uniform(buf) and math.prod(MemRefType(buf.type).shape) > 1:
                    raise NotVectorisable(
                        f"'{op.name}' addresses a scratchpad buffer as if it were flat, but "
                        f"the DMA banked it one slice per lane: {op}")

