"""tpu-legalize-vectors: every vector cut to one register, scalar transcendentals made vectors, and the lane loops
gone -- the machine runs them. The reductions are folded after, at that width (tpu-lower-reduction)."""

from collections import namedtuple

from ....dialect.pytorchsim import LaneIdOp, StridedLoadOp, StridedStoreOp
from ....support.ir_utils import (
    FUSED_DOT_OP, attrs_of, elem_bits, enum_of, funcs, is_shaped, loop_bounds, name_of, op_of, producer, trip_count,
    walk, walk_ops)
from ....support.math_ops import FUNCTIONS, STANDARD, is_elementwise
from ....support.register_groups import GROUPS, registers_live
from . import register_parts
from ....support.scratchpad_arguments import argument_slots, slot_of
from ....support.bank_layout import build_a_scratchpad_alloc
from ...target_independent.vectorize import LANE_SPLAT, REDUCE_LOOP, LANE_LOOP
from ....support.vector_loops import (
    REDUCE_KIND, VECTOR_LOOP, build_shuffle, build_slice, build_two_shuffle, get_vector)

FORBIDS = (f"affine.for[{LANE_LOOP}]", f"affine.for[{VECTOR_LOOP}]",
           f"affine.for[{REDUCE_LOOP}]", f"affine.*[{LANE_SPLAT}]")

# A vector loop and the elements of a trip of it: `v` of its `step`, `tail` left over; `parts` where its wider values
# take more registers of a trip than its narrowest (_get_parts), else None.
_Width = namedtuple("_Width", "lp step v tail parts")
# Values that take as many registers as one another, as an op's do (register_parts.count_parts).
_Tie = namedtuple("_Tie", "name operands results")

class _Fatal(Exception):
    pass


def run(module, *, vlen, **_opts):
    """Per function: each marked loop's width chosen and applied, scalar
    transcendentals reissued, then the lane loops and the marks taken off. A loop's sum is split
    (_split_accumulators) but where the scheduler overlaps its trips (trips_overlap)."""
    from mlir.ir import Location
    from .lower_math import trips_overlap

    loc, slots = Location.unknown(), argument_slots(module)
    with loc:
        for func in funcs(module):
            _mask_stores_of_fewer_lanes(func, slots)
            _mask_folded_values(func)
            _split_off_tails(func, vlen)
            for w in _choose_widths(func, vlen):
                if w.parts is None:
                    _apply_width(w)
                else:
                    w = w._replace(lp=_split_into_parts(w, vlen))
                if not trips_overlap(w.lp):
                    _split_accumulators(w, vlen)
            _rewrite_scalar_transcendentals(func, loc)
            _remove_lane_loops(func)
            _remove_consumed_marks(func)
    return module


def _mask_stores_of_fewer_lanes(func, slots):
    """A store into a scratchpad argument's slot from a loop over fewer lanes than hold its row writes back, in the
    other lanes, what the slot has there: every lane runs the loop's body once the loop is gone."""
    from mlir.dialects import affine, arith
    from mlir.ir import DenseElementsAttr, InsertionPoint, IntegerAttr, IntegerType, VectorType
    for op in [o for o in walk(func.operation) if o.name in ("affine.vector_store", StridedStoreOp.OPERATION_NAME)]:
        slot, loop = slots.get(slot_of(op.operands[1])), op_of(op.parent)
        while loop is not None and not (loop.name == "affine.for" and LANE_LOOP in loop.attributes):
            loop = op_of(loop.parent)
        if slot is None or loop is None or trip_count(loop) >= min(slot.lanes, slot.columns):
            continue
        value, mem, *at = op.operands
        ty = VectorType(value.type)
        word = IntegerType.get_signless(elem_bits(ty.element_type))
        ids = VectorType.get(ty.shape, word)
        with InsertionPoint(loop):
            stored = arith.ConstantOp(ids, DenseElementsAttr.get_splat(
                ids, IntegerAttr.get(word, trip_count(loop)))).result
        with InsertionPoint(op):
            held = affine.AffineVectorLoadOp(ty, mem, at, op.attributes["map"]).result \
                if op.name == "affine.vector_store" else StridedLoadOp(
                    ty, mem, at, *(IntegerAttr(op.attributes[k]).value for k in ("stride", "count"))).result
            inside = arith.CmpIOp(arith.CmpIPredicate.ult, LaneIdOp(ids, slot.lanes).result, stored).result
            op.operands[0] = arith.SelectOp(inside, value, held).result


def _mask_folded_values(func):
    """A reduce loop's `select(mask, x, k)` under a mask all trips and elements share, k its init and k folded with k
    being k: x folded bare, and the mask applied once, to the loop's folded value; `select(mask, acc op x, acc)` too."""
    from mlir.ir import InsertionPoint, Operation
    for lp in [o for o in walk(func.operation) if o.name == "affine.for" and REDUCE_LOOP in o.attributes]:
        block = lp.regions[0].blocks[0]
        term = [o.operation for o in block.operations][-1]
        for i, acc in enumerate(list(block.arguments)[1:]):
            init = list(lp.operands)[-len(lp.results):][i]
            sel, bare, comb = _get_masked_fold(term, i, acc, init)
            made = None if sel is None else _get_shared_ops(sel.operands[0], block)
            wide = None if made is None else _get_folded(lp.results[i], comb)
            if wide is None:
                continue
            with InsertionPoint(next(o.operation for o in _get_ops_after(wide))):
                kept = Operation.create(
                    "arith.select", results=[wide.results[0].type],
                    operands=[_build_elements(made)[sel.operands[0]], wide.results[0], _build_element(init)],
                    loc=wide.location)
            for u in list(wide.results[0].uses):
                if op_of(u.owner) != kept:
                    u.owner.operands[u.operand_number] = kept.results[0]
            sel.results[0].replace_all_uses_with(bare)
            sel.erase()
            _erase_unread(made, lp)


def _get_masked_fold(term, i, acc, init):
    """(the select, what it is without its mask, the combiner) of the value `term` yields i-th, where a masked-off row
    keeps `init`; Nones for any other."""
    y = producer(term.operands[i])
    if y is None:
        return None, None, None
    if y.name == "arith.select" and y.operands[2] == acc:
        comb, sel, bare = producer(y.operands[1]), y, y.operands[1]
    else:
        comb = y
        k = next((j for j in (0, 1) if len(comb.operands) == 2 and comb.operands[1 - j] == acc), None)
        sel = None if k is None else producer(comb.operands[k])
        if sel is None or sel.name != "arith.select" or not _is_same_splat(sel.operands[2], init):
            return None, None, None
        bare = sel.operands[1]
    if (comb is None or comb.name not in REDUCE_KIND or acc not in list(comb.operands)
            or len(list(sel.results[0].uses)) != 1 or not _folds_to_itself(comb.name, init)):
        return None, None, None
    return sel, bare, comb


def _get_folded(result, comb):
    """The vector<1> broadcast of loop `result` folded by one reduction of `comb`'s kind, else None."""
    reds = [op_of(u.owner) for u in result.uses]
    if len(reds) != 1 or reds[0].name != "vector.reduction" or len(reds[0].operands) != 1:
        return None
    kinds = sorted({k.lower() for k in REDUCE_KIND.values()})
    if enum_of(reds[0].attributes["kind"], "#vector.kind<%s>", kinds) != REDUCE_KIND[comb.name].lower():
        return None
    users = [op_of(u.owner) for u in reds[0].results[0].uses]
    if len(users) != 1 or users[0].name != "vector.broadcast" or get_vector(users[0].results[0])[0] != 1:
        return None
    return users[0]


def _folds_to_itself(combiner, v):
    """Whether splat constant `v` combined with itself is `v`: any for a max, min, and, or; a zero summed, a one
    multiplied."""
    if not _is_same_splat(v, v):
        return False
    kind = REDUCE_KIND[combiner].lower()
    return _idempotent_kind(kind) or _splat_value(v) == {"add": 0, "xor": 0, "mul": 1}.get(kind)


def _is_same_splat(a, b):
    """Whether `a` and `b` are vector constants of one value, the same bits."""
    p, q = producer(a), producer(b)
    if any(d is None or d.name != "arith.constant" or get_vector(d.results[0]) is None or not _is_splat(d)
           for d in (p, q)):
        return False
    return p.attributes["value"] == q.attributes["value"]


def _splat_value(v):
    """The one value of the splat constant `v`, as a python number."""
    from mlir.ir import DenseElementsAttr
    got = DenseElementsAttr(producer(v).attributes["value"]).get_splat_value()
    return getattr(got, "value", got)


def _build_elements(made):
    """`made` (_get_shared_ops) computed on one element at the insertion point: {its value: the vector<1> of it}."""
    from mlir.ir import Operation, VectorType
    env = {}
    for o in made:
        v = o.results[0]
        env[v] = _build_element(v) if o.name in _SPLATS else Operation.create(
            o.name, results=[VectorType.get([1], VectorType(v.type).element_type)],
            operands=[env[x] for x in o.operands], attributes=attrs_of(o)).results[0]
    return env


def _build_element(v):
    """The splat `v` (_SPLATS) as a vector<1> at the insertion point."""
    from mlir.ir import DenseElementsAttr, Operation, VectorType
    from mlir.dialects import arith
    p, one = producer(v), VectorType.get([1], VectorType(v.type).element_type)
    if p.name == "arith.constant":
        return arith.ConstantOp(one, DenseElementsAttr.get_splat(
            one, DenseElementsAttr(p.attributes["value"]).get_splat_value())).result
    return Operation.create("vector.broadcast", results=[one], operands=[p.operands[0]]).results[0]


def _erase_unread(made, lp):
    """The ops of `made` in loop `lp` that nothing reads any more, erased."""
    for o in reversed(made):
        if op_of(o).parent == lp and not list(o.results[0].uses):
            o.erase()


_SPLATS = ("arith.constant", "vector.broadcast")


def _get_ops_after(op):
    """The operations of `op`'s block after it, in order."""
    ops = list(op.block.operations)
    return ops[next(i for i, o in enumerate(ops) if o.operation == op) + 1:]


def _get_shared_ops(v, block):
    """The ops that make the vector `v` of `block`, defs first, when all of its elements and all of the loop's trips
    are one value: splats of what the loop does not change, lane numbers and elementwise arithmetic on them; else None."""
    from ....dialect.pytorchsim import LaneIdOp
    p = producer(v)
    if p is None or len(p.results) != 1 or get_vector(v) is None:
        return None
    if p.name == "arith.constant":
        return [p] if _is_splat(p) else None
    if p.name == "vector.broadcast":
        src = p.operands[0]
        inside = src in list(block.arguments) or (producer(src) is not None and producer(src).block == block)
        return None if inside or get_vector(src) else [p]
    if p.name == LaneIdOp.OPERATION_NAME:
        return [p]
    if not p.name.startswith("arith."):
        return None
    out = []
    for x in p.operands:
        got = _get_shared_ops(x, block)
        if got is None:
            return None
        out += [o for o in got if o not in out]
    return out + [p]


def _is_splat(constant):
    """Whether a vector constant holds one value."""
    from mlir.ir import DenseElementsAttr
    return DenseElementsAttr(constant.attributes["value"]).is_splat


def _from_scalars(v):
    """Whether `v` is made by a pure op from no vector (a constant, a step, a scalar's broadcast)."""
    from mlir.ir import VectorType
    from ....dialect.pytorchsim import is_memory_effect_free
    p = producer(v)
    return (p is not None and is_memory_effect_free(p)
            and not any(isinstance(x.type, VectorType) for x in p.operands))


def _split_off_tails(func, vlen):
    """The elements past the last whole trip of each marked loop that goes by registers in parts but for them (_get_parts),
    and carries nothing, are a loop of their own behind it."""
    from mlir.ir import InsertionPoint, IntegerAttr
    for lp in [o for o in walk(func.operation) if o.name == "affine.for" and VECTOR_LOOP in o.attributes]:
        step = IntegerAttr(lp.attributes["step"]).value
        trip = None if len(lp.results) else _get_parts(lp, step, vlen)
        whole = step - step % trip[0] if trip else 0
        if whole in (0, step):
            continue
        rest = lp.clone(InsertionPoint(lp)).operation
        rest.move_after(lp)
        for part, first, end in ((lp, 0, whole), (rest, whole, step)):
            set_bounds(part, first, end, end - first)
            _rewrite_crossers(part, _apply_width_to_body(part, step, lambda _: end - first), step,
                              lambda _: end - first)


def _choose_widths(func, vlen):
    """Each marked loop's width: as many elements a trip as a register holds of its widest value but those
    _from_scalars, a width dividing its step when one makes no more trips, else the remainder one tail trip
    (_apply_width). A loop that converts between bf16 and f32, or narrows integers, goes by the narrowest a register
    holds of those, its wider values in parts (_get_parts)."""
    from mlir.ir import IntegerAttr
    widths = []
    for lp in [o for o in walk(func.operation)
               if o.name == "affine.for" and VECTOR_LOOP in o.attributes]:
        body = lp.regions[0].blocks[0]
        step = IntegerAttr(lp.attributes["step"]).value
        widest = _get_widest_bits(body, step, free=_from_scalars) or _get_widest_bits(body, step)
        if not widest:
            continue
        trip = _get_parts(lp, step, vlen)
        if trip is not None and step % trip[0] == 0:
            widths.append(_Width(lp, step, *trip))
            continue
        cap = max(1, vlen // widest)
        v = max(d for d in range(1, min(step, cap) + 1) if step % d == 0)
        if -(-step // v) > -(-step // cap):
            v = cap
        widths.append(_Width(lp, step, v, step % v, None))
    return widths


def _get_parts(lp, step, vlen):
    """(the elements of a trip of `lp`, no tail, {each vector of `step` elements: the registers a trip of it takes}) where
    a cast of its body (register_parts.get_cast_bits) has a register whole on its narrower side, more on the other, and
    each op of the body, those of the loops in it among them, can be built a part at a time; else None, as where f32
    values take more than the two registers a cast makes of one of bf16, what they join being wider. The step is whole
    trips, or a remainder more (_split_off_tails)."""
    block = lp.regions[0].blocks[0]
    ops, accs = [o.operation for o in block.operations], list(block.arguments)[1:]
    inner = [o for o in walk(lp) if len(o.regions)]
    made = [o for o in walk(lp) if o.name != "affine.yield" and not len(o.regions)]
    narrow = [n for n in map(register_parts.get_cast_bits, made) if n]
    if not narrow or not all(
            o.name == "affine.for" and trip_count(o) is not None and VECTOR_LOOP not in o.attributes for o in inner):
        return None
    elements = vlen // min(narrow)
    carried = [_Tie("affine.for", vs, ()) for o in inner for vs in _get_carried(o)]
    values = {v: None for o in (*made, *carried, ops[-1]) for v in (*o.operands, *o.results) if _is_wide(v, step)}
    parts = register_parts.count_parts([*made, *carried], list(values), elements, vlen)
    casts = [sorted((o.operands[0], o.results[0]), key=lambda v: elem_bits(register_parts.get_element(v)))
             for o in made if register_parts.is_bf16_cast(o)]
    if (not any(register_parts.get_cast_bits(o) and parts.get(o.operands[0]) != parts.get(o.results[0]) for o in made)
            or not all(_is_built_in_parts(o, step) for o in made)
            or any(parts.get(f32, 1) not in (parts.get(bf16, 1), 2 * parts.get(bf16, 1)) for bf16, f32 in casts)):
        return None
    for acc, y in zip(accs, ops[-1].operands):
        whole = max(1, elements * elem_bits(get_vector(acc)[1]) // vlen)
        if not parts.get(acc) == parts.get(y) == whole or whole > 1 and not _folds_in_any_order(producer(y), acc):
            return None
    return elements, 0, parts


def _get_carried(loop):
    """(the initial value, the argument, the yielded value, the result) of each value `loop` carries."""
    block = loop.regions[0].blocks[0]
    accs = list(block.arguments)[1:]
    return list(zip(list(loop.operands)[len(loop.operands) - len(accs):], accs,
                    list(block.operations)[-1].operands, loop.results))


def _is_wide(v, step):
    got = get_vector(v)
    return got is not None and got[0] == step


def _is_built_in_parts(op, step):
    """Whether _split_into_parts builds `op`, of a loop of `step` elements: of index vectors, a step and the lane
    numbers alone, which index casts to 32 bits take."""
    from mlir.ir import IndexType
    from ....dialect.pytorchsim import LaneIdOp
    from .pytorchsim_tpu import MiscUnpackB11Op
    wide = [v for v in (*op.operands, *op.results) if _is_wide(v, step)]
    if not wide or op.name in ("affine.vector_load", "affine.vector_store", "vector.broadcast", "vector.step",
                               LaneIdOp.OPERATION_NAME, MiscUnpackB11Op.OPERATION_NAME):
        return op.name != "vector.broadcast" or not isinstance(get_vector(op.results[0])[1], IndexType)
    if op.name == "arith.constant":
        return _is_splat(op) and not isinstance(get_vector(op.results[0])[1], IndexType)
    if op.name in register_parts.INDEX_CASTS:
        return isinstance(get_vector(op.operands[0])[1], IndexType) and elem_bits(get_vector(op.results[0])[1]) == 32
    return is_elementwise(op.name) and not any(isinstance(get_vector(v)[1], IndexType) for v in wide)


def _folds_in_any_order(combiner, acc):
    """Whether `combiner`, what makes the next value of the accumulator `acc`, folds one value more into it by an op
    whose terms partial results can be made of (_split_accumulators)."""
    if combiner is None or combiner.name not in REDUCE_KIND or list(combiner.operands).count(acc) != 1:
        return False
    kind = REDUCE_KIND[combiner.name].lower()
    return _idempotent_kind(kind) or kind in ("add", "or", "xor")


def _split_into_parts(w, vlen):
    """`w`'s loop with each op of its body built a register part at a time (register_parts), an accumulator of more
    parts carried as as many partial results, combined after the loop, and by a loop in it as its parts; the new loop."""
    from mlir.dialects import affine, arith, vector
    from mlir.ir import DenseElementsAttr, InsertionPoint, VectorType
    from ....dialect.pytorchsim import LaneIdOp
    lp, elements = w.lp, w.v

    def width(elem):
        return min(elements, vlen // elem_bits(elem))
    _apply_width_to_enclosing_loops(lp, w.step, width)
    _rewrite_crossers(lp, [], w.step, width)
    block = lp.regions[0].blocks[0]
    accs, ops = list(block.arguments)[1:], [o.operation for o in block.operations]
    combiners = [producer(y) for y in ops[-1].operands]
    partial = []
    with InsertionPoint(lp), lp.location:
        for a, init, comb in zip(accs, list(lp.operands)[len(lp.operands) - len(accs):], combiners):
            partial.append(init)
            partial += [_get_first_partial(comb, init) for _ in range(1, w.parts[a])]
        new = affine.AffineForOp(0, w.step, elements, iter_args=partial, loc=lp.location)
    for name in (VECTOR_LOOP, REDUCE_LOOP):
        if name in lp.attributes:
            new.operation.attributes[name] = lp.attributes[name]
    # What a value of the old body is in the new one: a wide one its parts, any other one value.
    env, whole, outside = {}, {block.arguments[0]: new.induction_variable}, []
    carried = iter(new.inner_iter_args)
    for a in accs:
        env[a] = [next(carried) for _ in range(w.parts[a])]

    def clone(o, ip):
        c = o.clone(ip).operation
        for k, v in enumerate(list(c.operands)):
            if v in whole:
                c.operands[k] = whole[v]
        return c

    def parts_of(v):
        if v not in env:
            with InsertionPoint(new), lp.location:
                x = _build_uniform_at(v, elements // w.parts[v])
            if x is None:
                raise _Fatal(f"a vector<{w.step}> that is not uniform enters a loop cut to {elements}: {lp}")
            env[v] = [x] * w.parts[v]
            outside.append(v)
        return env[v]

    def flat(vs):
        return [x for v in vs for x in (parts_of(v) if v in w.parts else [whole.get(v, v)])]

    def build_loop(o, ip):
        inner = o.regions[0].blocks[0]
        with ip, o.location:
            made = affine.AffineForOp(*loop_bounds(o), iter_args=flat(init for init, *_ in _get_carried(o)))
        whole[inner.arguments[0]] = made.induction_variable
        args, results = iter(made.inner_iter_args), iter(made.results)
        for _, arg, _, result in _get_carried(o):
            for v, got in ((arg, args), (result, results)):
                if v in w.parts:
                    env[v] = [next(got) for _ in range(w.parts[v])]
                else:
                    whole[v] = next(got)
        *body, end = [x.operation for x in inner.operations]
        at = InsertionPoint(made.body)
        for x in body:
            build(x, at)
        with at, o.location:
            affine.AffineYieldOp(flat(end.operands))

    def build(o, ip):
        if o.name == "affine.for":
            build_loop(o, ip)
            return
        wide = next((v for v in (*o.results, *o.operands) if v in w.parts), None)
        if wide is None:
            whole.update(zip(o.results, clone(o, ip).results))
            return
        n = w.parts[wide]
        ty = VectorType.get([elements // n], register_parts.get_element(wide))
        with ip, lp.location:
            if o.name == "affine.vector_store":
                for k, x in enumerate(parts_of(wide)):
                    c = clone(o, ip)
                    c.operands[0] = x
                    _shift_access(c, k * ty.shape[0])
            elif o.name == "affine.vector_load":
                env[wide] = [clone(o, ip).results[0] for _ in range(n)]
                for k, x in enumerate(env[wide]):
                    x.set_type(ty)
                    _shift_access(op_of(x.owner), k * ty.shape[0])
            elif o.name == "vector.broadcast":
                env[wide] = [vector.BroadcastOp(ty, whole.get(o.operands[0], o.operands[0])).result] * n
            elif o.name == "vector.step":
                env[wide] = register_parts.build_steps(elements, n, ty.element_type)
            elif o.name == LaneIdOp.OPERATION_NAME:
                x = clone(o, ip).results[0]
                x.set_type(ty)
                env[wide] = [x] * n
            elif o.name == "arith.constant":
                value = DenseElementsAttr(o.attributes["value"]).get_splat_value()
                env[wide] = [arith.ConstantOp(ty, DenseElementsAttr.get_splat(ty, value)).result] * n
            else:
                env.update(zip(o.results, register_parts.build_in_parts(
                    o, [parts_of(v) for v in o.operands], n, elements, vlen)))
    ip = InsertionPoint(new.body)
    for o in ops[:-1]:
        build(o, ip)
    with ip, lp.location:
        affine.AffineYieldOp([x for y in ops[-1].operands for x in parts_of(y)])
    results = iter(new.results)
    with InsertionPoint(lp):
        for old, a, comb in zip(lp.results, accs, combiners):
            old.replace_all_uses_with(_combine(comb, [next(results) for _ in range(w.parts[a])]))
    lp.erase()
    _retire(outside)
    return new.operation


def _shift_access(access, elements):
    """The affine access `access` starting `elements` further along the last dim of its buffer."""
    from mlir.ir import AffineConstantExpr, AffineMap, AffineMapAttr
    m = AffineMapAttr(access.attributes["map"]).value
    last = m.results[-1] + AffineConstantExpr.get(elements)
    access.attributes["map"] = AffineMapAttr.get(AffineMap.get(m.n_dims, m.n_symbols, [*list(m.results)[:-1], last]))


def _get_first_partial(combiner, init):
    """What a partial result beside the one from `init` starts from, folded by `combiner`."""
    from mlir.dialects import arith
    from mlir.ir import VectorType
    kind, ty = REDUCE_KIND[combiner.name].lower(), VectorType(init.type)
    return init if _idempotent_kind(kind) else arith.ConstantOp(ty, _identity(kind, ty)).result


def _combine(combiner, values):
    """`values` folded into one by ops like `combiner`."""
    from mlir.ir import Operation
    got = values[0]
    for x in values[1:]:
        got = Operation.create(combiner.name, results=[got.type], operands=[got, x], attributes=attrs_of(combiner),
                               loc=combiner.location).results[0]
    return got


def _get_widest_bits(body, step, free=lambda v: False):
    """The bits of the widest element of the `step`-wide vectors `body`'s ops read and make, but those `free`."""
    widest = 0
    for inner in walk_ops(body):
        for val in list(inner.operation.operands) + list(inner.operation.results):
            got = get_vector(val)
            if got and got[0] == step and not free(val):
                widest = max(widest, elem_bits(got[1]))
    return widest


def _apply_width(w):
    """`w`'s loop walked at width v; a remainder walked by a copy of it after it, one trip at the
    remainder's width, which carries on the loop's partial sums in their first elements."""
    from mlir.ir import InsertionPoint
    if w.v == w.step:
        return

    def width(_):
        return w.v
    tail = w.lp.operation.clone(InsertionPoint(w.lp)).operation if w.tail else None
    start = _get_start(w.lp)
    set_bounds(w.lp, start, start + w.step - w.tail, w.v)
    _apply_width_to_enclosing_loops(w.lp, w.step, width)
    _rewrite_crossers(w.lp, _apply_width_to_body(w.lp, w.step, width), w.step, width)
    if tail is None:
        return
    tail.move_after(w.lp.operation)
    set_bounds(tail, start + w.step - w.tail, start + w.step, w.tail)
    _rewrite_crossers(tail, _apply_width_to_body(tail, w.step, lambda _: w.tail), w.step, lambda _: w.tail)
    _chain_tail(w.lp, tail, w.v, w.tail)


def _split_accumulators(w, vlen):
    """`w`'s reduce loop carries as many sets of its partial sums as the register file holds, its trips divide
    and span together at most the widest register group (GROUPS), set j folding every j-th chunk, their ops
    interleaved, combined after the loop by the loop's own combiners: the in-order core then overlaps one
    chunk's load -> combine chain with the next's, as it does within one group's registers."""
    from mlir.dialects import affine
    from mlir.ir import (AffineConstantExpr, AffineExpr, AffineMap, AffineMapAttr, IndexType, InsertionPoint,
                         Operation, VectorType)
    from ....contract.machine import VECTOR_REGISTERS
    lp = w.lp
    if REDUCE_LOOP not in lp.attributes or w.tail or w.v == w.step:
        return
    block = lp.regions[0].blocks[0]
    iv, accs = block.arguments[0], list(block.arguments)[1:]
    ops = [o.operation for o in block.operations]
    if not accs or any(len(o.regions) for o in ops):
        return
    combs = [producer(y) for y in ops[-1].operands]
    if not all(_folds_in_any_order(c, a) for c, a in zip(combs, accs)):
        return
    trips = w.step // w.v
    per = registers_live(ops[:-1], accs, vlen, free=_from_scalars)
    group = max(-(-VectorType(a.type).shape[0] * elem_bits(VectorType(a.type).element_type) // vlen) for a in accs)
    u = max(d for d in range(1, trips + 1)
            if trips % d == 0 and d * per <= VECTOR_REGISTERS and d * group <= GROUPS[-1])
    if u < 2:
        return
    inits = list(lp.operands)[-len(accs):]
    with InsertionPoint(lp):
        extra = [_get_first_partial(c, i) for _ in range(1, u) for i, c in zip(inits, combs)]
        new = affine.AffineForOp(0, w.step, w.v * u, iter_args=inits + extra, loc=lp.location)
    for name in (VECTOR_LOOP, REDUCE_LOOP):
        new.operation.attributes[name] = lp.attributes[name]
    sets = list(new.inner_iter_args)
    with InsertionPoint(new.body):
        envs = []
        for j in range(u):
            at = new.induction_variable if j == 0 else Operation.create(
                "affine.apply", results=[IndexType.get()], operands=[new.induction_variable],
                attributes={"map": AffineMapAttr.get(AffineMap.get(
                    1, 0, [AffineExpr.get_dim(0) + AffineConstantExpr.get(j * w.v)]))},
                loc=lp.location).results[0]
            envs.append(dict(zip([iv] + accs, [at] + sets[j * len(accs):(j + 1) * len(accs)])))
        for o in ops[:-1]:
            for env in envs:
                c = o.clone(InsertionPoint(new.body))
                for k, v in enumerate(c.operands):
                    if v in env:
                        c.operands[k] = env[v]
                env.update(zip(o.results, c.results))
        affine.AffineYieldOp([env[y] for env in envs for y in ops[-1].operands])
    with InsertionPoint(lp):
        got = [_combine(c, [new.results[j * len(accs) + k] for j in range(u)]) for k, c in enumerate(combs)]
    for old, made in zip(lp.results, got):
        old.replace_all_uses_with(made)
    lp.erase()


def _idempotent_kind(kind):
    """Whether folding a value in twice leaves the result as once: max, min, and, or."""
    return kind in ("and", "or") or kind.startswith(("max", "min"))


def _get_start(lp):
    """The constant the marked loop `lp` starts at."""
    from mlir.ir import AffineConstantExpr, AffineMapAttr
    return AffineConstantExpr(AffineMapAttr(lp.attributes["lowerBoundMap"]).value.results[0]).value


def set_bounds(lp, lo, hi, step):
    """`lp` walked from `lo` to `hi` by `step`."""
    from mlir.ir import AffineMap, AffineMapAttr, IntegerAttr
    lp.attributes["lowerBoundMap"] = AffineMapAttr.get(AffineMap.get_constant(lo))
    lp.attributes["upperBoundMap"] = AffineMapAttr.get(AffineMap.get_constant(hi))
    lp.attributes["step"] = IntegerAttr.get(lp.attributes["step"].type, step)


def _chain_tail(lp, tail, v, r):
    """Each partial `lp` carries out: its first r elements seed `tail`, and `tail`'s result put back
    over them is what `lp`'s readers read, by same-typed shuffles (a shufflevector each, not per element)."""
    from mlir.ir import InsertionPoint
    for i, res in enumerate(lp.results):
        uses = [(u.owner, u.operand_number) for u in res.uses]
        elem = get_vector(res)[1]
        with InsertionPoint(tail):
            seed = build_slice(res, 0, r, elem, tail.location)
        old = tail.operands[i]
        tail.operands[i] = seed
        _retire([old])
        with InsertionPoint(tail):
            wide = build_shuffle(tail.results[i], elem, list(range(r)) + [0] * (v - r),
                                  tail.location)
            back = build_two_shuffle(wide, res, elem, list(range(r)) + list(range(v + r, 2 * v)),
                                      tail.location)
        op_of(back.owner).move_after(tail)
        op_of(wide.owner).move_after(tail)
        for owner, k in uses:
            owner.operands[k] = back


def _set_vector_width(vals, step, width):
    """Sets the type of each vector of `step` elements in `vals` to `width(its element type)` elements, a constant's
    value with it."""
    from mlir.ir import DenseElementsAttr, VectorType
    for val in vals:
        got = get_vector(val)
        if got and got[0] == step:
            ty, made = VectorType.get([width(got[1])], got[1]), producer(val)
            if name_of(made) == "arith.constant":
                if not _is_splat(made):
                    raise _Fatal(f"a constant of {step} values in a loop cut to {width(got[1])}: {made}")
                value = DenseElementsAttr(made.attributes["value"]).get_splat_value()
                made.attributes["value"] = DenseElementsAttr.get_splat(ty, value)
            val.set_type(ty)


def narrow_vectors(lp, step, v):
    """Every vector<`step`> in `lp` a vector<`v`>, one from outside it made again at that width."""
    _rewrite_crossers(lp, _apply_width_to_body(lp, step, lambda _: v), step, lambda _: v)


def _apply_width_to_enclosing_loops(lp, step, width):
    """Sets to `width` the width of the accumulators the loops enclosing `lp` carry, and of their initial values."""
    first, around = None, op_of(lp.parent)
    while name_of(around) == "affine.for" and len(around.results):
        _set_vector_width(list(around.regions[0].blocks[0].arguments) + list(around.results), step, width)
        first, around = around, op_of(around.parent)
    if first is not None:
        _rewrite_crossers(first, [], step, width)


def _apply_width_to_body(lp, step, width):
    under = walk(lp)
    for inner in under:
        if LANE_SPLAT not in inner.attributes:
            _set_vector_width(inner.results, step, width)
    for owner in [lp] + under:
        for region in owner.regions:
            for blk in region.blocks:
                _set_vector_width(blk.arguments, step, width)
    _set_vector_width(lp.results, step, width)
    return under


def _rewrite_crossers(lp, under, step, width):
    from mlir.ir import InsertionPoint
    inside = set(under)
    made = {}
    for op in [lp] + under:
        for i, val in enumerate(op.operands):
            got = get_vector(val)
            if not got or got[0] != step or width(got[1]) == step or op_of(val.owner) in inside:
                continue
            key = (val, got[1])
            if key not in made:
                with InsertionPoint(lp):
                    made[key] = _build_uniform_at(val, width(got[1]))
                if made[key] is None:
                    raise _Fatal(f"a vector<{step}> that is not uniform enters a loop cut "
                                 f"to {width(got[1])}: {op}")
            op.operands[i] = made[key]
    _retire([val for val, _ in made])


_IDENTITY = {"add": (-0.0, 0), "maxnumf": (float("nan"), None), "minnumf": (float("nan"), None),
             "maxsi": (None, "smin"), "minsi": (None, "smax"), "maxui": (None, 0),
             "minui": (None, -1), "and": (None, -1), "or": (None, 0), "xor": (None, 0)}


def _identity(kind, vt):
    from mlir.ir import DenseElementsAttr, FloatAttr, IntegerAttr, IntegerType
    elem = vt.element_type
    f, i = _IDENTITY[kind]
    if not isinstance(elem, IntegerType):
        return DenseElementsAttr.get_splat(vt, FloatAttr.get(elem, f))
    w = elem.width
    i = {"smin": -(1 << (w - 1)), "smax": (1 << (w - 1)) - 1}.get(i, i)
    return DenseElementsAttr.get_splat(vt, IntegerAttr.get(elem, i))


def _rewrite_scalar_transcendentals(func, loc):
    from mlir.ir import InsertionPoint, Operation, VectorType
    seeds = [o for o in walk(func.operation) if _is_scalar_transcendental(o)]
    if not seeds:
        return
    must, sinks, back = _find_chain_to_move(seeds)
    twinned = _find_ops_to_twin(must)
    twin = _build_scalar_twins(func, twinned, loc)
    for owner, i, v in back:
        with InsertionPoint(op_of(owner.parent) if _is_in_scalar_body(owner) else owner):
            owner.operands[i] = _build_scalar_out_of_lanes(func, twin[v], loc)
    for b in sinks:
        src, want = twin[b.operands[0]], b.results[0].type
        wide = src
        if want != src.type:
            with InsertionPoint(b):
                one = _build_element0(src, VectorType(src.type).element_type, loc)
                wide = Operation.create("vector.broadcast", results=[want], operands=[one],
                                        loc=loc).results[0]
        b.results[0].replace_all_uses_with(wide)
        b.erase()
    dropped = []
    for op in reversed([o for o in walk(func.operation) if o in twinned]):
        if not any(True for _ in op.results[0].uses):
            dropped.extend(o for o in op.operands if op_of(o.owner) not in twinned)
            op.erase()
    _retire(dropped)
    left = [o for o in walk(func.operation) if _is_scalar_transcendental(o)]
    if left:
        raise _Fatal(f"a scalar transcendental survived reissue: {left[0]}")


def _is_scalar_transcendental(op):
    """A scalar float math op the base ISA has no instruction for: only a vector unit, or an
    expansion over vectors, can compute it. One in a region that a later pass widens is not: a reduction's combiner
    (tpu-lower-reduction), a fused dot's body (tpu-lower-dot)."""
    return (op.name in STANDARD and STANDARD[op.name] in FUNCTIONS and len(op.results) == 1
            and not is_shaped(op.results[0]) and _is_float(op.results[0])
            and not _is_in_scalar_body(op))


def _is_in_scalar_body(op):
    """Whether `op` is in the body of a reduction or a fused dot, which their own lowerings widen."""
    return name_of(op_of(op.parent)) in ("pytorchsim.reduction", FUSED_DOT_OP)


def _find_chain_to_move(seeds):
    must, work, sinks, back = set(), [o.results[0] for o in seeds], [], []
    while work:
        v = work.pop()
        if v in must:
            continue
        must.add(v)
        for use in v.uses:
            owner = op_of(use.owner)
            if _is_scalar_elementwise(owner):
                work.append(owner.results[0])
            elif name_of(owner) == "vector.broadcast":
                sinks.append(owner)
            elif _is_float(v):
                back.append((owner, use.operand_number, v))
            else:
                raise _Fatal(f"a scalar transcendental feeds '{name_of(owner)}', which "
                             f"wants a non-float scalar back out of the lanes: {owner}")
    return must, sinks, back


def _is_scalar_elementwise(op):
    return (is_elementwise(op.name) and op.name != "arith.constant"
            and len(op.results) == 1 and not is_shaped(op.results[0])
            and not any(is_shaped(o) for o in op.operands) and not _is_in_scalar_body(op))


def _is_float(v):
    got = get_vector(v)
    return str(got[1] if got else v.type) in ("f16", "bf16", "f32", "f64")


def _find_ops_to_twin(must):
    twinned, frontier = set(), [op_of(v.owner) for v in must]
    while frontier:
        op = frontier.pop()
        if op in twinned:
            continue
        twinned.add(op)
        for o in op.operands:
            d = op_of(o.owner)
            if name_of(d) is not None and _is_scalar_elementwise(d):
                frontier.append(d)
    return twinned


def _build_scalar_twins(func, twinned, loc):
    """Each op of `twinned` reissued on vector<1>, its scalar operands broadcast: a vector
    register is what a transcendental with no base-ISA instruction needs, and one element is one."""
    from mlir.ir import InsertionPoint, Operation, VectorType
    twin = {}
    for op in walk(func.operation):
        if op not in twinned:
            continue
        with InsertionPoint(op):
            ops = [twin[o] if o in twin else _build_uniform_at(o, 1, loc)
                   for o in op.operands]
            for o, t in zip(op.operands, ops):
                twin[o] = t
            new = Operation.create(op.name, results=[VectorType.get([1], op.results[0].type)],
                                   operands=ops, attributes=dict(op.attributes.items()), loc=loc)
        twin[op.results[0]] = new.results[0]
    return twin


def _build_scalar_out_of_lanes(func, wide, loc):
    from mlir.ir import AffineMap, AffineMapAttr, IndexType, VectorType
    from mlir.dialects import affine, arith, memref
    elem = VectorType(wide.type).element_type
    buf = build_a_scratchpad_alloc(func, [1], elem)
    one = _build_element0(wide, elem, loc)
    zero = arith.ConstantOp(IndexType.get(), 0).result
    affine.AffineVectorStoreOp(one, buf, [zero], AffineMapAttr.get(AffineMap.get_identity(1)))
    return memref.LoadOp(buf, [zero]).result


def _remove_lane_loops(func):
    """Unwrap each loop over the active lanes that pytorchsim-vectorize put around a nest: a vector op already
    runs in every lane at once, so the loop names the lanes and is no code."""
    for f in reversed([o for o in walk(func.operation)
                       if o.name == "affine.for" and LANE_LOOP in o.attributes]):
        for inner in list(f.regions[0].blocks[0].operations)[:-1]:
            inner.operation.move_before(f)
        f.erase()


def _remove_consumed_marks(func):
    for op in walk(func.operation):
        for mark in (VECTOR_LOOP, REDUCE_LOOP, LANE_SPLAT):
            if mark in op.attributes:
                del op.attributes[mark]


def _build_element0(val, elem, loc):
    """Register element 0 of `val` as a vector<1>: a position in the register, which every lane
    holds its own of, not machine lane 0."""
    return build_slice(val, 0, 1, elem, loc)


def _retire(vals):
    """Erase the producer of each of `vals` that nothing reads any more and that only names a
    value -- a constant or a broadcast -- and so on up through that producer's operands."""
    todo = list(vals)
    while todo:
        v = todo.pop()
        d = op_of(v.owner)
        if (name_of(d) not in ("arith.constant", "vector.broadcast")
                or any(True for _ in v.uses)):
            continue
        todo = [t for t in todo if t != v] + list(d.operands)
        d.erase()


def _build_uniform_at(val, width, loc=None):
    from mlir.ir import DenseElementsAttr, InsertionPoint, Operation, VectorType
    from mlir.dialects import arith
    got = get_vector(val)
    vt = VectorType.get([width], got[1] if got else val.type)
    d = op_of(val.owner)
    name = name_of(d)
    if name == "arith.constant":
        value = d.attributes["value"]
        if got:
            dense = DenseElementsAttr(value)
            if not dense.is_splat:
                return None
            value = dense.get_splat_value()
        with InsertionPoint(d):
            return arith.ConstantOp(vt, DenseElementsAttr.get_splat(vt, value)).result
    if got and name != "vector.broadcast":
        return None
    return Operation.create("vector.broadcast", results=[vt],
                            operands=[d.operands[0] if got else val], loc=loc).results[0]
