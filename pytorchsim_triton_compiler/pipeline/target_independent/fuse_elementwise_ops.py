"""pytorchsim-fuse-elementwise-ops: collapse the elementwise linalg chain into one op after the layouts are
decided; a cast, a copy or a broadcast is re-made at each reader, an op only a reduce reads goes into the
reduce's body, and two reduces of one tile are one walk, so no made tile is written to the scratchpad and read
back and no tile is read twice for a reduce."""

from ...support.bank_layout import is_uniform_shape
from ...support.ir_utils import (
    CASTS, funcs, indexing_maps, int_array, lanes_of_module, name_of, op_of, parallel_iterator, rank_of,
    reassoc_groups, walk)
from ...support.math_ops import EXTREMES

FENCE = "pytorchsim.fusion_fence"

FORBIDS = (FENCE,)

_ARRAY_OPS = ("pytorchsim.dot",)

_RESHAPES = ("tensor.collapse_shape", "tensor.expand_shape", "tensor.reshape")


def run(module, **_opts):
    """The table of contents: fence, let upstream fuse, unfence, lower what fusion left."""
    from mlir.ir import Location
    from mlir.passmanager import PassManager

    with Location.unknown():
        for f in funcs(module):
            _rewrite_broadcasts_to_generics(f.operation)
            _rewrite_array_fences(f.operation)
            _rewrite_reshape_fences(f.operation)
            _rewrite_casts_into_readers(f.operation)
            PassManager.parse("func.func(linalg-fuse-elementwise-ops)").run(f.operation)
            _erase_fences(f.operation)
            _rewrite_casts_behind_views(f.operation)
            _rewrite_loop_partials_into_rows(module, f.operation)
            _rewrite_producers_into_reduces(module, f.operation)
            _rewrite_sibling_reduces(f.operation)
            _rewrite_readers_into_producers(f.operation)
            _rewrite_index_makers_into_readers(f.operation)
    _clean_up(module)
    return module


def _rewrite_reshapes_past_readers(func):
    """An elementwise walk over a dot's result expanded to more axes walks the dot's own axes, and what it makes is
    expanded instead: the dot's results are then read as the dot leaves them, so the walk can run at its pops."""
    for g in [o for o in walk(func) if name_of(o) == "linalg.generic"]:
        for v in list(g.operands)[:-len(g.results)]:
            x = op_of(getattr(v, "owner", None))
            if (name_of(x) == "tensor.expand_shape"
                    and name_of(op_of(getattr(x.operands[0], "owner", None))) in _ARRAY_OPS):
                if _reshape_past_reader(g, v, reassoc_groups(x)):
                    break


def _reshape_past_reader(g, v, groups):
    """`g`, which reads the expanded `v` element for element, over `v`'s axes before the expansion (`groups`), its
    results expanded; False when a map takes part of a group or the body reads an index."""
    from mlir.dialects import tensor
    from mlir.ir import AffineDimExpr, AffineMap, ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, RankedTensorType
    maps, rank = indexing_maps(g), rank_of(v)
    axes = [e.position if isinstance(e, AffineDimExpr) else None
            for e in next(m for x, m in zip(g.operands, maps) if x == v).results]
    if sorted(a for a in axes if a is not None) != list(range(rank)) \
            or len(list(ArrayAttr(g.attributes["iterator_types"]))) != rank \
            or any(t != parallel_iterator() for t in ArrayAttr(g.attributes["iterator_types"])) \
            or any(name_of(o) == "linalg.index" for o in walk(g)) or len(list(v.uses)) != 1:
        return False
    taken = [_groups_taken(m, [[axes[a] for a in r] for r in groups]) for m in maps]
    n_in = len(g.operands) - len(g.results)
    if None in taken or any(t != list(range(len(groups))) for t in taken[n_in:]):
        return False
    i64 = IntegerType.get_signless(64)

    def collapsed(x, t):
        shape, at, re = RankedTensorType(x.type).shape, 0, []
        for k in t:
            re.append(list(range(at, at + len(groups[k]))))
            at += len(groups[k])
        if all(len(r) == 1 for r in re):
            return x
        dims = []
        for r in re:
            n = 1
            for d in r:
                n *= shape[d]
            dims.append(n)
        ty = RankedTensorType.get(dims, RankedTensorType(x.type).element_type)
        if name_of(op_of(getattr(x, "owner", None))) == "tensor.empty":
            return tensor.EmptyOp(dims, ty.element_type).result
        attr = ArrayAttr.get([ArrayAttr.get([IntegerAttr.get(i64, d) for d in r]) for r in re])
        return tensor.CollapseShapeOp(ty, x, attr).result

    with InsertionPoint(g):
        ins = [op_of(v.owner).operands[0] if x == v else collapsed(x, t) for x, t in zip(g.operands[:n_in], taken)]
        outs = [collapsed(x, t) for x, t in zip(g.operands[n_in:], taken[n_in:])]
        new_maps = [AffineMap.get(len(groups), 0, [AffineDimExpr.get(k) for k in t]) for t in taken]
        new, blk = _generic(ins, outs, new_maps, [parallel_iterator()] * len(groups), g.location)
        old = g.regions[0].blocks[0]
        with InsertionPoint(blk):
            from mlir.dialects import linalg
            linalg.YieldOp(_inline_body(old, dict(zip(old.arguments, blk.arguments))))
        attr = ArrayAttr.get([ArrayAttr.get([IntegerAttr.get(i64, d) for d in r]) for r in groups])
        for a, b in zip(g.results, new.results):
            shape = list(RankedTensorType(a.type).shape)
            a.replace_all_uses_with(tensor.ExpandShapeOp(a.type, b, attr, [], shape).result)
    op_of(g).erase()
    return True


def _groups_taken(m, groups):
    """The groups of axes the map `m` takes, each whole and in order, or None."""
    from mlir.ir import AffineDimExpr
    at = [e.position if isinstance(e, AffineDimExpr) else None for e in m.results]
    out = []
    while at:
        k = next((k for k, g in enumerate(groups) if at[:len(g)] == g), None)
        if k is None:
            return None
        out.append(k)
        at = at[len(groups[k]):]
    return out


def _rewrite_broadcasts_to_generics(func):
    from mlir.dialects import linalg
    from mlir.ir import (
        AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, Operation,
        RankedTensorType)
    for op in [o for o in walk(func) if name_of(o) == "linalg.broadcast"]:
        src, init = op.operands[0], op.operands[1]
        rank = rank_of(init)
        added = set(int_array(op.attributes["dimensions"]))
        kept = [AffineDimExpr.get(d) for d in range(rank) if d not in added]
        with InsertionPoint(op_of(op)):
            gen = Operation.create(
                "linalg.generic", results=[init.type], operands=[src, init],
                attributes={"indexing_maps": ArrayAttr.get([
                                AffineMapAttr.get(AffineMap.get(rank, 0, kept)),
                                AffineMapAttr.get(AffineMap.get_identity(rank))]),
                            "iterator_types": ArrayAttr.get([parallel_iterator()] * rank),
                            "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])},
                regions=1)
        blk = gen.regions[0].blocks.append(RankedTensorType(src.type).element_type,
                                           RankedTensorType(init.type).element_type)
        with InsertionPoint(blk):
            linalg.YieldOp([blk.arguments[0]])
        op.results[0].replace_all_uses_with(gen.results[0])
        op_of(op).erase()


_COMBINERS = {"arith.addf": 0.0, "arith.addi": 0, "arith.maxnumf": float("-inf"), "arith.minnumf": float("inf"),
              EXTREMES["arith.maximumf"]: float("-inf"), EXTREMES["arith.minimumf"]: float("inf")}


def _rewrite_loop_partials_into_rows(module, func, trimmed=False):
    """A loop that carries a tile of partials (`acc = combine(acc, v)` an element, each trip) and after it reduces one
    dim, of the tile or an expand_shape of it, unit dims aside, carries the reduce's result instead, a trip reducing its
    chunk into it, where both ops are one from its identity (a mask combines it where off); one over the lanes too."""
    for loop in [o for o in walk(func) if name_of(o) == "scf.for"]:
        _loop_partials_into_rows(module, loop, trimmed)
        for i in range(len(loop.results)):
            _lane_reduce_into_loop(loop, i)


def _lane_reduce_into_loop(loop, i):
    """A reduce over the lanes of result `i` of `loop`, partials each trip combines into by the reduce's own op from its
    identity, done in each trip as XLA's ReduceEmitter does in each window: the trip's partials start from the identity
    and the loop carries what they reduce to."""
    from mlir.ir import InsertionPoint
    body = loop.regions[0].blocks[0]
    carry, res = body.arguments[1 + i], loop.results[i]
    yields = [x.operation for x in body.operations][-1]
    if len(list(carry.uses)) != 1 or len(list(res.uses)) != 1:
        return
    use = next(iter(carry.uses))
    gen, k, red = op_of(use.owner), use.operand_number, op_of(next(iter(res.uses)).owner)
    if name_of(red) != "linalg.reduce" or len(red.operands) != 2 or red.operands[0] != res or not folds_lanes(red) \
            or name_of(gen) != "linalg.generic" or gen.block != body or len(gen.results) != 1 \
            or yields.operands[i] != gen.results[0] or len(list(gen.results[0].uses)) != 1:
        return
    combine = [o.operation.name for o in red.regions[0].blocks[0].operations][:-1]
    fill, start = producer_op(loop.operands[3 + i]), producer_op(red.operands[1])
    if len(combine) != 1 or combine[0] not in _COMBINERS or name_of(fill) != "linalg.fill" \
            or _const_number(fill.operands[0]) != _COMBINERS[combine[0]] or name_of(start) != "linalg.fill" \
            or not _is_empty(fill.operands[1]) or not _is_empty(start.operands[1]) \
            or not _dominates(start.operands[0], loop):
        return
    found = _accumulation(gen, k, combine[0])
    if found is None:
        return
    with InsertionPoint(loop):
        made = op_of(start.operands[1].owner).clone()
        into = start.clone()
    into.operands[1] = made.results[0]
    loop.operands[3 + i] = into.results[0]
    with InsertionPoint(gen):
        made = op_of(fill.operands[1].owner).clone()
        if _reduces_a_dim(gen):
            seed = fill.clone()
            seed.operands[0], seed.operands[1] = _identity(combine[0], fill.operands[0].type), made.results[0]
            made = seed
    gen.operands[k] = made.results[0]
    if made.name == "tensor.empty":
        _drop_accumulator(gen.regions[0].blocks[0].arguments[k], *found)
    carry.set_type(red.results[0].type)
    res.set_type(red.results[0].type)
    with InsertionPoint(yields):
        each = red.clone()
    each.operands[0], each.operands[1] = gen.results[0], carry
    yields.operands[i] = each.results[0]
    red.results[0].replace_all_uses_with(res)
    red.erase()
    for dead in (start, fill):
        if not list(dead.results[0].uses):
            dead.erase()


def _identity(combine, ty):
    """The value `combine` leaves any other of type `ty` unchanged with: of a float sum -0.0, which a fold drops."""
    from mlir.dialects import arith
    from mlir.ir import FloatAttr, FloatType, IntegerAttr
    value = -0.0 if combine == "arith.addf" else _COMBINERS[combine]
    return arith.ConstantOp(ty, (FloatAttr if isinstance(ty, FloatType) else IntegerAttr).get(ty, value)).result


def _accumulation(gen, k, combine):
    """(the op `combine` that alone combines what generic `gen` takes at operand `k` with a value made without it, the
    select that keeps what it takes where a mask is off, or None) where `gen` yields that at each index; else None."""
    from mlir.ir import AffineMapAttr, ArrayAttr
    maps = [AffineMapAttr(m).value for m in ArrayAttr(gen.attributes["indexing_maps"])]
    args, out = list(gen.regions[0].blocks[0].arguments), len(gen.operands) - 1
    if maps[k] != maps[out] or k != out and list(args[out].uses):
        return None
    acc, last = args[k], [x.operation for x in gen.regions[0].blocks[0].operations][-1]
    comb, keep = producer_op(last.operands[0]), None
    if name_of(comb) == "arith.select" and comb.operands[2] == acc and len(list(comb.results[0].uses)) == 1:
        comb, keep = producer_op(comb.operands[1]), comb
    if name_of(comb) != combine or len(list(comb.results[0].uses)) != 1 or acc not in list(comb.operands) \
            or len(list(acc.uses)) != (2 if keep else 1):
        return None
    return comb, keep


def _drop_accumulator(acc, comb, keep):
    """The value `comb` combines with `acc` in its place, the identity of `comb` where the mask of `keep` is off."""
    from mlir.ir import InsertionPoint
    x = comb.operands[1] if comb.operands[0] == acc else comb.operands[0]
    if keep is not None:
        with InsertionPoint(keep):
            masked = _where_on(keep.operands[0], x, _COMBINERS[comb.name])
        keep.results[0].replace_all_uses_with(masked)
        keep.erase()
    else:
        comb.results[0].replace_all_uses_with(x)
    comb.erase()


def _reduces_a_dim(gen):
    """Whether generic `gen` reduces a dim longer than one."""
    from mlir.ir import AffineDimExpr, AffineMapAttr, ArrayAttr, RankedTensorType
    iters = list(ArrayAttr(gen.attributes["iterator_types"]))
    return any(isinstance(e, AffineDimExpr) and iters[e.position] != parallel_iterator() and n != 1
               for v, m in zip(gen.operands, ArrayAttr(gen.attributes["indexing_maps"]))
               for n, e in zip(RankedTensorType(v.type).shape, AffineMapAttr(m).value.results))


def _loop_partials_into_rows(module, loop, trimmed):
    from mlir.ir import (
        AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Attribute, DenseI32ArrayAttr, InsertionPoint,
        IntegerAttr, Operation, RankedTensorType)
    body = loop.regions[0].blocks[0]
    n_iv = 1
    inits = list(loop.operands[3:])
    yields = [x.operation for x in body.operations][-1]
    for i, (init, res) in enumerate(zip(inits, loop.results)):
        carry = body.arguments[n_iv + i]
        if len(list(carry.uses)) != 1 or len(list(res.uses)) != 1:
            continue
        units = _unit_reshapes(carry, yields.operands[i], res)
        seen, after = (units[2].results[0], units[0].results[0]) if units else (carry, res)
        gen = _with_its_masks(lambda: op_of(next(iter(seen.uses)).owner))
        uses = list(seen.uses)
        red, view = op_of(next(iter(after.uses)).owner), None
        if name_of(red) == "tensor.expand_shape" and len(list(red.results[0].uses)) == 1:
            red, view = op_of(next(iter(red.results[0].uses)).owner), red
        fill = op_of(getattr(init, "owner", None))
        if name_of(gen) != "linalg.generic" or name_of(red) != "linalg.reduce" \
                or name_of(fill) != "linalg.fill" or gen.results[0] != (
                    units[1].operands[0] if units else yields.operands[i]):
            continue
        if len(gen.results) != 1 or len(red.operands) != 2 or len(list(gen.results[0].uses)) != 1:
            continue
        rank, wide = rank_of(seen), rank_of(red.operands[0])
        dims, shape = list(int_array(red.attributes["dimensions"])), list(RankedTensorType(red.operands[0].type).shape)
        if len(dims) != 1 or folds_lanes(red) or view and any(n < 0 for n in shape):
            continue
        maps = [AffineMapAttr(m).value for m in ArrayAttr(gen.attributes["indexing_maps"])]
        n_in = len(gen.operands) - 1
        k = uses[0].operand_number
        if k >= n_in or maps[k] != maps[n_in] or not maps[k].is_permutation or any(
                t != parallel_iterator() for t in ArrayAttr(gen.attributes["iterator_types"])):
            continue
        groups = reassoc_groups(view) if view else [[d] for d in range(rank)]
        axis_of = {AffineDimExpr(e).position: a for a, e in enumerate(maps[k].results)}
        by_dim = [groups[axis_of[d]] for d in range(rank)]
        gbody, rbody = gen.regions[0].blocks[0], red.regions[0].blocks[0]
        gsteps = [x.operation for x in gbody.operations]
        rsteps = [x.operation for x in rbody.operations]
        acc, comb, keep = gbody.arguments[k], producer_op(gsteps[-1].operands[0]), None
        if name_of(comb) == "arith.select" and comb.operands[2] == acc \
                and len(list(comb.results[0].uses)) == 1:
            keep, comb = comb, producer_op(comb.operands[1])
        if comb is None or len(rsteps) != 2 or rsteps[0].name != getattr(comb, "name", None) \
                or comb.name not in _COMBINERS or acc not in list(comb.operands):
            continue
        if list(gbody.arguments[n_in].uses) or len(list(acc.uses)) != (2 if keep else 1) \
                or len(list(comb.results[0].uses)) != 1:
            continue
        ident = _COMBINERS[comb.name]
        if _const_number(fill.operands[0]) != ident or _const_number(
                op_of(getattr(red.operands[1], "owner", None)).operands[0]
                if name_of(op_of(getattr(red.operands[1], "owner", None))) == "linalg.fill"
                else None) != ident:
            continue
        x = comb.operands[1] if comb.operands[0] == acc else comb.operands[0]
        masked = keep is not None and not (
            ident == 0.0 and _is_zero_where_off(
                x, keep.operands[0], gen, loop, next(d for d, g in enumerate(by_dim) if dims[0] in g)))
        reads = [_read_through(gen.operands[j], maps[j], by_dim, shape) for j in range(n_in) if j != k]
        if None in reads or view and (masked and not trimmed or _splits_off_the_lanes(module, groups[0], shape)):
            continue
        row_ty = RankedTensorType(red.results[0].type)
        # the carry starts from the reduce's own init, made ahead of the loop
        rinit = red.operands[1]
        rfill = op_of(rinit.owner)
        rempty = op_of(getattr(rfill.operands[1], "owner", None))
        with InsertionPoint(loop):
            e = rempty.clone() if rempty is not None else None
            f = rfill.clone()
        if e is not None:
            f.operands[1] = e.results[0]
        loop.operands[3 + i] = f.results[0]
        carry.set_type(row_ty)
        res.set_type(row_ty)
        kept = AffineMap.get(wide, 0, [AffineDimExpr.get(d) for d in range(wide) if d != dims[0]])
        with InsertionPoint(gen):
            ins = [_expanded(v, sizes) for v, _, sizes in reads]
            new = Operation.create(
                "linalg.generic", results=[row_ty], operands=ins + [carry],
                attributes={
                    "indexing_maps": ArrayAttr.get(
                        [AffineMapAttr.get(m) for _, m, _ in reads] + [AffineMapAttr.get(kept)]),
                    "iterator_types": ArrayAttr.get(
                        [Attribute.parse("#linalg.iterator_type<reduction>") if d == dims[0]
                         else parallel_iterator() for d in range(wide)]),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([len(ins), 1])},
                regions=1, loc=gen.location)
        blk = new.regions[0].blocks.append(
            *[gbody.arguments[j].type for j in range(n_in) if j != k], row_ty.element_type)
        env = {}
        it = iter(blk.arguments[:len(ins)])
        for j in range(n_in):
            if j != k:
                env[gbody.arguments[j]] = next(it)
        env[acc] = blk.arguments[len(ins)]
        with InsertionPoint(blk):
            for o in [s for s in gsteps[:-1] if s not in ([comb, keep] if keep else [comb])] + [comb, gsteps[-1]]:
                if o == comb and masked:
                    env[x] = _where_on(env.get(keep.operands[0], keep.operands[0]), env.get(x, x), ident)
                if o == gsteps[-1]:
                    env[o.operands[0]] = env[comb.results[0]]
                if o.name == "linalg.index":
                    group = by_dim[IntegerAttr(o.attributes["dim"]).value]
                    env[o.results[0]] = _collapsed_index(group, shape, group == groups[0])
                    continue
                got = Operation.create(o.name, results=[r.type for r in o.results],
                                       operands=[env.get(v, v) for v in o.operands],
                                       attributes=dict(o.attributes.items()), loc=o.location)
                env.update(zip(o.results, got.results))
        yields.operands[i] = new.results[0]
        red.results[0].replace_all_uses_with(res)
        for dead in [red, *([view] if view else []), *units[:2], gen, *units[2:]]:
            dead.erase()
        for dead in (rfill, rempty, fill):
            if dead is not None and not any(list(r.uses) for r in dead.results):
                dead.erase()


def _unit_reshapes(carry, yielded, res):
    """The reshapes that only drop the unit dims of a loop's carried tile, for the body and for the reader after the
    loop, and add them back for the yield: [the collapse of the result `res`, the expand that makes `yielded`, the
    collapse of `carry`]; none otherwise."""
    from mlir.ir import RankedTensorType
    after, back, first = op_of(next(iter(res.uses)).owner), producer_op(yielded), op_of(next(iter(carry.uses)).owner)
    if [name_of(o) for o in (after, back, first)] != [
            "tensor.collapse_shape", "tensor.expand_shape", "tensor.collapse_shape"]:
        return []
    inner = first.results[0]
    wide, narrow = ([n for n in RankedTensorType(v.type).shape if n != 1] for v in (carry, inner))
    one_each = all(len(list(v.uses)) == 1 for v in (after.results[0], yielded, inner))
    same = inner.type == after.results[0].type == back.operands[0].type
    return [after, back, first] if one_each and same and wide == narrow else []


def _with_its_masks(find):
    """The op `find` finds, a generic making the masks it reads (_index_maker_into) itself, found again after each."""
    while True:
        gen = find()
        if name_of(gen) != "linalg.generic" or not any(
                _is_index_maker(mk) and _index_maker_into(gen, n, mk)
                for n, mk in [(n, producer_op(v)) for n, v in enumerate(gen.operands)]):
            return gen


def _where_on(on, x, ident):
    from mlir.dialects import arith
    from mlir.ir import FloatAttr, FloatType, IntegerAttr
    none = (FloatAttr if isinstance(x.type, FloatType) else IntegerAttr).get(x.type, ident)
    return arith.SelectOp(on, x, arith.ConstantOp(x.type, none).result).result


def _is_zero_where_off(x, on, gen, loop, d):
    """Whether, on every trip of `loop`, `x` of `gen`'s body is 0 at each index of dim `d` where the mask `on`
    (index + offset < end) is off: `x` is casts and products of loads that fill 0 past an end no greater."""
    from mlir.ir import IntegerAttr
    from ...support.ir_utils import loop_bounds, trip_count
    from ...support.liveness import interval, known_of
    ends, cmp, trips = _zero_from(x, gen, d), producer_op(on), trip_count(loop)
    if not ends or not trips or name_of(cmp) != "arith.cmpi" or IntegerAttr(cmp.attributes["predicate"]).value != 2:
        return False
    at = [o.operation for o in gen.regions[0].blocks[0].operations if o.operation.name == "linalg.index"]
    along = [o.results[0] for o in at if IntegerAttr(o.attributes["dim"]).value == d]
    (lo, _, step), iv = loop_bounds(loop), loop.regions[0].blocks[0].arguments[0]
    for v in range(lo, lo + trips * step, step):
        known = known_of({iv: (v, v)})
        filled = [interval(e, known) for e in ends]
        if None in filled:
            return False
        reach = max(e[1] for e in filled)
        a, b = (interval(o, known_of({i: (0, reach - 1) for i in along}, known)) for o in cmp.operands)
        if reach > 0 and (a is None or b is None or a[1] >= b[0]):
            return False
    return True


def _zero_from(x, gen, d):
    """The ends past which, along dim `d` of `gen`, the element `x` of its body is 0 (all of them reached): those of
    the loads its casts and products are made of; None when one of them is not known to be."""
    from mlir.ir import AffineDimExpr, AffineMapAttr, ArrayAttr, BlockArgument, IntegerAttr
    from ...dialect import pytorchsim
    if not isinstance(x, BlockArgument):
        o = producer_op(x)
        if o.name not in CASTS + ("arith.mulf",) or o.block != gen.regions[0].blocks[0]:
            return None
        parts = [_zero_from(v, gen, d) for v in o.operands]
        return None if None in parts else [e for p in parts for e in p]
    if x.owner != gen.regions[0].blocks[0] or x.arg_number >= len(gen.operands) - len(gen.results):
        return None
    maps = [AffineMapAttr(m).value for m in ArrayAttr(gen.attributes["indexing_maps"])]
    axis = next((i for i, e in enumerate(maps[x.arg_number].results)
                 if isinstance(e, AffineDimExpr) and e.position == d), None)
    made = producer_op(gen.operands[x.arg_number])
    if axis is None or made is None:
        return None
    if made.name == "linalg.generic" and len(made.results) == 1:
        out = AffineMapAttr(ArrayAttr(made.attributes["indexing_maps"])[len(made.operands) - 1]).value
        if any(t != parallel_iterator() for t in ArrayAttr(made.attributes["iterator_types"])):
            return None
        last = [o.operation for o in made.regions[0].blocks[0].operations][-1]
        return _zero_from(last.operands[0], made, out.results[axis].position) \
            if out.is_permutation else None
    if made.name != pytorchsim.TransferOp.OPERATION_NAME or not pytorchsim.is_load(made.opview):
        return None
    tx = made.opview
    bounded = int_array(tx.bounded_dims) if tx.bounded_dims is not None else []
    if axis not in bounded or tx.dyn_pad is not None or tx.pad is None or IntegerAttr(tx.pad).value:
        return None
    low, high = list(tx.bounds)[2 * bounded.index(axis):][:2]
    return [high] if _const_number(low) == 0 else None


def producer_op(v):
    o = op_of(getattr(v, "owner", None))
    return o


def _const_number(v):
    """The value an arith.constant gives `v`, a float or an integer; None for anything else."""
    from mlir.ir import FloatAttr, IntegerAttr
    if v is None:
        return None
    o = op_of(getattr(v, "owner", None))
    if name_of(o) != "arith.constant":
        return None
    for cls in (FloatAttr, IntegerAttr):
        try:
            return cls(o.attributes["value"]).value
        except ValueError:
            pass
    return None


def _rewrite_producers_into_reduces(module, func, trimmed=False):
    """A `linalg.reduce` over one dim of one input that an all-parallel generic makes, as it is or through a
    `tensor.expand_shape`, and no one else reads becomes one generic over the reduce's dims: the producer's inputs
    expanded alike, the reduce's init, and a body that runs the producer's then combines into the init."""
    for red in [o for o in walk(func) if name_of(o) == "linalg.reduce"]:
        _producer_into_reduce(module, red, trimmed)


def _producer_into_reduce(module, red, trimmed):
    """`red` fused with its producer, or None where it is not. Until the tiles are `trimmed`, a producer behind an
    expand_shape that reads its indices stays: its masks say how far the tile is read, along the tile's own axes."""
    from mlir.ir import (
        AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Attribute, DenseI32ArrayAttr, InsertionPoint,
        IntegerAttr, Operation, RankedTensorType)
    if len(red.operands) != 2 or len(red.results) != 1:
        return None
    src, init = red.operands
    view = op_of(getattr(src, "owner", None))
    view = view if name_of(view) == "tensor.expand_shape" else None
    tile = view.operands[0] if view else src
    prod = op_of(getattr(tile, "owner", None))
    if name_of(prod) != "linalg.generic" or len(prod.results) != 1 \
            or len(list(src.uses)) != 1 or len(list(tile.uses)) != 1:
        return None
    rank = rank_of(src)
    dims = list(int_array(red.attributes["dimensions"]))
    if len(dims) != 1 or folds_lanes(red):
        return None
    if view:
        prod = _with_its_masks(lambda: op_of(view.operands[0].owner))
    if any(t != parallel_iterator() for t in ArrayAttr(prod.attributes["iterator_types"])):
        return None
    maps = [AffineMapAttr(m).value for m in ArrayAttr(prod.attributes["indexing_maps"])]
    if not maps[-1].is_permutation:
        return None
    n_in = len(prod.operands) - 1
    pbody, rbody = prod.regions[0].blocks[0], red.regions[0].blocks[0]
    if list(pbody.arguments[n_in].uses):
        return None                     # the producer reads its own init
    steps = [x.operation for x in pbody.operations]
    if view and not trimmed and any(o.name == "linalg.index" for o in steps):
        return None
    shape = list(RankedTensorType(src.type).shape)
    groups = reassoc_groups(view) if view else [[i] for i in range(rank)]
    if view and (any(n < 0 for n in shape) or _splits_off_the_lanes(module, groups[0], shape)):
        return None
    axis_of = {AffineDimExpr(e).position: a for a, e in enumerate(maps[-1].results)}
    by_dim = [groups[axis_of[d]] for d in range(len(groups))]
    reads = [_read_through(v, m, by_dim, shape) for v, m in zip(prod.operands[:n_in], maps)]
    if None in reads:
        return None
    kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank) if d != dims[0]])
    out_ty = RankedTensorType(red.results[0].type)
    with InsertionPoint(red):
        ins = [_expanded(v, sizes) for v, _, sizes in reads]
        gen = Operation.create(
            "linalg.generic", results=[out_ty], operands=ins + [init],
            attributes={
                "indexing_maps": ArrayAttr.get([AffineMapAttr.get(m) for m in [m for _, m, _ in reads] + [kept]]),
                "iterator_types": ArrayAttr.get(
                    [Attribute.parse("#linalg.iterator_type<reduction>") if d == dims[0]
                     else parallel_iterator() for d in range(rank)]),
                "operandSegmentSizes": DenseI32ArrayAttr.get([n_in, 1])},
            regions=1, loc=red.location)
    blk = gen.regions[0].blocks.append(*[a.type for a in pbody.arguments[:n_in]],
                                       out_ty.element_type)
    env = dict(zip(list(pbody.arguments[:n_in]), list(blk.arguments[:n_in])))
    with InsertionPoint(blk):
        for o in steps:
            if o.name == "linalg.yield":
                env[rbody.arguments[0]] = env.get(o.operands[0], o.operands[0])
                env[rbody.arguments[1]] = blk.arguments[n_in]
                break
            if o.name == "linalg.index":
                group = by_dim[IntegerAttr(o.attributes["dim"]).value]
                env[o.results[0]] = _collapsed_index(group, shape, group == groups[0])
                continue
            new = Operation.create(o.name, results=[r.type for r in o.results],
                                   operands=[env.get(v, v) for v in o.operands],
                                   attributes=dict(o.attributes.items()), loc=o.location)
            env.update(zip(o.results, new.results))
        Operation.create("linalg.yield", operands=_inline_body(rbody, env))
    for a, b in zip(red.results, gen.results):
        a.replace_all_uses_with(b)
    own = prod.operands[n_in]
    red.erase()
    if view:
        view.erase()
    prod.erase()
    if _is_empty(own) and not list(own.uses):
        op_of(own.owner).erase()
    return gen


def _read_through(v, m, groups, shape):
    """(`v`, its map, the extents each axis of it splits into) once each dim d of the generic that reads `v` through `m`
    is the dims `groups[d]` of extents `shape`; None where `m` reads an axis by anything but a dim or a constant."""
    from mlir.ir import AffineConstantExpr, AffineDimExpr, AffineMap, RankedTensorType
    exprs, sizes = [], []
    for n, e in zip(RankedTensorType(v.type).shape, m.results):
        if isinstance(e, AffineDimExpr):
            exprs += [AffineDimExpr.get(d) for d in groups[e.position]]
            sizes.append([shape[d] for d in groups[e.position]])
        elif isinstance(e, AffineConstantExpr):
            exprs.append(e)
            sizes.append([n])
        else:
            return None
    return v, AffineMap.get(len(shape), 0, exprs), sizes


def _expanded(v, sizes):
    """`v` with axis i split into the extents sizes[i], by a tensor.expand_shape; `v` itself when none splits."""
    from mlir.ir import (
        ArrayAttr, DenseI64ArrayAttr, IntegerAttr, IntegerType, Operation, RankedTensorType)
    if all(len(g) == 1 for g in sizes):
        return v
    t = RankedTensorType(v.type)
    flat = [n for g in sizes for n in g]
    i64 = IntegerType.get_signless(64)
    at, reassoc = 0, []
    for g in sizes:
        reassoc.append(ArrayAttr.get([IntegerAttr.get(i64, at + k) for k in range(len(g))]))
        at += len(g)
    return Operation.create(
        "tensor.expand_shape", results=[RankedTensorType.get(flat, t.element_type, t.encoding)], operands=[v],
        attributes={"reassociation": ArrayAttr.get(reassoc), "static_output_shape": DenseI64ArrayAttr.get(flat)}
    ).results[0]


def _splits_off_the_lanes(module, group, shape):
    """Whether `group`, the dims a tile's axis 0 is expanded into, splits it at other than the lanes: the index
    along the axis is then not known."""
    big = [d for d in group if shape[d] != 1]
    return len(big) > 1 and shape[big[0]] != lanes_of_module(module)


def _collapsed_index(group, shape, on_lanes):
    """The index along a dim the fused dims `group` of extents `shape` collapse to: their row-major sum, but on a
    tile's axis 0 (`on_lanes`) the first non-unit one is the lane, the minor one, and the rest the lane round."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, IntegerAttr, IntegerType, Operation
    i64 = IntegerType.get_signless(64)
    total, stride = None, 1
    big = [d for d in group if shape[d] != 1]
    for d in reversed(big[1:] + big[:1] if on_lanes else big):
        at = Operation.create("linalg.index", results=[IndexType.get()],
                              attributes={"dim": IntegerAttr.get(i64, d)}).results[0]
        if stride != 1:
            at = arith.MulIOp(at, arith.ConstantOp(IndexType.get(), stride).result).result
        total = at if total is None else arith.AddIOp(total, at).result
        stride *= shape[d]
    return arith.ConstantOp(IndexType.get(), 0).result if total is None else total


def _rewrite_sibling_reduces(func):
    """Two `linalg.reduce`s of one input over one dim, the same, each into an init of its own, become one
    generic with both inits as outputs: the input is walked once for both, as XLA's loop fusion takes a
    row's min and max together."""
    from mlir.dialects import linalg
    from mlir.ir import AffineDimExpr, AffineMap, Attribute, InsertionPoint
    while True:
        found = _sibling_reduces(func)
        if found is None:
            return
        a, b, at = found
        src = a.operands[0]
        rank = rank_of(src)
        dims = list(int_array(a.attributes["dimensions"]))
        kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank) if d not in dims])
        reduction = Attribute.parse("#linalg.iterator_type<reduction>")
        if at == a and not _dominates(b.operands[1], a):
            fill = op_of(b.operands[1].owner)
            for o in [op_of(v.owner) for v in fill.operands if not _dominates(v, a)] + [fill]:
                o.operation.move_before(a.operation)
        with InsertionPoint(at):
            new, blk = _generic([src], [a.operands[1], b.operands[1]],
                                [AffineMap.get_identity(rank), kept, kept],
                                [reduction if d in dims else parallel_iterator() for d in range(rank)],
                                b.location)
        x, ia, ib = list(blk.arguments)
        ab, bb = a.regions[0].blocks[0], b.regions[0].blocks[0]
        with InsertionPoint(blk):
            made = _inline_body(ab, {ab.arguments[0]: x, ab.arguments[1]: ia})
            made += _inline_body(bb, {bb.arguments[0]: x, bb.arguments[1]: ib})
            linalg.YieldOp(made)
        a.results[0].replace_all_uses_with(new.results[0])
        b.results[0].replace_all_uses_with(new.results[1])
        a.erase()
        b.erase()


def _sibling_reduces(func):
    """(a, b, at): two one-input `linalg.reduce`s of one block reading one value over one same dim, a first,
    into different inits, and the one of them the merged walk stands at -- b when nothing reads a's result
    before it, else a when b's init (or the fill making it) and what b's body reads are there; or None."""
    reds = [o for o in walk(func) if name_of(o) == "linalg.reduce" and len(o.operands) == 2
            and len(int_array(o.attributes["dimensions"])) == 1 and not folds_lanes(o)]
    for i, a in enumerate(reds):
        for b in reds[i + 1:]:
            if not _is_one_tile(a.operands[0], b.operands[0]) or b.operation.block != a.operation.block \
                    or b.operands[1] == a.operands[1] or b.operands[1] == a.results[0] \
                    or list(int_array(a.attributes["dimensions"])) != list(int_array(b.attributes["dimensions"])):
                continue
            if all(op_of(u.owner) != b and _after_or_at(op_of(u.owner), b) for u in a.results[0].uses):
                return a, b, b
            init = b.operands[1]
            fill = op_of(getattr(init, "owner", None))
            movable = name_of(fill) == "linalg.fill" and len(list(init.uses)) == 1 \
                and all(_dominates(v, a) or _is_empty(v) for v in fill.operands)
            if (_dominates(init, a) or movable) and all(_dominates(v, a) for v in _captured(b)):
                return a, b, a
    return None


def _is_one_tile(a, b):
    """Whether `a` and `b` are one value, or one expand_shape of one value made twice."""
    p, q = producer_op(a), producer_op(b)
    return a == b or name_of(p) == name_of(q) == "tensor.expand_shape" and p.operands[0] == q.operands[0] \
        and a.type == b.type and reassoc_groups(p) == reassoc_groups(q)


def folds_lanes(red):
    """A reduce over the lane axis (axis 0 of a tile not in one bank) folds the lanes: it is lowered
    as a move across them, so no walk takes it into its body."""
    from mlir.ir import ShapedType
    shape = list(ShapedType(red.operands[0].type).shape)
    return 0 in list(int_array(red.attributes["dimensions"])) and not is_uniform_shape(shape)


def _rewrite_readers_into_producers(func):
    """A tile several ops read is made once, by one walk that also does what its readers can do
    there: an elementwise reader over the same space joins it as another output, and a reduce over
    its last dim joins it as a reduced output. The tile stays an output only while something
    else still reads it, so softmax's p is never written in f32 for a sum and a cast to read."""
    failed = {}
    while True:
        for g in [o for o in walk(func) if hash(o) not in failed and _is_parallel_maker(o)]:
            seen = _seen_by(g)
            changed = {hash(x) for x in seen + walk(g) + [x for u in seen[1:] for r in u.results
                                                          for x in _seen_by_use_of(r)]}
            if _elementwise_reader_into(g) or _reduce_reader_into(g):
                failed = {f: s for f, s in failed.items() if not s & changed}
                break
            failed[hash(g)] = {hash(x) for x in seen}
        else:
            break
    for g in [o for o in walk(func) if name_of(o) == "linalg.generic" and len(o.results) > 1]:
        _drop_unread_outputs(g)


def _seen_by(g):
    """What a try to fuse `g` into a reader reads: `g`, the ops that read its results and the bodies of the
    generics and reduces among them. A failed try fails again until a fusion erases or rewires one of
    them; ops are told by their hash, taken while they live."""
    return [g] + [x for r in g.results for x in _seen_by_use_of(r)]


def _seen_by_use_of(v):
    """The ops that read `v`, and the body of a generic or reduce among them (where a fusion looks)."""
    out = []
    for u in v.uses:
        o = op_of(u.owner)
        out += [o] + (walk(o) if o.name in ("linalg.generic", "linalg.reduce") else [])
    return out


def _is_parallel_maker(op):
    """An all-parallel generic whose outputs are written element for element and never read."""
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr
    if name_of(op) != "linalg.generic" or not op.results:
        return False
    if any(t != parallel_iterator() for t in ArrayAttr(op.attributes["iterator_types"])):
        return False
    n_out = len(op.results)
    rank = rank_of(op.results[0])
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
    blk = op.regions[0].blocks[0]
    n_in = len(op.operands) - n_out
    return all(m == AffineMap.get_identity(rank) for m in maps[n_in:]) and not any(
        list(a.uses) for a in list(blk.arguments)[n_in:])


def _dominates(v, op):
    """`v` is available where `op` is: a value of an earlier op of a block that holds it, or an
    argument of one."""
    owner = getattr(v, "owner", None)
    blk = op.operation.block
    if hasattr(owner, "name") or hasattr(owner, "operation"):
        o = op_of(owner)
        at = op.operation
        while at is not None and at.block != o.operation.block:
            at = at.parent if at.parent is not None and at.parent.name != "builtin.module" else None
        return at is not None and at != o.operation and o.operation.is_before_in_block(at)
    b = blk
    while b is not None:
        if b == owner:
            return True
        parent = b.owner if hasattr(b, "owner") else None
        b = parent.block if parent is not None and hasattr(parent, "block") else None
    return False


def _after_or_at(user, anchor):
    """`user`, or the op of `anchor`'s block that holds it, is `anchor` or comes after it."""
    o = user.operation
    while o is not None and o.block != anchor.operation.block:
        o = o.parent
    return o is not None and (o == anchor.operation or anchor.operation.is_before_in_block(o))


def _is_empty(v):
    return name_of(op_of(getattr(v, "owner", None))) == "tensor.empty"


def _captured(op):
    """The values `op`'s body reads that are made outside it."""
    ops = walk(op)
    inside = set()
    for o in [op.operation] + ops:
        for r in o.regions:
            for b in r.blocks:
                inside.update(b.arguments)
        if o != op.operation:
            inside.update(o.results)
    return [v for o in ops for v in o.operands if v not in inside]


def _elem_type(v):
    from mlir.ir import RankedTensorType
    try:
        return RankedTensorType(v.type).element_type
    except ValueError:
        return v.type


def _inline_body(blk, env):
    """`blk`'s ops cloned at the insertion point with its arguments as `env` says; what it
    yields, in the clones' values."""
    from mlir.ir import Operation
    for inner in blk.operations:
        o = inner.operation
        if o.name == "linalg.yield":
            return [env.get(v, v) for v in o.operands]
        got = Operation.create(o.name, results=[r.type for r in o.results],
                               operands=[env.get(v, v) for v in o.operands],
                               attributes=dict(o.attributes.items()), loc=o.location)
        env.update(zip(o.results, got.results))
    return []


def _generic(ins, outs, maps, iters, loc):
    from mlir.ir import AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, Operation
    gen = Operation.create(
        "linalg.generic", results=[v.type for v in outs], operands=list(ins) + list(outs),
        attributes={"indexing_maps": ArrayAttr.get([AffineMapAttr.get(m) for m in maps]),
                    "iterator_types": ArrayAttr.get(iters),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([len(ins), len(outs)])},
        regions=1, loc=loc)
    blk = gen.regions[0].blocks.append(*[_elem_type(v) for v in list(ins) + list(outs)])
    return gen, blk


def _elementwise_reader_into(g):
    """An all-parallel reader `e` of one of `g`'s tiles, over the same space, every other operand
    of it already there where `g` is: `g` and `e` become one generic at `g`, `g`'s outputs first."""
    from mlir.dialects import linalg
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr, InsertionPoint
    rank = rank_of(g.results[0])
    for j, r in enumerate(g.results):
        for e in dict.fromkeys(op_of(u.owner) for u in r.uses):
            if not _is_parallel_maker(e) or rank_of(e.results[0]) != rank:
                continue
            e_in = len(e.operands) - len(e.results)
            emaps = [AffineMapAttr(m).value for m in ArrayAttr(e.attributes["indexing_maps"])]
            reads = [k for k in range(e_in) if e.operands[k] in list(g.results)]
            if any(emaps[k] != AffineMap.get_identity(rank) for k in reads):
                continue
            if any(e.operands[k] not in list(g.results) and not _dominates(e.operands[k], g)
                   for k in range(e_in)):
                continue
            if not all(_dominates(v, g) for v in _captured(e)):
                continue
            # Every output needs a buffer of its own: two on one init (an empty tensor of one type
            # is one value after cse) make bufferization run the op once for each.
            g_outs = list(g.operands)[len(g.operands) - len(g.results):]
            inits = [str(o.type) if _is_empty(o) else o for o in g_outs]
            outs = []
            for o in list(e.operands)[e_in:]:
                key = str(o.type) if _is_empty(o) else o
                if key in inits:
                    break
                inits.append(key)
                if _dominates(o, g):
                    outs.append(o)
                elif _is_empty(o):
                    outs.append(op_of(o.owner).clone(ip=InsertionPoint(g)).results[0])
                else:
                    break
            else:
                g_in = len(g.operands) - len(g.results)
                gmaps = [AffineMapAttr(m).value for m in ArrayAttr(g.attributes["indexing_maps"])]
                others = [k for k in range(e_in) if k not in reads]
                with InsertionPoint(g):
                    new, blk = _generic(
                        list(g.operands)[:g_in] + [e.operands[k] for k in others],
                        list(g.operands)[g_in:] + outs,
                        gmaps[:g_in] + [emaps[k] for k in others] + gmaps[g_in:] + emaps[e_in:],
                        list(ArrayAttr(g.attributes["iterator_types"])), g.location)
                    gb, eb = g.regions[0].blocks[0], e.regions[0].blocks[0]
                    args = list(blk.arguments)
                    with InsertionPoint(blk):
                        made = _inline_body(gb, dict(zip(list(gb.arguments)[:g_in], args[:g_in])))
                        env = {eb.arguments[k]: made[list(g.results).index(e.operands[k])]
                               for k in reads}
                        env.update(zip([eb.arguments[k] for k in others],
                                       args[g_in:g_in + len(others)]))
                        linalg.YieldOp(made + _inline_body(eb, env))
                for a, b in zip(list(g.results) + list(e.results), new.results):
                    a.replace_all_uses_with(b)
                e.erase()
                g.erase()
                return True
    return False


def _reduce_reader_into(g):
    """A `linalg.reduce` over the last dim of one of `g`'s tiles, everything else that reads
    `g` after it: one generic at the reduce, its last dim a reduction, `g`'s outputs written as
    they were and the reduce's init combined into as a row."""
    from mlir.dialects import linalg
    from mlir.ir import AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Attribute, InsertionPoint
    rank = rank_of(g.results[0])
    for j, r in enumerate(g.results):
        for red in dict.fromkeys(op_of(u.owner) for u in r.uses):
            if name_of(red) != "linalg.reduce" or len(red.operands) != 2 or red.operands[0] != r \
                    or list(int_array(red.attributes["dimensions"])) != [rank - 1] \
                    or folds_lanes(red):
                continue
            if not all(_after_or_at(op_of(u.owner), red) for x in g.results for u in x.uses):
                continue
            g_in = len(g.operands) - len(g.results)
            if red.operands[1] in list(g.operands)[g_in:]:
                continue
            gmaps = [AffineMapAttr(m).value for m in ArrayAttr(g.attributes["indexing_maps"])]
            kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank - 1)])
            with InsertionPoint(red):
                new, blk = _generic(
                    list(g.operands)[:g_in], list(g.operands)[g_in:] + [red.operands[1]],
                    gmaps + [kept],
                    [parallel_iterator()] * (rank - 1)
                    + [Attribute.parse("#linalg.iterator_type<reduction>")], red.location)
            gb, rb = g.regions[0].blocks[0], red.regions[0].blocks[0]
            args = list(blk.arguments)
            with InsertionPoint(blk):
                made = _inline_body(gb, dict(zip(list(gb.arguments)[:g_in], args[:g_in])))
                comb = _inline_body(rb, {rb.arguments[0]: made[j], rb.arguments[1]: args[-1]})
                linalg.YieldOp(made + comb)
            for a, b in zip(list(g.results) + list(red.results), new.results):
                a.replace_all_uses_with(b)
            red.erase()
            g.erase()
            return True
    return False


def _drop_unread_outputs(g):
    """`g` again without the outputs nothing reads, when made into an empty tensor."""
    from mlir.dialects import linalg
    from mlir.ir import AffineMapAttr, ArrayAttr, InsertionPoint
    n_out = len(g.results)
    g_in = len(g.operands) - n_out
    blk = g.regions[0].blocks[0]
    gone = [i for i, r in enumerate(g.results)
            if not list(r.uses) and not list(blk.arguments[g_in + i].uses)
            and name_of(op_of(getattr(g.operands[g_in + i], "owner", None))) == "tensor.empty"]
    if not gone or len(gone) == n_out:
        return
    keep = [i for i in range(n_out) if i not in gone]
    maps = [AffineMapAttr(m).value for m in ArrayAttr(g.attributes["indexing_maps"])]
    with InsertionPoint(g):
        new, nb = _generic(list(g.operands)[:g_in], [g.operands[g_in + i] for i in keep],
                           maps[:g_in] + [maps[g_in + i] for i in keep],
                           list(ArrayAttr(g.attributes["iterator_types"])), g.location)
    args = list(nb.arguments)
    with InsertionPoint(nb):
        env = dict(zip(list(blk.arguments)[:g_in], args[:g_in]))
        env.update({blk.arguments[g_in + i]: args[g_in + n] for n, i in enumerate(keep)})
        made = _inline_body(blk, env)
        linalg.YieldOp([made[i] for i in keep])
    for n, i in enumerate(keep):
        g.results[i].replace_all_uses_with(new.results[n])
    g.erase()


def _rewrite_casts_into_readers(func):
    """A generic that only casts, copies or broadcasts leaves no tile of its own: every elementwise reader gets one of
    its own, which upstream then fuses, and a reduce takes a cast into its body. Readers first, so a chain follows."""
    from mlir.ir import InsertionPoint
    for cast in reversed([o for o in walk(func) if _is_cast(o)]):
        for owner, n in [(op_of(u.owner), u.operand_number) for u in cast.results[0].uses]:
            if name_of(owner) == "linalg.reduce" and len(owner.operands) == 2 and n == 0:
                if not folds_lanes(owner) and not _is_broadcast(cast):
                    _rewrite_reduce_over_cast(owner, cast)
            elif name_of(owner) == "linalg.generic" and n < len(owner.operands) - len(owner.results):
                owner.operands[n] = cast.clone(ip=InsertionPoint(owner)).results[0]
        if not any(True for _ in cast.results[0].uses):
            cast.erase()


def _rewrite_index_makers_into_readers(func):
    """A generic that reads no tile -- its element made of its indices and constants, as a mask
    is -- leaves no tile of its own: each generic reading it makes the element itself, from its
    own indices through its map of that operand. A mask the reduces of a softmax share is then a
    compare on the index in each reduce, where eliminate-unread-padding sees how far the reduce needs to
    read."""
    for mk in [o for o in walk(func) if _is_index_maker(o)]:
        done = []
        while True:
            uses = [(op_of(u.owner), u.operand_number) for u in mk.results[0].uses]
            todo = [(o, k) for o, k in uses if name_of(o) == "linalg.generic"
                    and k < len(o.operands) - len(o.results) and (o, k) not in done]
            if not todo:
                break
            owner, n = todo[0]
            if not _index_maker_into(owner, n, mk):
                done.append((owner, n))
        if not any(True for _ in mk.results[0].uses):
            mk.erase()


def _is_index_maker(op):
    """An all-parallel generic of one output and no input, written through a permutation of its
    dims, whose body reads only its indices and values from outside."""
    from mlir.ir import AffineMapAttr, ArrayAttr
    if name_of(op) != "linalg.generic" or len(op.operands) != 1 or len(op.results) != 1:
        return False
    if any(t != parallel_iterator() for t in ArrayAttr(op.attributes["iterator_types"])):
        return False
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
    if len(maps) != 1 or not maps[0].is_permutation:
        return False
    blk = op.regions[0].blocks[0]
    if list(blk.arguments[0].uses):
        return False
    return all(i.operation.name in ("linalg.index", "linalg.yield")
               or i.operation.name.startswith("arith.") for i in blk.operations)


def _index_maker_into(reader, n, mk):
    """`reader` again without its operand `n`: its body makes that element with `mk`'s body, each
    `linalg.index d` of it the reader's dim its map gives for d. Left as it is when that map is
    not one dim of the reader per dim of the tile, `mk` reads a value not there at `reader`, or no
    other operand's map walks one of the reader's dims (its loops would have no bound)."""
    from mlir.ir import (
        AffineDimExpr, AffineMapAttr, ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, Operation)
    maps = [AffineMapAttr(m).value for m in ArrayAttr(reader.attributes["indexing_maps"])]
    made_by = AffineMapAttr(ArrayAttr(mk.attributes["indexing_maps"])[0]).value
    try:
        at = [AffineDimExpr(e).position for e in maps[n].results]
        # the maker's dim d is the tile's dim i where its (permutation) map puts d
        own = [AffineDimExpr(e).position for e in made_by.results]
        dims = [at[own.index(d)] for d in range(len(own))]
    except ValueError:
        return False
    if not all(_dominates(v, reader) for v in _captured(mk)):
        return False
    n_in = len(reader.operands) - len(reader.results)
    keep = [k for k in range(len(reader.operands)) if k != n]
    walked = {e.position for k in keep for e in maps[k].results if isinstance(e, AffineDimExpr)}
    if len(walked) != maps[n].n_dims:
        return False
    with InsertionPoint(reader):
        new, blk = _generic([reader.operands[k] for k in keep if k < n_in],
                            [reader.operands[k] for k in keep if k >= n_in],
                            [maps[k] for k in keep],
                            list(ArrayAttr(reader.attributes["iterator_types"])), reader.location)
    rb, mb = reader.regions[0].blocks[0], mk.regions[0].blocks[0]
    with InsertionPoint(blk):
        env = {}
        made = None
        for inner in mb.operations:
            o = inner.operation
            if o.name == "linalg.yield":
                made = env.get(o.operands[0], o.operands[0])
                break
            attrs = dict(o.attributes.items())
            if o.name == "linalg.index":
                attrs["dim"] = IntegerAttr.get(IntegerType.get_signless(64),
                                               dims[IntegerAttr(o.attributes["dim"]).value])
            got = Operation.create(o.name, results=[r.type for r in o.results],
                                   operands=[env.get(v, v) for v in o.operands],
                                   attributes=attrs, loc=o.location)
            env.update(zip(o.results, got.results))
        env = {rb.arguments[k]: blk.arguments[i] for i, k in enumerate(keep)}
        env[rb.arguments[n]] = made
        from mlir.dialects import linalg
        linalg.YieldOp(_inline_body(rb, env))
    for a, b in zip(reader.results, new.results):
        a.replace_all_uses_with(b)
    reader.erase()
    return True


def _is_cast(op):
    """A parallel generic of one tile, read whole or broadcast, whose body is casts of its element or a bare yield."""
    from mlir.ir import AffineMapAttr, ArrayAttr
    if name_of(op) != "linalg.generic" or len(op.operands) != 2 or len(op.results) != 1:
        return False
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
    if not maps[1].is_permutation or maps[0] != maps[1] and not _is_broadcast(op):
        return False
    blk = op.regions[0].blocks[0]
    cur, steps = blk.arguments[0], [i.operation for i in blk.operations]
    for st in steps[:-1]:
        if st.name not in CASTS or st.operands[0] != cur:
            return False
        cur = st.results[0]
    return steps[-1].name == "linalg.yield" and steps[-1].operands[0] == cur


def _is_broadcast(op):
    """Whether a generic of one tile reads it through fewer dims than it writes, each at most once."""
    from mlir.ir import AffineMapAttr, ArrayAttr
    m = AffineMapAttr(ArrayAttr(op.attributes["indexing_maps"])[0]).value
    return m.is_projected_permutation and len(m.results) < m.n_dims


def _rewrite_casts_behind_views(func):
    """The reduces that read an expand_shape of a cast's tile, and are all that does, read one of the cast's own input
    and cast each element before it combines, so the cast leaves no tile."""
    from mlir.ir import InsertionPoint, RankedTensorType
    for view in [o for o in walk(func) if name_of(o) == "tensor.expand_shape"]:
        cast, shape = producer_op(view.operands[0]), list(RankedTensorType(view.results[0].type).shape)
        reds = [op_of(u.owner) for u in view.results[0].uses]
        if cast is None or not _is_cast(cast) or _is_broadcast(cast) or any(n < 0 for n in shape) or not all(
                name_of(o) == "linalg.reduce" and len(o.operands) == 2 and not folds_lanes(o) for o in reds):
            continue
        with InsertionPoint(view):
            src = _expanded(cast.operands[0], [[shape[d] for d in g] for g in reassoc_groups(view)])
        for red in reds:
            _rewrite_reduce_over_cast(red, cast, src)
        view.erase()
        if not list(cast.results[0].uses):
            cast.erase()


def _rewrite_reduce_over_cast(red, cast, src=None):
    """`red` again, reading the cast's own input, or `src`, a view of it, and casting each element before it combines."""
    from mlir.ir import InsertionPoint, Operation
    src, init = src or cast.operands[0], red.operands[1]
    old = red.regions[0].blocks[0]
    with InsertionPoint(red):
        new = Operation.create("linalg.reduce", results=[r.type for r in red.results],
                               operands=[src, init], attributes=dict(red.attributes.items()), regions=1,
                               loc=red.location)
    blk = new.regions[0].blocks.append(cast.regions[0].blocks[0].arguments[0].type,
                                       old.arguments[1].type)
    env = {cast.regions[0].blocks[0].arguments[0]: blk.arguments[0]}
    with InsertionPoint(blk):
        for body, last in ((cast.regions[0].blocks[0], False), (old, True)):
            for inner in body.operations:
                o = inner.operation
                if o.name == "linalg.yield":
                    if last:
                        Operation.create("linalg.yield", operands=[env[v] for v in o.operands])
                    else:
                        env[old.arguments[0]], env[old.arguments[1]] = env[o.operands[0]], blk.arguments[1]
                    break
                got = Operation.create(o.name, results=[r.type for r in o.results],
                                       operands=[env.get(v, v) for v in o.operands],
                                       attributes=dict(o.attributes.items()), loc=o.location)
                env.update(zip(o.results, got.results))
    for a, b in zip(red.results, new.results):
        a.replace_all_uses_with(b)
    red.erase()


def _rewrite_array_fences(func):
    for op in [o for o in walk(func) if name_of(o) in _ARRAY_OPS]:
        for k in range(len(op.operands) - len(op.results)):
            if rank_of(op.operands[k]) is not None:
                _rewrite_operand_fenced(op, k)
        for r in op.results:
            if rank_of(r) is not None:
                _rewrite_result_fenced(r)


def _rewrite_reshape_fences(func):
    for op in [o for o in walk(func) if name_of(o) in _RESHAPES]:
        _rewrite_operand_fenced(op, 0)
        _rewrite_result_fenced(op.results[0])


def _rewrite_operand_fenced(op, k):
    from mlir.ir import InsertionPoint, Operation
    v = op.operands[k]
    with InsertionPoint(op_of(op)):
        f = Operation.create(FENCE, results=[v.type], operands=[v])
    op.operands[k] = f.results[0]


def _rewrite_result_fenced(r):
    from mlir.ir import InsertionPoint, Operation
    uses = [(u.owner, u.operand_number) for u in r.uses]
    if not uses:
        return
    with InsertionPoint.after(op_of(r.owner)):
        f = Operation.create(FENCE, results=[r.type], operands=[r])
    for owner, n in uses:
        owner.operands[n] = f.results[0]


def _erase_fences(func):
    for f in [o for o in walk(func) if name_of(o) == FENCE]:
        f.results[0].replace_all_uses_with(f.operands[0])
        op_of(f).erase()


def _clean_up(module):
    from mlir.passmanager import PassManager
    PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
