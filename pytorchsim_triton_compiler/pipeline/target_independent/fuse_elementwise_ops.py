"""pytorchsim-fuse-elementwise-ops: producer-consumer and sibling fusion of elementwise ops, broadcasts and
reductions once the layouts are decided; casts and broadcasts are rematerialized at their consumers. Intermediate
results are then not stored in the scratchpad."""

import itertools
import math

from ...support.bank_layout import is_uniform_shape, lane_rounds
from ...support.ir_utils import (
    DOT_OP, FUSED_DOT_OP, attr_int, attrs_of, const_int, elem_bytes, elementwise_generic, funcs, indexing_maps,
    int_array, is_shaped, name_of, op_of, operand_segments, parallel_iterator,
    rank_of, reassoc_groups, set_indexing_maps, walk, zero_of)
from ...support.math_ops import EXTREMES

FENCE = "pytorchsim.fusion_fence"

FORBIDS = (FENCE,)

_ARRAY_OPS = (DOT_OP,)

_COLLAPSE = "tensor.collapse_shape"
_REASSOCIATIONS = (_COLLAPSE, "tensor.expand_shape")
_RESHAPES = (*_REASSOCIATIONS, "tensor.reshape")
_CONVERSIONS = ("pytorchsim.convert_layout",)

_SPECULATABLE = ("linalg.", "arith.", "tensor.")


CASTS = ("arith.extf", "arith.truncf", "arith.sitofp", "arith.uitofp", "arith.fptosi",
          "arith.fptoui", "arith.extsi", "arith.extui", "arith.trunci")

def run(module, **_opts):
    """The table of contents: fence, let upstream fuse, unfence, lower what fusion left."""
    from mlir.ir import Location
    from mlir.passmanager import PassManager

    with Location.unknown():
        for f in funcs(module):
            _rewrite_broadcasts_to_generics(f.operation)
            _interchange_to_result_order(f.operation)
            _sink_reshapes(f.operation)
            _sink_accumulator_inits(f.operation)
            _rewrite_array_fences(f.operation)
            _rewrite_reshape_fences(f.operation)
            _rematerialize_casts_and_broadcasts(f.operation)
            PassManager.parse("func.func(linalg-fuse-elementwise-ops)").run(f.operation)
            _erase_fences(f.operation)
            PassManager.parse("func.func(canonicalize)").run(f.operation)
            _fuse_index_producers(f.operation)
            _rewrite_loop_carried_reductions(f.operation)
            _hoist_expansions(f.operation)
            fuse_producers_into_reductions(module, f.operation)
            _fuse_sibling_reductions(f.operation)
            _fuse_consumers_into_producers(f.operation)
            _select_in_the_narrow_type(f.operation)
    _clean_up(module)
    with Location.unknown():
        for f in funcs(module):
            _narrow_comparisons(f.operation)
    return module


def _narrow_comparisons(func):
    """A signed comparison of a sign-extended integer with a constant of the integer's own range, or an equality, on the
    integer itself: the vector unit holds no element of 64 bits."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, IntegerAttr
    for op in [o for o in walk(func) if name_of(o) == "arith.cmpi" and attr_int(o, "predicate") < 6]:
        extension, bound = producer_op(op.operands[0]), const_int(op.operands[1])
        if name_of(extension) != "arith.extsi" or bound is None:
            continue
        source = extension.operands[0]
        if is_shaped(source) or not -1 << source.type.width - 1 <= bound < 1 << source.type.width - 1:
            continue
        with InsertionPoint(op), op.location:
            bound = arith.ConstantOp(source.type, IntegerAttr.get(source.type, bound)).result
            op.results[0].replace_all_uses_with(arith.CmpIOp(op.attributes["predicate"], source, bound).result)
        op.erase()
        if not list(extension.results[0].uses):
            extension.erase()


def _sink_accumulator_inits(func):
    """Rewrites a dot whose init is an elementwise producer's result as a zero-initialized dot followed by an
    elementwise addition of that result, which is fused with the producer and the dot's consumers. Not for batched
    dots, which take no consumer."""
    from mlir.dialects import arith, linalg, tensor
    from mlir.ir import InsertionPoint, IntegerType, RankedTensorType
    for dot in [o for o in walk(func) if name_of(o) == DOT_OP and rank_of(o.results[0]) == 2]:
        init, result = dot.operands[2], dot.results[0]
        producer = producer_op(init)
        if (name_of(producer) != "linalg.generic" or producer.block != dot.block or len(list(init.uses)) != 1
                or not _has_elementwise_backward_slice(init)
                or any(name_of(op_of(u.owner)) == DOT_OP for u in result.uses)):
            continue
        init_type = RankedTensorType(init.type)
        add = arith.AddIOp if isinstance(init_type.element_type, IntegerType) else arith.AddFOp
        with InsertionPoint(dot), dot.location:
            empty = tensor.EmptyOp(init_type.shape, init_type.element_type).result
            dot.operands[2] = linalg.fill(zero_of(init_type.element_type), outs=[empty])
        with InsertionPoint.after(dot):
            accumulated = elementwise_generic([result, init], init_type.element_type,
                                              lambda a, b: add(a, b).result, dot.location)
        result.replace_all_uses_except(accumulated, producer_op(accumulated))


def _has_elementwise_backward_slice(value):
    """Whether the elementwise ops fused into `value` access every tensor with one indexing map, none a dot's result."""
    producer = producer_op(value)
    if name_of(producer) != "linalg.generic" or len(list(value.uses)) > 1:
        return name_of(producer) != DOT_OP
    maps, n_out = indexing_maps(producer), len(producer.results)
    outs = list(producer.regions[0].blocks[0].arguments)[-n_out:]
    return all(m == maps[0] for m in maps) and not any(list(a.uses) for a in outs) and all(
        _has_elementwise_backward_slice(x) for x in list(producer.operands)[:-n_out])


def fuse_consumers_into_dots(func):
    """Fuses into each dot of two axes the elementwise consumers over the axes of its result whose other operands can be
    computed before the dot (pytorchsim.fused_dot), wherever in the block they are; for a dot a loop accumulates in,
    into that of the last iteration, which is peeled."""
    for loop in [o for o in walk(func) if name_of(o) == "scf.for"]:
        if any(_is_fusible_into_dot(op_of(u.owner), dot, r) for dot, r in get_accumulating_dots(loop) for u in r.uses):
            _peel_last_iteration(loop)
    for dot in [o for o in walk(func) if name_of(o) == DOT_OP and rank_of(o.results[0]) == 2]:
        ops = [o.operation for o in dot.block.operations]
        following, fused = ops[ops.index(dot) + 1:], []
        for consumer in [o for o in following if _is_fusible_into_dot(o, dot, dot.results[0])]:
            operand_slice = _get_backward_slice(consumer, set(following))
            if all(o.name.startswith(_SPECULATABLE) and dot.results[0] not in _get_used_values(o)
                   for o in operand_slice):
                for o in [o for o in following if o in operand_slice]:
                    o.move_before(dot)
                following = [o for o in following if o not in operand_slice]
                fused.append(consumer)
        if fused:
            _fuse_into_dot(dot, fused)


def get_accumulating_dots(loop):
    """(dot, result of `loop`, an scf.for) for each dot of two axes in its body that adds into what the iteration before
    made."""
    block = loop.regions[0].blocks[0]
    accumulators, made = list(block.arguments)[1:], [producer_op(v) for v in _get_terminator(block).operands]
    return [(dot, result) for dot, init, result in zip(made, accumulators, loop.results)
            if name_of(dot) == DOT_OP and dot.operands[2] == init and rank_of(result) == 2]


def _get_terminator(block):
    return [o.operation for o in block.operations][-1]


def _peel_last_iteration(loop):
    """The last iteration of `loop`, of constant bounds, as ops after it."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, IntegerAttr
    from ...support.ir_utils import clone_ops, loop_bounds, trip_count
    trips, block = trip_count(loop), loop.regions[0].blocks[0]
    if not trips:
        return
    lower, _, step = loop_bounds(loop)
    ops, results = [o.operation for o in block.operations], list(loop.results)
    following = [o.operation for o in loop.block.operations]
    ip = InsertionPoint(following[following.index(loop) + 1])
    uses = [(op_of(u.owner), u.operand_number, k) for k, r in enumerate(results) for u in r.uses]
    ty = loop.operands[0].type
    with ip, loop.location:
        last = arith.ConstantOp(ty, IntegerAttr.get(ty, lower + (trips - 1) * step)).result
    values = dict(zip(block.arguments, [last, *results]))
    clone_ops(ops[:-1], values, ip)
    for owner, n, k in uses:
        owner.operands[n] = values.get(ops[-1].operands[k], ops[-1].operands[k])
    with InsertionPoint(loop), loop.location:
        loop.operands[1] = arith.ConstantOp(ty, IntegerAttr.get(ty, lower + (trips - 1) * step)).result


def _is_fusible_into_dot(consumer, dot, result):
    """Whether the body of `consumer`, a linalg.generic or linalg.reduce over the axes of the dot's `result`, can take
    each element as it is produced, in any order: the other operands are indexed by both axes, the lanes' or none, and
    an output by both or it is a reduction along the last, from its identity, by a combiner of any order."""
    from mlir.ir import AffineMap
    from ...support.fp8 import has_fp8
    from ...support.indexing_maps import MATMUL_N, matmul_axis
    from ...support.vector_loops import is_identity_fill, order_independent_combiner
    if (name_of(consumer) not in ("linalg.generic", "linalg.reduce") or list(consumer.operands).count(result) != 1
            or matmul_axis(dot, 2, MATMUL_N) != 0):
        return False
    slot, identity = list(consumer.operands).index(result), AffineMap.get_identity(2)
    n_in, maps = len(consumer.operands) - len(consumer.results), _get_maps_over(consumer, slot)
    body = consumer.regions[0]
    if (slot >= n_in or maps is None or any(m != identity and not _drops_last_dim(m) for m in maps)
            or any(has_fp8(o) for o in walk(consumer))):
        return False
    results = [o.operation for o in body.blocks[0].operations][-1].operands
    for k in range(n_in, len(maps)):
        accumulator = body.blocks[0].arguments[k]
        if maps[k] == identity:
            if list(accumulator.uses):
                return False
            continue
        combiner = order_independent_combiner(results[k - n_in], accumulator)
        if combiner is None or not is_identity_fill(producer_op(consumer.operands[k]), combiner):
            return False
    return True


def _get_maps(op):
    """The indexing maps of the linalg op `op`, which a named one implies."""
    from mlir.dialects import linalg
    from mlir.ir import AffineMapAttr, ArrayAttr
    return [AffineMapAttr(m).value for m in ArrayAttr(linalg.get_indexing_maps(op))]


def _get_maps_over(consumer, slot):
    """The indexing maps of `consumer` with the axes of its operand `slot` as dims; None unless that operand's map is a
    permutation."""
    from mlir.ir import AffineMap
    maps = _get_maps(consumer)
    if not maps[slot].is_permutation:
        return None
    axis_of = AffineMap.get_permutation(_get_axes(maps[slot]))
    return [AffineMap.get(m.n_dims, 0, [e.compose(axis_of) for e in m.results]) for m in maps]


def _get_axes(permutation):
    """For each dim of the map `permutation`, the result it is."""
    from mlir.ir import AffineDimExpr
    dims = [AffineDimExpr(e).position for e in permutation.results]
    return [dims.index(d) for d in range(len(dims))]


def _drops_last_dim(m):
    """Whether the map `m` of two dims has a result for the first at the most, the others the constant 0."""
    from mlir.ir import AffineConstantExpr, AffineDimExpr
    dims = [e for e in m.results if not isinstance(e, AffineConstantExpr)]
    return m.n_dims == 2 and (not dims or isinstance(dims[0], AffineDimExpr) and len(dims) == 1
                              and m.results[0] == dims[0] and AffineDimExpr(dims[0]).position == 0)


def _fuse_into_dot(dot, consumers):
    """`dot` and its `consumers`, none of which reads another, as one pytorchsim.fused_dot in the place of the dot."""
    from mlir.dialects import tensor
    from mlir.ir import (
        AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, IndexType, InsertionPoint, IntegerAttr, Operation,
        RankedTensorType)
    result, k_bound, ins, outs = dot.results[0], list(dot.operands)[3:], [], []
    for c in consumers:
        slot, n_in = list(c.operands).index(result), len(c.operands) - len(c.results)
        maps = _get_maps_over(c, slot)
        ins += [(c, k, maps[k]) for k in range(n_in) if k != slot]
        outs += [(c, k, maps[k]) for k in range(n_in, len(maps))]
    results = [r for c in consumers for r in c.results]
    with InsertionPoint(dot), dot.location:
        inits = [tensor.EmptyOp(RankedTensorType(r.type).shape, _elem_type(r)).result for r in results]
        fused = Operation.create(
            FUSED_DOT_OP, results=[result.type, *(v.type for v in inits)],
            operands=[*list(dot.operands)[:3], *inits, *(c.operands[k] for c, k, _ in ins), *k_bound],
            attributes={**dict(attrs_of(dot)),
                        "consumer_maps": ArrayAttr.get([AffineMapAttr.get(m) for _, _, m in outs + ins]),
                        "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1, 1, len(outs), len(ins), len(k_bound)])},
            regions=1)
    block = fused.regions[0].blocks.append(
        _elem_type(result), *(_elem_type(c.operands[k]) for c, k, _ in ins + outs), *[IndexType.get()] * 2)
    made, *others = block.arguments
    env = {c.regions[0].blocks[0].arguments[k]: a for (c, k, _), a in zip(ins + outs, others)}
    yielded = []
    for c in consumers:
        slot = list(c.operands).index(result)
        env[c.regions[0].blocks[0].arguments[slot]] = made
        axes = _get_axes(_get_maps(c)[slot])
        env.update({o.results[0]: others[len(ins + outs) + axes[IntegerAttr(o.attributes["dim"]).value]]
                    for o in walk(c) if name_of(o) == "linalg.index"})
        with InsertionPoint(block):
            yielded += _inline_body(c.regions[0].blocks[0], env)
    with InsertionPoint(block):
        Operation.create("pytorchsim.yield", operands=yielded, loc=consumers[-1].location)
    for old, new in zip([result, *results], fused.results):
        old.replace_all_uses_with(new)
    for c in consumers:
        c.erase()
    dot.erase()


def fuse_mask_into_dot(dot, k, held, bounds):
    """The fused dot `dot`, on memrefs, with its output at operand `k`, one indexed as the product is, written where
    each index of `bounds` {axis: (low, high)} is in [low, high) and what `held`, a tile of its shape, holds
    elsewhere."""
    from mlir.dialects import arith
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, MemRefType, Operation)
    _, _, _, n_out, n_in, n_bound = operand_segments(dot)
    operands, maps = list(dot.operands), list(ArrayAttr(dot.attributes["consumer_maps"]))
    end, body = 3 + n_out + n_in, dot.regions[0].blocks[0]
    with InsertionPoint(dot), dot.location:
        fused = Operation.create(
            FUSED_DOT_OP, operands=[*operands[:end], held, *operands[end:]],
            attributes={**dict(attrs_of(dot)),
                        "consumer_maps": ArrayAttr.get([*maps, AffineMapAttr.get(AffineMap.get_identity(2))]),
                        "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1, 1, n_out, n_in + 1, n_bound])},
            regions=1)
    old = list(body.arguments)
    types = [a.type for a in old]
    block = fused.regions[0].blocks.append(*types[:1 + n_in], MemRefType(held.type).element_type, *types[1 + n_in:])
    args = list(block.arguments)
    before, index = args[1 + n_in], args[-2:]
    with InsertionPoint(block), dot.location:
        results = _inline_body(body, dict(zip(old, args[:1 + n_in] + args[2 + n_in:])))
        inside = None
        for axis, (low, high) in bounds.items():
            for pred, bound in ((arith.CmpIPredicate.sge, low), (arith.CmpIPredicate.slt, high)):
                if pred == arith.CmpIPredicate.sge and const_int(bound) == 0:
                    continue
                one = arith.CmpIOp(pred, index[axis], bound).result
                inside = one if inside is None else arith.AndIOp(inside, one).result
        results[k - 3] = arith.SelectOp(inside, results[k - 3], before).result
        Operation.create("pytorchsim.yield", operands=results)
    dot.erase()
    return fused


def _get_backward_slice(op, within):
    """The ops of the set `within` that `op` transitively depends on."""
    backward_slice, worklist = set(), [op]
    while worklist:
        producers = {producer_op(v) for v in _get_used_values(worklist.pop())} & within - backward_slice
        backward_slice |= producers
        worklist += producers
    return backward_slice


def _get_used_values(op):
    """The operands of `op` and of the ops nested in it."""
    return [v for o in (op, *walk(op)) for v in o.operands]


def _sink_reshapes(func, producers=None):
    """Sinks each reshape of an elementwise producer's result, or each expansion of a result of `producers`, below its
    elementwise consumers and reductions: these then iterate over the dims of the producer and can be fused with it."""
    worklist = [o for o in walk(func) if name_of(o) in _REASSOCIATIONS]
    while worklist:
        reshape = worklist.pop(0)
        producer = producer_op(reshape.operands[0])
        if (name_of(producer) in producers and name_of(reshape) != _COLLAPSE if producers
                else _is_elementwise_producer(producer) and _preserves_vector_length(reshape)):
            for consumer in [o for o in walk(func) if reshape.results[0] in list(o.operands)]:
                worklist += _sink_reshape(consumer, reshape, preserve_fusion=not producers)


def _preserves_vector_length(reshape):
    """Whether iterating over the operand of `reshape` instead of its result splits neither the lane dim nor the vector
    loop into partial register groups."""
    from mlir.ir import RankedTensorType
    from ...contract import machine
    source_type, groups = RankedTensorType(reshape.operands[0].type), reassoc_groups(reshape)
    if groups[:1] != [[0]] or not all(RankedTensorType(v.type).has_static_shape
                                      for v in (reshape.operands[0], reshape.results[0])):
        return False
    splits_inner_dim = name_of(reshape) == _COLLAPSE and len(groups[-1]) > 1
    inner_bits = source_type.shape[-1] * elem_bytes(source_type.element_type) * 8
    return not splits_inner_dim or inner_bits % machine.VLEN_BITS == 0


def _sink_reshape(consumer, reshape, preserve_fusion):
    """Rewrites `consumer` over the dims of the operand of `reshape`; returns the reshapes of its results. Left as is if
    an indexing map splits a reassociation group, the body uses linalg.index, or (`preserve_fusion`) another operand
    could then not be fused."""
    from mlir.dialects import linalg
    from mlir.ir import AffineDimExpr, AffineMap, InsertionPoint
    reshaped, groups, collapse = reshape.results[0], reassoc_groups(reshape), name_of(reshape) == _COLLAPSE
    if name_of(consumer) == "linalg.reduce":
        _sink_reshape_below_reduction(consumer, reshape)
        return []
    if not _is_elementwise_producer(consumer) or any(name_of(o) == "linalg.index" for o in walk(consumer)):
        return []
    rank, n_in = len(groups) if collapse else rank_of(reshaped), len(consumer.operands) - len(consumer.results)
    maps = indexing_maps(consumer)
    if rank_of(consumer.results[0]) != rank or AffineMap.get_identity(rank) not in [
            indexing_map for operand, indexing_map in zip(consumer.operands, maps) if operand == reshaped]:
        return []
    source_dims = []
    for k, (operand, indexing_map) in enumerate(zip(consumer.operands, maps)):
        axes = [e.position if isinstance(e, AffineDimExpr) else None for e in indexing_map.results]
        if None in axes:
            return []
        operand_dims = [groups[d] for d in axes] if collapse else _match_reassociation(indexing_map, groups)
        if operand_dims is None:
            return []
        lane_dims = operand_dims[0] if collapse else groups[operand_dims[0]] if operand_dims else []
        is_reshaped = (any(len(r) > 1 for r in (operand_dims if collapse else [groups[d] for d in operand_dims]))
                       and _get_equal_reshape_source(operand, reshape) is None)
        if preserve_fusion and (len(lane_dims) > 1
                                or k < n_in and is_reshaped and _is_fusible_into_consumer(operand)):
            return []
        source_dims.append(operand_dims)
    source_rank = rank_of(reshape.operands[0])
    with InsertionPoint(consumer):
        operands = [_reshape_operand(operand, reshape, t) for operand, t in zip(consumer.operands, source_dims)]
        new_maps = [AffineMap.get(source_rank, 0, [AffineDimExpr.get(d) for d in (sum(t, []) if collapse else t)])
                    for t in source_dims]
        new, new_body = _generic(operands[:n_in], operands[n_in:], new_maps, [parallel_iterator()] * source_rank,
                                 consumer.location)
        body = consumer.regions[0].blocks[0]
        with InsertionPoint(new_body):
            linalg.YieldOp(_inline_body(body, dict(zip(body.arguments, new_body.arguments))))
        result_reshapes = [_create_reshape(r, a.type, groups, collapse) for a, r in zip(consumer.results, new.results)]
    for a, r in zip(consumer.results, result_reshapes):
        a.replace_all_uses_with(r)
    op_of(consumer).erase()
    return [op_of(r.owner) for r in result_reshapes]


def _sink_reshape_below_reduction(reduction, reshape):
    """Rewrites `reduction`, which reduces whole reassociation groups of `reshape`, over the dims of the operand of
    `reshape`."""
    from mlir.ir import DenseI64ArrayAttr
    from ...support.vector_loops import REDUCE_KIND
    groups, collapse = reassoc_groups(reshape), name_of(reshape) == _COLLAPSE
    reduced = _get_fusible_reduced_dims(reduction)
    if reduction.operands[0] != reshape.results[0] or not reduced:
        return
    if collapse:
        parallel_groups = [r for d, r in enumerate(groups) if d not in reduced]
        reduced_dims = [d for k in reduced for d in groups[k]]
    else:
        parallel_groups = [r for r in groups if not set(r) <= set(reduced)]
        reduced_dims = [k for k, r in enumerate(groups) if set(r) <= set(reduced)]
    block = reduction.regions[0].blocks[0]
    combiner, acc = producer_op([o.operation for o in block.operations][-1].operands[0]), block.arguments[1]
    if any(len(r) > 1 for r in parallel_groups) or name_of(combiner) not in REDUCE_KIND \
            or acc not in list(combiner.operands) or len(list(acc.uses)) != 1:
        return
    reduction.operands[0] = reshape.operands[0]
    reduction.attributes["dimensions"] = DenseI64ArrayAttr.get(reduced_dims)


def _interchange_to_result_order(func):
    """Interchanges the loops of each parallel linalg.generic so that the indexing map of its results, if they share one
    permutation, is the identity."""
    from mlir.ir import AffineMap, ArrayAttr, IntegerAttr
    for op in [o for o in walk(func) if name_of(o) == "linalg.generic" and o.results]:
        n_in, maps = len(op.operands) - len(op.results), indexing_maps(op)
        if (any(m != maps[-1] for m in maps[n_in:]) or not maps[-1].is_permutation
                or maps[-1] == AffineMap.get_identity(maps[-1].n_dims)
                or any(t != parallel_iterator() for t in ArrayAttr(op.attributes["iterator_types"]))):
            continue
        axes = _get_axes(maps[-1])
        set_indexing_maps(op, _get_maps_over(op, len(maps) - 1))
        for index in [o for o in walk(op) if name_of(o) == "linalg.index"]:
            dim = IntegerAttr(index.attributes["dim"])
            index.attributes["dim"] = IntegerAttr.get(dim.type, axes[dim.value])


def _hoist_expansions(func):
    """Hoists each tensor.expand_shape that a fusible linalg.reduce reads above the elementwise op that computes its
    operand: the op then iterates over the dims of the reduction and can be fused with it."""
    from mlir.ir import RankedTensorType
    collapses = []
    for expand in [o for o in walk(func) if name_of(o) == "tensor.expand_shape"]:
        result, groups = expand.results[0], reassoc_groups(expand)
        users = [op_of(u.owner) for u in result.uses]
        if not any(name_of(o) == "linalg.reduce" and _get_fusible_reduced_dims(o) for o in users):
            continue
        producer, result_type = producer_op(expand.operands[0]), RankedTensorType(result.type)
        if (_is_elementwise_producer(producer) and result_type.has_static_shape
                and _keeps_lane_dim(groups[0], result_type.shape)):
            collapses += _expand_dims(producer, groups, result_type.shape)
            producer = producer_op(expand.operands[0])
        if producer in collapses and producer.operands[0].type == result.type and reassoc_groups(producer) == groups:
            result.replace_all_uses_with(producer.operands[0])
            expand.erase()
    for collapse in collapses:
        if not list(collapse.results[0].uses):
            collapse.erase()


def _keeps_lane_dim(group, shape):
    """Whether the dims `group` that the first dim of a tile is expanded into are the lanes, then the rows of a lane."""
    from ...contract import machine
    sizes = [shape[d] for d in group if shape[d] != 1]
    return len(sizes) < 2 or sizes[0] == machine.VECTORLANE_SIZE


def _expand_dims(op, groups, shape):
    """Rewrites the elementwise `op` over dims of sizes `shape`, its dim d expanded into the dims groups[d]; returns the
    tensor.collapse_shape ops that give its results their types."""
    from mlir.dialects import linalg, tensor
    from mlir.ir import AffineDimExpr, AffineMap, InsertionPoint, IntegerAttr, RankedTensorType
    operands, maps, n_in = [], [], len(op.operands) - len(op.results)
    with InsertionPoint(op):
        for operand, indexing_map in zip(op.operands, indexing_maps(op)):
            exprs, sizes, reassociation = [], [], []
            for size, expr in zip(RankedTensorType(operand.type).shape, indexing_map.results):
                dims = groups[expr.position] if isinstance(expr, AffineDimExpr) else None
                reassociation.append(list(range(len(exprs), len(exprs) + len(dims or [expr]))))
                exprs += [AffineDimExpr.get(d) for d in dims] if dims else [expr]
                sizes += [shape[d] for d in dims] if dims else [size]
            maps.append(AffineMap.get(len(shape), 0, exprs))
            if _is_empty(operand):
                operand = tensor.EmptyOp(sizes, _elem_type(operand)).result
            elif len(sizes) != len(reassociation):
                expanded_type = RankedTensorType.get(sizes, _elem_type(operand))
                operand = _create_reshape(operand, expanded_type, reassociation, False)
            operands.append(operand)
        new, block = _generic(operands[:n_in], operands[n_in:], maps, [parallel_iterator()] * len(shape), op.location)
        collapses = [_create_reshape(r, a.type, groups, True) for a, r in zip(op.results, new.results)]
    body = op.regions[0].blocks[0]
    values = dict(zip(body.arguments, block.arguments))
    with InsertionPoint(block):
        for index in [o.operation for o in body.operations if name_of(o) == "linalg.index"]:
            dim = IntegerAttr(index.attributes["dim"]).value
            values[index.results[0]] = _build_collapsed_index(groups[dim], shape, is_lane_dim=dim == 0)
        linalg.YieldOp(_inline_body(body, values))
    for a, r in zip(op.results, collapses):
        a.replace_all_uses_with(r)
    op_of(op).erase()
    return [producer_op(r) for r in collapses]


def _build_collapsed_index(group, shape, is_lane_dim):
    """The index in the dim that the dims `group` of sizes `shape` collapse to: row-major, but in the first dim of a
    tile the lane is the innermost."""
    from mlir.dialects import arith, linalg
    from ...support.ir_utils import const_index
    dims = [d for d in group if shape[d] != 1] or group[:1]
    index, stride = None, 1
    for d in reversed(dims[1:] + dims[:1] if is_lane_dim else dims):
        term = linalg.IndexOp(d).result
        if stride != 1:
            term = arith.MulIOp(term, const_index(stride)).result
        index = term if index is None else arith.AddIOp(index, term).result
        stride *= shape[d]
    return index


def _get_equal_reshape_source(value, reshape):
    """The operand of the op that defines `value`, if that op is a reshape equal to `reshape`; else None."""
    producer = producer_op(value)
    is_equal = (name_of(producer) == name_of(reshape) and reassoc_groups(producer) == reassoc_groups(reshape)
                and producer.operands[0].type.shape == reshape.operands[0].type.shape)
    return producer.operands[0] if is_equal else None


def _is_fusible_into_consumer(value):
    """Whether `value` is fused into its consumer and never stored: the result of an elementwise op or a dot with a
    single use, or of a cast, broadcast or fill, which are rematerialized. A reshape between them would prevent that."""
    producer = producer_op(value)
    if name_of(producer) in ("arith.constant", "linalg.fill") or _is_cast(producer) or _is_broadcast(producer):
        return True
    return name_of(producer) in ("linalg.generic", *_ARRAY_OPS) and len(list(value.uses)) == 1


def _reshape_operand(operand, reshape, operand_dims):
    """`operand` reshaped by the inverse of `reshape`: expanded where `reshape` collapses. `operand_dims`: for each dim
    of `operand` the dims it is expanded to, or the reassociation groups its dims are collapsed to."""
    from mlir.dialects import tensor
    from mlir.ir import RankedTensorType
    groups, collapse = reassoc_groups(reshape), name_of(reshape) == _COLLAPSE
    operand_type, source = RankedTensorType(operand.type), _get_equal_reshape_source(operand, reshape)
    covers_all_dims = operand_dims == (groups if collapse else list(range(len(groups))))
    if covers_all_dims and source is not None:
        return source
    operand_groups = operand_dims if collapse else [groups[k] for k in operand_dims]
    if all(len(r) == 1 for r in operand_groups):
        return operand
    ends = list(itertools.accumulate(len(r) for r in operand_groups))
    reassociation = [list(range(e - len(r), e)) for e, r in zip(ends, operand_groups)]
    if collapse:
        source_shape = RankedTensorType(reshape.operands[0].type).shape
        shape = [source_shape[d] for r in operand_dims for d in r]
    else:
        shape = [math.prod(operand_type.shape[d] for d in r) for r in reassociation]
    if _is_empty(operand):
        return tensor.EmptyOp(shape, operand_type.element_type).result
    return _create_reshape(operand, RankedTensorType.get(shape, operand_type.element_type), reassociation, not collapse)


def _create_reshape(value, result_type, groups, collapse):
    """`value` collapsed, or expanded, to `result_type` with the reassociation `groups`."""
    from mlir.dialects import tensor
    from .merge_dot_rows import reassociation
    if collapse:
        return tensor.CollapseShapeOp(result_type, value, reassociation(groups)).result
    return tensor.ExpandShapeOp(result_type, value, reassociation(groups), [], list(result_type.shape)).result


def _match_reassociation(m, groups):
    """The reassociation groups that the results of the map `m` cover, each whole and in order, or None."""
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


def _rewrite_loop_carried_reductions(func):
    """Rewrites a loop that accumulates a tensor elementwise, reduced after the loop by the same op and from its
    identity, over the lanes or not: each iteration reduces its own tensor into the result, which the loop carries. So
    does one that accumulates under a mask, or through reshapes that only drop unit dims."""
    for loop in [o for o in walk(func) if name_of(o) == "scf.for"]:
        for i in range(len(loop.results)):
            while _rewrite_loop_carried_reduction(loop, i):
                pass


def _rewrite_loop_carried_reduction(loop, i):
    """Moves the reduction of result `i` of `loop` into it; whether there is one to move."""
    from mlir.ir import InsertionPoint
    body = loop.regions[0].blocks[0]
    terminator, carry, result = _get_terminator(body), body.arguments[1 + i], loop.results[i]
    if _get_single_user(carry) is None or _get_single_user(result) is None:
        return False
    units, reads = _unit_reshapes(carry, terminator.operands[i], result), []
    tile = units[2].results[0] if units else carry
    accumulate, user = _with_its_masks(lambda: _get_single_user(tile)), _get_single_user(result)
    while name_of(user) in _REASSOCIATIONS + _CONVERSIONS:
        reads.append(user)
        user = _get_single_user(user.results[0])
    reduction, yielded = user, units[1].operands[0] if units else terminator.operands[i]
    destinations = [producer_op(v) for read in reads for v in list(read.operands)[1:]]
    if name_of(reduction) != "linalg.reduce" or len(reduction.operands) != 2 \
            or name_of(accumulate) not in ("linalg.generic", "linalg.reduce") or len(accumulate.results) != 1 \
            or yielded != accumulate.results[0] or len(list(yielded.uses)) != 1 \
            or any(o is None or len(o.operands) for o in destinations):
        return False
    combiner = [name_of(o) for o in reduction.regions[0].blocks[0].operations][:-1]
    inits = [producer_op(loop.operands[3 + i]), producer_op(reduction.operands[1])]
    if len(combiner) != 1 or combiner[0] not in _COMBINERS or any(
            name_of(o) != "linalg.fill" or _const_number(o.operands[0]) != _COMBINERS[combiner[0]]
            or not _is_empty(o.operands[1]) for o in inits):
        return False
    with InsertionPoint(accumulate):
        value = _build_contribution(accumulate, tile, combiner[0], inits[0], loop)
    if value is None:
        return False
    with InsertionPoint(loop):
        init = _clone_with(inits[1], [producer_op(v).clone().results[0] for v in inits[1].operands])
    with InsertionPoint(terminator):
        for read in reads[len(units[:1]):]:
            made = [producer_op(v).clone().results[0] for v in list(read.operands)[1:]]
            value = _clone_with(read, [value, *made])
        terminator.operands[i] = _clone_with(reduction, [value, carry])
    loop.operands[3 + i] = init
    for v in (carry, result):
        v.set_type(reduction.results[0].type)
    reduction.results[0].replace_all_uses_with(result)
    for dead in [reduction, *reversed(reads), *units[1:2], accumulate, *units[2:], *inits, *destinations]:
        if not any(list(r.uses) for r in dead.results):
            dead.erase()
    return True


def _get_single_user(value):
    uses = list(value.uses)
    return op_of(uses[0].owner) if len(uses) == 1 else None


def _clone_with(op, operands):
    """The result of a clone of `op` that takes `operands`."""
    new = op.operation.clone()
    for k, v in enumerate(operands):
        new.operands[k] = v
    return new.results[0]


def _build_contribution(accumulate, carry, combiner, init, loop):
    """What the generic `accumulate` combines with `carry` by the op `combiner`, alone: from the clone of `init` where
    it reduces into `carry`, and the identity where a mask keeps `carry`. None where it reads `carry` otherwise."""
    from mlir.ir import InsertionPoint
    n_in, k = len(accumulate.operands) - 1, next(k for k, v in enumerate(accumulate.operands) if v == carry)
    block = accumulate.regions[0].blocks[0]
    acc, combine, keep = block.arguments[k], producer_op(_get_terminator(block).operands[0]), None
    if name_of(combine) == "arith.select" and combine.operands[2] == acc and len(list(combine.results[0].uses)) == 1:
        combine, keep = producer_op(combine.operands[1]), combine
    if name_of(combine) != combiner or len(list(acc.uses)) != (2 if keep else 1) or acc not in list(combine.operands) \
            or len(list(combine.results[0].uses)) != 1:
        return None
    if k == n_in:
        if init.results[0].type != carry.type:
            return None
        start = _clone_with(init, [init.operands[0], producer_op(init.operands[1]).clone().results[0]])
        return _clone_with(accumulate, [*list(accumulate.operands)[:k], start])
    if name_of(accumulate) != "linalg.generic" or list(block.arguments[n_in].uses):
        return None
    maps = indexing_maps(accumulate)
    if maps[k] != maps[n_in]:
        return None
    value = combine.operands[1 - list(combine.operands).index(acc)]
    if keep:
        on, identity = keep.operands[0], _COMBINERS[combiner]
        if identity != 0 or not any(
                _is_zero_where_off(value, on, accumulate, loop, d) for d in range(maps[k].n_dims)):
            with InsertionPoint(keep):
                value = _where_on(on, value, identity)
        keep.results[0].replace_all_uses_with(value)
        keep.erase()
    else:
        combine.results[0].replace_all_uses_with(value)
    combine.erase()
    kept = [j for j in range(n_in + 1) if j != k]
    new, body = _generic([accumulate.operands[j] for j in kept[:-1]], [accumulate.operands[n_in]],
                         [maps[j] for j in kept], list(_get_iterators(accumulate)), accumulate.location)
    from mlir.dialects import linalg
    with InsertionPoint(body):
        linalg.YieldOp(_inline_body(block, {block.arguments[j]: a for j, a in zip(kept, body.arguments)}))
    return new.results[0]


def _get_iterators(generic):
    from mlir.ir import ArrayAttr
    return ArrayAttr(generic.attributes["iterator_types"])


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
    """The op `find` finds, a generic making the masks it reads (_fuse_index_producer) itself, found again after
    each."""
    while True:
        gen = find()
        if name_of(gen) != "linalg.generic" or not any(
                _is_index_producer(mk) and _fuse_index_producer(gen, n, mk)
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


def fuse_producers_into_reductions(module, func, trimmed=False):
    """A `linalg.reduce` of one input that an all-parallel generic makes, as it is or through a
    `tensor.expand_shape`, and no one else reads becomes one generic over the reduce's dims: the producer's inputs
    expanded alike, the reduce's init, and a body that runs the producer's then combines into the init."""
    for red in [o for o in walk(func) if name_of(o) == "linalg.reduce"]:
        _fuse_producer_into_reduction(module, red, trimmed)


def _fuse_producer_into_reduction(module, red, trimmed):
    """`red` fused with its producer, or None where it is not. Until the tiles are `trimmed`, a producer behind an
    expand_shape that reads its indices stays: its masks say how far the tile is read, along the tile's own axes. So
    does one no input of which runs along a reduced dim: the dim's size would be in no operand."""
    from mlir.ir import (
        AffineDimExpr, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, IntegerAttr, Operation,
        RankedTensorType)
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
    rank, dims = rank_of(src), _get_fusible_reduced_dims(red)
    if not dims:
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
    if view and (any(n < 0 for n in shape) or not _keeps_lane_dim(groups[0], shape)):
        return None
    axis_of = {AffineDimExpr(e).position: a for a, e in enumerate(maps[-1].results)}
    by_dim = [groups[axis_of[d]] for d in range(len(groups))]
    reads = [_read_through(v, m, by_dim, shape) for v, m in zip(prod.operands[:n_in], maps)]
    if None in reads or not _are_dims_bounded([m for _, m, _ in reads], dims):
        return None
    kept, iterators = _get_reduction_space(rank, dims)
    out_ty = RankedTensorType(red.results[0].type)
    with InsertionPoint(red):
        ins = [_expanded(v, sizes) for v, _, sizes in reads]
        gen = Operation.create(
            "linalg.generic", results=[out_ty], operands=ins + [init],
            attributes={
                "indexing_maps": ArrayAttr.get([AffineMapAttr.get(m) for m in [m for _, m, _ in reads] + [kept]]),
                "iterator_types": ArrayAttr.get(iterators),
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
                env[o.results[0]] = _build_collapsed_index(group, shape, group == groups[0])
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


def _fuse_sibling_reductions(func):
    """Fuses two linalg.reduce ops of one input over the same dims, with different inits, into one generic with both
    inits as outputs (sibling fusion, as XLA does for a row's min and max)."""
    from mlir.dialects import linalg
    from mlir.ir import AffineMap, InsertionPoint
    while True:
        found = _find_sibling_reductions(func)
        if found is None:
            return
        a, b, at = found
        src = a.operands[0]
        rank = rank_of(src)
        kept, iterators = _get_reduction_space(rank, _get_fusible_reduced_dims(a))
        if at == a and not _dominates(b.operands[1], a):
            fill = op_of(b.operands[1].owner)
            for o in [op_of(v.owner) for v in fill.operands if not _dominates(v, a)] + [fill]:
                o.operation.move_before(a.operation)
        with InsertionPoint(at):
            new, blk = _generic([src], [a.operands[1], b.operands[1]],
                                [AffineMap.get_identity(rank), kept, kept], iterators, b.location)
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


def _find_sibling_reductions(func):
    """(a, b, at): two sibling reductions in one block, a first, and the one the fused op replaces: b if no use of
    a's result precedes it, else a if b's init (or its linalg.fill) and captured values are available there. Or None."""
    reds = [o for o in walk(func) if name_of(o) == "linalg.reduce" and _get_fusible_reduced_dims(o)]
    for i, a in enumerate(reds):
        for b in reds[i + 1:]:
            if not _is_one_tile(a.operands[0], b.operands[0]) or b.operation.block != a.operation.block \
                    or _get_fusible_reduced_dims(b) != _get_fusible_reduced_dims(a) \
                    or b.operands[1] == a.operands[1] or b.operands[1] == a.results[0]:
                continue
            if all(op_of(u.owner) != b and _is_at_or_after(op_of(u.owner), b) for u in a.results[0].uses):
                return a, b, b
            init = b.operands[1]
            fill = op_of(getattr(init, "owner", None))
            movable = name_of(fill) == "linalg.fill" and len(list(init.uses)) == 1 \
                and all(_dominates(v, a) or _is_empty(v) for v in fill.operands)
            if (_dominates(init, a) or movable) and all(_dominates(v, a) for v in _get_captured_values(b)):
                return a, b, a
    return None


def _is_one_tile(a, b):
    """Whether `a` and `b` are one value, or one expand_shape of one value made twice."""
    p, q = producer_op(a), producer_op(b)
    return a == b or name_of(p) == name_of(q) == "tensor.expand_shape" and p.operands[0] == q.operands[0] \
        and a.type == b.type and reassoc_groups(p) == reassoc_groups(q)


def _get_fusible_reduced_dims(red):
    """The dims `red` reduces, if it has one input and the lane dim is not among them; else none."""
    if len(red.operands) != 2 or reduces_lane_dim(red):
        return []
    return sorted(int_array(red.attributes["dimensions"]))


def _get_reduction_space(rank, reduced):
    """The indexing map of an output that the dims `reduced` of `rank` dims are reduced into, and the iterator types."""
    from mlir.ir import AffineDimExpr, AffineMap, Attribute
    reduction = Attribute.parse("#linalg.iterator_type<reduction>")
    return (AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank) if d not in reduced]),
            [reduction if d in reduced else parallel_iterator() for d in range(rank)])


def reduces_lane_dim(red):
    """Whether `red` reduces the lane dimension (dim 0 of a distributed tensor). It is lowered to a cross-lane
    operation and therefore not fused."""
    from mlir.ir import ShapedType
    shape = list(ShapedType(red.operands[0].type).shape)
    return 0 in list(int_array(red.attributes["dimensions"])) and not is_uniform_shape(shape)


def _fuse_consumers_into_producers(func):
    """Fuses into a producer its elementwise consumers over the same iteration space, as further outputs, and its
    reductions. A result stays an output only while it has another use."""
    failed = {}
    while True:
        for g in [o for o in walk(func) if hash(o) not in failed and _is_elementwise_producer(o)]:
            seen = _get_fusion_dependencies(g)
            changed = {hash(x) for x in seen + walk(g) + [x for u in seen[1:] for r in u.results
                                                          for x in _get_users(r)]}
            if _fuse_elementwise_consumer(g) or _fuse_reduction_consumer(g):
                failed = {f: s for f, s in failed.items() if not s & changed}
                break
            failed[hash(g)] = {hash(x) for x in seen}
        else:
            break
    for g in [o for o in walk(func) if name_of(o) == "linalg.generic" and len(o.results) > 1]:
        remove_unused_outputs(g)


def _get_fusion_dependencies(g):
    """The ops whose change can turn a failed fusion of `g` into a possible one: `g`, the users of its results and
    the bodies of the generics and reduces among them. They are compared by hash while they live."""
    return [g] + [x for r in g.results for x in _get_users(r)]


def _get_users(v):
    """The users of `v`, and the ops in the body of each linalg.generic or linalg.reduce among them."""
    out = []
    for u in v.uses:
        o = op_of(u.owner)
        out += [o] + (walk(o) if o.name in ("linalg.generic", "linalg.reduce") else [])
    return out


def _is_elementwise_producer(op):
    """Whether `op` is a linalg.generic with parallel iterators only, identity output maps and no use of its outputs'
    initial values."""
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


def _are_dims_bounded(maps, dims):
    """Whether each of `dims` occurs in one of `maps`, which gives its loop a bound."""
    from mlir.ir import AffineDimExpr
    return set(dims) <= {e.position for m in maps for e in m.results if isinstance(e, AffineDimExpr)}


def _is_at_or_after(user, anchor):
    """Whether `user`, or its ancestor in the block of `anchor`, is `anchor` or follows it; False if it has no
    ancestor in that block."""
    o, block = user.operation, anchor.operation.block
    while o.name != "func.func" and o.block != block:
        o = o.parent
    return o.name != "func.func" and (o == anchor.operation or anchor.operation.is_before_in_block(o))


def _is_empty(v):
    return name_of(op_of(getattr(v, "owner", None))) == "tensor.empty"


def _is_unwritten(v):
    """Whether `v` is an empty tensor or an expansion of one."""
    return _is_empty(v) or name_of(producer_op(v)) == "tensor.expand_shape" and _is_empty(producer_op(v).operands[0])


def _get_captured_values(op):
    """The values used in the body of `op` and defined outside it."""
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
        if o.name in ("linalg.yield", "pytorchsim.yield"):
            return [env.get(v, v) for v in o.operands]
        if o.name == "linalg.index" and o.results[0] in env:
            continue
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


def _fuse_elementwise_consumer(g):
    """Fuses into the producer `g` an elementwise consumer `e` over the same iteration space whose other operands
    dominate `g`. Not fused: a conditionally executed `e`, a contiguous access with a row-wise one (unless `e` is a
    cast), and outputs that together exceed the scratchpad."""
    from mlir.dialects import linalg
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr, InsertionPoint
    rank = rank_of(g.results[0])
    for j, r in enumerate(g.results):
        for e in dict.fromkeys(op_of(u.owner) for u in r.uses):
            if not _is_elementwise_producer(e) or rank_of(e.results[0]) != rank or _is_conditionally_executed(e, g):
                continue
            e_in = len(e.operands) - len(e.results)
            emaps = [AffineMapAttr(m).value for m in ArrayAttr(e.attributes["indexing_maps"])]
            reads = [k for k in range(e_in) if e.operands[k] in list(g.results)]
            if any(emaps[k] != AffineMap.get_identity(rank) for k in reads):
                continue
            if _has_contiguous_access(g) != _has_contiguous_access(e) and not _is_cast(e):
                continue
            if any(e.operands[k] not in list(g.results) and not _dominates(e.operands[k], g)
                   for k in range(e_in)):
                continue
            if not all(_dominates(v, g) for v in _get_captured_values(e)):
                continue
            kept = [v for v in g.results if any(op_of(u.owner) != e for u in v.uses)]
            if not _fits_scratchpad(kept + list(e.results)):
                continue
            # Two outputs cannot be written over one tile; of an empty one each gets a buffer of its own.
            inits, outs = list(g.operands)[len(g.operands) - len(g.results):], []
            for o in list(e.operands)[e_in:]:
                if o in inits and not _is_empty(o):
                    break
                inits.append(o)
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


def _is_conditionally_executed(op, before):
    """Whether `op` is nested in an scf.if after `before`. Fusing it would execute it unconditionally, and the emptied
    branch would fold to a select of tensors, which has no lowering."""
    op = op.operation
    while op.block != before.operation.block:
        op = op.parent
        if op.name == "scf.if":
            return True
    return False


def _fits_scratchpad(tiles):
    """Whether the per-lane size of the tensors `tiles` together is within the scratchpad budget."""
    from mlir.ir import RankedTensorType
    from ...contract import machine
    types = [RankedTensorType(v.type) for v in tiles]
    return sum(lane_rounds(t.shape[0], machine.VECTORLANE_SIZE) * math.prod(t.shape[1:]) * elem_bytes(t.element_type)
               for t in types if t.rank) <= machine.subtarget().spad_budget


def _has_contiguous_access(op):
    """Whether vectorize lowers the elementwise `op` to one contiguous loop per lane: all indexing maps are equal, or a
    lane holds a single row. An `op` that broadcasts a value along a row is lowered row by row."""
    from mlir.ir import RankedTensorType
    from ...contract import machine
    maps, shape = indexing_maps(op), RankedTensorType(op.results[0].type).shape
    rows = lane_rounds(shape[0], machine.VECTORLANE_SIZE) * math.prod(shape[1:-1]) if len(shape) > 1 else 1
    return rows == 1 or all(m == maps[0] for m in maps)


def _fuse_reduction_consumer(g):
    """Fuses into the producer `g` a linalg.reduce over the trailing dims of one of its results, or over dims of an
    expand_shape of it, whose init can be computed before `g`: one generic in the place of `g`, over the dims of the
    reduce's operand, with the outputs of `g` and the reduction's."""
    from mlir.ir import AffineMapAttr, ArrayAttr, InsertionPoint
    for j, r in enumerate(g.results):
        for user in dict.fromkeys(op_of(u.owner) for u in r.uses):
            view = user if name_of(user) == "tensor.expand_shape" and len(list(user.results[0].uses)) == 1 else None
            red = op_of(next(iter(view.results[0].uses)).owner) if view else user
            tile = view.results[0] if view else r
            if name_of(red) != "linalg.reduce" or red.operands[0] != tile or red.block != g.block:
                continue
            dims = list(int_array(red.attributes["dimensions"]))
            if not (_is_expansion_reduced_in_its_lanes(g, view, red) if view
                    else _get_fusible_reduced_dims(red)):
                continue
            ops = [o.operation for o in g.block.operations]
            between = [o for o in ops[ops.index(g) + 1:ops.index(red)] if view is None or o != view]
            init_slice = _get_backward_slice(red, set(between))
            if any(not o.name.startswith(_SPECULATABLE) or g in [producer_op(v) for v in _get_used_values(o)]
                   for o in init_slice):
                continue
            g_in = len(g.operands) - len(g.results)
            if red.operands[1] in list(g.operands)[g_in:]:
                continue
            gmaps = [AffineMapAttr(m).value for m in ArrayAttr(g.attributes["indexing_maps"])]
            groups = reassoc_groups(view) if view else [[d] for d in range(rank_of(r))]
            reads = [_read_through(v, m, groups, list(tile.type.shape)) for v, m in zip(g.operands, gmaps)]
            if None in reads:
                continue
            read_on = [m for (_, m, _), x in zip(reads[g_in:], g.results)
                       if any(op_of(u.owner) != user for u in x.uses)]
            if not _are_dims_bounded([m for _, m, _ in reads[:g_in]] + read_on, dims):
                continue                # nothing left would bound the loop of a reduced dim
            for o in [o for o in between if o in init_slice]:
                o.move_before(g)
            results = _fuse_reduction(g, j, red, dims, reads)
            if view:
                view.erase()
            for a, b in zip(g.results, results):
                if list(a.uses):
                    if view:
                        with InsertionPoint.after(producer_op(b)):
                            b = _create_reshape(b, a.type, groups, True)
                    a.replace_all_uses_with(b)
            g.erase()
            return True
    return False


def _is_expansion_reduced_in_its_lanes(g, view, red):
    """Whether `red` reduces dims of `view`, an expansion of a result of `g`, each lane its own elements: the lanes are
    split off whole, no index of `g` still says how far a tile is read, and `g` reads no product, whose dot takes it."""
    shape = list(view.results[0].type.shape)
    return (len(red.operands) == 2 and not reduces_lane_dim(red) and all(n >= 0 for n in shape)
            and _keeps_lane_dim(reassoc_groups(view)[0], shape)
            and not any(name_of(o) == "linalg.index" for o in walk(g))
            and not any(name_of(producer_op(v)) == DOT_OP for v in g.operands))


def _fuse_reduction(g, j, red, dims, reads):
    """The results of one generic in the place of `g` that takes the operands of `g` as `reads` (_read_through) says and
    makes the results of `g`, then that of `red`, which reduces `dims` of result `j` and is erased."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint
    g_in = len(g.operands) - len(g.results)
    kept, iterators = _get_reduction_space(reads[0][1].n_dims, dims)
    with InsertionPoint(g):
        operands = [_expanded(v, sizes) for v, _, sizes in reads]
        new, blk = _generic(operands[:g_in], operands[g_in:] + [red.operands[1]], [m for _, m, _ in reads] + [kept],
                            iterators, red.location)
    gb, rb = g.regions[0].blocks[0], red.regions[0].blocks[0]
    args = list(blk.arguments)
    with InsertionPoint(blk):
        made = _inline_body(gb, dict(zip(list(gb.arguments)[:g_in], args[:g_in])))
        linalg.YieldOp(made + _inline_body(rb, {rb.arguments[0]: made[j], rb.arguments[1]: args[-1]}))
    red.results[0].replace_all_uses_with(new.results[-1])
    red.erase()
    return list(new.results)[:-1]


def remove_unused_outputs(g):
    """Rebuilds `g` without its unused outputs whose init is unwritten, those that repeat another output among them."""
    from mlir.dialects import linalg
    from mlir.ir import AffineMapAttr, ArrayAttr, InsertionPoint
    n_out = len(g.results)
    g_in = len(g.operands) - n_out
    blk = g.regions[0].blocks[0]
    outputs = {}
    maps = list(ArrayAttr(g.attributes["indexing_maps"]))[g_in:]
    for r, made, m in zip(g.results, _get_terminator(blk).operands, maps):
        first = outputs.setdefault((made, str(m), r.type), r)
        if first != r:
            r.replace_all_uses_with(first)
    gone = [i for i, r in enumerate(g.results)
            if not list(r.uses) and not list(blk.arguments[g_in + i].uses)
            and _is_unwritten(g.operands[g_in + i])]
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


def _rematerialize_casts_and_broadcasts(func):
    """Rematerializes each cast and broadcast at its consumers, the last first, so that its result is not stored: a cast
    is fused into a reduction, either is cloned for an elementwise consumer, with which upstream fuses it. A
    materialized one is not duplicated."""
    from mlir.ir import InsertionPoint
    for op in reversed([o for o in walk(func) if (_is_cast(o) or _is_broadcast(o)) and not _is_materialized(o)]):
        for owner, n in [(op_of(u.owner), u.operand_number) for u in op.results[0].uses]:
            if name_of(owner) == "linalg.reduce" and len(owner.operands) == 2 and n == 0:
                if _is_cast(op) and not reduces_lane_dim(owner):
                    _fuse_cast_into_reduction(owner, op)
            elif name_of(owner) == "linalg.generic" and n < len(owner.operands) - len(owner.results):
                owner.operands[n] = op.clone(ip=InsertionPoint(owner)).results[0]
        if not any(True for _ in op.results[0].uses):
            op.erase()


def _is_materialized(op):
    """Whether the result of the cast or broadcast `op` is written to the scratchpad in any case (it has a user other
    than a linalg.generic or linalg.reduce) while its source, an elementwise result with no other use, need not be."""
    source = op.operands[0]
    return _is_elementwise_producer(producer_op(source)) and len(list(source.uses)) == 1 and any(
        name_of(op_of(u.owner)) not in ("linalg.generic", "linalg.reduce") for u in op.results[0].uses)


def _is_broadcast(op):
    """Whether `op` is an elementwise linalg.generic that only copies or broadcasts its one input."""
    from mlir.ir import AffineConstantExpr, AffineDimExpr
    return (_is_elementwise_producer(op) and len(op.operands) == 2
            and [name_of(o) for o in walk(op)] == ["linalg.yield"]
            and op.regions[0].blocks[0].arguments[0] == _get_terminator(op.regions[0].blocks[0]).operands[0]
            and all(isinstance(e, (AffineDimExpr, AffineConstantExpr)) for e in indexing_maps(op)[0].results))


def _fuse_index_producers(func):
    """Fuses a generic without inputs, computed from its indices and constants (such as a mask), into every generic
    that consumes it. A mask is then a comparison in the consumer, where eliminate-unread-padding can read its bound."""
    for producer in [o for o in walk(func) if _is_index_producer(o)]:
        done = []
        while True:
            uses = [(op_of(u.owner), u.operand_number) for u in producer.results[0].uses]
            todo = [(o, k) for o, k in uses if name_of(o) == "linalg.generic"
                    and k < len(o.operands) - len(o.results) and (o, k) not in done]
            if not todo:
                break
            owner, n = todo[0]
            if not _fuse_index_producer(owner, n, producer):
                done.append((owner, n))
        if not any(True for _ in producer.results[0].uses):
            producer.erase()


def _is_index_producer(op):
    """Whether `op` is a linalg.generic with one output, no input and parallel iterators only, whose output map is a
    permutation and whose body uses only indices and captured values."""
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


def _fuse_index_producer(consumer, n, producer):
    """Rewrites `consumer` with the body of `producer` in place of operand `n`, indices mapped by that operand's map.
    False if the map is no projection onto dims, a captured value is unavailable, or a dim would lose its loop bound."""
    from mlir.ir import (
        AffineDimExpr, AffineMapAttr, ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, Operation)
    maps = [AffineMapAttr(m).value for m in ArrayAttr(consumer.attributes["indexing_maps"])]
    made_by = AffineMapAttr(ArrayAttr(producer.attributes["indexing_maps"])[0]).value
    try:
        at = [AffineDimExpr(e).position for e in maps[n].results]
        # the maker's dim d is the tile's dim i where its (permutation) map puts d
        own = [AffineDimExpr(e).position for e in made_by.results]
        dims = [at[own.index(d)] for d in range(len(own))]
    except ValueError:
        return False
    if not all(_dominates(v, consumer) for v in _get_captured_values(producer)):
        return False
    n_in = len(consumer.operands) - len(consumer.results)
    keep = [k for k in range(len(consumer.operands)) if k != n]
    walked = {e.position for k in keep for e in maps[k].results if isinstance(e, AffineDimExpr)}
    if len(walked) != maps[n].n_dims:
        return False
    with InsertionPoint(consumer):
        new, blk = _generic([consumer.operands[k] for k in keep if k < n_in],
                            [consumer.operands[k] for k in keep if k >= n_in],
                            [maps[k] for k in keep],
                            list(ArrayAttr(consumer.attributes["iterator_types"])), consumer.location)
    rb, mb = consumer.regions[0].blocks[0], producer.regions[0].blocks[0]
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
    for a, b in zip(consumer.results, new.results):
        a.replace_all_uses_with(b)
    consumer.erase()
    return True


def _is_cast(op):
    """An elementwise generic of one tile whose body is casts of its element and nothing else."""
    from mlir.ir import AffineMapAttr, ArrayAttr
    if name_of(op) != "linalg.generic" or len(op.operands) != 2 or len(op.results) != 1:
        return False
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
    if any(m != maps[0] or not m.is_permutation for m in maps):
        return False
    blk = op.regions[0].blocks[0]
    cur, steps = blk.arguments[0], [i.operation for i in blk.operations]
    for st in steps[:-1]:
        if st.name not in CASTS or st.operands[0] != cur:
            return False
        cur = st.results[0]
    return len(steps) > 1 and steps[-1].name == "linalg.yield" and steps[-1].operands[0] == cur


def _fuse_cast_into_reduction(red, cast):
    """Rewrites `red` to take the operand of `cast` and to cast each element in its body."""
    from mlir.ir import InsertionPoint, Operation
    src, init = cast.operands[0], red.operands[1]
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


def _select_in_the_narrow_type(func):
    """truncf(select(c, a, b)) selects in the type it is cast to, where `a` and `b` are each a constant or extended from
    that type: a selection changes no value, so neither cast is made."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint
    for cast in [o for o in walk(func) if name_of(o) == "arith.truncf"]:
        select, ty = op_of(getattr(cast.operands[0], "owner", None)), cast.results[0].type
        if name_of(select) != "arith.select" or len(list(select.results[0].uses)) != 1:
            continue
        makers = [op_of(getattr(v, "owner", None)) for v in list(select.operands)[1:]]
        extended = [name_of(m) == "arith.extf" and m.operands[0].type == ty for m in makers]
        if not any(extended) or not all(e or name_of(m) == "arith.constant" for e, m in zip(extended, makers)):
            continue
        with InsertionPoint(cast):
            arms = [m.operands[0] if e else arith.TruncFOp(ty, m.results[0]).result for e, m in zip(extended, makers)]
            got = arith.SelectOp(select.operands[0], *arms).result
        cast.results[0].replace_all_uses_with(got)
        cast.erase()
        select.erase()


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
