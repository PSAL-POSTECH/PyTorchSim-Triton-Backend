"""pytorchsim-fuse-elementwise-ops: producer-consumer and sibling fusion of elementwise ops, broadcasts and
reductions once the layouts are decided; casts are rematerialized at their consumers. Intermediate results are then
not stored in the scratchpad."""

import itertools
import math

from ...support.bank_layout import is_uniform_shape, lane_rounds
from ...support.ir_utils import (
    DOT_OP, elem_bytes, elementwise_generic, funcs, indexing_maps, int_array, name_of, op_of, parallel_iterator,
    rank_of, reassoc_groups, walk, zero_of)
from ...support.math_ops import EXTREMES

FENCE = "pytorchsim.fusion_fence"

FORBIDS = (FENCE,)

_ARRAY_OPS = (DOT_OP,)

_COLLAPSE = "tensor.collapse_shape"
_REASSOCIATIONS = (_COLLAPSE, "tensor.expand_shape")
_RESHAPES = (*_REASSOCIATIONS, "tensor.reshape")


CASTS = ("arith.extf", "arith.truncf", "arith.sitofp", "arith.uitofp", "arith.fptosi",
          "arith.fptoui", "arith.extsi", "arith.extui", "arith.trunci")

def run(module, **_opts):
    """The table of contents: fence, let upstream fuse, unfence, lower what fusion left."""
    from mlir.ir import Location
    from mlir.passmanager import PassManager

    with Location.unknown():
        for f in funcs(module):
            _rewrite_broadcasts_to_generics(f.operation)
            _sink_reshapes(f.operation)
            _sink_accumulator_inits(f.operation)
            _rewrite_array_fences(f.operation)
            _rewrite_reshape_fences(f.operation)
            _rematerialize_casts(f.operation)
            PassManager.parse("func.func(linalg-fuse-elementwise-ops)").run(f.operation)
            _erase_fences(f.operation)
            _rewrite_loop_carried_reductions(f.operation)
            _fuse_producers_into_reductions(f.operation)
            _fuse_sibling_reductions(f.operation)
            _fuse_consumers_into_producers(f.operation)
            _fuse_index_producers(f.operation)
    _clean_up(module)
    return module


def _sink_accumulator_inits(func):
    """Rewrites a dot whose init is an elementwise producer's result as a zero-initialized dot followed by an
    elementwise addition of that result, which is fused with the producer and the dot's consumers. Not for batched
    dots, which are lowered without an epilogue."""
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
    return not splits_inner_dim or inner_bits % (machine.VLEN_BITS * machine.ISA_MAX_LMUL) == 0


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
    if reduction.operands[0] != reshape.results[0] or not _count_trailing_reduced_dims(reduction):
        return
    num_parallel_dims = rank_of(reduction.operands[0]) - _count_trailing_reduced_dims(reduction)
    parallel_groups = groups[:num_parallel_dims] if collapse else [r for r in groups if r[0] < num_parallel_dims]
    reduced_dims = list(range(len(parallel_groups), rank_of(reshape.operands[0])))
    block = reduction.regions[0].blocks[0]
    combiner, acc = producer_op([o.operation for o in block.operations][-1].operands[0]), block.arguments[1]
    if any(len(r) > 1 for r in parallel_groups) or name_of(combiner) not in REDUCE_KIND \
            or acc not in list(combiner.operands) or len(list(acc.uses)) != 1:
        return
    reduction.operands[0] = reshape.operands[0]
    reduction.attributes["dimensions"] = DenseI64ArrayAttr.get(reduced_dims)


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
    if name_of(producer) in ("arith.constant", "linalg.fill") or _is_cast(producer):
        return True
    if name_of(producer) != "linalg.generic":
        return name_of(producer) in _ARRAY_OPS and len(list(value.uses)) == 1
    is_broadcast = [o.name for o in walk(producer)] == ["linalg.yield"]
    return is_broadcast or len(list(value.uses)) == 1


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
    """Rewrites a loop that accumulates a [rows, R0] tensor elementwise, reduced over R0 after the loop by the same
    op and from its identity: each iteration reduces its own R0 and the loop carries [rows]. Inductor emits this
    form."""
    for loop in [o for o in walk(func) if name_of(o) == "scf.for"]:
        _rewrite_loop_carried_reduction(loop)


def _rewrite_loop_carried_reduction(loop):
    from mlir.ir import (
        AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Attribute, DenseI32ArrayAttr, InsertionPoint,
        Operation, RankedTensorType)
    body = loop.regions[0].blocks[0]
    n_iv = 1
    inits = list(loop.operands[3:])
    yields = [x.operation for x in body.operations][-1]
    for i, (init, res) in enumerate(zip(inits, loop.results)):
        carry = body.arguments[n_iv + i]
        uses = list(carry.uses)
        if len(uses) != 1 or len(list(res.uses)) != 1:
            continue
        gen = op_of(uses[0].owner)
        red = op_of(next(iter(res.uses)).owner)
        fill = op_of(getattr(init, "owner", None))
        if name_of(gen) != "linalg.generic" or name_of(red) != "linalg.reduce" \
                or name_of(fill) != "linalg.fill" or yields.operands[i] != gen.results[0]:
            continue
        if len(gen.results) != 1 or len(red.operands) != 2 or len(list(gen.results[0].uses)) != 1:
            continue
        rank = rank_of(carry)
        if list(int_array(red.attributes["dimensions"])) != [rank - 1]:
            continue
        maps = [AffineMapAttr(m).value for m in ArrayAttr(gen.attributes["indexing_maps"])]
        if any(m != AffineMap.get_identity(rank) for m in maps) or any(
                t != parallel_iterator() for t in ArrayAttr(gen.attributes["iterator_types"])):
            continue
        n_in = len(gen.operands) - 1
        k = uses[0].operand_number
        if k >= n_in:
            continue
        gbody, rbody = gen.regions[0].blocks[0], red.regions[0].blocks[0]
        gsteps = [x.operation for x in gbody.operations]
        rsteps = [x.operation for x in rbody.operations]
        comb = producer_op(gsteps[-1].operands[0])
        if comb is None or len(rsteps) != 2 or rsteps[0].name != getattr(comb, "name", None) \
                or comb.name not in _COMBINERS or gbody.arguments[k] not in list(comb.operands):
            continue
        if list(gbody.arguments[n_in].uses) or len(list(gbody.arguments[k].uses)) != 1:
            continue
        ident = _COMBINERS[comb.name]
        if _const_number(fill.operands[0]) != ident or _const_number(
                op_of(getattr(red.operands[1], "owner", None)).operands[0]
                if name_of(op_of(getattr(red.operands[1], "owner", None))) == "linalg.fill"
                else None) != ident:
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
        ins = [v for j, v in enumerate(gen.operands[:n_in]) if j != k]
        kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank - 1)])
        with InsertionPoint(gen):
            new = Operation.create(
                "linalg.generic", results=[row_ty], operands=ins + [carry],
                attributes={
                    "indexing_maps": ArrayAttr.get(
                        [AffineMapAttr.get(AffineMap.get_identity(rank))] * len(ins)
                        + [AffineMapAttr.get(kept)]),
                    "iterator_types": ArrayAttr.get(
                        [parallel_iterator()] * (rank - 1)
                        + [Attribute.parse("#linalg.iterator_type<reduction>")]),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([len(ins), 1])},
                regions=1, loc=gen.location)
        blk = new.regions[0].blocks.append(
            *[gbody.arguments[j].type for j in range(n_in) if j != k], row_ty.element_type)
        env = {}
        it = iter(blk.arguments[:len(ins)])
        for j in range(n_in):
            if j != k:
                env[gbody.arguments[j]] = next(it)
        env[gbody.arguments[k]] = blk.arguments[len(ins)]
        with InsertionPoint(blk):
            for inner in gbody.operations:
                o = inner.operation
                got = Operation.create(o.name, results=[r.type for r in o.results],
                                       operands=[env.get(v, v) for v in o.operands],
                                       attributes=dict(o.attributes.items()), loc=o.location)
                env.update(zip(o.results, got.results))
        yields.operands[i] = new.results[0]
        gen.erase()
        red.results[0].replace_all_uses_with(res)
        red.erase()
        for dead in (rfill, rempty, fill):
            if dead is not None and not any(list(r.uses) for r in dead.results):
                dead.erase()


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


def _fuse_producers_into_reductions(func):
    """Fuses into a linalg.reduce over the trailing dims the elementwise producer of its input, if it has no other
    use: one generic with the producer's inputs and maps and the init of the reduction."""
    for red in [o for o in walk(func) if name_of(o) == "linalg.reduce"]:
        fused = _fuse_producer_into_reduction(red)
        if fused is not None:
            prod = op_of(red.operands[0].owner)
            for a, b in zip(red.results, fused.results):
                a.replace_all_uses_with(b)
            red.erase()
            prod.erase()


def _fuse_producer_into_reduction(red):
    from mlir.ir import (
        AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Attribute, DenseI32ArrayAttr, InsertionPoint,
        Operation, RankedTensorType)
    if len(red.operands) != 2 or len(red.results) != 1:
        return None
    src, init = red.operands
    prod = op_of(getattr(src, "owner", None))
    if name_of(prod) != "linalg.generic" or len(prod.results) != 1 \
            or len(list(src.uses)) != 1:
        return None
    rank, last = rank_of(src), _count_trailing_reduced_dims(red)
    if not last:
        return None
    if any(t != parallel_iterator() for t in ArrayAttr(prod.attributes["iterator_types"])):
        return None
    maps = [AffineMapAttr(m).value for m in ArrayAttr(prod.attributes["indexing_maps"])]
    if maps[-1] != AffineMap.get_identity(rank):
        return None
    n_in = len(prod.operands) - 1
    pbody, rbody = prod.regions[0].blocks[0], red.regions[0].blocks[0]
    if list(pbody.arguments[n_in].uses):
        return None                     # the producer reads its own init
    if not _are_dims_bounded(maps[:n_in], range(rank - last, rank)):
        return None                     # nothing left would bound the loop of a reduced dim
    kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank - last)])
    out_ty = RankedTensorType(red.results[0].type)
    with InsertionPoint(red):
        gen = Operation.create(
            "linalg.generic", results=[out_ty], operands=list(prod.operands[:n_in]) + [init],
            attributes={
                "indexing_maps": ArrayAttr.get([AffineMapAttr.get(m) for m in maps[:n_in]]
                                               + [AffineMapAttr.get(kept)]),
                "iterator_types": ArrayAttr.get(
                    [parallel_iterator()] * (rank - last)
                    + [Attribute.parse("#linalg.iterator_type<reduction>")] * last),
                "operandSegmentSizes": DenseI32ArrayAttr.get([n_in, 1])},
            regions=1, loc=red.location)
    blk = gen.regions[0].blocks.append(*[a.type for a in pbody.arguments[:n_in]],
                                       out_ty.element_type)
    env = dict(zip(list(pbody.arguments[:n_in]), list(blk.arguments[:n_in])))
    with InsertionPoint(blk):
        for inner in pbody.operations:
            o = inner.operation
            if o.name == "linalg.yield":
                env[rbody.arguments[0]] = env.get(o.operands[0], o.operands[0])
                env[rbody.arguments[1]] = blk.arguments[n_in]
                break
            new = Operation.create(o.name, results=[r.type for r in o.results],
                                   operands=[env.get(v, v) for v in o.operands],
                                   attributes=dict(o.attributes.items()), loc=o.location)
            env.update(zip(o.results, new.results))
        for inner in rbody.operations:
            o = inner.operation
            new = Operation.create(o.name, results=[r.type for r in o.results],
                                   operands=[env.get(v, v) for v in o.operands],
                                   attributes=dict(o.attributes.items()), loc=o.location)
            env.update(zip(o.results, new.results))
    return gen


def _fuse_sibling_reductions(func):
    """Fuses two linalg.reduce ops of one input over the same trailing dims, with different inits, into one generic
    with both inits as outputs (sibling fusion, as XLA does for a row's min and max)."""
    from mlir.dialects import linalg
    from mlir.ir import AffineDimExpr, AffineMap, Attribute, InsertionPoint
    while True:
        found = _find_sibling_reductions(func)
        if found is None:
            return
        a, b, at = found
        src = a.operands[0]
        rank = rank_of(src)
        dims = list(int_array(a.attributes["dimensions"]))
        kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank) if d not in dims])
        reduction = Attribute.parse("#linalg.iterator_type<reduction>")
        if at == a and not _dominates(b.operands[1], a):
            op_of(b.operands[1].owner).operation.move_before(a.operation)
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


def _find_sibling_reductions(func):
    """(a, b, at): two sibling reductions in one block, a first, and the one the fused op replaces: b if no use of
    a's result precedes it, else a if b's init (or its linalg.fill) and captured values are available there. Or None."""
    reds = [o for o in walk(func) if name_of(o) == "linalg.reduce" and _count_trailing_reduced_dims(o)]
    for i, a in enumerate(reds):
        for b in reds[i + 1:]:
            if b.operands[0] != a.operands[0] or b.operation.block != a.operation.block \
                    or _count_trailing_reduced_dims(b) != _count_trailing_reduced_dims(a) \
                    or b.operands[1] == a.operands[1] or b.operands[1] == a.results[0]:
                continue
            if all(op_of(u.owner) != b and _is_at_or_after(op_of(u.owner), b) for u in a.results[0].uses):
                return a, b, b
            init = b.operands[1]
            fill = op_of(getattr(init, "owner", None))
            movable = name_of(fill) == "linalg.fill" and len(list(init.uses)) == 1 \
                and all(_dominates(v, a) for v in fill.operands)
            if (_dominates(init, a) or movable) and all(_dominates(v, a) for v in _get_captured_values(b)):
                return a, b, a
    return None


def _count_trailing_reduced_dims(red):
    """The number of dims `red` reduces if it has one input and they are its trailing dims, without the lane dim;
    else 0."""
    dims, rank = list(int_array(red.attributes["dimensions"])), rank_of(red.operands[0])
    last = dims == list(range(rank - len(dims), rank))
    return len(dims) if len(red.operands) == 2 and last and not reduces_lane_dim(red) else 0


def reduces_lane_dim(red):
    """Whether `red` reduces the lane dimension (dim 0 of a distributed tensor). It is lowered to a cross-lane
    operation and therefore not fused."""
    from mlir.ir import ShapedType
    shape = list(ShapedType(red.operands[0].type).shape)
    return 0 in list(int_array(red.attributes["dimensions"])) and not is_uniform_shape(shape)


def _fuse_consumers_into_producers(func):
    """Fuses into a producer its elementwise consumers over the same iteration space, as further outputs, and its
    reductions over the trailing dims. A result stays an output only while it has another use."""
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
        _remove_unused_outputs(g)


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
    """`v` is available where `op` is: a value of an earlier op of its block, or an argument of a
    block that holds it."""
    owner = getattr(v, "owner", None)
    blk = op.operation.block
    if hasattr(owner, "name") or hasattr(owner, "operation"):
        o = op_of(owner)
        return o.operation.block == blk and o.operation.is_before_in_block(op.operation)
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
    """Fuses into the producer `g` a linalg.reduce over the trailing dims of one of its results, if all other users
    of `g` follow it: one generic at the reduce, with the outputs of `g` and the reduction's."""
    from mlir.dialects import linalg
    from mlir.ir import AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, Attribute, InsertionPoint
    rank = rank_of(g.results[0])
    for j, r in enumerate(g.results):
        for red in dict.fromkeys(op_of(u.owner) for u in r.uses):
            last = _count_trailing_reduced_dims(red) if name_of(red) == "linalg.reduce" and red.operands[0] == r else 0
            if not last:
                continue
            if not all(_is_at_or_after(op_of(u.owner), red) for x in g.results for u in x.uses):
                continue
            g_in = len(g.operands) - len(g.results)
            if red.operands[1] in list(g.operands)[g_in:]:
                continue
            gmaps = [AffineMapAttr(m).value for m in ArrayAttr(g.attributes["indexing_maps"])]
            read_on = [m for m, x in zip(gmaps[g_in:], g.results) if any(op_of(u.owner) != red for u in x.uses)]
            if not _are_dims_bounded(gmaps[:g_in] + read_on, range(rank - last, rank)):
                continue                # nothing left would bound the loop of a reduced dim
            kept = AffineMap.get(rank, 0, [AffineDimExpr.get(d) for d in range(rank - last)])
            with InsertionPoint(red):
                new, blk = _generic(
                    list(g.operands)[:g_in], list(g.operands)[g_in:] + [red.operands[1]],
                    gmaps + [kept],
                    [parallel_iterator()] * (rank - last)
                    + [Attribute.parse("#linalg.iterator_type<reduction>")] * last, red.location)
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


def _remove_unused_outputs(g):
    """Rebuilds `g` without its unused outputs whose init is a tensor.empty."""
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


def _rematerialize_casts(func):
    """Rematerializes each cast at its consumers, so that its result is not stored: fused into a reduction, cloned
    for an elementwise consumer, with which upstream fuses it. A materialized cast is not duplicated."""
    from mlir.ir import InsertionPoint
    for cast in [o for o in walk(func) if _is_cast(o) and not _is_materialized_cast(o)]:
        for owner, n in [(op_of(u.owner), u.operand_number) for u in cast.results[0].uses]:
            if name_of(owner) == "linalg.reduce" and len(owner.operands) == 2 and n == 0:
                if not reduces_lane_dim(owner):
                    _fuse_cast_into_reduction(owner, cast)
            elif name_of(owner) == "linalg.generic" and n < len(owner.operands) - len(owner.results):
                owner.operands[n] = cast.clone(ip=InsertionPoint(owner)).results[0]
        if not any(True for _ in cast.results[0].uses):
            cast.erase()


def _is_materialized_cast(cast):
    """Whether the result of `cast` is written to the scratchpad in any case (it has a user other than a linalg.generic
    or linalg.reduce) while its source, an elementwise result with no other use, need not be."""
    source = cast.operands[0]
    return _is_elementwise_producer(producer_op(source)) and len(list(source.uses)) == 1 and any(
        name_of(op_of(u.owner)) not in ("linalg.generic", "linalg.reduce") for u in cast.results[0].uses)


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
