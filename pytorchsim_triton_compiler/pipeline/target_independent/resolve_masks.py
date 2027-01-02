"""pytorchsim-resolve-masks: tts -> tts. After it every access says what it moves, so convert-tts-to-pytorchsim
converts it without judging a mask: a read's element mask is a select after a subview read, a write's an aliasing-aware
subview read-modify-write, a gather's a select over its offsets, a subview stays inside its tensor. Refuses a masked store
on a structured address that cannot be a subview write and a subview that starts before its tensor."""

import itertools
import math

from ...contract.stop import Reason, Refusal
from ...support.indexing_maps import maps_of
from ...support.ir_utils import (
    GATHER_MASK, GATHER_OTHER, GATHER_OFF, GATHER_PTR, GS_MASK_SEG, attr_int, const_int, elem_bytes, elem_type, funcs,
    int_array, name_of, op_of, operand_segments, producer, splat, walk, zero_of)
from ...support.tts_access import (
    GATHER_PTR_OP, KDYN, MAX_WRAP_CHUNKS, Fatal, build_read_masked_offset, build_select, get_base_offset, get_descriptor,
    get_dram_arg, get_dram_strides, get_flat_shape, get_gather_ptr_facts, get_mask_window,
    get_operand_at_segment, get_ptr_op, get_steps, is_buffer, split_access_operands)

FORBIDS = ()

_GS_ATTRS = ("gather_scatter_dim", "sizes", "static_offsets",
             "static_shape", "static_strides")
_MASK_SUBVIEW = ("static_mask_dims", "static_mask_lows")
ELEMENT_MASKED = "torchsim.element_masked"
"""On the subview load _rewrite_elem_mask leaves: its mask is a select after the move, so the subview may start anywhere, its first element masked off."""
WRAPS_PAST_THE_MASK = "torchsim.wraps_past_the_mask"
"""On an access through a make_tptr: the axes whose wrap only moves masked elements, so they are plain axes."""
SUBVIEW_FLOOR = "torchsim.box_floor"
"""On an element-masked subview load: [axis, stride], the one moving axis whose positions before the tensor take the fill."""


class MaskedStoreNotASubview(Fatal, Refusal):
    """A masked store on a structured address whose subview cannot be read-modified-written."""
    reason = Reason.MASKED_STORE_NOT_A_BOX


class MaskedSubviewBeforeTensor(Fatal, Refusal):
    """An element-masked subview read of several moving axes that starts before its tensor."""
    reason = Reason.MASKED_BOX_BEFORE_TENSOR


def run(module, arg_numels=None, **opts):
    """The table of contents, in the file's order: 1 loops split where a load ends, 2 subviews over the launch, 3
    subviews inside their tensors, 4 read masks into selects, 5 write masks into subview read-modify-writes, 6 subviews
    over gathered rows, 7 the facts a structured subview hands down, 8 the check that nothing is left unresolved."""
    from mlir.ir import Location

    if arg_numels is None:
        raise Fatal("arg_numels required: {arg index -> element count} for the "
                    "DRAM args (the memref<*xf32> params are unranked).")
    loc = Location.unknown()
    with loc:
        _rewrite_loops_a_load_ends_in(module, opts.get("grid"))
        _rewrite_subviews_known_over_the_grid(module, opts.get("grid"))
        _rewrite_subviews_into_their_tensors(module, arg_numels, opts.get("grid"))
        _rewrite_read_masks(module, loc)
        _rewrite_write_masks(module, arg_numels, loc)
        _rewrite_subviews_over_gathered_rows(module)
        _rewrite_structured_subviews(module, opts.get("grid"))
        _verify_masks_resolved(module)
    return module


def _rewrite_loops_a_load_ends_in(module, grid):
    """Index-set splitting: a loop of constant bounds is cut in two at a trip from which on, or up to which, a load in
    it is empty at every program id, as the loads of a concatenation are along its axis; a load empty in every trip of
    its loop is its fill."""
    from ...support.liveness import program_ids
    for func in funcs(module):
        known = program_ids(func, grid)
        for loop in [o for o in walk(func.operation) if name_of(o) == "scf.for"]:
            trips = _trips(loop)
            for cut in sorted({c for load in _loads_in(loop) for c in _ends_of(load, loop, trips, known)}):
                loop = _split_loop(loop, cut)
        for load in _loads_in(func.operation):
            _fold_empty_load(load, known)


def _trips(loop):
    """The values of the variable of `loop`, empty where its bounds are not constant."""
    bounds = [const_int(v) for v in list(loop.operands)[:3]]
    return () if None in bounds else range(*bounds)


def _loads_in(op):
    return [o for o in walk(op) if name_of(o) == "tts.load"]


def _ends_of(load, loop, trips, known):
    """The one of the `trips` of `loop` from which on, or up to which, `load` is empty by one of its dims, for each
    such."""
    from ...support.liveness import cases_of
    variable = loop.regions[0].blocks[0].arguments[0]
    for dim in split_access_operands(load)[0]:
        cases = cases_of([variable, dim], known) if len(trips) > 1 else None
        moves = {trip for trip, size in cases or () if size > 0}
        turns = [b for a, b in zip(trips, trips[1:]) if (a in moves) != (b in moves)]
        if len(turns) == 1:
            yield turns[0]


def _split_loop(loop, cut):
    """`loop` up to the value `cut` of its variable, then on from there: the second."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, IntegerAttr
    kind = loop.operands[0].type
    with InsertionPoint(loop), loop.location:
        at = arith.ConstantOp(kind, IntegerAttr.get(kind, cut)).result
        first = loop.clone(ip=InsertionPoint(loop))
    first.operands[1] = at
    loop.operands[0] = at
    for k, v in enumerate(first.results):
        loop.operands[3 + k] = v
    return loop


def _fold_empty_load(load, known):
    """`load` as its fill, where one of its dims is empty in every trip of the loops around it."""
    from mlir.ir import InsertionPoint
    from ...support.liveness import values_of
    dims, _, other, _ = split_access_operands(load)
    if other is not None and any(max(values_of(dim, known) or (1,)) <= 0 for dim in dims):
        with InsertionPoint(load), load.location:
            fill = splat(other, load.results[0], load.location)
        load.results[0].replace_all_uses_with(fill)
        pointer = producer(load.operands[0])
        load.erase()
        if pointer is not None and not any(list(r.uses) for r in pointer.results):
            pointer.erase()


def _rewrite_subviews_known_over_the_grid(module, grid):
    """A subview end the launch decides becomes static: a dim or low that keeps one value at every program id below
    the grid's bound, and in every trip of the loops around it, takes it, so a numel mask that never cuts (Inductor's
    `x < N` where the block divides N) leaves no runtime bounds. An end that varies stays as it is."""
    from ...support.liveness import program_ids
    from ..common.verify_scratchpad_containment import Ranges
    for func in funcs(module):
        known = Ranges(func.operation, known=program_ids(func, grid)).known
        for op in list(walk(func.operation)):
            if name_of(op) in ("tts.load", "tts.store") and "static_mask_dims" in op.attributes:
                _rewrite_subview_ends_known(op, grid, known)


def _rewrite_subview_ends_known(access_op, grid, known):
    """Rebuild `access_op` with every subview end the grid or the loops decide made static; nothing is built if none
    is."""
    from mlir.ir import DenseI32ArrayAttr, DenseI64ArrayAttr, InsertionPoint, Operation
    dims, lows, _, _ = split_access_operands(access_op)
    seg = operand_segments(access_op)
    at = 1 if name_of(access_op) == "tts.load" else 2
    new_dims, kept_dims = _get_ends_known(int_array(access_op.attributes["static_mask_dims"]), dims, grid, known, 1)
    has_lows = "static_mask_lows" in access_op.attributes
    new_lows, kept_lows = (_get_ends_known(int_array(access_op.attributes["static_mask_lows"]), lows, grid, known, 0)
                           if has_lows else (None, lows))
    if len(kept_dims) == len(dims) and len(kept_lows) == len(lows):
        return
    ops = list(access_op.operands)
    head, tail = ops[:sum(seg[:at])], ops[sum(seg[:at + 2]):]
    attrs = {a.name: a.attr for a in access_op.attributes}
    attrs["static_mask_dims"] = DenseI64ArrayAttr.get(new_dims)
    if has_lows:
        attrs["static_mask_lows"] = DenseI64ArrayAttr.get(new_lows)
    attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get(
        list(seg[:at]) + [len(kept_dims), len(kept_lows)] + list(seg[at + 2:]))
    with InsertionPoint(access_op):
        new = Operation.create(name_of(access_op), results=[r.type for r in access_op.results],
                               operands=head + kept_dims + kept_lows + tail, attributes=attrs,
                               loc=access_op.location)
    for old, got in zip(access_op.results, new.results):
        old.replace_all_uses_with(got)
    access_op.operation.erase()


def _get_ends_known(static, values, grid, known, least):
    """(`static` with each dynamic end the grid or the loops decide filled in, the values still dynamic); an end below
    `least` (an empty dim) is left dynamic, for the access that never moves is not this step's to remove."""
    from ...support.liveness import constant_over_grid, values_of
    out, kept, it = list(static), [], iter(values)
    for i, s in enumerate(static):
        if s != KDYN:
            continue
        v = next(it)
        c = constant_over_grid(v, grid)
        if c is None and len(taken := values_of(v, known) or ()) == 1:
            c, = taken
        if c is None or c < least:
            kept.append(v)
        else:
            out[i] = c
    return out, kept


def _rewrite_subviews_into_their_tensors(module, arg_numels, grid):
    for func in funcs(module):
        tensor_args = [a for a in func.operation.regions[0].blocks[0].arguments if is_buffer(a.type)]
        for op in walk(func.operation):
            if name_of(op) == "tts.load" and _has_element_mask(op):
                _fold_the_argument_into_the_subview(op, arg_numels, tensor_args, grid)


def _rewrite_read_masks(module, loc):
    from mlir.passmanager import PassManager

    changed = 0
    for func in funcs(module):
        for op in walk(func.operation):
            if op.name == "tts.gather":
                changed += _rewrite_gather(op, loc)
            elif op.name == "tts.load":
                changed += (_rewrite_elem_mask(op, loc) or _rewrite_gs_mask(op, loc))
    if changed:
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)


def _rewrite_write_masks(module, arg_numels, loc):
    for func in funcs(module):
        tensor_args = [a for a in func.operation.regions[0].blocks[0].arguments if is_buffer(a.type)]
        for op in [o for o in walk(func.operation) if name_of(o) == "tts.store"]:
            _rewrite_store_elem_mask(arg_numels, tensor_args, op, loc)


def _rewrite_subviews_over_gathered_rows(module):
    for func in funcs(module):
        for op in walk(func.operation):
            if name_of(op) not in ("tts.load", "tts.store"):
                continue
            gs = get_ptr_op(op)
            if name_of(gs) != GATHER_PTR_OP:
                continue
            sizes, _, _, _, _, gs_mask, _ = get_gather_ptr_facts(gs)
            if gs_mask is None:
                continue
            _refuse_read_mask_on_pointer(gs, op)
            _open_subview_over_gathered(op, sizes, attr_int(gs, "gather_scatter_dim"))


def _rewrite_structured_subviews(module, grid):
    from mlir.ir import DenseI64ArrayAttr
    from ...support.liveness import program_ids

    for func in funcs(module):
        known = program_ids(func, grid)
        for op in walk(func.operation):
            if name_of(op) not in ("tts.load", "tts.store") or name_of(get_ptr_op(op)) != "tts.make_tptr":
                continue
            ptr = get_ptr_op(op)
            sizes, strides, offsets, wrap = get_descriptor(ptr)
            sdims = {d for d, k in enumerate(get_steps(ptr)) if k}
            wdims = {d for d, w in enumerate(wrap) if not (isinstance(w, int) and w == 0)}
            past = _get_wraps_past_the_mask(op, sizes, strides, offsets, wrap, wdims - sdims)
            _verify_mask_leaves_subview(op, split_access_operands(op)[3])
            if past:
                op.attributes[WRAPS_PAST_THE_MASK] = DenseI64ArrayAttr.get(sorted(past))
            if wdims - past or sdims or get_flat_shape(ptr) is not None:
                continue
            base = get_base_offset(ptr)
            floor = _get_axis_below_the_tensor(
                known, op, sizes, get_dram_strides(sizes, strides),
                list(offsets) + ([] if base is None else [base]))
            if floor is not None:
                op.attributes[SUBVIEW_FLOOR] = DenseI64ArrayAttr.get(list(floor))


def _verify_masks_resolved(module):
    for op in walk(module.operation):
        name = name_of(op)
        if name == "tts.load" and _has_element_mask(op):
            raise Fatal(f"an element-masked load survived _rewrite_read_masks: {op}")
        if name == "tts.store" and _has_element_mask(op) and name_of(get_ptr_op(op)) == "tts.make_tptr":
            raise Fatal(f"an element-masked store on a structured address survived: {op}")
        if name == "tts.gather":
            seg = int_array(op.attributes["operandSegmentSizes"])
            if seg[GATHER_MASK] or seg[GATHER_OTHER]:
                raise Fatal(f"a gather's mask reached convert-tts-to-pytorchsim, so _rewrite_gather "
                            f"left that carrier full: {op}")


def _has_element_mask(access_op):
    seg = operand_segments(access_op)
    return len(seg) >= 5 and bool(seg[4])


def _fold_the_argument_into_the_subview(load_op, arg_numels, tensor_args, grid):
    """End the subview of an element-masked load at its tensor's last element, along its outermost moving axis,
    where it starts at one address over the grid; a start that moves with the program is left as it is."""
    from mlir.ir import DenseI64ArrayAttr
    from ...support.liveness import constant_over_grid
    ptr = get_ptr_op(load_op)
    if ptr.name != "tts.make_tptr":
        return False
    sizes, strides, offsets, wrap = get_descriptor(ptr)
    if (any(not isinstance(x, int) for x in list(wrap) + list(sizes)) or any(get_steps(ptr))
            or get_flat_shape(ptr) is not None):
        return False
    dstride = get_dram_strides(sizes, strides)
    if any(not isinstance(d, int) or d < 0 for d in dstride):
        return False
    try:
        numel = _get_argument_numel(ptr, elem_type(load_op.results[0]), arg_numels, tensor_args)
    except Fatal:
        return False
    window = get_mask_window(load_op, sizes)
    base = get_base_offset(ptr)
    starts = [x if isinstance(x, int) else constant_over_grid(x, grid)
              for x in list(offsets) + ([] if base is None else [base])]
    cands = [a for a in range(len(sizes)) if not wrap[a] and dstride[a] > 0 and sizes[a] > 1]
    if None in starts or not cands or any(lo == KDYN for lo, _ in window):
        return False
    lanes = [range(lo, size if hi == KDYN else min(hi, size)) for size, (lo, hi) in zip(sizes, window)]
    if not all(lanes):
        return False
    axis = max(cands, key=lambda a: dstride[a])
    first = sum(starts[len(sizes):]) + sum(map(_get_least_offset, starts, strides, wrap, lanes))
    low, high = window[axis]
    fits = low + -(-(numel - first) // dstride[axis])
    if first < 0 or not low < fits < high:
        return False
    dims = list(int_array(load_op.attributes["static_mask_dims"]))
    dims[axis] = fits - low
    load_op.attributes["static_mask_dims"] = DenseI64ArrayAttr.get(dims)
    return True


def _get_least_offset(start, stride, wrap, lanes):
    """The least that `lanes` of an axis add to the address; an axis that wraps may reach it in any lane."""
    return min((start + lane * stride) % wrap if wrap else start + lane * stride for lane in lanes)


def _get_argument_numel(ptr_op, elem, arg_numels, tensor_args):
    """How many elements of type `elem`, the pointer's, fit in the tensor behind it, whose own type may be another."""
    arg, index = get_dram_arg(ptr_op.operands[0], tensor_args)
    return arg_numels[index] * elem_bytes(elem_type(arg)) // elem_bytes(elem)


def _rewrite_gather(op, loc):
    from mlir.ir import DenseI32ArrayAttr, InsertionPoint, Operation
    seg = operand_segments(op)
    if not seg[GATHER_MASK]:
        return False
    mask = op.operands[GATHER_MASK]
    other = op.operands[GATHER_OTHER] if seg[GATHER_OTHER] else None
    res = op.results[0]
    with InsertionPoint(op):
        off = op.operands[GATHER_OFF]
        off = build_select(mask, off,
                      splat(zero_of(elem_type(off), loc), off, loc), loc)
        g = Operation.create(
            "tts.gather", results=[res.type], operands=[op.operands[GATHER_PTR], off],
            attributes={"operandSegmentSizes": DenseI32ArrayAttr.get([1, 1, 0, 0])}, loc=loc).results[0]
        if other is None:
            other = zero_of(elem_type(g), loc)
        new = build_select(mask, g, splat(other, g, loc), loc)
    res.replace_all_uses_with(new)
    op.operation.erase()
    return True


def _rewrite_elem_mask(load_op, loc):
    from mlir.ir import DenseI32ArrayAttr, InsertionPoint, Operation, UnitAttr
    lseg = operand_segments(load_op)
    if len(lseg) < 5 or not lseg[4]:
        return False
    ops = list(load_op.operands)
    _, _, other, mask = split_access_operands(load_op)
    res = load_op.results[0]
    with InsertionPoint(load_op):
        bare = Operation.create(
            "tts.load", results=[res.type], operands=ops[:-1],
            attributes=dict(
                {"operandSegmentSizes": DenseI32ArrayAttr.get(
                    list(lseg[:4]) + [0]),
                 "static_mask_dims": load_op.attributes["static_mask_dims"],
                 ELEMENT_MASKED: UnitAttr.get()},
                **({"static_mask_lows": load_op.attributes["static_mask_lows"]}
                   if "static_mask_lows" in load_op.attributes else {})),
            loc=loc).results[0]
        if other is None:
            other = zero_of(elem_type(bare), loc)
        new = build_select(mask, bare, splat(other, bare, loc), loc)
    res.replace_all_uses_with(new)
    load_op.operation.erase()
    return True


def _rewrite_gs_mask(load_op, loc):
    from mlir.ir import DenseI32ArrayAttr, DenseI64ArrayAttr, InsertionPoint, Operation
    gs = op_of(load_op.operands[0].owner)
    if name_of(gs) != "tts.make_gather_scatter_tptr":
        return False
    gseg = operand_segments(gs)
    if not gseg[GS_MASK_SEG]:
        return False
    mask = get_operand_at_segment(gs, GS_MASK_SEG)
    dim = attr_int(gs, "gather_scatter_dim")
    sizes = int_array(gs.attributes["sizes"])
    res = load_op.results[0]

    lseg = operand_segments(load_op)
    other = list(load_op.operands)[-1] if lseg[3] else None

    with InsertionPoint(load_op):
        attrs = {n: gs.attributes[n] for n in _GS_ATTRS}
        mask_at = sum(gseg[:GS_MASK_SEG])
        attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get(
            gseg[:GS_MASK_SEG] + [0] + gseg[GS_MASK_SEG + 1:])
        ops = list(gs.operands)
        idx_at = sum(gseg[:1])
        idx = ops[idx_at]
        ops[idx_at] = build_select(mask, idx, splat(_build_masked_offset_index(gs, idx, loc), idx, loc), loc)
        bare_ptr = Operation.create(
            "tts.make_gather_scatter_tptr", results=[gs.results[0].type],
            operands=ops[:mask_at] + ops[mask_at + 1:],
            attributes=attrs, loc=loc).results[0]
        dims = int_array(load_op.attributes["static_mask_dims"])
        if dims:
            dims[dim] = sizes[dim]
        attrs = {"operandSegmentSizes": DenseI32ArrayAttr.get(lseg),
                 "static_mask_dims": DenseI64ArrayAttr.get(dims)}
        if "static_mask_lows" in load_op.attributes:
            lows = int_array(load_op.attributes["static_mask_lows"])
            if lows:
                lows[dim] = 0
            attrs["static_mask_lows"] = DenseI64ArrayAttr.get(lows)
        bare = Operation.create(
            "tts.load", results=[res.type],
            operands=[bare_ptr] + list(load_op.operands)[1:],
            attributes=attrs, loc=loc).results[0]
        if other is None:
            other = zero_of(elem_type(bare), loc)
        new = build_select(mask, bare, splat(other, bare, loc), loc, mask_axes=[dim])
    res.replace_all_uses_with(new)
    load_op.operation.erase()
    if not any(len(list(r.uses)) for r in gs.results):
        gs.erase()
    return True


def _build_masked_offset_index(gs, idx, loc):
    """The index a masked-off row of `gs` reads, pointed at its masked offset, by build_read_masked_offset against the gather's base."""
    _, _, strides, _, _, _, base = get_gather_ptr_facts(gs)
    return build_read_masked_offset(base, strides[attr_int(gs, "gather_scatter_dim")], elem_type(idx), loc)


def _rewrite_store_elem_mask(arg_numels, tensor_args, store_op, loc):
    """An element-masked store becomes, per wrap, a subview read-modify-write: a wrap is a contiguous range of tile
    positions inside one period of the address map, injective, so the wraps run in program order and a
    later one reads what an earlier wrote. Refused (False) where the wraps cannot be computed."""
    from mlir.ir import DenseI32ArrayAttr, InsertionPoint, Operation
    seg = operand_segments(store_op)
    if len(seg) < 5 or not seg[4]:
        return False
    ptr_op = op_of(store_op.operands[0].owner)
    if ptr_op is None or name_of(ptr_op) != "tts.make_tptr":
        return False
    if get_flat_shape(ptr_op) is not None:
        return False
    sizes, strides, offsets, wrap = get_descriptor(ptr_op)
    steps, ops = get_steps(ptr_op), list(store_op.operands)
    value, mask = ops[seg[0]], ops[-1]
    window = get_mask_window(store_op, sizes)
    wraps = _get_wraps(sizes, strides, wrap, steps, window, _get_varying_axes(mask, {}))
    if wraps is None:
        return False
    bounds = _get_tile_bounds(sizes, strides, offsets, wrap, steps, get_base_offset(ptr_op))
    subview = ops[seg[0] + seg[1]:seg[0] + seg[1] + seg[2] + seg[3]]
    numel = _get_argument_numel(ptr_op, elem_type(value), arg_numels, tensor_args)
    if bounds is None or not (0 <= bounds[0] and bounds[1] < numel):
        return False
    with InsertionPoint(store_op):
        for one_wrap in wraps:
            keep = {n: store_op.attributes[n] for n in _MASK_SUBVIEW if n in store_op.attributes}
            if one_wrap:
                keep = {"static_mask_dims": _get_wrap_attr(store_op, "static_mask_dims", sizes,
                                                           {d: high - low for d, (low, high) in one_wrap.items()}),
                        "static_mask_lows": _get_wrap_attr(store_op, "static_mask_lows", [0] * len(sizes),
                                                           {d: low for d, (low, _) in one_wrap.items()})}
            held = Operation.create(
                "tts.load", results=[value.type], operands=ops[:seg[0]] + subview,
                attributes=dict({"operandSegmentSizes": DenseI32ArrayAttr.get(
                    [seg[0], seg[2], seg[3], 0, 0])}, **keep), loc=loc).results[0]
            Operation.create(
                "tts.store", results=[],
                operands=ops[:seg[0]] + [build_select(mask, value, held, loc)] + subview,
                attributes=dict({"operandSegmentSizes": DenseI32ArrayAttr.get(
                    [seg[0], seg[1], seg[2], seg[3], 0])}, **keep), loc=loc)
    store_op.operation.erase()
    return True


def _get_varying_axes(tile, known):
    """The axes along which the elements of `tile` may differ. A linalg.generic's do along those its body reads the
    index of, or an input that differs along them; a fill's do nowhere. `known`: the answers so far, by the tile."""
    from mlir.ir import ShapedType
    if tile in known:
        return known[tile]
    op, axes = producer(tile), {d for d, n in enumerate(ShapedType(tile.type).shape) if n != 1}
    if op is not None and op.name == "linalg.fill":
        axes = set()
    elif op is not None and op.name == "linalg.generic" and len(op.results) == 1:
        maps = maps_of(op)
        dims = {attr_int(o, "dim") for o in walk(op) if o.name == "linalg.index"}
        for v, of, read in zip(op.operands, maps, op.regions[0].blocks[0].arguments):
            if len(list(read.uses)):
                dims |= {of[d] for d in _get_varying_axes(v, known)}
        if None not in dims:
            axes = {d for d in axes if maps[-1][d] is None or maps[-1][d] in dims}
    known[tile] = axes
    return axes


def _get_wraps(sizes, strides, wrap, steps, window, varying):
    """Each axis of `varying`, those the mask differs along, that repeats an address (stride 0, a step, or a wrap of
    period W/gcd(W, stride) shorter than its window) split into one-period wraps, one subview per combination in program
    order; [{}] when nothing repeats. None where the wraps are runtime, too many, or a wrap still shares an address."""
    runs, spans = [], []
    for d, n in enumerate(sizes):
        st = const_int(strides[d])
        w = wrap[d] if d < len(wrap) else 0
        W = 0 if isinstance(w, int) and w == 0 else const_int(w)
        if st is None or W is None or W < 0:
            return None
        dyn = KDYN in window[d]
        lo, hi = (0, n) if dyn else (max(window[d][0], 0), min(window[d][1], n))
        if st == 0 or (steps[d] and d in varying):
            period = 1
        elif steps[d]:
            period = (hi - 1) // steps[d] - lo // steps[d] + 1
        else:
            period = W // math.gcd(W, abs(st)) if W else n + 1
        if hi - lo > period and d in varying:
            if dyn:
                return None
            runs.append((d, [(a, min(a + period, hi)) for a in range(lo, hi, period)]))
        size = min(max(hi - lo, 0), period)
        g = math.gcd(W, abs(st)) if W else abs(st)
        spans.append((g, W - g if W else (size - 1) * g, size))
    reach = 0
    for g, span, size in sorted(spans):
        if size <= 1:
            continue
        if g <= reach:
            return None
        reach += span
    total = 1
    for _, chunks in runs:
        total *= len(chunks)
    if total > MAX_WRAP_CHUNKS:
        return None
    return [{d: c for (d, _), c in zip(runs, combo)}
            for combo in itertools.product(*[c for _, c in runs])]


def _get_wrap_attr(access_op, attr, whole, of_wrap):
    """`attr` with the wrap's axes as `of_wrap` says them; the others keep what the access said, or `whole`."""
    from mlir.ir import DenseI64ArrayAttr
    old = int_array(access_op.attributes[attr]) if attr in access_op.attributes else []
    if len(old) != len(whole):
        old = whole
    return DenseI64ArrayAttr.get([of_wrap.get(d, v) for d, v in enumerate(old)])


def _get_tile_bounds(sizes, strides, offsets, wrap, steps, base):
    lo = hi = 0
    if base is not None:
        o = const_int(base)
        if o is None:
            return None
        lo += o
        hi += o
    for d in range(len(sizes)):
        w = wrap[d] if d < len(wrap) else 0
        if not (isinstance(w, int) and w == 0):
            W = const_int(w)
            if W is None or W <= 0:
                return None
            g, o = math.gcd(W, abs(const_int(strides[d]) or 0)), const_int(offsets[d])
            hi += W - g + o % g if g and o is not None else W - 1
            continue
        n, st, off = (const_int(sizes[d]), const_int(strides[d]),
                      const_int(offsets[d]))
        if None in (n, st, off):
            return None
        lo += off
        hi += off
        span = (n - 1) // (steps[d] or 1) * st
        hi += span if span >= 0 else 0
        lo += span if span < 0 else 0
    return lo, hi


def _refuse_read_mask_on_pointer(gs_op, access_op):
    if name_of(access_op) == "tts.load":
        raise Fatal(f"a read's mask reached the pointer of a gather-scatter, so _rewrite_read_masks "
                    f"left that carrier full: {gs_op}")


def _open_subview_over_gathered(access_op, sizes, gather_dim):
    from mlir.ir import DenseI64ArrayAttr
    if "static_mask_dims" not in access_op.attributes:
        return
    dims = int_array(access_op.attributes["static_mask_dims"])
    if not dims:
        return
    dims[gather_dim] = sizes[gather_dim]
    access_op.attributes["static_mask_dims"] = DenseI64ArrayAttr.get(dims)
    if "static_mask_lows" in access_op.attributes:
        lo = int_array(access_op.attributes["static_mask_lows"])
        lo[gather_dim] = 0
        access_op.attributes["static_mask_lows"] = DenseI64ArrayAttr.get(lo)


def _verify_mask_leaves_subview(access_op, elem_mask):
    if elem_mask is not None:
        raise MaskedStoreNotASubview(
            f"a masked store on a structured address cannot be a box write: a box "
            f"read-modify-write needs distinct, in-bounds, unwrapped addresses, and "
            f"a mask never turns it into a per-element transfer: {access_op}")


def _get_wraps_past_the_mask(access_op, sizes, strides, offsets, wrap, wdims):
    """The wrapping axes whose every element inside the access's static mask sits in the address map's first wrap: the
    wrap moves only masked elements there, so the axis is a plain one (a head index (k // D) % H under a K tile
    wider than H * D)."""
    if "static_mask_dims" not in access_op.attributes:
        return set()
    window, past = get_mask_window(access_op, sizes), set()
    for d in wdims:
        n, st = const_int(sizes[d]), const_int(strides[d])
        W, o = const_int(wrap[d]), const_int(offsets[d])
        low, high = window[d]
        if None in (n, st, W, o) or W <= 0 or st < 0 or KDYN in (low, high):
            continue
        first, last = max(low, 0), min(high, n) - 1
        if first <= last and 0 <= o + first * st and o + last * st < W:
            past.add(d)
    return past


def _get_axis_below_the_tensor(known, access_op, sizes, dstride, offsets):
    """(axis, stride) of an element-masked subview whose start (its offsets plus its subview's static lows) may lie
    before its tensor and whose one moving axis can be bounded exactly; else None."""
    from ...support.liveness import interval
    if ELEMENT_MASKED not in access_op.attributes:
        return None
    lo = 0
    for o in offsets:
        got = (o, o) if isinstance(o, int) else interval(o, known)
        if got is None:
            lo = None
            break
        lo += got[0]
    if lo is not None:
        lo += sum(low * dstride[d] for d, (low, _) in enumerate(get_mask_window(access_op, sizes))
                  if low != KDYN and low > 0 and isinstance(dstride[d], int) and dstride[d] > 0)
    if lo is not None and lo >= 0:
        return None
    moving = [d for d, n in enumerate(sizes) if n > 1 and not (isinstance(dstride[d], int) and dstride[d] == 0)]
    if len(moving) != 1 or not isinstance(dstride[moving[0]], int) or dstride[moving[0]] < 0:
        if lo is not None:
            raise MaskedSubviewBeforeTensor(
                f"an element-masked read of {len(moving)} moving axes may start {-lo} elements before its tensor: "
                f"clamping an axis would drop the valid elements of the rows it cuts, "
                f"and a masked-off element must not be read: {access_op}")
        return None
    return moving[0], dstride[moving[0]]
