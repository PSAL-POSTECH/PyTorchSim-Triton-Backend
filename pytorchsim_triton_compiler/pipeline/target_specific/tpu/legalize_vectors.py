"""tpu-legalize-vectors: every vector cut to a width one instruction issues, scalar transcendentals made
vectors, and the lane loops gone -- the machine runs them. The reductions are folded after, at that width
(tpu-lower-reduction)."""

from collections import namedtuple

from ....support.ir_utils import attrs_of, elem_bits, enum_of, funcs, is_shaped, name_of, op_of, producer, walk, walk_ops
from ....support.math_ops import FUNCTIONS, STANDARD, is_elementwise
from ....support.register_groups import GROUPS, registers_live
from ....support.bank_layout import build_a_scratchpad_alloc
from ...target_independent.vectorize import LANE_SPLAT, REDUCE_LOOP, LANE_LOOP
from ....support.vector_loops import (
    REDUCE_KIND, VECTOR_LOOP, build_shuffle, build_slice, build_two_shuffle, get_vector)

FORBIDS = (f"affine.for[{LANE_LOOP}]", f"affine.for[{VECTOR_LOOP}]",
           f"affine.for[{REDUCE_LOOP}]", f"affine.*[{LANE_SPLAT}]")

_Width = namedtuple("_Width", "lp step widest v tail")

class _Fatal(Exception):
    pass


def run(module, *, vlen, lmul, subtarget, **_opts):
    """Per function: each marked loop's width chosen and applied, scalar
    transcendentals reissued, the lane loops taken off, the partial sums split but in a loop
    that runs at a dot's pops (a row's one fold there), then the marks taken off."""
    from mlir.ir import Location

    from .generic_sched.scheduler import issue_model
    from .lower_dot import walks_at_pops
    from .mxu import within
    valu_slots = issue_model(subtarget)["valu_slots"] or GROUPS[-1]
    loc = Location.unknown()
    with loc:
        for func in funcs(module):
            _mask_folded_values(func)
            widths = _choose_widths(func, vlen, lmul, valu_slots)
            for w in widths:
                _apply_width(w)
            _rewrite_scalar_transcendentals(func, loc)
            _remove_lane_loops(func)
            at_pops = walks_at_pops(func, subtarget, lmul)
            for w in widths:
                if not any(within(w.lp.operation, o) for o in at_pops):
                    _split_accumulators(w, vlen)
            _remove_consumed_marks(func)
    return module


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


def _loop_lmul(lp, lmul):
    """`lp`'s LMUL: the kernel's, or less where the EUP bounds it (lower_math.max_lmul) for it or a loop
    around it."""
    from .lower_math import max_lmul as bound
    got, o = lmul, lp.operation
    while o is not None:
        if bound(o) is not None:
            got = min(got, bound(o))
        parent = o.parent
        o = parent.operation if parent is not None else None
    return got


def _register_bound(lp, vlen, widest, step, valu_slots):
    """The widest LMUL of GROUPS within a cycle's `valu_slots` whose live registers fit the file: what `lp`'s body keeps live
    at once (registers_live) and holds over its trips (_held_over_trips). An invariant is remade and not counted, and a
    value a pure op makes from no vector (_from_scalars) holds none: llc makes it where it is read."""
    from ....contract.machine import VECTOR_REGISTERS
    block = lp.regions[0].blocks[0]
    ops, carried = [o.operation for o in block.operations], list(block.arguments)[1:]
    held = carried + _held_over_trips(ops)
    fits = (m for m in reversed(GROUPS) if m <= valu_slots and registers_live(
        ops, held, min(step, vlen * m // widest), vlen, free=_from_scalars) <= VECTOR_REGISTERS)
    return next(fits, GROUPS[0])


def _held_over_trips(ops):
    """Twice each row that a layout conversion brings to a loop of body `ops`: the next trip's is popped while this trip's
    is read (registers_live counts a value as often as it is listed)."""
    from ....dialect.pytorchsim import view_root
    from .lower_convert_layout import _users_of

    def popped(o):
        root = view_root(o.operands[0]) if o.name == "affine.vector_load" else None
        return root is not None and any(u.name == "pytorchsim.convert_layout" and view_root(u.operands[1]) == root
                                        for u in _users_of(root))
    return 2 * [o.results[0] for o in ops if popped(o)]


def _from_scalars(v):
    """Whether `v` is made by a pure op from no vector (a constant, a step, a scalar's broadcast)."""
    from mlir.ir import VectorType
    from ....dialect.pytorchsim import is_memory_effect_free
    p = producer(v)
    return (p is not None and is_memory_effect_free(p)
            and not any(isinstance(x.type, VectorType) for x in p.operands))


def _choose_widths(func, vlen, lmul, valu_slots):
    """Each marked loop's width: the fewest trips at most its cap (its LMUL, _loop_lmul and _register_bound, of the widest
    element that holds a register, and no vector above the widest group), a width dividing its step when one gives them,
    else the cap and the remainder one tail trip (_apply_width); one loop at a width dividing its step where it reads
    whole pops of a dot's result, which the matmul lowering then hands it at its pops."""
    from mlir.ir import IntegerAttr
    widths, dots = [], _get_dot_rows(func, vlen)
    for lp in [o for o in walk(func.operation)
               if o.name == "affine.for" and VECTOR_LOOP in o.attributes]:
        body = lp.regions[0].blocks[0]
        step = IntegerAttr(lp.attributes["step"]).value
        every = _get_widest_bits(body, step)
        if not every:
            continue
        widest = _get_widest_bits(body, step, _from_scalars) or every
        bound = min(_loop_lmul(lp, lmul), _register_bound(lp, vlen, widest, step, valu_slots))
        cap = max(1, min(vlen * bound // widest, vlen * GROUPS[-1] // every))
        v = max(d for d in range(1, min(step, cap) + 1) if step % d == 0)
        if -(-step // v) > -(-step // cap):
            rows = _get_read_rows(body, dots)
            whole = min(step & -step, 1 << (cap.bit_length() - 1))
            v = whole if rows and step % cap and whole % rows == 0 else cap
        widths.append(_Width(lp, step, widest, v, step % v))
    return widths


def _get_dot_rows(func, vlen):
    """{the scratchpad buffer of a dot's result: the rows of it one pop of the matrix unit writes}."""
    from mlir.ir import MemRefType
    from ....dialect.pytorchsim import view_root
    return {view_root(o.operands[2]): vlen // elem_bits(MemRefType(o.operands[0].type).element_type)
            for o in walk(func.operation) if o.name == "pytorchsim.dot"}


def _get_read_rows(body, dots):
    """The rows a pop writes of the dot's result `body` reads; None when it reads none."""
    from ....dialect.pytorchsim import view_root
    return next((dots[r] for o in walk_ops(body) if name_of(o) == "affine.vector_load"
                 for r in [view_root(op_of(o).operands[0])] if r in dots), None)


def _get_widest_bits(body, step, free=lambda v: False):
    """The bits of the widest element of the `step`-wide vectors `body`'s ops read and make, but for those `free`."""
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
    tail = w.lp.operation.clone(InsertionPoint(w.lp)).operation if w.tail else None
    set_bounds(w.lp, 0, w.step - w.tail, w.v)
    narrow_vectors(w.lp, w.step, w.v)
    if tail is None:
        return
    tail.move_after(w.lp.operation)
    set_bounds(tail, w.step - w.tail, w.step, w.tail)
    narrow_vectors(tail, w.step, w.tail)
    _chain_tail(w.lp, tail, w.v, w.tail)


def _split_accumulators(w, vlen):
    """`w`'s reduce loop carries as many sets of its partial sums as the register file holds, its trips divide
    and span together at most the widest register group (GROUPS), set j folding every j-th chunk, their ops
    interleaved, combined after the loop by the loop's own combiners: the in-order core then overlaps one
    chunk's load -> combine chain with the next's, as it does within one group's registers."""
    from mlir.dialects import affine, arith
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
    if any(c is None or c.name not in REDUCE_KIND or len(c.operands) != 2 or a not in list(c.operands)
           for c, a in zip(combs, accs)):
        return
    kinds = [REDUCE_KIND[c.name].lower() for c in combs]
    if any(not _idempotent_kind(k) and k not in ("add", "or", "xor") for k in kinds):
        return
    trips = w.step // w.v
    per = registers_live(ops[:-1], accs, w.v, vlen, free=_from_scalars)
    group = max(-(-VectorType(a.type).shape[0] * elem_bits(VectorType(a.type).element_type) // vlen) for a in accs)
    u = max(d for d in range(1, trips + 1)
            if trips % d == 0 and d * per <= VECTOR_REGISTERS and d * group <= GROUPS[-1])
    if u < 2:
        return
    inits = list(lp.operands)[-len(accs):]
    with InsertionPoint(lp):
        extra = [i if _idempotent_kind(k) else arith.ConstantOp(i.type, _identity(k, VectorType(i.type))).result
                 for _ in range(1, u) for i, k in zip(inits, kinds)]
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
        got = []
        for k, c in enumerate(combs):
            acc = new.results[k]
            for j in range(1, u):
                acc = Operation.create(c.name, results=[acc.type], operands=[acc, new.results[j * len(accs) + k]],
                                       attributes=dict(c.attributes.items()), loc=c.location).results[0]
            got.append(acc)
    for old, made in zip(lp.results, got):
        old.replace_all_uses_with(made)
    lp.erase()


def _idempotent_kind(kind):
    """Whether folding a value in twice leaves the result as once: max, min, and, or."""
    return kind in ("and", "or") or kind.startswith(("max", "min"))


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


def narrow_vectors(lp, step, v):
    """Every vector<`step`> in `lp` a vector<`v`>, one from outside it made again at that width."""
    _rewrite_crossers(lp, _apply_width_inside(lp, step, v), step, v)


def _apply_width_inside(lp, step, v):
    from mlir.ir import VectorType

    def resize(val):
        got = get_vector(val)
        if got and got[0] == step:
            val.set_type(VectorType.get([v], got[1]))

    under = walk(lp)
    for inner in under:
        if LANE_SPLAT not in inner.attributes:
            for res in inner.results:
                resize(res)
    for owner in [lp] + under:
        for region in owner.regions:
            for blk in region.blocks:
                for arg in blk.arguments:
                    resize(arg)
    for res in lp.results:
        resize(res)
    return under


def _rewrite_crossers(lp, under, step, v):
    from mlir.ir import InsertionPoint
    inside = set(under)
    made = {}
    for op in [lp] + under:
        for i, val in enumerate(op.operands):
            got = get_vector(val)
            if not got or got[0] != step or op_of(val.owner) in inside:
                continue
            key = (val, got[1])
            if key not in made:
                with InsertionPoint(lp):
                    made[key] = _build_uniform_at(val, v)
                if made[key] is None:
                    raise _Fatal(f"a vector<{step}> that is not uniform enters a loop cut "
                                 f"to {v}: {op}")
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
        with InsertionPoint(owner):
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
    expansion over vectors, can compute it. A reduction's combiner is not one: tpu-lower-reduction widens it."""
    return (op.name in STANDARD and STANDARD[op.name] in FUNCTIONS and len(op.results) == 1
            and not is_shaped(op.results[0]) and _is_float(op.results[0])
            and op.parent.name != "pytorchsim.reduction")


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
            and not any(is_shaped(o) for o in op.operands))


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
