"""mxu: what the matrix unit lowering reads around a dot -- a C proven zero and its dead fill, a loop
reading C run as the epilogue at its last pops (or KEPT_APART with why not), how far a masked operand's
data reaches and who reads C past it, and a buffer's uses between two ops."""
import sys
from collections import namedtuple

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ...dialect.pytorchsim import TransferOp, effects_on, is_bank_view, is_retyped_view, is_load
from ...passes.utils.bank_layout import bank_depth, bank_layout, bank_view, lane_extent  # noqa: E402
from ...passes.utils.ir_utils import (
    const_int, eval_affine, int_array, is_get_global, is_view, loop_bounds, never_together, op_of, producer,
    touches_data,
    transfer_read, transfer_write, view_source, writes_through_this_operand, zero_of)
from ...passes.utils.liveness import interval, program_ids  # noqa: E402,F401
from ...passes.utils.matmul import KEPT_APART, MATMUL_OPS  # noqa: E402
from ...passes.utils.vector_loops import REDUCE_KIND  # noqa: E402

Pops = namedtuple("Pops", "rows words reach")


GemmOperand = namedtuple("GemmOperand", "value vec pad")


# fill: the zero-splat store nests (nest, the runs it writes) that are C's last writers before the dot
ZeroInit = namedtuple("ZeroInit", "dot acc runs fill")


def dead_initializers(inits):
    """The zero fills nothing reads any more before a first-K dot overwrites them: a fill nest whose first
    user after it, the other nests of the same fill aside, is the dot, which overwrites every run it writes."""
    dead = []
    for i in inits:
        nests = [f for f, _ in i.fill]
        for fill, runs in i.fill:
            if _among(fill, dead):
                continue
            users = _block_users(_access_buffer(_nest(fill)[1][0]), fill.block)
            for o in _ops_after(fill):
                if not _among(o, users) or _among(o, nests):
                    continue
                if o == i.dot and covers(i.runs, runs):
                    dead.append(fill)
                break
    return dead


def merged_runs(runs):
    """[lo, hi) runs sorted, those that overlap or touch joined."""
    out = []
    for lo, hi in sorted(runs):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def buffer_root(v):
    """The buffer `v` names: a global by its symbol, else the value under its view ops -- an
    allocated buffer itself."""
    while True:
        p = producer(v)
        if is_get_global(p):
            return ("global", ir.FlatSymbolRefAttr(p.attributes["name"]).value)
        if p is None or not is_view(p):
            return v
        v = view_source(p)


def is_fresh(root):
    """Is `root` (a buffer_root) a buffer no other root can name: a global, or one the op making it
    states it allocates (its effects, not its name)?"""
    if isinstance(root, tuple):
        return True
    p = producer(root)
    return p is not None and "allocate" in effects_on(p, root)


def is_plain(v):
    p = producer(v)
    return isinstance(v.type, ir.MemRefType) and (p is None or not is_view(p))


_Use = namedtuple("_Use", "operand_number")


def _users(v):
    """(op, operand number) of every op that may read or write `v`'s buffer (touches_data), past
    view ops, off the use-lists of each value naming it -- for a global, its every get_global."""
    from ...passes.utils.ir_utils import walk
    root = buffer_root(v)
    names = [root]
    if isinstance(root, tuple):
        func = producer(v)
        while not is_get_global(func):
            func = producer(func.operands[0])
        while func.name != "func.func":
            func = func.parent
        names = [o.results[0] for o in walk(func) if is_get_global(o)
                 and ir.FlatSymbolRefAttr(o.attributes["name"]).value == root[1]]
    out = []
    while names:
        for use in names.pop().uses:
            o = op_of(use.owner)
            if is_view(o):
                names.extend(o.results)
            elif touches_data(o, use):
                out.append((o, use.operand_number))
    return out


def _block_users(v, block, writes=False):
    """The ops of `block` that hold a user of `v`'s buffer (`writes`: one writing it)."""
    out = []
    for o, k in _users(v):
        if writes and not writes_through_this_operand(o, _Use(k)):
            continue
        while o is not None and o.name != "func.func" and o.block != block:
            o = _parent(o)
        if o is not None and o.name != "func.func" and not _among(o, out):
            out.append(o)
    return out


def _among(o, ops):
    return any(o == x for x in ops)


def _ops_after(op):
    ops = [o.operation for o in op.block.operations]
    return ops[next(i for i, o in enumerate(ops) if o == op) + 1:]


def last_writer(op, buf):
    """The last op before `op` in its block that writes `buf`'s buffer, or None."""
    ops = [o.operation for o in op.block.operations]
    writers = _block_users(buf, op.block, True)
    for o in reversed(ops[:next(i for i, o in enumerate(ops) if o == op)]):
        if _among(o, writers):
            return o
    return None


def used_between(buf, a, b, writes=False, first=1):
    """The first op of the block from `a` (`first` = 0) or past it (1) up to, not at, `b` that uses
    (`writes`: writes) `buf`'s buffer, or None."""
    ops = [o.operation for o in a.block.operations]
    lo = next(i for i, o in enumerate(ops) if o == a)
    hi = next(i for i, o in enumerate(ops) if o == b)
    users = _block_users(buf, a.block, writes)
    return next((o for o in ops[lo + first:hi] if _among(o, users)), None)


def _nest(loop):
    """(the perfect affine.for nest from `loop`, the ops of its innermost body)."""
    nest = [loop]
    while True:
        inner = _body_ops(nest[-1])
        if len(inner) == 1 and inner[0].name == "affine.for":
            nest.append(inner[0])
            continue
        return nest, inner


def store_nest(loop, C):
    """The runs of C's bank a nest at `loop` writes with one zero-splat store, or None."""
    if loop.name != "affine.for":
        return None
    nest, inner = _nest(loop)
    if len(inner) != 1 or inner[-1].name not in _STORES:
        return None
    store = inner[-1]
    dst, val = _access_buffer(store), store.operands[0]
    if buffer_root(dst) != buffer_root(C) or not _one_vector(val.type) or not _banked_alike(dst, C):
        return None
    if not _is_zero(_splat_of(val)):
        return None
    bounds = [loop_bounds(lp) for lp in nest]
    if any(b is None or None in b or b[2] <= 0 for b in bounds):
        return None
    ivs = [lp.regions[0].blocks[0].arguments[0] for lp in nest]
    try:
        starts = _consumer_starts(_access(store), bounds, ivs, bank_layout(C)[0])
    except _KeptApart as e:
        loop.attributes[KEPT_APART] = ir.StringAttr.get(f"not read as a zero initializer: {e}")
        return None
    runs = starts and runs_of(starts, ir.VectorType(val.type).shape[0])
    return runs or None


def _is_zero(attr):
    if attr is None:
        return False
    for kind in (ir.FloatAttr, ir.IntegerAttr):
        try:
            return kind(attr).value == 0
        except (TypeError, ValueError):
            continue
    return False


def covers(outer, inner):
    """Is every [lo, hi) run of `inner` inside one of `outer`'s?"""
    return all(any(a <= lo and hi <= b for a, b in outer) for lo, hi in inner)


_Epilogue = namedtuple("_Epilogue", "nest loaded inputs body stored d invariant width walk "
                                    "coords n_axis prelude reduce outputs")

# The running reduction of an epilogue's innermost loop: the value it carries, what each trip
# combines into it, its seed, the loop's result, and the ops after the loop that make the row's
# answer of that result and store it.
_Reduction = namedtuple("_Reduction", "carried combined init result post")


_LOADS = ("affine.vector_load", "vector.load")


_STORES = ("affine.vector_store", "vector.store")


_ELEMENTWISE_DIALECTS = ("arith", "math")


_SPLATS = ("vector.broadcast", "vector.splat")


_MAX_POINTS = 1 << 16


class _KeptApart(Exception):
    """Why a loop beside a dot stays a loop; stamped on it as KEPT_APART."""


# Ops whose element i the pops make, at their own width, as the walk makes it at its own: from the
# operands' element i, from i itself (vector.step), or the lane's index (pytorchsim.lane_id).
_ALIGNED = _SPLATS + ("vector.step", "pytorchsim.lane_id")


# Ops after a reducing loop that fold what it carried into its row's answer.
_FOLDS = ("vector.shape_cast", "vector.multi_reduction", "vector.shuffle",
          "vector.extract_strided_slice")


# The combining ops whose answer does not depend on the order they take the terms in: the pops
# reach a row's elements in another order, and fewer at a time, than the walk.
_ORDERLESS = tuple(k for k in REDUCE_KIND if k not in ("arith.addf", "arith.mulf"))


# The _ORDERLESS ops whose answer changes with how many times a term is folded, by their identity:
# a row's seed is folded once a lane, so at the pops' width as many times as it has lanes there.
_COUNTED = {"arith.addi": 0, "arith.muli": 1, "arith.xori": 0}


def _is_aligned(o):
    return o.name.split(".")[0] in _ELEMENTWISE_DIALECTS or o.name in _ALIGNED


def find_epilogue(op, g, c, ip):
    """The first loop after `op`, past nothing but ops of no effect that make values from values
    (elementwise, _ALIGNED), when it reads C's elements only to write each, through elementwise
    ops (by dialect, _ELEMENTWISE_DIALECTS: effects_on could say an op has no effect, not that it
    is elementwise), to the same element of one other buffer, or to fold them along each row of C (_Reduction). The
    loops around its innermost may make, a row at a time, what the row's elements take."""
    o = epilogue_loop(op)
    if o is None:
        return None
    try:
        return _match_epilogue(op, o, g, c, ip)
    except _KeptApart as e:
        if _among(o, _block_users(op.operands[2], o.block)):
            o.attributes[KEPT_APART] = ir.StringAttr.get(f"not run at the pops: {e}")
        return None


def epilogue_loop(op, loads=None):
    """The loop find_epilogue tries to run at `op`'s pops, or None. Given a list `loads`, a whole-tile load of a
    buffer `op` does not touch (whole_tile_load) does not end the walk to it either: it is added to `loads`."""
    roots = {buffer_root(v) for v in op.operands}
    ops = [o.operation for o in op.operation.block.operations]
    at = next(i for i, o in enumerate(ops) if o == op.operation)
    for o in ops[at + 1:]:
        if o.name == "affine.for":
            return o
        if loads is not None and whole_tile_load(o) and buffer_root(o.opview.sram) not in roots:
            loads.append(o)
            continue
        if (len(o.regions) or not len(o.results) or not _is_aligned(o)
                or any(isinstance(v.type, ir.MemRefType)
                       for v in list(o.operands) + list(o.results))):
            return None
    return None


def whole_tile_load(o):
    """Whether `o` is a load the descriptor moves as one tile: no index, cut, subtile or run-time stride."""
    if o.name != TransferOp.OPERATION_NAME or not is_load(o):
        return False
    tx = o.opview
    return not (tx.index is not None or len(tx.dyn_strides) or tx.dyn_offset_stride is not None
                or tx.dyn_fill is not None or any(a in o.attributes for a in ("subtile_size", "cut", "indirect_dim")))


def runs_at_pops(op, g, vec):
    """The loop find_epilogue would run at `op`'s pops of `g`, each a `vec`, or None; nothing is built
    or stamped."""
    o = epilogue_loop(op)
    if o is None:
        return None
    try:
        _match_epilogue(op, o, g, GemmOperand(None, vec, None), None)
    except _KeptApart:
        return None
    return o


def widest_element_bits(loop):
    """The widest element, in bits, of a vector `loop` makes or takes (an index is 64): what a pop
    of the elements the loop runs at it holds at the most, in the epilogue's widest type."""
    from mlir.ir import IndexType
    from ...passes.utils.ir_utils import elem_bits, walk
    widest = 0
    for o in [loop] + walk(loop):
        for v in list(o.operands) + list(o.results):
            if isinstance(v.type, ir.VectorType):
                e = ir.VectorType(v.type).element_type
                widest = max(widest, 64 if isinstance(e, IndexType) else elem_bits(e))
    return widest


def registers_at_pops(loop, words, vlen):
    """The vector registers the epilogue `loop` holds at once where it runs at pops of `words`
    elements: what its ops (the rows' and the innermost body's, in order) and the values its loops
    carry keep live at once (register_groups.registers_live)."""
    from ...passes.utils.register_groups import registers_live
    nest, prelude, inner, post = _levels(loop)
    carried = [a for lp in nest for a in list(lp.regions[0].blocks[0].arguments)[1:]]
    return registers_live(prelude + inner + post, carried, words, vlen,
                          free=lambda v: _splat_of(v) is not None)


def _levels(loop):
    """The nest from `loop`: its loops, outermost first; the ops before the next loop in each but
    the innermost, in order, which run once a row of the loops around them; the innermost body;
    and the ops after the innermost loop in the loop around it. _KeptApart when a body holds two
    loops, or ops after a loop that holds another."""
    nest, prelude, post = [loop], [], []
    while True:
        ops = _body_ops(nest[-1])
        at = [k for k, o in enumerate(ops) if o.name == "affine.for"]
        if not at:
            return nest, prelude, ops, post
        if len(at) > 1:
            raise _KeptApart("a body of its loops holds more than one loop")
        if post:
            raise _KeptApart("ops follow a loop of it that holds another")
        prelude += ops[:at[0]]
        post = ops[at[0] + 1:]
        nest.append(ops[at[0]])


def _reduction_of(loop, inner, post):
    """The running reduction of the innermost loop `loop` (`inner` its body, `post` the ops after
    it), or None when it carries nothing; _KeptApart when it carries more than one value, or folds
    it by anything but one _ORDERLESS op that only the yield reads."""
    block = loop.regions[0].blocks[0]
    carried = list(block.arguments)[1:]
    if not carried:
        if post:
            raise _KeptApart("ops follow its innermost loop, which folds nothing")
        return None
    if len(carried) != 1:
        raise _KeptApart(f"its innermost loop carries {len(carried)} values, not one")
    carried = carried[0]
    yld = [o.operation for o in block.operations][-1]
    combined = yld.operands[0]
    comb = producer(combined)
    if (comb is None or not _among(comb, inner) or comb.name not in _ORDERLESS
            or len(comb.operands) != 2 or carried not in list(comb.operands)
            or [op_of(u.owner) for u in carried.uses] != [comb]
            or [op_of(u.owner) for u in combined.uses] != [yld]):
        raise _KeptApart("its innermost loop does not fold by one op whose answer is the same "
                         "in any order")
    result = loop.results[0]
    if not all(_among(op_of(u.owner), post) for u in result.uses):
        raise _KeptApart("what its innermost loop folds is read past the row")
    return _Reduction(carried, combined, loop.opview.inits[0], result, post)


def _match_epilogue(op, loop, g, c, ip):
    """find_epilogue's loop as an _Epilogue, or _KeptApart saying why it stays a loop."""
    from ...passes.utils.indexing_maps import MATMUL_N, matmul_axis
    C = op.operands[2]
    nest, prelude, inner, post = _levels(loop)
    bounds = [loop_bounds(lp) for lp in nest]
    if any(b is None or None in b or b[2] <= 0 for b in bounds):
        raise _KeptApart("its loop bounds are not constants")
    ivs = [lp.regions[0].blocks[0].arguments[0] for lp in nest]
    reduce = _reduction_of(nest[-1], inner, post)
    loads, stores, body = [], [], []
    for o in inner:
        if o.name in _LOADS:
            loads.append(o)
        elif o.name in _STORES:
            stores.append(o)
        elif not len(o.regions) and _is_aligned(o):
            body.append(o)
        else:
            raise _KeptApart(f"its body holds {o.name}, not an elementwise op")
    if len(stores) > 1 or not (stores or reduce):
        raise _KeptApart(f"it stores {len(stores)} times, not once")
    reads_c = [x for x in loads if _access_buffer(x) == C]
    if len(reads_c) != 1 or not _one_vector(reads_c[0].results[0].type):
        raise _KeptApart("it does not read C once into a 1-D vector")
    width_cons = ir.VectorType(reads_c[0].results[0].type).shape[0]
    access = _access(reads_c[0])
    D, stored = (_access_buffer(stores[0]), stores[0].operands[0]) if stores else (None, None)
    if stores and (_access(stores[0]) != access or not _one_vector(stored.type)
                   or ir.VectorType(stored.type).shape[0] != width_cons):
        raise _KeptApart("it does not store the element it reads of C")
    row_loads, row_stores = ([o for o in prelude if o.name in _LOADS],
                             [o for o in post if o.name in _STORES])
    for o in prelude + post:
        if o.name in _LOADS + _STORES:
            if (o.name in _STORES) == _among(o, prelude):
                raise _KeptApart(f"a row of it runs {o.name} where it cannot")
        elif o.regions or not (_is_aligned(o) or (o.name in _FOLDS and _among(o, post))):
            raise _KeptApart(f"a row of it runs {o.name}, not an elementwise op")
    # A walk's rows are taken for what it folds along them. One that only maps each row (the
    # normalize after attention's second dot) would run at the pops as well, but its store is then
    # cut into one an N pair (_SplitStore), which TOGSim ran slower: prefill 16x8 S512 54151 ->
    # 64380 cycles, S1024 138993 -> 148437.
    if reduce is None and prelude:
        raise _KeptApart("the loops around its innermost make values for a walk that folds nothing")
    if reduce is not None and not row_stores:
        raise _KeptApart("what its rows fold is stored nowhere")
    outs = ([D] if D is not None else []) + [_access_buffer(x) for x in row_stores]
    ins = [_access_buffer(x) for x in loads if _access_buffer(x) != C]
    buffers = [C] + outs + ins + [_access_buffer(x) for x in row_loads]
    if len({buffer_root(x) for x in buffers}) != len(buffers):
        raise _KeptApart("two of C, its outputs and its other inputs are one buffer")
    _refuse_overlap(op, loop, outs, buffers[1 + len(outs):])
    for x in loads:
        if _access(x) != access or not _one_vector(x.results[0].type) \
                or ir.VectorType(x.results[0].type).shape[0] != width_cons:
            raise _KeptApart("a load does not read the element its store writes")
    if not all(_banked_alike(x, C) for x in ([D] if D is not None else []) + ins):
        raise _KeptApart("a buffer it touches is not banked as C is")
    width = ir.VectorType(c.vec).shape[0]
    if reduce is not None and width != width_cons:
        comb = producer(reduce.combined).name
        if comb in _COUNTED and not _splat_is(reduce.init, _COUNTED[comb]):
            raise _KeptApart(f"its {comb} fold's seed is not the identity, which a row folds once "
                             f"a lane: {width} times at the pops, {width_cons} in the walk")
    strides = bank_layout(C)[0]
    gr, _, M, rows, SS = g.reach
    # Where the walk takes a loop's counter for a value, the pops give it: the in-lane row of C
    # along N, the tile a pop's lanes are of; along M, the pop's first element. C must be the
    # pops' [N in-lane, M] bank for it.
    n_axis = matmul_axis(op, 2, MATMUL_N)
    m, idx = access
    by_rows = (len(strides) == 2 and strides[n_axis] == M and strides[1 - n_axis] == 1
               and (m is None or _is_identity(m)))
    coords = {v: d for d, v in enumerate(idx) if v in ivs} if by_rows else {}
    defined = {r for o in prelude + loads + body + post for r in o.results}
    if reduce is not None:
        defined |= {reduce.carried, reduce.result}
        if not (coords.get(ivs[-1]) == 1 - n_axis
                and all(coords.get(v) == n_axis for v in ivs[:-1])):
            raise _KeptApart("it folds along other than the rows of C the pops give")
    for o in row_loads + row_stores:
        if any(const_int(v) is None and coords.get(v) != n_axis for v in _access(o)[1]):
            raise _KeptApart(f"a row of it runs {o.name} at an index the pops cannot give")
    outside, counted = [], set()
    for o in prelude + body + post:
        if o.name in _LOADS + _STORES:
            counted.update(v for v in _access(o)[1] if v in ivs)
            continue
        if not _narrows(o, width_cons):
            raise _KeptApart(f"{o.name} works on a vector of another width")
        for v in o.operands:
            if v in ivs:
                if v not in coords or (not _among(o, body) and coords[v] != n_axis):
                    raise _KeptApart(f"{o.name} takes a loop counter the pops cannot give")
                counted.add(v)
            elif v not in defined:
                outside.append(v)
    coords = {v: d for v, d in coords.items() if v in counted}
    for o in body:
        for v in list(o.operands) + list(o.results):
            if isinstance(v.type, ir.VectorType) and not (
                    _one_vector(v.type) and ir.VectorType(v.type).shape[0] == width_cons):
                raise _KeptApart(f"{o.name} works on a vector of another width")
    for o in row_loads:
        if _wide(o.results[0].type, width_cons) and width != width_cons:
            raise _KeptApart("a row of it loads a vector as wide as its walk's")
    if stores and stored not in defined:
        raise _KeptApart("what it stores is not computed in it")
    cons = _consumer_starts(access, bounds, ivs, strides)
    # A short last input's registers past M are popped and dropped: they write nothing.
    pops = [n * M + m * rows + i for n in range(gr[0]) for m in range(gr[2])
            for i in range(0, g.rows, g.words) if m * rows + i < M]
    if runs_of(cons, width_cons) is None or runs_of(cons, width_cons) != runs_of(pops, width):
        raise _KeptApart("the elements it reads are not the ones the pops write")
    if ip is None:
        return None
    invariant = {}
    with ip:
        for v in outside + ([reduce.init] if reduce is not None else []):
            _invariant(v, op.operation, width_cons, width, invariant)
        inputs = []
        for x in loads:
            buf = _access_buffer(x)
            if buf == C:
                continue
            elt = ir.MemRefType(buf.type).element_type
            inputs.append((x.results[0], GemmOperand(bank_view(buf, SS),
                                                      ir.VectorType.get([width], elt),
                                                      zero_of(elt))))
        d = None if D is None else GemmOperand(
            bank_view(D, SS), ir.VectorType.get([width], ir.MemRefType(D.type).element_type), None)
    return _Epilogue(loop, reads_c[0].results[0], inputs, body, stored, d, invariant,
                     width, width_cons, coords, n_axis, prelude, reduce, outs)


def _is_identity(m):
    """Is the affine map (None: no map) one that takes each index as its own?"""
    return m is None or (m.n_symbols == 0 and len(m.results) == m.n_dims and all(
        isinstance(e, ir.AffineDimExpr) and e.position == k for k, e in enumerate(m.results)))


def _wide(ty, walk):
    """Is `ty` a vector whose last dimension is the walk's width -- one the pops narrow?"""
    return isinstance(ty, ir.VectorType) and len(ir.VectorType(ty).shape) > 0 \
        and ir.VectorType(ty).shape[-1] == walk


def _narrow(ty, walk, width):
    """`ty` as the pops make it: a vector the walk's `walk` wide `width` wide, the rest as is."""
    if not _wide(ty, walk):
        return ty
    vt = ir.VectorType(ty)
    return ir.VectorType.get(list(vt.shape)[:-1] + [width], vt.element_type)


def _narrows(o, walk):
    """Can `o` run on vectors of another width where the walk runs it on vectors `walk` wide:
    _is_aligned (a vector constant a splat), a shape_cast that keeps the last dimension, a
    multi_reduction over it?"""
    vals = list(o.operands) + list(o.results)
    if not any(_wide(v.type, walk) for v in vals):
        return True
    if o.name == "arith.constant":
        return _splat_of(o.results[0]) is not None
    if _is_aligned(o):
        return True
    if o.name == "vector.shape_cast":
        return all(_wide(v.type, walk) for v in vals)
    if o.name == "vector.multi_reduction":
        dims = list(ir.DenseI64ArrayAttr(o.attributes["reduction_dims"]))
        return len(ir.VectorType(o.operands[0].type).shape) - 1 in dims \
            and not _wide(o.results[0].type, walk)
    return False


def _invariant(v, dot, walk, width, made):
    """`v`, which the walk takes from outside it, entered in `made` as the pops take it, built at
    the insertion point when it has to be: `v` itself when it is defined before the `dot` and no
    vector the pops narrow; else a splat constant at the pops' width, or an op that _narrows of
    _is_aligned's, made again of such values -- one between the dot and the walk the pops cannot
    see. _KeptApart for anything else."""
    if v in made:
        return made[v]
    narrowed = _wide(v.type, walk) and walk != width
    splat = _splat_of(v) if isinstance(v.type, ir.VectorType) else None
    if not narrowed and _dominates(v, dot):
        got = v
    elif splat is not None:
        got = _build_constant(_narrow(v.type, walk, width), splat)
    else:
        p = producer(v)
        if (p is None or len(p.regions) or not _is_aligned(p) or not _narrows(p, walk)
                or any(isinstance(x.type, ir.MemRefType) for x in p.operands)):
            raise _KeptApart(f"it takes a value the pops cannot see"
                             f"{', not a splat' if narrowed else ''}")
        vals = {x: _invariant(x, dot, walk, width, made) for x in p.operands}
        new = _clone(p, vals, walk, width)
        got = new.results[[r for r in p.results].index(v)]
    made[v] = got
    return got


def _clone(o, vals, walk, width):
    """`o` again at the insertion point, on what `vals` gives for its operands (the rest as they
    are), a vector it makes `walk` wide `width` wide; its results entered in `vals`."""
    attrs = {n: o.attributes[n] for n in (getattr(x, 'name', x) for x in o.attributes)}
    if o.name == "arith.constant" and _wide(o.results[0].type, walk):
        attrs["value"] = ir.DenseElementsAttr.get_splat(_narrow(o.results[0].type, walk, width),
                                                        _splat_of(o.results[0]))
    new = ir.Operation.create(o.name, results=[_narrow(r.type, walk, width) for r in o.results],
                              operands=[vals.get(v, v) for v in o.operands], attributes=attrs)
    for old, r in zip(o.results, new.results):
        vals[old] = r
    return new


def _refuse_overlap(op, loop, outs, inputs):
    """_KeptApart unless, from the dot to the loop, nothing but the loop uses a buffer it writes
    -- the pops write them from the first last-K one on, while the dot still reads A and B -- and
    nothing writes an input the loop reads."""
    for D in outs:
        user = used_between(D, op.operation, loop, first=0)
        if user is not None:
            raise _KeptApart(f"its output buffer is also used by {user.name} before it, which the "
                             f"stream would overwrite while it is still being read")
    for x in inputs:
        user = used_between(x, op.operation, loop, writes=True, first=0)
        if user is not None:
            raise _KeptApart(f"{user.name} writes an input it reads before it runs")


def _body_ops(loop):
    return [o.operation for o in loop.regions[0].blocks[0].operations
            if o.operation.name != "affine.yield"]


def _access_buffer(o):
    return o.operands[1] if o.name in _STORES else o.operands[0]


def _access(o):
    """(map or None, index operands) of a vector load or store."""
    idx = list(o.operands[2:] if o.name in _STORES else o.operands[1:])
    m = ir.AffineMapAttr(o.attributes["map"]).value if "map" in o.attributes else None
    return (m, tuple(idx))


def _one_vector(ty):
    return isinstance(ty, ir.VectorType) and len(ir.VectorType(ty).shape) == 1


def _banked_alike(x, C):
    """Does element o of `x` sit, in each lane, where element o of C does -- same shape, strides,
    lanes, and neither a view whose own offset would shift it?"""
    if any(is_view(p) and not (is_bank_view(p) or is_retyped_view(p))
           for p in (producer(v) for v in (x, C)) if p is not None):
        return False
    tx, tc = ir.MemRefType(x.type), ir.MemRefType(C.type)
    return (list(tx.shape) == list(tc.shape) and bank_layout(x) == bank_layout(C)
            and lane_extent(x) == lane_extent(C) and lane_extent(C) is not None)


def _dominates(v, at):
    p = producer(v)
    anc = at
    if p is None:
        blk = v.owner
        while anc is not None:
            if anc.block == blk:
                return True
            anc = _parent(anc)
        return False
    while anc is not None and anc.block != p.block:
        anc = _parent(anc)
    return anc is not None and p.is_before_in_block(anc)


def _parent(o):
    try:
        return o.parent
    except (ValueError, AttributeError):
        return None


def _consumer_starts(access, bounds, ivs, strides):
    """Each in-bank offset the loop's access starts a vector at, in iteration order; _KeptApart
    when they cannot be listed."""
    import itertools
    trips = 1
    for lo, hi, st in bounds:
        trips *= max(0, -(-(hi - lo) // st))
    if trips > _MAX_POINTS:
        raise _KeptApart(f"its {trips} iterations are more than the {_MAX_POINTS} whose offsets "
                         f"this pass checks one by one")
    m, idx = access
    out = []
    for point in itertools.product(*[range(lo, hi, st) for lo, hi, st in bounds]):
        env = list(zip(ivs, point))
        vals = [_index_value(v, env) for v in idx]
        if None in vals:
            raise _KeptApart("an index is neither a loop counter nor a constant")
        if m is not None:
            dims, syms = vals[:m.n_dims], vals[m.n_dims:]
            vals = [eval_affine(e, dims, syms) for e in m.results]
        if len(vals) != len(strides):
            raise _KeptApart("its access has not one index per dimension")
        out.append(sum(v * s for v, s in zip(vals, strides)))
    return out


def _index_value(v, env):
    from ...passes.utils.ir_utils import const_int
    for iv, x in env:
        if v == iv:
            return x
    return const_int(v)


def runs_of(starts, width):
    """The [lo, hi) runs `width`-wide vectors at `starts` cover, or None when two overlap."""
    out = []
    for s in sorted(starts):
        if out and s < out[-1][1]:
            return None
        if out and s == out[-1][1]:
            out[-1][1] = s + width
        else:
            out.append([s, s + width])
    return out


def _splat_of(v):
    p = producer(v)
    if p is None or p.name != "arith.constant":
        return None
    attr = ir.DenseElementsAttr(p.attributes["value"])
    return attr.get_splat_value() if attr.is_splat else None


def _splat_is(v, value):
    """Is `v` a vector constant of integers that are all `value`?"""
    if not (isinstance(v.type, ir.VectorType)
            and isinstance(ir.VectorType(v.type).element_type, ir.IntegerType)):
        return False
    splat = _splat_of(v)
    return splat is not None and ir.IntegerAttr(splat).value == value


def _build_constant(ty, splat):
    from mlir.dialects import arith
    return arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, splat)).result


class Row:
    """One row of an epilogue's walk the pops reach: in-lane row `n` of C along N, the tile a pop's
    lanes are of. What the walk's loops around its innermost one make for the row (`vals`), and
    the running value of its reduction (`acc`, None without one), which the pops carry along."""

    def __init__(self, n, vals, acc):
        self.n, self.vals, self.acc = n, vals, acc


def open_row(epi, n, at=None):
    """Row `n` of the epilogue `epi`, what its loops make for it built at the insertion point; `at`,
    when given, is row n's index as a value (a loop over N pairs), in place of the constant n."""
    from ...passes.utils.ir_utils import const_index
    vals = dict(epi.invariant)
    for iv, d in epi.coords.items():
        if d == epi.n_axis:
            vals[iv] = const_index(n) if at is None else at
    for o in epi.prelude:
        _clone(o, vals, epi.walk, epi.width)
    return Row(n, vals, None if epi.reduce is None else epi.invariant[epi.reduce.init])


def close_row(epi, row):
    """What the walk does at the end of `row`, at the insertion point: what it folded made into
    the row's answer and stored."""
    if epi.reduce is None:
        return
    vals = dict(row.vals)
    vals[epi.reduce.result] = row.acc
    for o in epi.reduce.post:
        _clone(o, vals, epi.walk, epi.width)


def build_epilogue(epi, total, at, row, column):
    """The epilogue on one pop's sum, of `row`: its other inputs read where the pop's C element
    sits, its ops retyped to the pop's width, the result written there in its own buffer and folded
    into the row's. `column()` is the index along M of the pop's first element, for an op that
    takes it."""
    vals = dict(row.vals)
    vals[epi.loaded] = total
    if epi.reduce is not None:
        vals[epi.reduce.carried] = row.acc
    for iv, d in epi.coords.items():
        if d != epi.n_axis:
            vals[iv] = column()
            break
    for loaded, operand in epi.inputs:
        vals[loaded] = transfer_read(operand.vec, operand.value, at, operand.pad, True)
    for o in epi.body:
        _clone(o, vals, epi.walk, epi.width)
    if epi.d is not None:
        transfer_write(vals[epi.stored], epi.d.value, at, True)
    if epi.reduce is not None:
        row.acc = vals[epi.reduce.combined]


def data_reach(op, buf, axis, known, lanes=None, depth=0):
    """How far the data of `buf` reaches along its `axis` when `op` runs -- past it every element is zero -- or
    None for all of it. Its last writer in the block is a load of the whole tile, `buf` itself, that clamps the
    axis and fills what is past the clamp with zeros: the high end of that clamp. Or, `lanes` given, a dot that
    sums into all of it from zero, whose sums reach along M as far as its A and along N as far as its B; or a
    loop that casts such a buffer to all of it, element for element (_cast_from)."""
    from ...passes.utils.indexing_maps import MATMUL_M, MATMUL_N, matmul_axis
    w = last_writer(getattr(op, "operation", op), buf)
    if w is None:
        return None
    if lanes is not None and depth < 4 and is_plain(buf):
        if w.name in MATMUL_OPS:
            if w.operands[2] != buf or not _zero_before(w, buf, lanes):
                return None
            for slot, dim in ((0, MATMUL_M), (1, MATMUL_N)):
                if matmul_axis(w, 2, dim) == axis:
                    return data_reach(w, w.operands[slot], matmul_axis(w, slot, dim), known, lanes,
                                      depth + 1)
            return None
        src = _cast_from(w, buf, lanes)
        if src is not None:
            return data_reach(w, src, axis, known, lanes, depth + 1)
    if w.name != TransferOp.OPERATION_NAME or not is_load(w):
        return None
    tx = w.opview
    if (tx.index is not None or tx.dyn_fill is not None or tx.masked_axes is None
            or tx.masked_fill is None or ir.IntegerAttr(tx.masked_fill).value != 0
            or tx.sram.type != buf.type or interval(tx.sram_idx, known) != (0, 0)):
        return None
    if tx.subtile_size is not None and \
            list(int_array(tx.subtile_size)) != list(ir.MemRefType(buf.type).shape):
        return None
    axes = list(int_array(tx.masked_axes))
    if axis not in axes:
        return None
    high = interval(list(tx.clamp)[2 * axes.index(axis) + 1], known, choices=True)
    return None if high is None else high[1]


def _whole(buf, lanes):
    """The one run that is all of a lane's bank of `buf`."""
    depth = bank_depth(buf, lanes)
    return None if depth is None else [[0, depth]]


def _zero_before(op, C, lanes):
    """Whether all of `C` is zero when `op` runs: its last writers in the block are zero-splat store nests
    (store_nest) that together cover it."""
    whole, filled = _whole(C, lanes), []
    writer = last_writer(op, C)
    while whole is not None and writer is not None:
        got = store_nest(writer, C)
        if got is None:
            return False
        filled = merged_runs(filled + [list(r) for r in got])
        if covers(filled, whole):
            return True
        writer = last_writer(writer, C)
    return False


# The casts that make a zero of a zero.
_KEEP_ZERO = ("arith.truncf", "arith.extf")


def _cast_from(loop, buf, lanes):
    """The buffer the nest at `loop` casts to all of `buf`, or None: its body is one load of that buffer, casts
    that keep a zero (_KEEP_ZERO) and one store of the result where it was read, in `buf` -- banked as that
    buffer is, so an element of one is the same element of the other -- and its trips cover `buf`."""
    if loop.name != "affine.for":
        return None
    nest, inner = _nest(loop)
    loads = [o for o in inner if o.name in _LOADS]
    stores = [o for o in inner if o.name in _STORES]
    casts = [o for o in inner if o.name in _KEEP_ZERO]
    if len(loads) != 1 or len(stores) != 1 or len(casts) != len(inner) - 2:
        return None
    load, store = loads[0], stores[0]
    v = store.operands[0]
    for o in reversed(casts):
        if o.results[0] != v:
            return None
        v = o.operands[0]
    src, whole = load.operands[0], _whole(buf, lanes)
    if (v != load.results[0] or store.operands[1] != buf or buffer_root(src) == buffer_root(buf)
            or _access(load) != _access(store) or not _banked_alike(src, buf) or whole is None):
        return None
    bounds = [loop_bounds(lp) for lp in nest]
    if any(b is None or None in b or b[2] <= 0 for b in bounds):
        return None
    ivs = [lp.regions[0].blocks[0].arguments[0] for lp in nest]
    try:
        starts = _consumer_starts(_access(store), bounds, ivs, bank_layout(buf)[0])
    except _KeptApart:
        return None
    runs = starts and runs_of(starts, ir.VectorType(store.operands[0].type).shape[0])
    return src if runs and covers(runs, whole) else None


_NEST_OPS = ("affine.for", "affine.yield", "affine.apply", "scf.for", "scf.yield",
             "vector.broadcast", "vector.splat")


def within(o, nest):
    """Whether the op `o` is `nest` or inside it."""
    while o is not None and o.name != "func.func":
        if o == nest:
            return True
        o = _parent(o)
        o = op_of(o) if o is not None else None
    return False


def _carried_to(load, buf, op):
    """The buffer an elementwise loop nest moves `buf` to, column for column, or None: `load`
    reads `buf` in a nest of loops that holds nothing but loads, arithmetic and stores, the dot
    `op` is not in it, and every store is to one other buffer at the indices a load of `buf` has.
    What is past a column of `buf` is then past the same column of that buffer, and nowhere else."""
    from ...passes.utils.ir_utils import walk
    if load.name not in _LOADS or buffer_root(load.operands[0]) != buffer_root(buf):
        return None
    nest, o = None, load
    while True:
        o = _parent(o)
        o = op_of(o) if o is not None else None
        if o is None or o.name not in ("affine.for", "scf.for"):
            break
        nest = o
    if nest is None or within(op.operation, nest):
        return None
    reads, stores = set(), []
    for x in walk(nest):
        if x.name in _LOADS:
            if buffer_root(x.operands[0]) == buffer_root(buf):
                reads.add(_access(x))
        elif x.name in _STORES:
            stores.append(x)
        elif x.name not in _NEST_OPS and x.name.split(".")[0] not in _ELEMENTWISE_DIALECTS:
            return None
    if not stores:
        return None
    to = stores[0].operands[1]
    for x in stores:
        if buffer_root(x.operands[1]) != buffer_root(to) or buffer_root(to) == buffer_root(buf) \
                or _access(x) not in reads:
            return None
    return to


def read_only_within(op, buf, axis, columns, known, depth=0, carriers=None):
    """Whether nothing reads `buf` past its first `columns` along `axis` but what cannot tell:
    every user is the dot `op`, a write, an op no run of the program runs with it (never_together), a
    store to memory that clamps the axis within the columns, or a loop that moves the buffer
    element for element to another of which the same holds (_carried_to: the same indices, so the
    same axis); each load of such a loop joins `carriers`."""
    for o, k in _users(buf):
        if o == op.operation or writes_through_this_operand(o, _Use(k)) or never_together(o, op.operation):
            continue
        if o.name == TransferOp.OPERATION_NAME and not is_load(o):
            tx = o.opview
            axes = [] if tx.masked_axes is None else list(int_array(tx.masked_axes))
            high = (interval(list(tx.clamp)[2 * axes.index(axis) + 1], known, choices=True) if axis in axes
                    else None)
            if high is None or high[1] > columns:
                return False
            continue
        to = _carried_to(o, buf, op)
        if (to is None or depth > 2 or ir.MemRefType(to.type).rank != ir.MemRefType(buf.type).rank
                or not read_only_within(op, to, axis, columns, known, depth + 1, carriers)):
            return False
        if carriers is not None:
            carriers.append(o)
    return True


# The folds a column leaves as it was when it gives the fold's identity, by that identity: max(-inf, a) and
# min(+inf, a) are a for every a (maxnumf/minnumf for every a but NaN, which their seed rules out: they make NaN
# only of two NaNs, so a fold seeded with a number never holds one).
_FOLD_IDENTITY = {"arith.maxnumf": float("-inf"), "arith.maximumf": float("-inf"),
                  "arith.minnumf": float("inf"), "arith.minimumf": float("inf")}
_NAN_SKIPPING = ("arith.maxnumf", "arith.minnumf")
_CMPI = {0: lambda a, b: a == b, 1: lambda a, b: a != b, 2: lambda a, b: a < b, 3: lambda a, b: a <= b,
         4: lambda a, b: a > b, 5: lambda a, b: a >= b, 6: lambda a, b: a < b, 7: lambda a, b: a <= b,
         8: lambda a, b: a > b, 9: lambda a, b: a >= b}
_INT_CASTS = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui")


def _float_splat(v):
    """The float every element of the vector constant `v` is, or None."""
    s = _splat_of(v) if isinstance(v.type, ir.VectorType) else None
    if s is None:
        return None
    try:
        return ir.FloatAttr(s).value
    except (TypeError, ValueError):
        return None


# _eval_int's key for the lane a pytorchsim.lane_id is read in.
LANE = "lane"


def tiles_read(op, buf, axis, lanes, tiles):
    """The lane tiles along `axis` (the lanes' axis of the banked buffer `buf`, `tiles` of them) in which anything
    reads `buf` to an effect, sorted; None when that is not shown (every tile is then read). A reader is past the
    dot `op`, a write, or an op no run runs with it; shown of loads only: a vector load whose index along the axis
    lies within one tile of a lane's bank (its start by the bank's strides, the indices loop counters' or
    constants), and whose value goes only to arith.select ops as the picked or the other value. In a tile and a lane the mask's value is computed (_eval_int, the lane a pytorchsim.lane_id
    reads): the load is read there when a chain of selects hands it on to anything else."""
    import itertools
    from ...passes.utils.bank_layout import bank_strides
    read = set()
    for o, k in _users(buf):
        if o == op.operation or writes_through_this_operand(o, _Use(k)) or never_together(o, op.operation):
            continue
        if o.name != "affine.vector_load" or not _one_vector(o.results[0].type) or axis != 0:
            return None
        strides = list(bank_strides(o.operands[0]))
        if len(strides) != 2 or strides[1] != 1:
            return None
        m, idx = _access(o)
        loops, at = [], o.parent
        while at is not None and at.name != "func.func":
            if at.name == "affine.for":
                loops.append(at)
            at = at.parent
        ivs = [lp.regions[0].blocks[0].arguments[0] for lp in loops]
        used = [i for i, iv in enumerate(ivs) if iv in idx]
        bounds = [loop_bounds(loops[i]) for i in used]
        if any(b is None or None in b or b[2] <= 0 for b in bounds):
            return None
        points = list(itertools.product(*[range(lo, hi, st) for lo, hi, st in bounds]))
        if len(points) > _MAX_POINTS:
            return None
        for point in points:
            env = [(ivs[i], x) for i, x in zip(used, point)]
            vals = [_index_value(v, env) for v in idx]
            if None in vals:
                return None
            if m is not None:
                vals = [eval_affine(e, vals[:m.n_dims], vals[m.n_dims:]) for e in m.results]
            # where in a lane's bank the vector starts and ends: a tile of the lanes' axis is that axis' stride
            if len(vals) != len(strides) or min(vals) < 0:
                return None
            start = sum(v * st for v, st in zip(vals, strides))
            first, last = start // strides[axis], (start + ir.VectorType(o.results[0].type).shape[0] - 1) // strides[axis]
            if first != last or last >= tiles:
                return None
            if first in read:
                continue
            for lane in range(lanes):
                at_lane = dict(env)
                at_lane[LANE] = lane
                taken = _taken(o.results[0], at_lane, {})
                if taken is None:
                    return None
                if taken:
                    read.add(first)
                    break
    return sorted(read)


def _taken(v, env, memo, depth=0):
    """Whether the value `v` reaches anything but an arith.select that drops it, the masks as _eval_int reads
    them in `env`; None when a mask is not read."""
    for use in v.uses:
        o = op_of(use.owner)
        if o.name != "arith.select" or use.operand_number == 0 or depth > 16:
            return True
        c = _eval_int(o.operands[0], env, memo)
        if c is None:
            return None
        c = set(c) if isinstance(c, tuple) else {c}
        if (1 if use.operand_number == 1 else 0) not in {int(bool(x)) for x in c}:
            continue
        on = _taken(o.results[0], env, memo, depth + 1)
        if on is None or on:
            return on
    return False


def _int_bits(ty):
    t = ir.VectorType(ty).element_type if isinstance(ty, ir.VectorType) else ty
    if isinstance(t, ir.IndexType):
        return 64
    return ir.IntegerType(t).width if isinstance(t, ir.IntegerType) else None


def _eval_int(v, env, memo):
    """The value of the integer (or i1) scalar or 1-D vector `v` when the loop counters are `env`'s: an int, or a
    tuple of one a lane; None where an op on the way is not one this reads exactly (constants, vector.step,
    broadcasts, integer casts that keep the value, addi/subi/muli without overflow, cmpi, andi/ori/xori)."""
    if v in env:
        return env[v]
    if v in memo:
        return memo[v]
    memo[v] = None
    o = producer(v)
    bits = _int_bits(v.type)
    if o is None or bits is None:
        return None
    n = ir.VectorType(v.type).shape[0] if _one_vector(v.type) else None
    got = None
    if o.name == "arith.constant":
        if n is None:
            got = const_int(v)
        else:
            attr = ir.DenseElementsAttr(o.attributes["value"])
            if attr.is_splat:
                got = (ir.IntegerAttr(attr.get_splat_value()).value,) * n
            else:
                got = tuple(int(x) for x in ir.DenseIntElementsAttr(attr))
    elif o.name == "vector.step" and n is not None:
        got = tuple(range(n))
    elif o.name == "pytorchsim.lane_id" and LANE in env:
        got = env[LANE] if n is None else (env[LANE],) * n
    elif o.name == "arith.divsi":
        a, b = (_eval_int(x, env, memo) for x in o.operands)
        if a is None or b is None or isinstance(a, tuple) != isinstance(b, tuple):
            return None
        pairs = list(zip(a, b)) if isinstance(a, tuple) else [(a, b)]
        if any(x < 0 or y <= 0 for x, y in pairs):
            return None
        got = tuple(x // y for x, y in pairs) if isinstance(a, tuple) else a // b
    elif o.name in ("vector.broadcast", "vector.splat") and n is not None:
        x = _eval_int(o.operands[0], env, memo)
        got = None if x is None or isinstance(x, tuple) else (x,) * n
    elif o.name in _INT_CASTS:
        x = _eval_int(o.operands[0], env, memo)
        neg = x is not None and min(x if isinstance(x, tuple) else (x,)) < 0
        got = None if x is None or (neg and o.name in ("arith.index_castui", "arith.extui")) else x
    elif o.name in ("arith.addi", "arith.subi", "arith.muli", "arith.andi", "arith.ori", "arith.xori",
                    "arith.cmpi"):
        a, b = (_eval_int(x, env, memo) for x in o.operands)
        if a is None or b is None or isinstance(a, tuple) != isinstance(b, tuple):
            return None
        if o.name == "arith.cmpi":
            pred = ir.IntegerAttr(o.attributes["predicate"]).value
            sides = list(a) + list(b) if isinstance(a, tuple) else [a, b]
            if pred not in _CMPI or (pred >= 6 and min(sides) < 0):
                return None
            f = lambda x, y: int(_CMPI[pred](x, y))  # noqa: E731
        else:
            f = {"arith.addi": lambda x, y: x + y, "arith.subi": lambda x, y: x - y,
                 "arith.muli": lambda x, y: x * y, "arith.andi": lambda x, y: x & y,
                 "arith.ori": lambda x, y: x | y, "arith.xori": lambda x, y: x ^ y}[o.name]
        got = tuple(f(x, y) for x, y in zip(a, b)) if isinstance(a, tuple) else f(a, b)
        if o.name != "arith.cmpi" and bits > 1:
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            if any(not lo <= x <= hi for x in (got if isinstance(got, tuple) else (got,))):
                return None
    memo[v] = got
    return got


def _fold_reach(epi, M):
    """How many first columns along M the epilogue's fold takes something of: past them each column it folds
    is a select of the fold's identity (_FOLD_IDENTITY) whose mask is false at every lane, at every trip of
    the walk. M when that is not shown."""
    red = epi.reduce
    if red is None:
        return 0
    comb = producer(red.combined)
    if comb is None or comb.name not in _FOLD_IDENTITY:
        return M
    other = [x for x in comb.operands if x != red.carried]
    sel = producer(other[0]) if len(other) == 1 else None
    if sel is None or sel.name != "arith.select" or _float_splat(sel.operands[2]) != _FOLD_IDENTITY[comb.name]:
        return M
    if comb.name in _NAN_SKIPPING:
        seed = _float_splat(red.init)
        if seed is None or seed != seed:
            return M
    nest, _, _, _ = _levels(epi.nest)
    ivs = [lp.regions[0].blocks[0].arguments[0] for lp in nest]
    bounds = [loop_bounds(lp) for lp in nest]
    if any(b is None or None in b or b[2] <= 0 for b in bounds):
        return M
    points = 1
    for lo, hi, step in bounds:
        points *= max(0, -(-(hi - lo) // step))
    if points > _MAX_POINTS:
        return M
    reach = 0

    def walk(k, env):
        nonlocal reach
        if k < len(ivs):
            lo, hi, step = bounds[k]
            for x in range(lo, hi, step):
                env[ivs[k]] = x
                if not walk(k + 1, env):
                    return False
            return True
        got = _eval_int(sel.operands[0], env, {})
        if got is None:
            return False
        lanes = got if isinstance(got, tuple) else (got,) * ir.VectorType(sel.operands[0].type).shape[0]
        live = [i for i, x in enumerate(lanes) if x]
        if live:
            reach = max(reach, env[ivs[-1]] + live[-1] + 1)
        return True
    return reach if walk(0, {}) else M


def _store_reach(op, epi, known, M):
    """How many first columns along M of the epilogue's buffer anything reads: the highest clamp along that
    axis of the stores that move it to memory, when nothing else reads it past that (read_only_within). M
    when that is not shown; 0 with no buffer."""
    if epi.d is None:
        return 0
    D, axis = epi.outputs[0], 1 - epi.n_axis
    high = 0
    for o, k in _users(D):
        if o.name == TransferOp.OPERATION_NAME and not is_load(o):
            tx = o.opview
            axes = [] if tx.masked_axes is None else list(int_array(tx.masked_axes))
            got = interval(list(tx.clamp)[2 * axes.index(axis) + 1], known) if axis in axes else None
            if got is None:
                return M
            high = max(high, got[1])
    if high >= M or not read_only_within(op, D, axis, high, known):
        return M
    return max(0, high)


def epilogue_reach(op, epi, known, M):
    """How many of C's first columns along M (the inputs' rows) the epilogue `epi` of the dot `op` has an
    effect of: past them what it stores of a column nobody reads (_store_reach) and what it folds of one is its
    fold's identity (_fold_reach). A pop of columns all past them is still popped, its epilogue not run."""
    return min(M, max(_store_reach(op, epi, known, M), _fold_reach(epi, M)))
